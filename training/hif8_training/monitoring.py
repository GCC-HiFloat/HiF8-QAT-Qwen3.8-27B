"""Per-rank training measurements and scale checkpoint callbacks."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from .compat import validate_optimizer_parameters


class TrainingMonitor(TrainerCallback):
    def __init__(self, *, model, qat=None):
        self.model = model
        self.qat = qat
        self.writer = None
        self.started = None
        self.tokens = None
        self.supervised_tokens = None
        self.history = []
        self.handle = model.register_forward_pre_hook(self.count_tokens, with_kwargs=True)

    def count_tokens(self, module, args, kwargs):
        if not module.training or self.tokens is None:
            return
        ids = kwargs.get("input_ids")
        if ids is not None:
            mask = kwargs.get("attention_mask")
            self.tokens.add_(mask.sum() if mask is not None else ids.numel())
        labels = kwargs.get("labels")
        if labels is not None and self.supervised_tokens is not None:
            self.supervised_tokens.add_(labels[..., 1:].ne(-100).sum())

    def on_train_begin(self, args, state, control, **kwargs):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.device = next(self.model.parameters()).device
        self.backend = torch.npu if self.device.type == "npu" else None
        self.directory = Path(args.output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.optimizer = kwargs["optimizer"]
        self.optimizer_parameter_count = validate_optimizer_parameters(self.model, self.optimizer)
        if state.global_step and len(self.optimizer.state) != self.optimizer_parameter_count:
            raise RuntimeError("Resume did not restore every trainable adapter's optimizer state")
        (self.directory / f"optimizer-rank-{self.rank:02d}.json").write_text(json.dumps({
            "rank": self.rank, "unique_trainable_tensors": self.optimizer_parameter_count,
            "restored_state_tensors": len(self.optimizer.state), "start_step": state.global_step,
        }, indent=2) + "\n")
        self.tokens = torch.zeros((), dtype=torch.float32, device=self.device)
        self.supervised_tokens = torch.zeros_like(self.tokens)
        if self.rank == 0:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.directory / "telemetry"))

    def on_step_begin(self, args, state, control, **kwargs):
        self.tokens.zero_()
        self.supervised_tokens.zero_()
        if self.backend:
            self.backend.synchronize()
            self.backend.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if self.backend:
            self.backend.synchronize()
        duration = time.perf_counter() - self.started
        if len(self.optimizer.state) != self.optimizer_parameter_count:
            raise RuntimeError("Optimizer failed to update every trainable adapter tensor")
        if self.qat:
            self.qat.end_step(state.global_step)
        mib = 1024 ** 2
        metrics = {
            "step": state.global_step, "rank": self.rank, "step_seconds": duration,
            "tokens": self.tokens.item(),
            "supervised_tokens": self.supervised_tokens.item(),
            "allocated_mib": self.backend.memory_allocated() / mib if self.backend else 0,
            "reserved_mib": self.backend.memory_reserved() / mib if self.backend else 0,
            "peak_allocated_mib": self.backend.max_memory_allocated() / mib if self.backend else 0,
            "peak_reserved_mib": self.backend.max_memory_reserved() / mib if self.backend else 0,
        }
        if self.qat:
            metrics.update(self.qat.metrics())
        with (self.directory / f"rank-{self.rank:02d}.jsonl").open("a") as file:
            file.write(json.dumps(metrics, allow_nan=False) + "\n")
        sample = torch.tensor([duration, metrics["tokens"], metrics["peak_allocated_mib"],
                               metrics["peak_reserved_mib"], metrics["supervised_tokens"]],
                              device=self.device, dtype=torch.float32)
        world = dist.get_world_size() if dist.is_initialized() else 1
        gathered = [torch.empty_like(sample) for _ in range(world)]
        if dist.is_initialized():
            dist.all_gather(gathered, sample)
        else:
            gathered = [sample]
        if self.writer:
            rows = torch.stack(gathered).cpu().tolist()
            elapsed = max(row[0] for row in rows)
            throughput = sum(row[1] for row in rows) / max(elapsed, 1e-9)
            self.writer.add_scalar("performance/global_tokens_per_second", throughput, state.global_step)
            self.writer.add_scalar("performance/global_supervised_tokens_per_second",
                                   sum(row[4] for row in rows) / max(elapsed, 1e-9), state.global_step)
            self.writer.add_scalar("performance/step_seconds", elapsed, state.global_step)
            for rank, row in enumerate(rows):
                self.writer.add_scalar(f"memory/rank_{rank:02d}_peak_allocated_mib", row[2], state.global_step)
                self.writer.add_scalar(f"memory/rank_{rank:02d}_peak_reserved_mib", row[3], state.global_step)
            for key, value in metrics.items():
                if key.startswith("qat/"):
                    self.writer.add_scalar(key, value, state.global_step)
            self.writer.flush()
            (self.directory / "latest_metrics.json").write_text(json.dumps({
                "step": state.global_step, "global_tokens_per_second": throughput,
                "step_seconds": elapsed, "ranks": rows, "qat": self.qat.metrics() if self.qat else None,
                "global_supervised_tokens": sum(row[4] for row in rows),
            }, indent=2) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        for key in ("loss", "grad_norm", "eval_loss"):
            if key in logs and not math.isfinite(float(logs[key])):
                raise RuntimeError(f"Training produced non-finite {key} at step {state.global_step}")
        if self.rank == 0:
            record = {"step": state.global_step, **logs}
            self.history.append(record)
            with (self.directory / "metrics.jsonl").open("a") as file:
                file.write(json.dumps(record, default=str, allow_nan=False) + "\n")
            if self.writer:
                for key, value in logs.items():
                    if isinstance(value, (int, float)):
                        self.writer.add_scalar("training/" + key, value, state.global_step)

    def on_save(self, args, state, control, **kwargs):
        checkpoint = self.directory / f"checkpoint-{state.global_step}"
        validate_optimizer_parameters(self.model, self.optimizer)
        (checkpoint / f"optimizer_health_rank{self.rank}.json").write_text(json.dumps({
            "rank": self.rank, "parameter_tensors": self.optimizer_parameter_count,
            "state_tensors": len(self.optimizer.state), "step": state.global_step,
        }, indent=2) + "\n")
        if self.qat and self.rank == 0:
            self.qat.save(checkpoint, step=state.global_step)
        if dist.is_initialized():
            dist.barrier()
        if self.rank == 0:
            world = dist.get_world_size() if dist.is_initialized() else 1
            required = ["adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "scheduler.pt"]
            required += [f"optimizer_0_rank{rank}.bin" for rank in range(world)]
            required += [f"optimizer_health_rank{rank}.json" for rank in range(world)]
            if world > 1:
                required += [f"rng_state_{rank}.pth" for rank in range(world)]
            if self.qat:
                required += ["hif8_qat.json", "hif8_qat_scales.safetensors"]
            missing = [name for name in required if not (checkpoint / name).is_file()]
            if missing:
                raise RuntimeError(f"Incomplete training checkpoint: {missing}")
            (checkpoint / "checkpoint_complete.json").write_text(json.dumps({
                "step": state.global_step, "world_size": world,
                "precision": "hif8_qat" if self.qat else "bf16", "files": required,
            }, indent=2) + "\n")

    def on_train_end(self, args, state, control, **kwargs):
        if self.qat and self.rank == 0:
            self.qat.save(self.directory, step=state.global_step)
        if self.writer:
            self.writer.close()
        self.handle.remove()
