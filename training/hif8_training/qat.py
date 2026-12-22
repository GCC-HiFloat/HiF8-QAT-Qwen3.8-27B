"""Per-instance PEFT integration with merged-weight QAT and fixed-scale export."""

from __future__ import annotations

import json
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from vllm_ascend_hif8.exporter import _canonical_activation_group, is_qwen35_target_weight

from .quantization import merged_weight, quantize_ste, weight_scales


def checkpoint_name(name: str) -> str:
    # PEFT prepends base_model.model; keep the underlying HF checkpoint name.
    return name.removeprefix("base_model.model.")


def _effective_weight(module):
    base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
    if not hasattr(module, "lora_A"):
        return base.weight
    active = module.active_adapters
    if len(active) != 1 or module.disable_adapters or module.merged:
        raise ValueError("HiF8 QAT requires exactly one active, unmerged LoRA adapter")
    adapter = active[0]
    if getattr(module.lora_dropout[adapter], "p", 0.0) != 0 or module.use_dora.get(adapter, False):
        raise ValueError("Merged-weight HiF8 QAT requires lora_dropout=0 and use_dora=false")
    return merged_weight(base.weight, module.lora_A[adapter].weight, module.lora_B[adapter].weight,
                         module.scaling[adapter])


def _initialize_weight_scale(module, base):
    if not module._hif8_ready:
        module._hif8_w_scale.copy_(weight_scales(base.weight.detach()))
        module._hif8_ready = True


def _linear_forward(module, x, *args, **kwargs):
    if args or kwargs:
        raise ValueError("HiF8 QAT does not support mixed-batch adapter routing")
    base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
    _initialize_weight_scale(module, base)
    # Activation observers are updated only while training. Recomputed
    # checkpoint forwards repeat a MAX, which is idempotent.
    if module.training and module._hif8_observing:
        with torch.no_grad():
            module._hif8_amax.copy_(torch.maximum(module._hif8_amax, x.detach().float().abs().amax()))
    weight = quantize_ste(_effective_weight(module), module._hif8_w_scale, rowwise=True)
    if module._hif8_observing:
        quantized_x = x  # Collect representative inputs before freezing A8 scales.
    else:
        quantized_x = quantize_ste(x, module._hif8_a_scale)
    with torch.no_grad():
        sample = x.detach().flatten()[:2048].float()
        quantized_sample = quantized_x.detach().flatten()[:2048].float()
        module._hif8_error.copy_((sample - quantized_sample).square().mean())
        module._hif8_energy.copy_(sample.square().mean())
    return F.linear(quantized_x.to(weight.dtype), weight, base.bias)


def _embedding_forward(module, input_ids):
    _initialize_weight_scale(module, module)
    selected = F.embedding(input_ids, module.weight, module.padding_idx, module.max_norm,
                           module.norm_type, module.scale_grad_by_freq, module.sparse)
    scales = module._hif8_w_scale[input_ids.reshape(-1)]
    return quantize_ste(selected.reshape(-1, selected.shape[-1]), scales, rowwise=True).reshape(selected.shape)


class QATRegistry:
    """Owns observer lifecycle and a sidecar saved alongside every adapter.

    PEFT deliberately excludes arbitrary buffers from adapter checkpoints.
    Consequently scales and observer state are explicitly saved/restored;
    silently recalibrating on resume is forbidden.
    """

    def __init__(self, model: nn.Module, *, observer_steps: int = 4):
        if observer_steps < 1:
            raise ValueError("observer_steps must be positive")
        self.observer_steps = observer_steps
        self.frozen = False
        self.modules: dict[str, nn.Module] = {}
        self.groups: dict[str, list[nn.Module]] = {}
        for raw_name, module in list(model.named_modules()):
            name = checkpoint_name(raw_name)
            if not is_qwen35_target_weight(name + ".weight"):
                continue
            # Ignore Linear children inside the PEFT wrapper.
            if not isinstance(module, (nn.Linear, nn.Embedding)) and not hasattr(module, "lora_A"):
                continue
            base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
            if base.weight.requires_grad:
                raise ValueError(f"QAT-LoRA expects a frozen base weight: {name}")
            if hasattr(module, "lora_A"):
                adapter = module.active_adapters[0]
                if getattr(module.lora_dropout[adapter], "p", 0.0) != 0 or module.use_dora.get(adapter, False):
                    raise ValueError("QAT requires zero LoRA dropout and no DoRA")
            module.register_buffer("_hif8_w_scale", torch.ones(base.weight.shape[0], dtype=torch.float32,
                                                              device=base.weight.device), persistent=False)
            module._hif8_ready = False
            module._hif8_observing = True
            self.modules[name] = module
            module._hif8_original_forward = module.forward
            if isinstance(module, nn.Embedding):
                if module.max_norm is not None:
                    raise ValueError("Embedding max_norm is incompatible with frozen weight scales")
                module.forward = MethodType(_embedding_forward, module)
            else:
                for key, initial in [("a_scale", 1.0), ("amax", 0.0), ("error", 0.0), ("energy", 0.0)]:
                    module.register_buffer("_hif8_" + key, torch.tensor(initial, dtype=torch.float32,
                                                                      device=base.weight.device), persistent=False)
                group = _canonical_activation_group(name + ".weight")
                self.groups.setdefault(group, []).append(module)
                module.forward = MethodType(_linear_forward, module)
        if not self.modules or not self.groups:
            raise ValueError("No supported Qwen3.5/3.8 text modules found for QAT")

    @torch.no_grad()
    def end_step(self, step: int):
        if self.frozen:
            return
        groups = list(self.groups.values())
        peaks = torch.stack([torch.stack([m._hif8_amax for m in members]).max() for members in groups])
        if dist.is_initialized():
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        if not torch.isfinite(peaks).all():
            raise RuntimeError("Non-finite activation observer; refusing to freeze invalid HiF8 scales")
        for peak, members in zip(peaks, groups):
            for module in members:
                module._hif8_amax.copy_(peak)
                module._hif8_a_scale.copy_(peak.clamp_min(1e-12))
        if step >= self.observer_steps:
            self.frozen = True
            for module in self.modules.values():
                module._hif8_observing = False

    def metrics(self) -> dict[str, float]:
        modules = [members[0] for members in self.groups.values()]
        error = torch.stack([m._hif8_error for m in modules]).sum()
        energy = torch.stack([m._hif8_energy for m in modules]).sum().clamp_min(1e-20)
        return {"qat/activation_nmse": (error / energy).item(), "qat/scales_frozen": float(self.frozen),
                "qat/weight_count": len(self.modules), "qat/activation_group_count": len(self.groups)}

    def save(self, directory: str | Path, *, step: int):
        from safetensors.torch import save_file
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = {}
        for name, module in self.modules.items():
            if not module._hif8_ready:
                raise RuntimeError(f"QAT weight was never exercised: {name}")
            state[name + ".weight_scale"] = module._hif8_w_scale.detach().float().cpu().contiguous()
        for name, modules in self.groups.items():
            state[name + ".input_scale"] = modules[0]._hif8_a_scale.detach().float().cpu().reshape(1).contiguous()
            state[name + ".observer_amax"] = modules[0]._hif8_amax.detach().float().cpu().reshape(1).contiguous()
        save_file(state, directory / "hif8_qat_scales.safetensors")
        metadata = {"format": "HIF8_QAT_LORA_V1", "step": step, "observer_steps": self.observer_steps,
                    "frozen": self.frozen, "weight_names": list(self.modules), "activation_groups": list(self.groups),
                    "compute": "BF16/FP32 with exact HiF8 Q/DQ and identity STE", "kv_cache_trained": False,
                    "merge": "fp32_delta_and_add_then_base_dtype", "weight_scale": "base_per_row_amax_frozen",
                    "activation_scale": "global_max_observer_then_frozen"}
        (directory / "hif8_qat.json").write_text(json.dumps(metadata, indent=2) + "\n")

    @torch.no_grad()
    def restore(self, directory: str | Path):
        from safetensors.torch import load_file
        directory = Path(directory)
        metadata = json.loads((directory / "hif8_qat.json").read_text())
        if metadata["format"] != "HIF8_QAT_LORA_V1" or set(metadata["weight_names"]) != set(self.modules):
            raise ValueError("QAT checkpoint scope does not match the loaded model")
        if set(metadata["activation_groups"]) != set(self.groups):
            raise ValueError("QAT checkpoint activation groups differ")
        state = load_file(directory / "hif8_qat_scales.safetensors")
        self.observer_steps = int(metadata["observer_steps"])
        self.frozen = bool(metadata["frozen"])
        for name, module in self.modules.items():
            scale = state[name + ".weight_scale"]
            if not torch.isfinite(scale).all() or not (scale > 0).all():
                raise ValueError(f"Invalid checkpoint scale: {name}")
            module._hif8_w_scale.copy_(scale)
            module._hif8_ready = True
            module._hif8_observing = not self.frozen
        for name, modules in self.groups.items():
            scale = state[name + ".input_scale"]
            amax = state[name + ".observer_amax"]
            if (scale.numel() != 1 or amax.numel() != 1 or not torch.isfinite(scale).all()
                    or not (scale > 0).all() or not torch.isfinite(amax).all() or not (amax >= 0).all()):
                raise ValueError(f"Invalid checkpoint activation observer: {name}")
            for module in modules:
                module._hif8_a_scale.copy_(scale.reshape(()))
                module._hif8_amax.copy_(amax.reshape(()))
