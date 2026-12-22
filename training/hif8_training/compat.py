"""Narrow, version-checked compatibility fixes in the training process only."""

import os
from copy import copy
from importlib.metadata import version
from pathlib import Path


def discard_nonloader_parameters(model):
    """Release nonzero ranks' CPU placeholders before Swift's FP32 conversion.

    Transformers materializes these even with CPU-efficient FSDP loading.
    Accelerate FSDP2 broadcasts rank 0's complete parameter state after meta
    sharding, so nonzero ranks do not need to retain them. Preserve all real
    buffers. Keep trainable adapters on CPU: Accelerate 1.15 maps optimizer
    parameters by data_ptr(), which is zero for every meta tensor.
    """
    if version("accelerate") != "1.15.0":
        raise RuntimeError("Revalidate the FSDP initialization adapter before changing Accelerate version")
    # Trainer may initialize the process group AFTER prepare_model. torchrun
    # already supplies authoritative rank/world values at this point.
    if (int(os.environ.get("WORLD_SIZE", "1")) <= 1 or int(os.environ.get("RANK", "0")) == 0
            or os.environ.get("FSDP_VERSION") != "2"
            or os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING", "false").lower() != "true"):
        return False
    import torch

    replacements = {}
    for module in model.modules():
        for name, value in list(module._parameters.items()):
            if value is not None and not value.requires_grad:
                if id(value) not in replacements:
                    replacements[id(value)] = torch.nn.Parameter(
                        torch.empty_like(value, device="meta"), requires_grad=False)
                module.register_parameter(name, replacements[id(value)])
    return True


def validate_optimizer_parameters(model, optimizer):
    """Reject silent FSDP optimizer remapping to duplicate/frozen parameters."""
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError("Optimizer parameters do not exactly match the unique trainable adapter parameters")
    return len(actual)


def use_sharded_optimizer_checkpoints():
    """Keep adapter model exports full, save optimizer state per rank.

    Avoid thousands of small HCCL gathers and host transfers on rank 0 when
    saving Adam states. Accelerate provides this path via use_dcp=False;
    loading uses the matching API. The demo requires the same 16-rank layout
    on resume, and still saves optimizer/scheduler/RNG for stateful continuation.
    """
    import transformers.trainer as trainer_module
    from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType

    if getattr(trainer_module.save_fsdp_optimizer, "_hif8_sharded_optimizer", False):
        return
    original_save = trainer_module.save_fsdp_optimizer
    original_load = trainer_module.load_fsdp_optimizer
    original_restore = trainer_module.Trainer._load_optimizer_and_scheduler

    def sharded(plugin):
        result = copy(plugin)
        result.state_dict_type = StateDictType.SHARDED_STATE_DICT
        result.state_dict_config = ShardedStateDictConfig(offload_to_cpu=True)
        result.optim_state_dict_config = ShardedOptimStateDictConfig(offload_to_cpu=True)
        return result

    def save(plugin, accelerator, optimizer, model, output_dir, optimizer_index=0, **kwargs):
        if plugin.fsdp_version != 2:
            raise ValueError("This checkpoint adapter is for FSDP2 only")
        return original_save(sharded(plugin), accelerator, optimizer, model, output_dir,
                             optimizer_index=optimizer_index, use_dcp=False)

    def load(plugin, accelerator, optimizer, model, input_dir, optimizer_index=0, **kwargs):
        path = Path(input_dir) / f"optimizer_{optimizer_index}_rank{accelerator.process_index}.bin"
        if not path.is_file():
            raise FileNotFoundError(f"Missing sharded optimizer checkpoint: {path}")
        kwargs.pop("use_dcp", None)
        return original_load(sharded(plugin), accelerator, optimizer, model, input_dir,
                             optimizer_index=optimizer_index, use_dcp=False, **kwargs)

    def restore(trainer, checkpoint):
        # Transformers detects optimizer.bin or a DCP directory, but its
        # current existence check misses Accelerate's per-rank .bin layout.
        if checkpoint is None or not trainer.is_fsdp_enabled:
            return original_restore(trainer, checkpoint)
        path = Path(checkpoint) / f"optimizer_0_rank{trainer.accelerator.process_index}.bin"
        if not path.is_file():
            return original_restore(trainer, checkpoint)
        import torch

        load(trainer.accelerator.state.fsdp_plugin, trainer.accelerator, trainer.optimizer,
             trainer.model, checkpoint, **trainer_module.get_fsdp_ckpt_kwargs())
        trainer.lr_scheduler.load_state_dict(torch.load(
            Path(checkpoint) / "scheduler.pt", map_location="cpu", weights_only=True))

    save._hif8_sharded_optimizer = True
    trainer_module.save_fsdp_optimizer = save
    trainer_module.load_fsdp_optimizer = load
    trainer_module.Trainer._load_optimizer_and_scheduler = restore
