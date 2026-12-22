"""ms-swift entry point, launched through Accelerate on all selected NPUs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, required=True)
    options = parser.parse_args()
    recipe = json.loads(options.recipe.read_text())

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    from swift.arguments import SftArguments
    from swift.pipelines.train.sft import SwiftSft

    from .compat import discard_nonloader_parameters, use_sharded_optimizer_checkpoints
    from .monitoring import TrainingMonitor
    from .qat import QATRegistry

    use_sharded_optimizer_checkpoints()

    class HiF8Sft(SwiftSft):
        def prepare_model(self, args, model, **kwargs):
            model = super().prepare_model(args, model, **kwargs)
            model.config.use_cache = False
            if hasattr(model.config, "text_config"):
                model.config.text_config.use_cache = False
            if recipe.get("loss_chunk_size", 0):
                from .chunked_loss import install_chunked_loss
                install_chunked_loss(model, recipe["loss_chunk_size"])
            self.qat = None
            if recipe["precision"] == "hif8_qat":
                self.qat = QATRegistry(model, observer_steps=recipe["observer_steps"])
                if args.resume_from_checkpoint:
                    self.qat.restore(args.resume_from_checkpoint)
            discarded = discard_nonloader_parameters(model)
            rank = int(os.environ.get("RANK", "0"))
            metadata = {
                "rank": rank, "nonloader_parameters_on_meta": discarded,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "qat_weights": len(self.qat.modules) if self.qat else 0,
                "qat_activation_groups": len(self.qat.groups) if self.qat else 0,
                "loss_chunk_size": recipe.get("loss_chunk_size", 0),
                "gdn_backends": sorted({m.chunk_gated_delta_rule.__module__ for m in model.modules()
                                         if hasattr(m, "chunk_gated_delta_rule")}),
            }
            (Path(args.output_dir) / f"model-rank-{rank:02d}.json").write_text(json.dumps(metadata, indent=2) + "\n")
            self.monitor = TrainingMonitor(model=model, qat=self.qat)
            return model

        def train(self, trainer):
            # Swift builds its own callback list in Trainer.__init__.
            plugin = trainer.accelerator.state.fsdp_plugin
            if not plugin.cpu_ram_efficient_loading:
                raise RuntimeError("This 16-device recipe requires CPU-efficient FSDP loading")
            trainer.add_callback(self.monitor)
            return super().train(trainer)

    pipeline = HiF8Sft(SftArguments(**recipe["swift"]))
    pipeline.main()


if __name__ == "__main__":
    main()
