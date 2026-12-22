"""Importable vLLM worker audit used across both spawn boundaries."""

import hashlib


def audit(model):
    import torch
    import torch_npu  # noqa: F401

    digest = hashlib.sha256()
    weights, activations = 0, 0
    kv8_layers = 0
    for name, module in model.named_modules():
        kv8_layers += int(bool(getattr(getattr(module, "impl", None), "_hif8_kv_cache", False)))
        if hasattr(module, "_hif8_compute_backend"):
            if module.weight.dtype != torch.uint8:
                raise ValueError(f"HiF8 weight was not stored as uint8: {name}")
            weights += 1
            for key in ("weight_scale", "input_scale"):
                if hasattr(module, key):
                    scale = getattr(module, key).detach().float().cpu()
                    if not torch.isfinite(scale).all() or not (scale > 0).all():
                        raise ValueError(f"Invalid scale: {name}.{key}")
                    digest.update(f"{name}.{key}".encode())
                    digest.update(scale.numpy().tobytes())
            activations += int(hasattr(module, "input_scale"))
    if kv8_layers:
        raise ValueError("This W8A8 reload requires BF16 KV; set HIF8_DISABLE_KV_CACHE=1")
    return {"hif8_modules": weights, "activation_scales": activations,
            "scale_sha256": digest.hexdigest(), "kv8_attention_layers": kv8_layers}
