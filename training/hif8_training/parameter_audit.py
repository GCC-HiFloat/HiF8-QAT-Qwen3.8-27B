"""Exhaustively check trained parameters, merged weights and exported HiF8 bytes."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .benchmark_sources import sha

# The export audit worker sets all paths explicitly before inspecting a shard.
BASE: Path | None = None
MODELS: dict[str, Path] = {}
ADAPTERS: dict[str, Path] = {}


def read(path):
    return json.loads(path.read_text())


def stats():
    return {"numel": 0, "changed": 0, "sum_squared_error": 0.0, "sum_squared_reference": 0.0, "max_abs": 0.0}


def add_stat(result, reference, actual):
    difference = actual.float() - reference.float()
    result["numel"] += reference.numel()
    result["changed"] += int((actual != reference).sum())
    result["sum_squared_error"] += float(difference.square().double().sum())
    result["sum_squared_reference"] += float(reference.float().square().double().sum())
    result["max_abs"] = max(result["max_abs"], float(difference.abs().max()))


def finish(result):
    return {**result, "changed_fraction": result["changed"] / max(1, result["numel"]),
            "rmse": math.sqrt(result["sum_squared_error"] / max(1, result["numel"])),
            "relative_l2": math.sqrt(result["sum_squared_error"] / max(1e-30, result["sum_squared_reference"]))}


def inspect_shard(shard):
    import torch
    from safetensors.torch import load_file

    from vllm_ascend_hif8.calibration import static_quantize_tensor
    from vllm_ascend_hif8.codec import ASCEND_DECODE_TABLE
    from vllm_ascend_hif8.exporter import is_qwen35_target_weight, scale_name

    from .export import adapter_pairs
    from .quantization import merged_weight

    torch.set_num_threads(2)
    pairs = {arm: adapter_pairs(load_file(path / "adapter_model.safetensors")) for arm, path in ADAPTERS.items()}
    base = load_file(BASE / shard)
    merged = {arm: load_file(MODELS[arm] / shard) for arm in ADAPTERS}
    exported = load_file(MODELS["qat_hif8"] / shard)
    scales = load_file(ADAPTERS["qat_merged"] / "hif8_qat_scales.safetensors")
    rows = []
    for name, original in base.items():
        record = {"name": name, "shape": list(original.shape), "numel": original.numel()}
        for arm, adapter_path in ADAPTERS.items():
            actual = merged[arm][name]
            if name not in pairs[arm]:
                record[arm] = {"untouched_bit_exact": torch.equal(actual, original)}
                if not record[arm]["untouched_bit_exact"]:
                    raise ValueError(f"Unexpected update: {arm} {name}")
                continue
            pair = pairs[arm][name]
            configuration = read(adapter_path / "adapter_config.json")
            scaling = configuration["lora_alpha"] / configuration["r"]
            delta = stats()
            for start in range(0, original.shape[0], 1024):
                expected = merged_weight(original[start:start + 1024], pair["A"], pair["B"][start:start + 1024], scaling)
                if not torch.equal(actual[start:start + 1024], expected):
                    raise ValueError(f"Incorrect adapter merge: {arm} {name}")
                add_stat(delta, original[start:start + 1024], actual[start:start + 1024])
            record[arm] = {"merge_bit_exact": True, "update": finish(delta),
                           "lora_a_l2": float(pair["A"].float().norm()),
                           "lora_b_l2": float(pair["B"].float().norm()),
                           "lora_b_nonzero": int(torch.count_nonzero(pair["B"]))}
        if is_qwen35_target_weight(name):
            scale = scales[scale_name(name)]
            if exported[name].dtype != torch.uint8 or not torch.equal(exported[scale_name(name)].reshape(-1), scale):
                raise ValueError(f"Invalid weight/scale export: {name}")
            quantization = stats()
            embedding_rounding = stats()
            lut = torch.tensor(ASCEND_DECODE_TABLE, dtype=torch.float32)
            for start in range(0, original.shape[0], 128):
                weight = merged["qat_merged"][name][start:start + 128]
                scale_chunk = scale[start:start + 128]
                encoded, _ = static_quantize_tensor(weight, scale_chunk, group_axis=0)
                if not torch.equal(encoded, exported[name][start:start + 128]):
                    raise ValueError(f"Incorrect exported HiF8 bytes: {name}")
                decoded = (lut[encoded.long()] * scale_chunk[:, None]).to(weight.dtype)
                add_stat(quantization, weight, decoded)
                if name.endswith("embed_tokens.weight"):
                    deployed = lut.to(torch.bfloat16)[encoded.long()] * scale_chunk.to(torch.bfloat16)[:, None]
                    add_stat(embedding_rounding, decoded, deployed)
            record["hif8"] = {"encoded_bytes_bit_exact": True, "scale_bit_exact": True,
                              "qdq_error": finish(quantization)}
            if embedding_rounding["numel"]:
                record["embedding_deployment_rounding"] = finish(embedding_rounding)
        elif not torch.equal(exported[name], merged["qat_merged"][name]):
            raise ValueError(f"Untargeted export tensor changed: {name}")
        rows.append(record)
    for name, value in exported.items():
        if name.endswith("input_scale") and not torch.equal(value.reshape(-1), scales[name].reshape(-1)):
            raise ValueError(f"Activation scale changed: {name}")
    return {"shard": shard, "rows": rows,
            "sha256": {arm: sha(directory / shard) for arm, directory in MODELS.items()}}


def inspect_quantized_updates(shard):
    """Measure which trained changes survive the actual fixed-scale encoding."""
    import torch
    from safetensors.torch import load_file

    from vllm_ascend_hif8.calibration import static_quantize_tensor
    from vllm_ascend_hif8.exporter import is_qwen35_target_weight, scale_name

    torch.set_num_threads(2)
    base = load_file(BASE / shard)
    exported = load_file(MODELS["qat_hif8"] / shard)
    rows = []
    for name, original in base.items():
        if not is_qwen35_target_weight(name):
            continue
        scale = exported[scale_name(name)].reshape(-1)
        changed = 0
        for start in range(0, original.shape[0], 128):
            before, _ = static_quantize_tensor(original[start:start + 128], scale[start:start + 128], group_axis=0)
            changed += int((before != exported[name][start:start + 128]).sum())
        rows.append({"name": name, "numel": original.numel(), "changed_codes": changed,
                     "changed_fraction": changed / original.numel()})
    return {"shard": shard, "rows": rows}
