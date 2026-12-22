"""Stream LoRA merging and fixed-scale QAT export without loading the model.

W/A scales come from the training checkpoint. KV8 is optional and requires a
fresh calibration artifact identifying the merged BF16 checkpoint. Without
that artifact, the export explicitly keeps the inference KV cache in BF16.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from vllm_ascend_hif8.calibration import file_sha256, static_quantize_tensor
from vllm_ascend_hif8.exporter import (
    METADATA_FILENAME,
    QUANT_DESCRIPTION_FILENAME,
    STATIC_QUANT_TYPE,
    _canonical_activation_group,
    _copy_model_files,
    _load_index,
    _validate_calibration_for_checkpoint,
    build_quant_description,
    expected_target_count,
    is_qwen35_target_weight,
    scale_name,
)

from .qat import checkpoint_name
from .quantization import merged_weight


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def adapter_pairs(state):
    pairs = {}
    for key, tensor in state.items():
        match = re.match(r"(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$", key)
        if match is None:
            raise ValueError(f"Unsupported adapter tensor: {key}")
        name = checkpoint_name(match[1]) + ".weight"
        if not is_qwen35_target_weight(name):
            raise ValueError(f"Adapter is outside the text QAT scope: {key}")
        pair = pairs.setdefault(name, {})
        if match[2] in pair:
            raise ValueError(f"Multiple adapters for {name}")
        pair[match[2]] = tensor
    if not pairs or any(set(pair) != {"A", "B"} for pair in pairs.values()):
        raise ValueError("Adapter must contain complete A/B pairs")
    return pairs


def prepare_output(source, output):
    if source.resolve() == output.resolve() or output.exists():
        raise FileExistsError("Export requires a new output directory")
    output.mkdir(parents=True)


def write_index(output, weight_map, size):
    write_json(output / "model.safetensors.index.json", {"metadata": {"total_size": size}, "weight_map": weight_map})


def merge_checkpoint(base: Path, adapter: Path, output: Path):
    configuration = read_json(adapter / "adapter_config.json")
    if configuration.get("peft_type") != "LORA" or configuration.get("bias", "none") != "none":
        raise ValueError("Only plain, bias-free LoRA is supported")
    for option in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save"):
        if configuration.get(option):
            raise ValueError(f"Unsupported adapter option: {option}")
    source_path = configuration.get("base_model_name_or_path")
    if source_path and Path(source_path).exists() and Path(source_path).resolve() != base.resolve():
        raise ValueError("Adapter base checkpoint does not match --base")
    pairs = adapter_pairs(load_file(adapter / "adapter_model.safetensors"))
    scaling = configuration["lora_alpha"] / configuration["r"]
    weight_map, _ = _load_index(base)
    if not set(pairs).issubset(weight_map):
        raise ValueError("Adapter targets are absent from the source checkpoint")
    prepare_output(base, output)
    shards = set(weight_map.values())
    _copy_model_files(base, output, shards)
    total_size = 0
    merged_names = set()
    for shard in sorted(shards):
        state = load_file(base / shard)
        for name, pair in pairs.items():
            if name not in state:
                continue
            weight = state[name]
            # Bound the FP32 merge temporary for the widest projections.
            for start in range(0, weight.shape[0], 1024):
                weight[start:start + 1024] = merged_weight(
                    weight[start:start + 1024], pair["A"], pair["B"][start:start + 1024], scaling)
            merged_names.add(name)
        save_file(state, output / shard)
        total_size += sum(t.numel() * t.element_size() for t in state.values())
        print(f"Merged {shard}", flush=True)
    if merged_names != set(pairs):
        raise RuntimeError("Incomplete adapter merge")
    write_index(output, weight_map, total_size)
    for name in ("hif8_qat.json", "hif8_qat_scales.safetensors"):
        if (adapter / name).exists():
            shutil.copy2(adapter / name, output / name)
    write_json(output / "training_export.json", {
        "stage": "merged_bf16", "base": str(base.resolve()), "adapter": str(adapter.resolve()),
        "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
        "base_config_sha256": file_sha256(base / "config.json"),
        "merge": "fp32_delta_and_add_then_base_dtype", "merged_modules": len(merged_names),
    })
    return {"merged_modules": len(merged_names), "total_size": total_size}


def quantize_checkpoint(merged: Path, output: Path, *, kv_calibration: Path | None = None):
    qat = read_json(merged / "hif8_qat.json")
    if qat.get("format") != "HIF8_QAT_LORA_V1" or not qat.get("frozen"):
        raise ValueError("Export requires a completed QAT checkpoint with frozen scales")
    scales = load_file(merged / "hif8_qat_scales.safetensors")
    config = read_json(merged / "config.json")
    weight_map, _ = _load_index(merged)
    shards = set(weight_map.values())
    target_names = {name for name in weight_map if is_qwen35_target_weight(name)}
    if target_names != {name + ".weight" for name in qat["weight_names"]}:
        raise ValueError("QAT scales do not exactly cover the merged checkpoint")
    if len(target_names) != expected_target_count(config):
        raise ValueError("Unexpected quantized weight count for this model")
    calibration = None
    if kv_calibration:
        calibration = read_json(kv_calibration)
        # Verifies ALL source shard hashes, topology and KV head counts.
        _validate_calibration_for_checkpoint(calibration, input_dir=merged, config=config,
                                             tensor_names=set(weight_map), shard_names=shards)
    prepare_output(merged, output)
    _copy_model_files(merged, output, shards)
    output_map = dict(weight_map)
    total_size, layers, written_groups = 0, {}, set()
    for shard in sorted(shards):
        state = load_file(merged / shard)
        for name in list(state):
            if name not in target_names:
                continue
            weight = state[name]
            scale = scales[scale_name(name)]
            if scale.shape != (weight.shape[0],) or not torch.isfinite(scale).all() or not (scale > 0).all():
                raise ValueError(f"Invalid frozen weight scale: {name}")
            encoded = torch.empty_like(weight, dtype=torch.uint8)
            for start in range(0, weight.shape[0], 256):
                encoded[start:start + 256], _ = static_quantize_tensor(
                    weight[start:start + 256], scale[start:start + 256], group_axis=0)
            state[name] = encoded
            state[scale_name(name)] = scale.reshape(-1, 1)
            output_map[scale_name(name)] = shard
            group = _canonical_activation_group(name)
            if group and group not in written_groups and name == group + ".weight":
                a_scale = scales[group + ".input_scale"]
                if a_scale.numel() != 1 or not torch.isfinite(a_scale).all() or not (a_scale > 0).all():
                    raise ValueError(f"Invalid frozen activation scale: {group}")
                state[group + ".input_scale"] = a_scale
                output_map[group + ".input_scale"] = shard
                written_groups.add(group)
            layers[name] = {"shape": list(weight.shape), "stored_dtype": "uint8", "encoding": "ascend_hifloat8",
                            "scale": "per_output_channel_fp32", "weight_scale_mode": "qat_frozen",
                            "activation": "static_per_tensor_fp32" if group else "none"}
        save_file(state, output / shard)
        total_size += sum(t.numel() * t.element_size() for t in state.values())
        print(f"Quantized {shard}", flush=True)
    if written_groups != set(qat["activation_groups"]):
        raise RuntimeError("Incomplete activation scale export")
    write_index(output, output_map, total_size)
    description = build_quant_description(tuple(weight_map), static_activation=True, model_type=config["model_type"])
    write_json(output / QUANT_DESCRIPTION_FILENAME, description)
    kv = {"mode": "bf16", "reason": "KV8 was not trained; requires independent merged-model calibration"}
    if calibration:
        kv = {"mode": "static_per_layer_per_head", "layers": {
            layer: {"key_scales": entry["key"]["scales"], "value_scales": entry["value"]["scales"]}
            for layer, entry in calibration["kv_cache"]["layers"].items()}}
    metadata = {"format": STATIC_QUANT_TYPE, "model_type": config["model_type"], "byte_layout": "ascend_hifloat8",
                "activation_quantization": "static_per_linear_input_tensor", "weight_quantization": "per_output_channel",
                "weight_scale_mode": "qat_frozen", "output_dtype": "bfloat16", "layers": layers,
                "quantized_layer_count": len(layers), "static_activation_scale_count": len(written_groups),
                "kv_cache": kv, "qat": qat, "qat_scales_sha256": file_sha256(merged / "hif8_qat_scales.safetensors")}
    if calibration:
        metadata["kv_calibration"] = calibration
    write_json(output / METADATA_FILENAME, metadata)
    write_json(output / "training_export.json", {
        "stage": "qat_hif8", "merged": str(merged.resolve()), "kv_mode": kv["mode"],
        "quantized_modules": len(layers), "activation_groups": len(written_groups),
        "qat_scales_sha256": metadata["qat_scales_sha256"],
    })
    return {"quantized_modules": len(layers), "activation_groups": len(written_groups), "kv_mode": kv["mode"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--base", type=Path, required=True)
    merge.add_argument("--adapter", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    quantize = sub.add_parser("quantize")
    quantize.add_argument("--merged", type=Path, required=True)
    quantize.add_argument("--output", type=Path, required=True)
    quantize.add_argument("--kv-calibration", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.command == "merge":
        result = merge_checkpoint(args.base, args.adapter, args.output)
    else:
        result = quantize_checkpoint(args.merged, args.output, kv_calibration=args.kv_calibration)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
