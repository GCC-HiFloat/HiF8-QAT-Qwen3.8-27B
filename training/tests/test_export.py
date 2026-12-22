import json

import pytest
import torch
from hif8_training.export import merge_checkpoint, quantize_checkpoint, write_json
from hif8_training.quantization import fake_quantize, merged_weight, weight_scales
from safetensors.torch import load_file, save_file

from vllm_ascend_hif8.codec import ASCEND_DECODE_TABLE
from vllm_ascend_hif8.exporter import _canonical_activation_group, scale_name


def fixture_checkpoint(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    config = {"model_type": "qwen3_5", "text_config": {"layer_types": ["full_attention"],
               "num_hidden_layers": 1, "num_key_value_heads": 2}}
    write_json(base / "config.json", config)
    prefix = "model.language_model.layers.0."
    names = [prefix + "self_attn." + key + ".weight" for key in ("q_proj", "k_proj", "v_proj", "o_proj")]
    names += [prefix + "mlp." + key + ".weight" for key in ("gate_proj", "up_proj", "down_proj")]
    names += ["model.language_model.embed_tokens.weight"]
    torch.manual_seed(33)
    state = {key: torch.randn(8, 8).bfloat16() for key in names}
    state["lm_head.weight"] = torch.randn(8, 8).bfloat16()
    save_file(state, base / "model-00001-of-00001.safetensors")
    write_json(base / "model.safetensors.index.json", {
        "metadata": {}, "weight_map": {key: "model-00001-of-00001.safetensors" for key in state}})
    write_json(adapter / "adapter_config.json", {"peft_type": "LORA", "r": 2, "lora_alpha": 4,
                                                "base_model_name_or_path": str(base), "bias": "none"})
    a, b = torch.randn(2, 8), torch.randn(8, 2)
    module = names[0].removesuffix(".weight")
    save_file({f"base_model.model.{module}.lora_A.weight": a,
               f"base_model.model.{module}.lora_B.weight": b}, adapter / "adapter_model.safetensors")
    groups = sorted({g for name in names if (g := _canonical_activation_group(name))})
    scales = {scale_name(name): weight_scales(state[name]) for name in names}
    scales.update({group + ".input_scale": torch.tensor([1.23]) for group in groups})
    save_file(scales, adapter / "hif8_qat_scales.safetensors")
    write_json(adapter / "hif8_qat.json", {"format": "HIF8_QAT_LORA_V1", "frozen": True,
               "weight_names": [name.removesuffix(".weight") for name in names], "activation_groups": groups})
    return base, adapter, state, a, b, names[0], scales


def test_streamed_export_matches_training_effective_weight(tmp_path):
    base, adapter, source, a, b, name, scales = fixture_checkpoint(tmp_path)
    merged, output = tmp_path / "merged", tmp_path / "hif8"
    merge_checkpoint(base, adapter, merged)
    effective = merged_weight(source[name], a, b, 2)
    merged_state = load_file(merged / "model-00001-of-00001.safetensors")
    torch.testing.assert_close(merged_state[name], effective, atol=0, rtol=0)
    result = quantize_checkpoint(merged, output)
    assert result == {"quantized_modules": 8, "activation_groups": 4, "kv_mode": "bf16"}
    exported = load_file(output / "model-00001-of-00001.safetensors")
    decoded = torch.tensor(ASCEND_DECODE_TABLE)[exported[name].long()] * exported[scale_name(name)]
    torch.testing.assert_close(decoded.bfloat16(), fake_quantize(effective, scales[scale_name(name)], rowwise=True),
                               atol=0, rtol=0)
    # Export must preserve frozen training scales, not recompute them after merging.
    torch.testing.assert_close(exported[scale_name(name)].reshape(-1), scales[scale_name(name)], atol=0, rtol=0)
    torch.testing.assert_close(exported["lm_head.weight"], source["lm_head.weight"], atol=0, rtol=0)
    assert exported[name].dtype == torch.uint8
    metadata = json.loads((output / "hif8_metadata.json").read_text())
    assert metadata["kv_cache"]["mode"] == "bf16"
    assert json.loads((output / "training_export.json").read_text())["stage"] == "qat_hif8"


def test_unfrozen_qat_export_is_rejected(tmp_path):
    base, adapter, *_ = fixture_checkpoint(tmp_path)
    merged = tmp_path / "merged"
    merge_checkpoint(base, adapter, merged)
    metadata = json.loads((merged / "hif8_qat.json").read_text())
    metadata["frozen"] = False
    write_json(merged / "hif8_qat.json", metadata)
    with pytest.raises(ValueError, match="frozen"):
        quantize_checkpoint(merged, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
