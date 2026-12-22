import json

import pytest
import torch
from hif8_training.qat import QATRegistry
from hif8_training.quantization import fake_quantize, merged_weight, quantize_ste
from peft import LoraConfig
from peft.tuners.lora import Linear
from torch import nn
from torch.nn import functional as F

from vllm_ascend_hif8.calibration import static_fake_quantize


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        language = self.model.language_model
        language.embed_tokens = nn.Embedding(32, 8)
        layer = nn.Module()
        language.layers = nn.ModuleList([layer])
        layer.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base = nn.Linear(8, 8, bias=False)
            base.requires_grad_(False)
            config = LoraConfig(r=2, lora_alpha=4, lora_dropout=0)
            setattr(layer.self_attn, name, Linear(base, "default", config=config, r=2, lora_alpha=4))
        language.embed_tokens.requires_grad_(False)

    def forward(self, ids):
        hidden = self.model.language_model.embed_tokens(ids)
        attn = self.model.language_model.layers[0].self_attn
        return attn.o_proj(torch.tanh(attn.q_proj(hidden) + attn.k_proj(hidden) + attn.v_proj(hidden)))


def test_codec_and_identity_ste():
    x = torch.linspace(-50000, 50000, 1001).reshape(7, 143).requires_grad_()
    scale = torch.linspace(0.1, 2, 7)
    actual = quantize_ste(x, scale, rowwise=True)
    expected = static_fake_quantize(x.detach(), scale, group_axis=0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    torch.testing.assert_close(x.grad, gradient, atol=0, rtol=0)


def test_effective_weight_quantization_and_adapter_update(tmp_path):
    torch.manual_seed(7)
    model = Toy()
    qat = QATRegistry(model, observer_steps=1)
    assert not any("_hif8_" in key for key in model.state_dict())
    ids = torch.arange(16).reshape(2, 8)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    for step in range(1, 3):
        optimizer.zero_grad()
        output = model(ids)
        output.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        optimizer.step()
        qat.end_step(step)
    q = model.model.language_model.layers[0].self_attn.q_proj
    assert q.lora_B["default"].weight.abs().sum() > 0
    x = torch.randn(3, 8)
    effective = merged_weight(q.base_layer.weight, q.lora_A["default"].weight,
                              q.lora_B["default"].weight, q.scaling["default"])
    expected = F.linear(fake_quantize(x, q._hif8_a_scale),
                        fake_quantize(effective, q._hif8_w_scale, rowwise=True))
    torch.testing.assert_close(q(x), expected, atol=0, rtol=0)
    assert not q.base_layer.weight.requires_grad
    for members in qat.groups.values():
        for member in members:
            torch.testing.assert_close(member._hif8_a_scale, members[0]._hif8_a_scale, atol=0, rtol=0)
    qat.save(tmp_path, step=2)
    metadata = json.loads((tmp_path / "hif8_qat.json").read_text())
    assert metadata["frozen"] and len(metadata["weight_names"]) == 5


def test_resume_preserves_outputs_and_observers(tmp_path):
    torch.manual_seed(9)
    model = Toy()
    qat = QATRegistry(model, observer_steps=2)
    model(torch.arange(16).reshape(2, 8))
    qat.end_step(1)
    qat.save(tmp_path, step=1)
    restored = Toy()
    new_qat = QATRegistry(restored, observer_steps=99)
    restored.load_state_dict(model.state_dict())
    new_qat.restore(tmp_path)
    assert not new_qat.frozen and new_qat.observer_steps == 2
    input_ids = torch.arange(4).reshape(1, 4)
    model(input_ids)
    restored(input_ids)
    qat.end_step(2)
    new_qat.end_step(2)
    torch.testing.assert_close(model(input_ids), restored(input_ids), atol=0, rtol=0)
    before = new_qat.groups[next(iter(new_qat.groups))][0]._hif8_a_scale.clone()
    restored(input_ids)
    new_qat.end_step(3)
    torch.testing.assert_close(before, new_qat.groups[next(iter(new_qat.groups))][0]._hif8_a_scale)


def test_nonzero_dropout_is_rejected():
    model = Toy()
    q = model.model.language_model.layers[0].self_attn.q_proj
    q.lora_dropout["default"] = nn.Dropout(0.1)
    with pytest.raises(ValueError, match="dropout"):
        QATRegistry(model)
