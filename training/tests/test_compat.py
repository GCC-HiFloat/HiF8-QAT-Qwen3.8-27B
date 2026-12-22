import pytest
import torch
from hif8_training.compat import discard_nonloader_parameters, validate_optimizer_parameters
from torch import nn


def test_nonloader_drops_parameters_but_preserves_real_buffers(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("RANK", "7")
    monkeypatch.setenv("FSDP_VERSION", "2")
    monkeypatch.setenv("FSDP_CPU_RAM_EFFICIENT_LOADING", "true")
    model = nn.Linear(8, 4, bias=False)
    model.weight.requires_grad_(False)
    model.register_parameter("adapter", nn.Parameter(torch.randn(4, 2)))
    original_adapter = model.adapter
    model.register_buffer("observer", torch.tensor([1.25]))
    model.register_buffer("rotary", torch.tensor([2.5]), persistent=False)
    assert discard_nonloader_parameters(model)
    assert model.weight.device.type == "meta"
    assert model.adapter is original_adapter and model.adapter.device.type == "cpu"
    assert model.adapter.data_ptr() != 0
    assert model.observer.device.type == "cpu" and model.observer.item() == 1.25
    assert model.rotary.device.type == "cpu" and model.rotary.item() == 2.5
    assert "observer" in model.state_dict() and "rotary" not in model.state_dict()


def test_rank_zero_keeps_source_values(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("FSDP_VERSION", "2")
    monkeypatch.setenv("FSDP_CPU_RAM_EFFICIENT_LOADING", "true")
    model = nn.Linear(8, 4)
    original = model.weight.detach().clone()
    assert not discard_nonloader_parameters(model)
    torch.testing.assert_close(model.weight, original, atol=0, rtol=0)


def test_optimizer_audit_rejects_silent_remapping():
    from types import SimpleNamespace

    model = nn.Linear(8, 4)
    optimizer = torch.optim.AdamW(model.parameters())
    assert validate_optimizer_parameters(model, optimizer) == 2
    invalid = SimpleNamespace(param_groups=[{"params": [model.weight, model.weight]}])
    with pytest.raises(RuntimeError, match="unique trainable"):
        validate_optimizer_parameters(model, invalid)
