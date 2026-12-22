import os

import pytest
import torch
from hif8_training.chunked_loss import chunked_causal_loss
from torch.nn import functional as F

if os.environ.get("HIF8_RUN_NPU_TESTS") == "1":
    # Register the private-use backend before CPU tests initialize autograd's
    # device queues, matching train.py's initialization order.
    import torch_npu  # noqa: F401


@pytest.mark.parametrize("chunk_size", [1, 7, 128])
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_chunked_causal_loss_and_hidden_gradient_match_full_ce(chunk_size, device):
    if device == "npu":
        if os.environ.get("HIF8_RUN_NPU_TESTS") != "1":
            pytest.skip("requires an idle Ascend device")
        import torch_npu  # noqa: F401
    torch.manual_seed(19)
    dtype = torch.bfloat16 if device == "npu" else torch.float32
    head = torch.nn.Linear(48, 257, bias=False).to(device=device, dtype=dtype).requires_grad_(False)
    reference = torch.randn(2, 23, 48, device=device, dtype=dtype, requires_grad=True)
    actual = reference.detach().clone().requires_grad_()
    labels = torch.randint(0, 257, (2, 23), device=device)
    labels[:, :5] = -100
    labels[1, 18:] = -100
    expected = F.cross_entropy(head(reference[:, :-1]).float().reshape(-1, 257), labels[:, 1:].reshape(-1))
    observed = chunked_causal_loss(actual, head, labels, chunk_size)
    expected.backward()
    observed.backward()
    torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual.grad, reference.grad, atol=5e-6 if device == "npu" else 1e-8,
                               rtol=.01 if device == "npu" else 1e-6)


def test_empty_or_trainable_head_rejected():
    head = torch.nn.Linear(8, 16).requires_grad_(False)
    hidden = torch.randn(1, 4, 8, requires_grad=True)
    with pytest.raises(ValueError, match="No supervised"):
        chunked_causal_loss(hidden, head, torch.full((1, 4), -100), 2)
    head.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        chunked_causal_loss(hidden, head, torch.zeros((1, 4), dtype=torch.long), 2)
