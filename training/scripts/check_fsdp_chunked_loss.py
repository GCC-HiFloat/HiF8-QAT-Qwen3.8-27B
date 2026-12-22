"""All-rank FSDP2 backward equivalence against an unsharded full-logit control."""
import copy
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from hif8_training.chunked_loss import chunked_causal_loss
from torch.distributed.fsdp import fully_shard
from torch.nn import functional as F


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(32, 48, bias=False)
        self.lm_head = torch.nn.Linear(48, 257, bias=False).requires_grad_(False)
        self.chunked = False

    def forward(self, x, labels):
        hidden = self.projection(x)
        if self.chunked:
            return chunked_causal_loss(hidden, self.lm_head, labels, 7)
        return F.cross_entropy(self.lm_head(hidden[:, :-1]).float().reshape(-1, 257), labels[:, 1:].reshape(-1))


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    torch.manual_seed(421)
    control = Model().to(device=f"npu:{rank}", dtype=torch.bfloat16)
    sharded = copy.deepcopy(control)
    sharded.chunked = True
    # Match Accelerate's independent output-head group, not just root sharding.
    fully_shard(sharded.lm_head, reshard_after_forward=False)
    fully_shard(sharded)
    x = torch.randn(2, 23, 32, device=f"npu:{rank}", dtype=torch.bfloat16)
    labels = torch.randint(0, 257, (2, 23), device=f"npu:{rank}")
    labels[:, :5] = -100
    labels[1, 18:] = -100
    expected = control(x, labels)
    expected.backward()
    actual = sharded(x, labels)
    actual.backward()
    gradient = sharded.projection.weight.grad.full_tensor()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gradient, control.projection.weight.grad, atol=8e-5, rtol=.02)
    record = {"rank": rank, "loss_abs_difference": float(abs(actual - expected).detach()),
              "gradient_max_abs_difference": float((gradient - control.projection.weight.grad).abs().max())}
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, record)
    if rank == 0:
        Path(os.environ["HIF8_FSDP_TEST_OUTPUT"]).write_text(json.dumps({"passed": True, "ranks": results}, indent=2) + "\n")
        print("FSDP_CHUNKED_LOSS_PASSED", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
