"""Tensor-parallel projections for fixed-scale HiF8 weights."""

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from .static_linear import StaticExpertLinear


class StaticTPLinear(StaticExpertLinear):
    def __init__(self, in_size, out_size, *, kind, merged=False):
        self.tp = get_tensor_model_parallel_world_size()
        self.rank = get_tensor_model_parallel_rank()
        self.kind, self.merged = kind, merged
        self.global_input, self.global_output = in_size, out_size
        if kind not in {"row", "column", "replicated"} or merged and kind != "column":
            raise ValueError("unsupported static TP projection")
        divisor = 2 if merged else 1
        if kind == "column" and out_size % (self.tp * divisor) or kind == "row" and in_size % self.tp:
            raise ValueError("static TP projection is not evenly divisible")
        super().__init__(in_size // self.tp if kind == "row" else in_size,
                         out_size // self.tp if kind == "column" else out_size)
        self.weight.weight_loader = self.load_weight
        self.weight_scale.weight_loader = self.load_scale

    def _column_piece(self, parameter, source, shard_id):
        if self.merged:
            if shard_id not in (0, 1):
                raise ValueError("merged static projection requires gate/up shard ID")
            local = self.weight.shape[0] // 2
            if source.shape[0] != local * self.tp:
                raise ValueError("wrong global gate/up output size")
            target = parameter[shard_id * local:(shard_id + 1) * local]
        else:
            if shard_id is not None or source.shape[0] != self.global_output:
                raise ValueError("wrong global static output size")
            local, target = self.weight.shape[0], parameter
        default_weight_loader(target, source[self.rank * local:(self.rank + 1) * local])

    def load_weight(self, parameter, source, shard_id=None):
        if source.dtype != torch.uint8:
            raise ValueError("static weight loader requires physical HIF8 bytes")
        if self.kind == "column":
            self._column_piece(parameter, source, shard_id)
        elif self.kind == "row":
            if source.shape != (self.global_output, self.global_input):
                raise ValueError("wrong global row-parallel weight shape")
            default_weight_loader(parameter, source.chunk(self.tp, dim=1)[self.rank])
        else:
            default_weight_loader(parameter, source)

    def load_scale(self, parameter, source, shard_id=None):
        if source.dtype != torch.float32:
            raise ValueError("static weight scale loader requires FP32")
        source = source.reshape(-1)
        if self.kind == "column":
            self._column_piece(parameter, source, shard_id)
        else:
            default_weight_loader(parameter, source)

    def forward(self, x):
        output = super().forward(x)
        if self.kind == "row" and self.tp > 1:
            output = tensor_model_parallel_all_reduce(output)
        return output
