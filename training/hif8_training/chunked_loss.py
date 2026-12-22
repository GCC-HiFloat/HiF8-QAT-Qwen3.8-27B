"""Exact masked causal CE in recomputed token chunks for a frozen LM head.

Avoid retaining [sequence, vocabulary] logits/softmax for every token. This
changes memory scheduling, not labels, vocabulary, or the CE objective.
"""
from __future__ import annotations

from functools import wraps
from types import MethodType

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _head_loss(head, hidden, labels, chunk_size):
    return _local_chunked_loss(hidden, head, labels, chunk_size)


def chunked_causal_loss(hidden, head, labels, chunk_size):
    from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method
    if isinstance(head, FSDPModule):
        # Accelerate 1.15 shards the output head independently of the root.
        # Register this as a real FSDP forward so weight gathering and the
        # pre-backward hook also surround the checkpointed loss calculation.
        if not hasattr(head, "hif8_chunked_loss"):
            head.hif8_chunked_loss = MethodType(_head_loss, head)
            register_fsdp_forward_method(head, "hif8_chunked_loss")
        return head.hif8_chunked_loss(hidden, labels, chunk_size)
    return _local_chunked_loss(hidden, head, labels, chunk_size)


def _local_chunked_loss(hidden, head, labels, chunk_size):
    if chunk_size < 1 or hidden.shape[:2] != labels.shape or labels.ndim != 2:
        raise ValueError("Chunked CE requires aligned [batch, sequence] labels and positive chunk size")
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError("This memory profile requires a frozen LM head")
    targets = labels[:, 1:].reshape(-1)
    states = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    valid = targets.ne(-100)
    targets, states = targets[valid], states[valid]
    if not targets.numel():
        raise ValueError("No supervised causal targets")

    def loss_part(x, y, weight, bias):
        # Save the forward's unsharded tensor as a checkpoint input. Re-reading
        # head.weight from the module during recomputation can instead see
        # FSDP2's resharded DTensor, mixed with local hidden states.
        return F.cross_entropy(F.linear(x, weight, bias).float(), y, reduction="sum")

    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for start in range(0, targets.numel(), chunk_size):
        x, y = states[start:start + chunk_size], targets[start:start + chunk_size]
        if torch.is_grad_enabled() and x.requires_grad:
            loss = checkpoint(loss_part, x, y, head.weight, head.bias,
                              use_reentrant=False, preserve_rng_state=False)
        else:
            loss = loss_part(x, y, head.weight, head.bias)
        total = total + loss
    return total / targets.numel()


def install_chunked_loss(model, chunk_size):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if base.__class__.__name__ != "Qwen3_5ForConditionalGeneration":
        raise ValueError("Chunked forward is validated only for Qwen3_5ForConditionalGeneration")
    if any(p.requires_grad for p in base.lm_head.parameters()):
        raise ValueError("The Qwen LM head must remain frozen")
    original = base.forward.__func__

    @wraps(original)
    def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
        if labels is None:
            return original(self, input_ids=input_ids, logits_to_keep=logits_to_keep, **kwargs)
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5CausalLMOutputWithPast
        if any(kwargs.get(k) is not None for k in ("pixel_values", "pixel_values_videos", "past_key_values")):
            raise ValueError("Chunked training currently supports text-only, cache-free batches")
        if kwargs.get("return_dict") is False:
            raise ValueError("Chunked training requires ModelOutput")
        outputs = self.model(input_ids=input_ids, **kwargs)
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        loss = chunked_causal_loss(outputs[0][:, selection, :], self.lm_head, labels, chunk_size)
        return Qwen3_5CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=outputs.past_key_values,
                                          hidden_states=outputs.hidden_states, attentions=outputs.attentions,
                                          rope_deltas=outputs.rope_deltas)

    base.forward = MethodType(forward, base)
