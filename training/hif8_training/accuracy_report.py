"""Paired task accuracy and token-level numerical comparison helpers."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation

import numpy as np

from .benchmark_data import digest


def paired_accuracy(reference, candidate, *, iterations=10000):
    reference, candidate = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
    if reference.shape != candidate.shape or reference.ndim != 1 or len(reference) == 0:
        raise ValueError("Paired observations must have matching nonempty shapes")
    if not np.isin(reference, (0, 1)).all() or not np.isin(candidate, (0, 1)).all():
        raise ValueError("Accuracy observations must be binary")
    difference = candidate - reference
    # Exact multinomial resampling of paired {-1,0,+1} observations; memory
    # independent of dataset size. This is a nonparametric paired bootstrap.
    probabilities = np.asarray([(difference == i).mean() for i in (-1, 0, 1)])
    draws = np.random.default_rng(42).multinomial(len(reference), probabilities, size=iterations)
    bootstrap = (draws[:, 2] - draws[:, 0]) * 100 / len(reference)
    return {"count": len(reference), "reference_pct": float(reference.mean() * 100),
            "candidate_pct": float(candidate.mean() * 100), "delta_pp": float(difference.mean() * 100),
            "paired_bootstrap_95ci_pp": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "gained": int((difference == 1).sum()), "lost": int((difference == -1).sum()),
            "correctness_agreement_pct": float((difference == 0).mean() * 100)}



def number(text, strict=True):
    pattern = r"####\s*(-?\d[\d,]*(?:\.\d+)?)" if strict else r"-?\d[\d,]*(?:\.\d+)?"
    matches = re.findall(pattern, text)
    if not matches:
        return None
    try:
        value = Decimal(matches[-1].replace(",", ""))
    except InvalidOperation:
        return None
    return "0" if value == 0 else str(value.normalize())



def probe_difference(inputs, left, right):
    if len(inputs) != len(left) or len(left) != len(right):
        raise ValueError("Incomplete paired probe set")
    sets = {name: {"left": [], "right": [], "agreement": []} for name in ("all_tokens", "external_answers", "demo_answers")}
    for gid, (key, a, b) in enumerate(zip(inputs, left, right, strict=True)):
        if a["gid"] != gid or b["gid"] != gid or a["key_sha256"] != digest(key) or b["key_sha256"] != digest(key):
            raise ValueError("Probe identity differs")
        for ids, ctx, x, y in zip(key["ids"], key["context_lengths"], a["rows"], b["rows"], strict=True):
            if not (len(x["token_logprobs"]) == len(y["token_logprobs"]) == len(ids) - 1):
                raise ValueError("Token scores not aligned")
            group = "demo_answers" if key["source"] == "demo_validation" else "external_answers"
            for name, start in (("all_tokens", 0), (group, ctx - 1)):
                sets[name]["left"].extend(x["token_logprobs"][start:])
                sets[name]["right"].extend(y["token_logprobs"][start:])
                sets[name]["agreement"].extend(i == j for i, j in zip(x["top1"][start:], y["top1"][start:], strict=True))
    result = {}
    for name, values in sets.items():
        a, b = np.asarray(values["left"]), np.asarray(values["right"])
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite scores")
        result[name] = {"tokens": len(a), "left_nll": float(-a.mean()), "right_nll": float(-b.mean()),
                        "nll_delta": float((a - b).mean()), "logprob_mae": float(np.abs(a - b).mean()),
                        "logprob_max_abs": float(np.abs(a - b).max()),
                        "top1_agreement_pct": float(np.mean(values["agreement"]) * 100),
                        "logprobs_bit_exact": bool(np.array_equal(a, b))}
    return result



def logits_difference(left, right):
    from safetensors.torch import load_file

    a, b = load_file(left / "selected_logits.safetensors"), load_file(right / "selected_logits.safetensors")
    if a.keys() != b.keys():
        raise ValueError("Logit probes differ")
    count, sse, maximum, kl, same, total = 0, 0.0, 0.0, 0.0, 0, 0
    for key in a:
        x, y = a[key].float(), b[key].float()
        delta = x - y
        maximum = max(maximum, delta.abs().max().item())
        sse += delta.square().double().sum().item()
        count += delta.numel()
        px, py = x.log_softmax(-1), y.log_softmax(-1)
        kl += (px.exp() * (px - py)).double().sum().item()
        same += int((x.argmax(-1) == y.argmax(-1)).sum())
        total += x.shape[0]
    return {"positions": total, "vocabulary_values": count, "max_abs": maximum, "rmse": math.sqrt(sse / count),
            "mean_kl_reference_to_candidate": kl / total, "top1_agreement_pct": same / total * 100,
            "logits_bit_exact": maximum == 0}
