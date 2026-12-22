"""Recompute both QAT comparisons from per-question correctness flags."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "training/reports/benchmark8-v2-choice"


def read_scores(precision):
    scores = {}
    with (ROOT / f"{precision}-scores.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in scores or row["correct"] not in (0, 1):
                raise ValueError(row["id"])
            scores[row["id"]] = row["task"], row["correct"]
    return scores


def check(actual, expected, label):
    if not math.isclose(actual, float(expected), abs_tol=1e-9):
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def verify():
    summary = json.loads((ROOT / "accuracy.json").read_text())
    a, b = map(read_scores, ("original_bf16", "posttrained_hif8"))
    if a.keys() != b.keys() or any(a[k][0] != b[k][0] for k in a):
        raise ValueError("Unpaired questions")
    counts = Counter(t for t, _ in a.values())
    hits = [Counter(t for t, ok in group.values() if ok) for group in (a, b)]
    seen = set()
    for name, size, total in (("accuracy", 8, 36961), ("regression", 2, 1819)):
        with (ROOT / f"{name}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        tasks = {r["task"] for r in rows}
        if len(tasks) != size or len(rows) != size or tasks & seen:
            raise ValueError(name)
        seen.update(tasks)
        check(sum(counts[t] for t in tasks), total, name)
        for row in rows:
            task = row["task"]
            check(counts[task], row["count"], task)
            x, y = (100 * h[task] / counts[task] for h in hits)
            for key, value in (("reference_pct", x), ("candidate_pct", y), ("delta_pp", y - x)):
                check(value, row[key], task)
        if name == "accuracy":
            for mode in ("macro", "weighted"):
                if mode == "macro":
                    x, y = (mean(100 * h[t] / counts[t] for t in tasks) for h in hits)
                else:
                    x, y = (100 * sum(h[t] for t in tasks) / total for h in hits)
                for key, value in (("reference_pct", x), ("candidate_pct", y), ("delta_pp", y - x)):
                    expected = summary["macro_" + key] if mode == "macro" else summary["primary_question_weighted"][key]
                    check(value, expected, mode)
                print(f"{mode}  {x:.2f}% -> {y:.2f}%  {y - x:+.2f} pp")
    if seen != set(counts):
        raise ValueError("Unrecognized task")
    print(f"Verified {len(a):,} paired scores")


if __name__ == "__main__":
    verify()
