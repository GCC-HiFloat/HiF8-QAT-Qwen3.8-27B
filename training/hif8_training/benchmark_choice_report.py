"""Complete the second-run report without mixing primary and regression tasks."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from .benchmark_choice_data import PRIMARY, REGRESSION
from .benchmark_data import digest
from .benchmark_eval import ARMS, read_rows, verify
from .benchmark_eval_runtime import verify_sources
from .benchmark_report import format_markdown, memory_samples
from .benchmark_run import verify_training
from .benchmark_sources import sha, write


def verify_scored_totals(result, report):
    """Check reported percentages against integer counts without NumPy."""
    tables = result["per_task"] + result["regression"]
    expected_counts = {row["task"]: row["count"] for row in tables}
    primary_tasks = {row["task"] for row in result["per_task"]}
    identities = None
    percentages = []
    for arm, key in zip(ARMS, ("reference_pct", "candidate_pct"), strict=True):
        records = read_rows(report / f"{arm}-scores.jsonl")
        current = [(r["id"], r["task"]) for r in records]
        if (len(set(current)) != len(current) or
                (identities is not None and current != identities) or
                Counter(r["task"] for r in records) != expected_counts or
                any(r["correct"] not in (0, 1) for r in records)):
            raise ValueError("Scored question identity, coverage or binary labels changed")
        identities = current
        correct = Counter()
        for row in records:
            correct[row["task"]] += row["correct"]
        for row in tables:
            if not math.isclose(row[key], 100 * correct[row["task"]] / row["count"], abs_tol=1e-10):
                raise ValueError(f"Task accuracy disagrees with integer counts: {row['task']}/{arm}")
        total = sum(expected_counts[task] for task in primary_tasks)
        percentage = 100 * sum(correct[task] for task in primary_tasks) / total
        pooled = result["primary_question_weighted"]
        if pooled["count"] != total or not math.isclose(pooled[key], percentage, abs_tol=1e-10):
            raise ValueError(f"Pooled accuracy disagrees with integer counts: {arm}")
        percentages.append(percentage)
    if not math.isclose(pooled["delta_pp"], percentages[1] - percentages[0], abs_tol=1e-10):
        raise ValueError("Pooled accuracy delta disagrees with integer counts")


def report_run(root, report):
    evaluation = root / "evaluation"
    protocol = verify(evaluation)
    verify_sources(protocol)
    result = json.loads((report / "accuracy.json").read_text())
    if not result["complete"] or result["protocol"] != protocol:
        raise ValueError("Scoring evidence does not match the protocol")
    if tuple(r["task"] for r in result["per_task"]) != PRIMARY or tuple(r["task"] for r in result["regression"]) != REGRESSION:
        raise ValueError("Primary and regression tasks changed")
    verify_scored_totals(result, report)
    spec = json.loads((root / "formal-recipe.json").read_text())
    adapter = verify_training(root / "training", expected_steps=spec["swift"]["max_steps"])
    audit = json.loads((root / "export-audit/summary.json").read_text())
    if (not audit['complete'] or audit['merged_modules_bit_exact'] != 400 or audit['quantized_tensors_bit_exact'] != 401):
        raise ValueError("Export audit is incomplete or the selected adapter changed")
    train_hbm, train_samples = memory_samples(root / "training/devices.jsonl")
    eval_hbm, eval_samples = memory_samples(evaluation / "devices.jsonl")
    memory = []
    for rank in range(16):
        rows = read_rows(root / "training" / f"rank-{rank:02d}.jsonl")
        memory.append({"stage": "training", "device": rank,
                       "peak_allocated_gib": max(r["peak_allocated_mib"] for r in rows) / 1024,
                       "peak_reserved_gib": max(r["peak_reserved_mib"] for r in rows) / 1024,
                       "sampled_hbm_peak_gib": train_hbm[rank] / 1024})
    for arm_index, arm in enumerate(ARMS):
        for part in range(4):
            directory = evaluation / arm / f"part-{part}"
            complete = json.loads((directory / "complete.json").read_text())
            if (not complete['complete']):
                raise ValueError("Response evidence changed")
            for rank, peaks in enumerate(complete["memory"]):
                device = arm_index * 8 + part * 2 + rank
                memory.append({"stage": arm, "device": device,
                               "peak_allocated_gib": peaks["peak_allocated_mib"] / 1024,
                               "peak_reserved_gib": peaks["peak_reserved_mib"] / 1024,
                               "sampled_hbm_peak_gib": eval_hbm[device] / 1024})
    with (report / "memory.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(memory[0]))
        writer.writeheader()
        writer.writerows(memory)
    summary = {"complete": True, "selected_adapter": str(adapter), "deployment": str(root / "hif8-model"),
               "training_steps": spec["swift"]["max_steps"], "devices": 16,
               "export_audit": audit, "memory": memory, "sample_counts": {"training": train_samples, "evaluation": eval_samples},
               "scope": "Eight primary tasks and two separately reported math regressions; two model arms only.",
               "source_sha256": sha(__file__), "protocol_sha256": digest(protocol),
               "artifact_sha256": {name: sha(report / name) for name in ("accuracy.json", "accuracy.csv", "regression.csv",
                    "original_bf16-scores.jsonl", "posttrained_hif8-scores.jsonl", "training.png", "training.svg", "accuracy.png", "accuracy.svg", "regression.png", "regression.svg", "memory.csv")}}
    write(report / "completion.json", summary)
    text = ["", "## 训练、参数与显存", "",
            f"全部 16 个设备完成 {summary['training_steps']:,} 步训练。按内部开发 loss 选择 `{adapter.name}`。",
            "400 个 LoRA 合并模块和 401 个 HiF8 张量的全量参数/编码校验通过。",
            "HiF8 训练为 Q/DQ + STE，矩阵计算和梯度仍为 BF16/FP32。", "",
            "| 阶段 | 单卡 HBM 采样峰值范围（GiB） |", "| --- | ---: |"]
    for stage in ("training", *ARMS):
        values = [r["sampled_hbm_peak_gib"] for r in memory if r["stage"] == stage]
        text.append(f"| {stage} | {min(values):.2f}–{max(values):.2f} |")
    text += ["", "HBM 取约 5 秒离散采样的最大值，包含驱动、模型和缓存等开销；allocator 与 HBM 分别统计。推理均为 TP2/BF16 KV、每片 8 GiB KV 预算、batch 4；框架峰值覆盖 worker 生命周期。", "",
             f"部署目录：`{root / 'hif8-model'}`。", "",
             "[数据与划分](data-manifest.json) · [训练配方](recipe.json) · [固定协议](evaluation-protocol.json) · [参数审计](export-audit.json) · [逐卡显存](memory.csv) · [完整证据摘要](completion.json)"]
    readme = report / "README.md"
    readme.write_text(format_markdown(readme.read_text().rstrip() + "\n\n" + "\n".join(text)))
    print(json.dumps({"complete": True, "report": str(report)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report_run(args.root.resolve(), args.report.resolve())


if __name__ == "__main__":
    main()
