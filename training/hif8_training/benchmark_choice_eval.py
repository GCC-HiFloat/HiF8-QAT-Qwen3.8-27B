"""Eight choice tasks as primary endpoints, plus separate frozen math regressions."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import benchmark_eval as engine
from .benchmark_choice_data import EVALUATION, PRIMARY, REGRESSION
from .benchmark_data import MODEL, digest
from .benchmark_eval_runtime import verify_sources
from .benchmark_sources import ROOT, sha, write


def prepare(data, output, hif8):
    from transformers import AutoTokenizer

    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data / "manifest.json").read_text())
    expected = next(x["sha256"] for x in manifest["files"] if x["name"] == "evaluation.jsonl")
    if manifest['evaluation_counts'] != EVALUATION:
        raise ValueError("Prepared evaluation identity or coverage changed")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    grouped = defaultdict(list)
    for row in engine.read_rows(data / "evaluation.jsonl"):
        grouped[row["dataset"]].append(row)
    if {task: len(rows) for task, rows in grouped.items()} != EVALUATION:
        raise ValueError("Evaluation task coverage changed")
    # Keep the published per-question seeds without loading an earlier run.
    seed_offsets, ordinal = {}, 0
    for task in (*engine.ORDER, "sciq", "socialiqa"):
        seed_offsets[task] = 42 + ordinal
        ordinal += EVALUATION[task]
    batches, gold = [], []
    for task in (*PRIMARY, *REGRESSION):
        records = []
        for index, row in enumerate(grouped[task]):
            reference = {k: row[k] for k in ("id", "dataset", "answer", "choices", "question")}
            thinking = task in REGRESSION
            ids = engine.prompt_ids(tokenizer, row["prompt"], thinking)
            if not 0 < len(ids) <= 32768:
                raise ValueError("Input exceeds fixed context budget")
            seed = seed_offsets[task] + index
            records.append({"id": row["id"], "ids": ids, "thinking": thinking, "seed": seed})
            gold.append(reference)
        for start in range(0, len(records), 4):
            batches.append({"gid": len(batches), "task": task, "rows": records[start:start + 4]})
    (output / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in batches))
    (output / "gold.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold))
    tokenizer_files = {p.name: sha(p) for p in Path(MODEL).iterdir()
                       if p.name.startswith("tokenizer") or p.name == "chat_template.jinja"}
    protocol = {"schema_version": 1, "arms": {engine.ARMS[0]: MODEL, engine.ARMS[1]: str(hif8.resolve())},
                "datasets": manifest["evaluation_counts"], "count": len(gold), "batches": len(batches),
                "method": "Zero-shot chat generation; newly measured paired baseline, not raw-continuation lm-eval scores.",
                "batch_size": 4, "replicas_per_arm": 4, "tensor_parallel_size": 2,
                "max_model_len": 65536, "kv_cache_memory_bytes": 8 * 1024 ** 3, "kv_cache_dtype": "BF16",
                "choice_generation": {"enable_thinking": False, "temperature": 0, "max_tokens": 32},
                "math_generation": {"enable_thinking": True, "reasoning_effort": "medium", "temperature": 1.0,
                                    "top_p": .95, "top_k": 20, "min_p": 0.0, "max_tokens": 32768},
                "seed_rule": "42 + frozen question ordinal, identical per request in both arms",
                "scoring": {"choices": "Single option letter with optional trailing period/parenthesis; no inferred answers",
                            "gsm8k": "Last #### numeric final answer, Decimal normalization, final response only",
                            "math500": "Last boxed expression in final response; math-verify 0.8.0 symbolic equivalence",
                            "unfinished_thinking": "Count incorrect when closing think marker is missing",
                            "denominator": "All frozen questions; missing/invalid responses are not dropped"},
                "inputs_sha256": sha(output / "inputs.jsonl"), "gold_sha256": sha(output / "gold.jsonl"),
                "data_manifest_sha256": sha(data / "manifest.json"), "tokenizer_files": tokenizer_files,
                "source_sha256": sha(engine.__file__), "task_selection_uses_model_results": False}
    protocol.update(schema_version=3,
        primary_tasks=list(PRIMARY), regression_tasks=list(REGRESSION),
        primary_question_count=sum(EVALUATION[t] for t in PRIMARY),
        regression_question_count=sum(EVALUATION[t] for t in REGRESSION),
        scope="Eight non-thinking choice tasks; GSM8K/MATH500 are separate thinking-on regression tests.",
        sciq_protocol="No support paragraph; fixed question-specific shuffled choices; closed-book accuracy.",
        socialiqa_protocol="Official labelled validation; never used for training or checkpoint selection.",
        seed_rule="42 + question ordinal in MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, GSM8K, MATH500, SciQ, SocialIQA order.",
        additional_sources_sha256={"training/hif8_training/" + name: sha(ROOT / "training/hif8_training" / name)
            for name in ("benchmark_choice_eval.py", "benchmark_choice_data.py", "benchmark_data.py",
                         "benchmark_eval_runtime.py", "inference_audit.py", "accuracy_report.py", "quality_audit.py", "source_identity.py")},
        task_selection_uses_model_results=True,
        selection_note="Task families follow an earlier experiment; this run's held-out scores do not select sources or hyperparameters.")
    write(output / "protocol.json", protocol)
    snapshot = output / "source-snapshot"
    snapshot.mkdir()
    for relative in protocol["additional_sources_sha256"]:
        (snapshot / Path(relative).name).write_bytes((ROOT / relative).read_bytes())
    (snapshot / "benchmark_eval.py").write_bytes(Path(engine.__file__).read_bytes())
    print(json.dumps({"prepared": True, "primary_count": protocol["primary_question_count"],
                      "regression_count": protocol["regression_question_count"]}))


def summarize_task(task, scored):
    from .accuracy_report import paired_accuracy
    arms = [[r for r in scored[arm] if r["task"] == task] for arm in engine.ARMS]
    row = {"task": task, **paired_accuracy(*[[r["correct"] for r in records] for records in arms])}
    for arm, records in zip(engine.ARMS, arms, strict=True):
        row[arm] = {"length_limited": sum(r["finish_reason"] == "length" for r in records),
                    "format_errors": sum(r["status"] != "scored" for r in records),
                    "statuses": dict(Counter(r["status"] for r in records)),
                    "output_tokens_mean": sum(r["output_tokens"] for r in records) / len(records),
                    "output_tokens_max": max(r["output_tokens"] for r in records)}
    return row


def score(output, report):
    from .accuracy_report import paired_accuracy

    protocol = engine.verify(output)
    verify_sources(protocol)
    if importlib.metadata.version("math-verify") != "0.8.0":
        raise ValueError("Math scorer version changed")
    report.mkdir(parents=True, exist_ok=True)
    gold, scored = engine.read_rows(output / "gold.jsonl"), {}
    for arm in engine.ARMS:
        responses = {}
        for part in range(4):
            directory = output / arm / f"part-{part}"
            complete = json.loads((directory / "complete.json").read_text())
            if (not complete['complete']):
                raise ValueError("Incomplete or changed evaluation evidence")
            for batch in engine.read_rows(directory / "responses.jsonl"):
                for row in batch["rows"]:
                    if row["id"] in responses:
                        raise ValueError("Duplicate response")
                    responses[row["id"]] = row
        if set(responses) != {r["id"] for r in gold}:
            raise ValueError("Missing or unexpected evaluation questions")
        records = []
        for row in gold:
            response = responses[row["id"]]
            correct, status = engine.score_one(row, response)
            records.append({"id": row["id"], "task": row["dataset"], "correct": int(correct), "status": status,
                            "output_tokens": len(response["token_ids"]), "finish_reason": response["finish_reason"]})
        scored[arm] = records
        (report / f"{arm}-scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    primary = [summarize_task(task, scored) for task in PRIMARY]
    regression = [summarize_task(task, scored) for task in REGRESSION]
    macro_left = sum(r["reference_pct"] for r in primary) / len(primary)
    macro_right = sum(r["candidate_pct"] for r in primary) / len(primary)
    pooled = paired_accuracy(*[[r["correct"] for r in scored[arm] if r["task"] in PRIMARY] for arm in engine.ARMS])
    summary = {"complete": True, "protocol": protocol, "per_task": primary, "regression": regression,
               "macro_reference_pct": macro_left, "macro_candidate_pct": macro_right, "macro_delta_pp": macro_right - macro_left,
               "primary_question_weighted": pooled}
    write(report / "accuracy.json", summary)
    for name, rows in (("accuracy.csv", primary), ("regression.csv", regression)):
        with (report / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=["task", "count", "reference_pct", "candidate_pct", "delta_pp"])
            writer.writeheader()
            writer.writerows({k: row[k] for k in writer.fieldnames} for row in rows)
    lines = ["# Qwen3.8-27B：八类选择题 HiF8 后训练", "",
             "使用 MMLU、ARC、HellaSwag、PIQA、WinoGrande、BoolQ、SciQ 和 SocialIQA 联合训练，仅比较原始 BF16 与 HiF8 后训练。", "",
             "| 主任务 | 题数 | 原始 BF16 | HiF8 后训练 | 差值（百分点） |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['task']} | {r['count']} | {r['reference_pct']:.2f}% | {r['candidate_pct']:.2f}% | {r['delta_pp']:+.2f} |" for r in primary]
    lines += ["", f"主八项等权平均：{macro_left:.2f}% → {macro_right:.2f}%（{macro_right - macro_left:+.2f}pp）；按题数加权：{pooled['reference_pct']:.2f}% → {pooled['candidate_pct']:.2f}%（{pooled['delta_pp']:+.2f}pp）。", "",
              "## 独立数学回归检查", "", "以下不参与主八项平均，也不参与选择 checkpoint；使用冻结提示和逐题 seed、32,768-token 思考预算与严格格式评分。", "",
              "| 回归任务 | 题数 | 原始 BF16 | HiF8 后训练 | 差值（百分点） |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['task']} | {r['count']} | {r['reference_pct']:.2f}% | {r['candidate_pct']:.2f}% | {r['delta_pp']:+.2f} |" for r in regression]
    lines += ["", "本轮训练与主任务均关闭思考，选择题答案采用单字母。SciQ 不提供 support 段落，选项按固定种子打乱；SocialIQA 使用未参与训练的官方 validation。", "",
              "主八项与数学回归分别统计。原始 BF16 与最终 HiF8 的差异包含训练和量化两种影响。逐题判分、格式错误、长度上限和配对 bootstrap 95% 区间见 accuracy.json。"]
    (report / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--hif8", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data.resolve(), args.output.resolve(), args.hif8.resolve())
    else:
        score(args.output.resolve(), args.report.resolve())


if __name__ == "__main__":
    main()
