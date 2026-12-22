"""Frozen two-arm generation evaluation: original BF16 versus post-trained HiF8."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .benchmark_sources import ROOT, sha, write
from .benchmark_data import MODEL, digest

ARMS = ("original_bf16", "posttrained_hif8")
ORDER = ("mmlu", "arc", "hellaswag", "piqa", "winogrande", "boolq", "gsm8k", "math500")


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def prompt_ids(tokenizer, prompt, thinking):
    # New Transformers may return a BatchEncoding from tokenize=True.
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=thinking,
                                             reasoning_effort="medium")
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if not isinstance(ids, list) or any(not isinstance(x, int) for x in ids):
        raise TypeError("Expected a plain list of prompt token IDs")
    return ids


def prepare(data, output, hif8):
    from transformers import AutoTokenizer
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data / "manifest.json").read_text())
    expected = next(x["sha256"] for x in manifest["files"] if x["name"] == "evaluation.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    inputs, gold = [], []
    grouped = defaultdict(list)
    for row in read_rows(data / "evaluation.jsonl"):
        grouped[row["dataset"]].append(row)
    gid = 0
    for task in ORDER:
        records = []
        for row in grouped[task]:
            thinking = task in {"gsm8k", "math500"}
            ids = prompt_ids(tokenizer, row["prompt"], thinking)
            if not 0 < len(ids) <= 32768:
                raise ValueError("Evaluation input would exceed the fixed context budget")
            records.append({"id": row["id"], "ids": ids, "thinking": thinking, "seed": 42 + len(gold)})
            gold.append({k: row[k] for k in ("id", "dataset", "answer", "choices", "question")})
        for start in range(0, len(records), 4):
            inputs.append({"gid": gid, "task": task, "rows": records[start:start + 4]})
            gid += 1
    (output / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in inputs))
    (output / "gold.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold))
    tokenizer_files = {p.name: sha(p) for p in Path(MODEL).iterdir()
                       if p.name.startswith("tokenizer") or p.name == "chat_template.jinja"}
    protocol = {"schema_version": 1, "arms": {ARMS[0]: MODEL, ARMS[1]: str(hif8.resolve())},
                "datasets": manifest["evaluation_counts"], "count": len(gold), "batches": len(inputs),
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
                "source_sha256": sha(__file__), "task_selection_uses_model_results": False}
    write(output / "protocol.json", protocol)
    print(json.dumps({"prepared": True, "questions": len(gold), "datasets": protocol["datasets"]}), flush=True)


def verify(output):
    protocol = json.loads((output / "protocol.json").read_text())
    return protocol


def memory(model):
    import torch
    return {"peak_allocated_mib": torch.npu.max_memory_allocated() / 1024 ** 2,
            "peak_reserved_mib": torch.npu.max_memory_reserved() / 1024 ** 2}


def worker(output, arm, part):
    import torch_npu  # noqa: F401
    from vllm import LLM, SamplingParams
    from .inference_audit import audit
    protocol = verify(output)
    directory = output / arm / f"part-{part}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "complete.json").exists():
        complete = json.loads((directory / "complete.json").read_text())
        if complete["protocol_sha256"] == digest(protocol) and complete["responses_sha256"] == sha(directory / "responses.jsonl"):
            return
        raise ValueError("Existing completed evaluation changed")
    model = Path(protocol["arms"][arm])
    assigned = {r["gid"]: r for r in read_rows(output / "inputs.jsonl") if r["gid"] % 4 == part}
    responses_path = directory / "responses.jsonl"
    completed = set()
    if responses_path.exists():
        for row in read_rows(responses_path):
            if row["gid"] in completed or row["input_sha256"] != digest(assigned[row["gid"]]):
                raise ValueError("Invalid evaluation resume response")
            if [x["id"] for x in row["rows"]] != [x["id"] for x in assigned[row["gid"]]["rows"]]:
                raise ValueError("Incomplete resumed batch")
            completed.add(row["gid"])
    write(directory / "status.json", {"stage": "loading", "arm": arm, "part": part})
    llm = LLM(model=str(model), dtype="bfloat16", tensor_parallel_size=2, distributed_executor_backend="mp",
              enforce_eager=True, async_scheduling=False, enable_prefix_caching=False,
              max_model_len=protocol["max_model_len"], max_num_seqs=4, max_num_batched_tokens=2048,
              kv_cache_memory_bytes=protocol["kv_cache_memory_bytes"], gpu_memory_utilization=.85,
              generation_config="vllm", seed=42)
    try:
        before = llm.apply_model(audit)
        expected_modules = 257 if arm == "posttrained_hif8" else 0
        if any(x["hif8_modules"] != expected_modules for x in before):
            raise ValueError("Wrong inference precision")
        if arm == "posttrained_hif8" and any(x["activation_scales"] != 256 for x in before):
            raise ValueError("Incomplete activation quantization")
        write(directory / "audit.json", before)
        started = time.monotonic()
        with responses_path.open("a") as stream:
            for gid, batch in assigned.items():
                if gid in completed:
                    continue
                thinking = batch["rows"][0]["thinking"]
                params = [SamplingParams(temperature=1.0 if thinking else 0, top_p=.95 if thinking else 1.0,
                                         top_k=20 if thinking else -1, min_p=0.0, seed=r["seed"],
                                         max_tokens=32768 if thinking else 32) for r in batch["rows"]]
                tick = time.monotonic()
                generated = llm.generate([{"prompt_token_ids": r["ids"]} for r in batch["rows"]], params, use_tqdm=False)
                records = []
                for row, result in zip(batch["rows"], generated, strict=True):
                    if list(result.prompt_token_ids) != row["ids"]:
                        raise ValueError("Engine changed frozen prompt tokens")
                    response = result.outputs[0]
                    records.append({"id": row["id"], "text": response.text, "token_ids": list(response.token_ids),
                                    "finish_reason": response.finish_reason, "thinking": thinking})
                stream.write(json.dumps({"gid": gid, "task": batch["task"], "input_sha256": digest(batch),
                                         "seconds": time.monotonic() - tick, "rows": records}, ensure_ascii=False) + "\n")
                stream.flush()
                completed.add(gid)
                write(directory / "status.json", {"stage": "running", "task": batch["task"],
                                                   "completed_batches": len(completed), "total_batches": len(assigned),
                                                   "seconds": time.monotonic() - started})
        after = llm.apply_model(audit)
        if before != after:
            raise ValueError("Quantization scales changed during evaluation")
        write(directory / "complete.json", {"complete": True, "protocol_sha256": digest(protocol),
                                             "responses_sha256": sha(responses_path), "batches": len(completed),
                                             "memory": llm.apply_model(memory), "audit": after})
        write(directory / "status.json", {"stage": "complete", "completed_batches": len(completed)})
    finally:
        llm.llm_engine.engine_core.shutdown()


def run(output):
    verify(output)
    children, jobs = [], []
    for replica in range(8):
        arm, part = ARMS[replica // 4], replica % 4
        precision = "hif8" if arm == ARMS[1] else "bf16"
        port = 55000 + replica * 200
        command = ["bash", "-c", 'source scripts/env_formal.sh qwen "$1"\n'
                   'export ASCEND_RT_VISIBLE_DEVICES="$2" HCCL_NPU_SOCKET_PORT_RANGE="$3" HCCL_HOST_SOCKET_PORT_RANGE="$4"\n'
                   'export HIF8_KV_CACHE=0 HIF8_DISABLE_KV_CACHE=1 PYTHONPATH="$PWD/training:$PYTHONPATH"\n'
                   'shift 4\nexec python -m hif8_training.benchmark_eval worker "$@"', "benchmark-eval", precision,
                   f"{replica * 2},{replica * 2 + 1}", f"{port}-{port + 99}", f"{port + 100}-{port + 199}",
                   "--output", str(output), "--arm", arm, "--part", str(part)]
        with (output / f"{arm}-part-{part}.log").open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child)
        jobs.append({"pid": child.pid, "arm": arm, "part": part, "devices": [replica * 2, replica * 2 + 1], "command": command})
    write(output / "jobs.json", jobs)
    from .launch import npu_snapshot
    while any(child.poll() is None for child in children):
        try:
            with (output / "devices.jsonl").open("a") as stream:
                stream.write(json.dumps(npu_snapshot()) + "\n")
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        time.sleep(5)
    codes = [child.wait() for child in children]
    write(output / "run.json", {"complete": not any(codes), "exit_codes": codes})
    if any(codes):
        raise RuntimeError(f"Evaluation worker failures: {codes}")


def final_text(text, thinking):
    if thinking:
        if "</think>" not in text:
            return None
        return text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in text or "</think>" in text:
        return None
    return text.strip()


def score_one(gold, response):
    text = final_text(response["text"], response["thinking"])
    if text is None:
        return False, "unfinished_or_unexpected_thinking"
    if gold["choices"]:
        match = re.fullmatch(r"([A-Z])[.)]?", text.strip())
        if not match or ord(match[1]) - 65 >= len(gold["choices"]):
            return False, "invalid_option_format"
        return ord(match[1]) - 65 == gold["answer"], "scored"
    if gold["dataset"] == "gsm8k":
        matches = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d./])", text)
        if not matches:
            return False, "missing_numeric_final"
        try:
            return Decimal(matches[-1].replace(",", "")) == Decimal(str(gold["answer"]).replace(",", "")), "scored"
        except InvalidOperation:
            return False, "invalid_numeric_final"
    from math_verify import LatexExtractionConfig, parse, verify as math_verify
    from .quality_audit import last_boxed
    boxed = last_boxed(text)
    if boxed is None:
        return False, "missing_boxed_final"
    try:
        reference = parse("\\boxed{" + str(gold["answer"]) + "}", extraction_config=[LatexExtractionConfig()])
        predicted = parse("\\boxed{" + boxed + "}", extraction_config=[LatexExtractionConfig()])
        return bool(math_verify(reference, predicted)), "scored"
    except Exception as error:
        return False, "math_parse_error:" + type(error).__name__


def score(output, report):
    import csv
    import importlib.metadata
    import numpy as np
    from .accuracy_report import paired_accuracy
    protocol = verify(output)
    if importlib.metadata.version("math-verify") != "0.8.0":
        raise ValueError("Math scorer version changed")
    gold = read_rows(output / "gold.jsonl")
    samples = {}
    report.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        responses = {}
        for part in range(4):
            directory = output / arm / f"part-{part}"
            complete = json.loads((directory / "complete.json").read_text())
            for batch in read_rows(directory / "responses.jsonl"):
                for row in batch["rows"]:
                    if row["id"] in responses:
                        raise ValueError("Duplicate response")
                    responses[row["id"]] = row
        if set(responses) != {r["id"] for r in gold}:
            raise ValueError("Incomplete benchmark coverage")
        records = []
        for row in gold:
            response = responses[row["id"]]
            correct, status = score_one(row, response)
            records.append({"id": row["id"], "task": row["dataset"], "correct": int(correct), "status": status,
                            "output_tokens": len(response["token_ids"]), "finish_reason": response["finish_reason"]})
        samples[arm] = records
        (report / f"{arm}-scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    table = []
    for task in ORDER:
        baseline = [r for r in samples[ARMS[0]] if r["task"] == task]
        candidate = [r for r in samples[ARMS[1]] if r["task"] == task]
        row = {"task": task, **paired_accuracy([x["correct"] for x in baseline], [x["correct"] for x in candidate])}
        for arm, records in zip(ARMS, (baseline, candidate), strict=True):
            row[arm] = {"length_limited": sum(r["finish_reason"] == "length" for r in records),
                        "format_errors": sum(r["status"] != "scored" for r in records),
                        "output_tokens_mean": float(np.mean([r["output_tokens"] for r in records])),
                        "output_tokens_max": max(r["output_tokens"] for r in records)}
        table.append(row)
    summary = {"complete": True, "protocol": protocol, "per_task": table,
               "macro_reference_pct": float(np.mean([r["reference_pct"] for r in table])),
               "macro_candidate_pct": float(np.mean([r["candidate_pct"] for r in table]))}
    summary["macro_delta_pp"] = summary["macro_candidate_pct"] - summary["macro_reference_pct"]
    write(report / "accuracy.json", summary)
    with (report / "accuracy.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task", "count", "reference_pct", "candidate_pct", "delta_pp"])
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in table)
    lines = ["# Qwen3.8-27B：原始 BF16 与 HiF8 后训练对比", "", "完整八类评测，同题目、提示、生成预算和评分。选择题为零样本生成协议，不与历史似然评分混用。", "",
             "| 任务 | 题数 | 原始 BF16 | HiF8 后训练 | 差值（百分点） |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['task']} | {r['count']} | {r['reference_pct']:.2f}% | {r['candidate_pct']:.2f}% | {r['delta_pp']:+.2f} |" for r in table]
    lines += ["", f"八类宏平均：{summary['macro_reference_pct']:.2f}% → {summary['macro_candidate_pct']:.2f}%，差值 {summary['macro_delta_pp']:+.2f} 个百分点。", "",
              "两组只比较原始 BF16 与最终 HiF8 后训练部署；该差值同时包含训练和量化影响，不能单独归因于量化。", "",
              "数学任务启用思考，统一允许最多 32,768 新 token；选择题关闭思考、最多 32 token。截断、未完成思考和格式错误均保留在分母。", "",
              "逐题判分、配对 bootstrap 95% 区间、实际输出长度和格式错误见 accuracy.json 与 scores.jsonl。"]
    (report / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "worker", "score"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hif8", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--part", type=int, choices=range(4))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        prepare(args.data.resolve(), output, args.hif8)
    elif args.action == "run":
        run(output)
    elif args.action == "worker":
        worker(output, args.arm, args.part)
    else:
        score(output, args.report.resolve())


if __name__ == "__main__":
    main()
