"""Importable evaluation workers and evidence-preserving finalization recovery.

The frozen evaluator stays unchanged. Importing its worker makes the memory
callback pickleable across both vLLM process boundaries, unlike a -m __main__.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import benchmark_eval as evaluation
from .benchmark_data import digest
from .benchmark_sources import ROOT, sha, write
from .source_identity import verify_source


def verify_sources(protocol):
    for relative, expected in protocol.get("additional_sources_sha256", {}).items():
        verify_source(relative, expected, root=ROOT)


def validate_responses(path, assigned):
    """Require every frozen batch exactly once, including its original IDs."""
    seen, counts = set(), Counter()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            gid = row["gid"]
            if gid not in assigned or gid in seen:
                raise ValueError("Duplicate or unassigned response batch")
            expected = assigned[gid]
            if row["input_sha256"] != digest(expected) or row["task"] != expected["task"]:
                raise ValueError("Response does not match frozen input")
            if [r["id"] for r in row["rows"]] != [r["id"] for r in expected["rows"]]:
                raise ValueError("Incomplete response batch")
            if any(a["thinking"] != b["thinking"] for a, b in zip(row["rows"], expected["rows"], strict=True)):
                raise ValueError("Response thinking mode changed")
            seen.add(gid)
            counts[row["task"]] += len(row["rows"])
    if seen != set(assigned):
        raise ValueError("Finalization recovery requires all response batches")
    return {"responses_sha256": sha(path), "batches": len(seen), "questions": sum(counts.values()),
            "tasks": dict(counts)}


def recovery_evidence(output, protocol):
    path = output / "finalization-recovery.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    batches = evaluation.read_rows(output / "inputs.jsonl")
    shards = {}
    for arm in evaluation.ARMS:
        counts = Counter()
        for part in range(4):
            key = f"{arm}/part-{part}"
            directory = output / key
            assigned = {r["gid"]: r for r in batches if r["gid"] % 4 == part}
            evidence = validate_responses(directory / "responses.jsonl", assigned)
            counts.update(evidence["tasks"])
            if previous:
                shards[key] = previous["shards"][key]
                continue
            log = output / f"{arm}-part-{part}.log"
            if "it's not the same object as __main__.memory" not in log.read_text():
                raise ValueError("Recovery is limited to the known final memory callback failure")
            evidence.update(original_audit=json.loads((directory / "audit.json").read_text()),
                            original_status=json.loads((directory / "status.json").read_text()),
                            original_log_sha256=sha(log))
            shards[key] = evidence
        if dict(counts) != protocol["datasets"]:
            raise ValueError("Response coverage differs from the frozen protocol")
    if previous:
        return previous
    record = {"complete": False, "started_at": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": digest(protocol), "frozen_source_sha256": protocol["source_sha256"],
              "runtime_source_sha256": sha(__file__), "shards": shards,
              "original_run": json.loads((output / "run.json").read_text()),
              "original_jobs": json.loads((output / "jobs.json").read_text()),
              "original_device_samples_sha256": sha(output / "devices.jsonl"),
              "scope": "All original responses retained byte-for-byte; reload and finalize only.",
              "memory_scope": "Recovered complete.json allocator peaks cover model reload, not original generation; original devices.jsonl retains sampled full-run HBM."}
    write(path, record)
    return record


def run(output, *, finalization_only=False):
    protocol = evaluation.verify(output)
    verify_sources(protocol)
    recovery = recovery_evidence(output, protocol) if finalization_only else None
    children, jobs = [], []
    for replica in range(8):
        arm, part = evaluation.ARMS[replica // 4], replica % 4
        precision = "hif8" if arm == evaluation.ARMS[1] else "bf16"
        port = 55000 + replica * 200
        command = ["bash", "-c", 'source scripts/env_formal.sh qwen "$1"\n'
                   'export ASCEND_RT_VISIBLE_DEVICES="$2" HCCL_NPU_SOCKET_PORT_RANGE="$3" HCCL_HOST_SOCKET_PORT_RANGE="$4"\n'
                   'export HIF8_KV_CACHE=0 HIF8_DISABLE_KV_CACHE=1 PYTHONPATH="$PWD/training:$PYTHONPATH"\n'
                   'shift 4\nexec python -m hif8_training.benchmark_eval_runtime worker "$@"',
                   "benchmark-eval-runtime", precision, f"{replica * 2},{replica * 2 + 1}",
                   f"{port}-{port + 99}", f"{port + 100}-{port + 199}",
                   "--output", str(output), "--arm", arm, "--part", str(part)]
        with (output / f"{arm}-part-{part}.log").open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child)
        jobs.append({"pid": child.pid, "arm": arm, "part": part,
                     "devices": [replica * 2, replica * 2 + 1], "command": command})
    write(output / "jobs.json", jobs)
    from .launch import npu_snapshot
    telemetry = output / ("recovery-devices.jsonl" if recovery else "devices.jsonl")
    while any(child.poll() is None for child in children):
        try:
            with telemetry.open("a") as stream:
                stream.write(json.dumps(npu_snapshot()) + "\n")
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        time.sleep(5)
    codes = [child.wait() for child in children]
    if any(codes):
        write(output / "run.json", {"complete": False, "exit_codes": codes})
        raise RuntimeError(f"Evaluation worker failures: {codes}")
    verify_sources(protocol)
    if recovery:
        recovery_evidence(output, protocol)
        for key, evidence in recovery["shards"].items():
            directory = output / key
            complete = json.loads((directory / "complete.json").read_text())
            if (complete['audit'] != evidence['original_audit']):
                raise ValueError("Recovery changed responses or inference precision")
            complete.update(memory_scope="model_reload_only; original generation allocator peak unavailable",
                            finalization_recovered=True)
            write(directory / "complete.json", complete)
        recovery.update(complete=True, finished_at=datetime.now(timezone.utc).isoformat(),
                        responses_unchanged=True, inference_audits_unchanged=True)
        write(output / "finalization-recovery.json", recovery)
    write(output / "run.json", {"complete": True, "exit_codes": codes, "finalization_recovered": bool(recovery)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "worker"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=evaluation.ARMS)
    parser.add_argument("--part", type=int, choices=range(4))
    parser.add_argument("--finalization-only", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run(args.output.resolve(), finalization_only=args.finalization_only)
    else:
        verify_sources(evaluation.verify(args.output.resolve()))
        evaluation.worker(args.output.resolve(), args.arm, args.part)


if __name__ == "__main__":
    main()
