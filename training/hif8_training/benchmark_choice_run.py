"""Run the current eight-task training, audited export and paired evaluation."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

from .benchmark_choice_data import PRIMARY, REGRESSION, TRAINING
from .benchmark_data import MODEL
from .benchmark_run import command, prepare_pilot, recipe, status, verify_training
from .benchmark_sources import sha, write


def configured_recipe(data, output, micro_batch, *, pilot=False):
    spec = recipe(data, output, micro_batch, pilot=pilot)
    spec["stage"] = "benchmark8-v2-choice-pilot" if pilot else "benchmark8-v2-choice-qat"
    spec["swift"].update(learning_rate=1e-5, warmup_ratio=.05)
    write(output, spec)
    return spec


def wait_for_prepared_data(data, root):
    producer = json.loads((data.parent / "prepare-process.json").read_text())["pid"]
    started, announced = time.monotonic(), 0
    while not (data / "manifest.json").exists():
        try:
            os.kill(producer, 0)
            if Path(f"/proc/{producer}/stat").read_text().split(") ", 1)[1].startswith("Z"):
                raise ProcessLookupError("Data preparation exited without a complete manifest")
        except (ProcessLookupError, FileNotFoundError) as error:
            raise RuntimeError(f"Data preparation stopped; inspect {data.parent / 'prepare.log'}") from error
        now = time.monotonic()
        if now - announced >= 60:
            status(root, "preparing_data", producer_pid=producer, data=str(data))
            announced = now
        if now - started > 21600:
            raise TimeoutError("Data preparation stopped making progress")
        time.sleep(5)


def run(data, root, report, scoring_python, resume_after_export=False, wait_for_data=False):
    root.mkdir(parents=True, exist_ok=resume_after_export)
    report.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if wait_for_data and not (data / "manifest.json").exists():
                wait_for_prepared_data(data, root)
            manifest = json.loads((data / "manifest.json").read_text())
            if not manifest["formal_training_ready"] or set(manifest["datasets"]) != set(TRAINING):
                raise ValueError("The eight replacement training families are not ready")
            scope = {"train_base": MODEL, "arms": ["original_bf16", "posttrained_hif8"],
                     "primary_tasks": PRIMARY, "regression_tasks": REGRESSION, "devices": list(range(16)),
                     "data_manifest_sha256": sha(data / "manifest.json"), "starts_from_original_bf16": True,
                     "precision": "HiF8 Q/DQ STE; BF16/FP32 training compute; BF16 inference KV",
                     "hyperparameters": {"learning_rate": 1e-5, "warmup_ratio": .05, "epochs": 1, "global_batch": 128},
                     "checkpoint_selection": "Internal development loss only; no held-out benchmark selection"}
            if resume_after_export:
                previous_scope = json.loads((root / "scope.json").read_text())
                if previous_scope != json.loads(json.dumps(scope)):
                    raise ValueError("Resume scope changed")
            else:
                write(root / "scope.json", scope)
            training, evaluation = root / "training", root / "evaluation"
            merged, hif8 = root / "merged-bf16-intermediate", root / "hif8-model"
            config = root / "formal-recipe.json"
            if not resume_after_export:
                status(root, "prepare_evaluation", primary_tasks=PRIMARY, regression_tasks=REGRESSION)
                command(root, "prepare-evaluation", [sys.executable, "-m", "hif8_training.benchmark_choice_eval", "prepare",
                        "--data", str(data), "--output", str(evaluation), "--hif8", str(hif8)])
                preflight = data.parent / "protocol-preflight/protocol.json"
                if preflight.exists():
                    checked = json.loads(preflight.read_text())
                    actual = json.loads((evaluation / "protocol.json").read_text())
                    for key in ("inputs_sha256", "gold_sha256", "datasets", "primary_tasks", "regression_tasks"):
                        if checked[key] != actual[key]:
                            raise ValueError(f"Formal evaluation differs from checked preflight: {key}")
                pilot_data = root / "pilot-data"
                prepare_pilot(data, pilot_data)
                success_batch = None
                for micro_batch in (2, 1):
                    pilot_run, pilot_config = root / f"pilot-b{micro_batch}", root / f"pilot-b{micro_batch}.json"
                    pilot_spec = configured_recipe(pilot_data, pilot_config, micro_batch, pilot=True)
                    status(root, "pilot", micro_batch=micro_batch, devices=list(range(16)))
                    try:
                        command(root, f"pilot-b{micro_batch}", [sys.executable, "-m", "hif8_training.launch",
                                "--config", str(pilot_config), "--profile", "pilot", "--run-dir", str(pilot_run)])
                        verify_training(pilot_run, expected_steps=pilot_spec["swift"]["max_steps"])
                        success_batch = micro_batch
                        break
                    except (RuntimeError, ValueError):
                        log = (pilot_run / "train.log").read_text() if (pilot_run / "train.log").exists() else ""
                        if micro_batch == 1 or not any(x in log.lower() for x in ("out of memory", "out_of_memory", "memory allocation")):
                            raise
                if success_batch is None:
                    raise ValueError("No verified 16-device pilot")
                spec = configured_recipe(data, config, success_batch)
                status(root, "training", run=str(training), max_steps=spec["swift"]["max_steps"],
                       data_rows=manifest["train_rows"], micro_batch=success_batch, global_batch=128)
                command(root, "training", [sys.executable, "-m", "hif8_training.launch", "--config", str(config),
                        "--profile", "qat", "--run-dir", str(training)])
            spec = json.loads(config.read_text())
            adapter = verify_training(training, expected_steps=spec["swift"]["max_steps"])
            if not resume_after_export:
                status(root, "export", adapter=str(adapter))
                command(root, "merge", [sys.executable, "-m", "hif8_training.export", "merge", "--base", MODEL,
                        "--adapter", str(adapter), "--output", str(merged)])
                command(root, "quantize", [sys.executable, "-m", "hif8_training.export", "quantize", "--merged", str(merged), "--output", str(hif8)])
                status(root, "export_audit")
                command(root, "export-audit", [sys.executable, "-m", "hif8_training.benchmark_export_audit", "--base", MODEL,
                        "--adapter", str(adapter), "--merged", str(merged), "--hif8", str(hif8), "--output", str(root / "export-audit")])
            audit = json.loads((root / "export-audit/summary.json").read_text())
            if not audit['complete']:
                raise ValueError("Exported adapter audit missing or changed")
            status(root, "evaluation", primary_count=sum(manifest["evaluation_counts"][t] for t in PRIMARY),
                   regression_count=sum(manifest["evaluation_counts"][t] for t in REGRESSION))
            command(root, "evaluation", [sys.executable, "-m", "hif8_training.benchmark_eval_runtime", "run", "--output", str(evaluation)])
            status(root, "scoring")
            command(root, "scoring", [str(scoring_python), "-m", "hif8_training.benchmark_choice_eval", "score",
                    "--output", str(evaluation), "--report", str(report)])
            command(root, "plots", [sys.executable, "-m", "hif8_training.benchmark_plot",
                    "--root", str(root), "--report", str(report)])
            for name, source in (("data-manifest.json", data / "manifest.json"), ("recipe.json", config),
                                 ("evaluation-protocol.json", evaluation / "protocol.json"), ("export-audit.json", root / "export-audit/summary.json")):
                (report / name).write_bytes(source.read_bytes())
            command(root, "report", [sys.executable, "-m", "hif8_training.benchmark_choice_report", "--root", str(root), "--report", str(report)])
            status(root, "complete", report=str(report), adapter=str(adapter), model=str(hif8))
        except BaseException as error:
            status(root, "failed", error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scoring-python", type=Path, default=Path(".venv-scoring/bin/python"))
    parser.add_argument("--resume-after-export", action="store_true")
    parser.add_argument("--wait-for-data", action="store_true")
    args = parser.parse_args()
    run(args.data.resolve(), args.root.resolve(), args.report.resolve(),
        args.scoring_python.absolute(), args.resume_after_export, args.wait_for_data)


if __name__ == "__main__":
    main()
