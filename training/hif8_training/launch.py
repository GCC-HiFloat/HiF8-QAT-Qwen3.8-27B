"""Validated, reproducible all-device launch used by both CLI and Web UI."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
from contextlib import ExitStack
from uuid import uuid4
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def absolute(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def validate_dataset(path: Path, *, max_length=None, require_provenance=False) -> set[str]:
    prompts = set()
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{line_number}: expected a nonempty messages list")
            if not any(m.get("role") == "assistant" and m.get("content") for m in messages):
                raise ValueError(f"{path}:{line_number}: missing assistant training target")
            if any(m.get("role") not in {"system", "user", "assistant"} or
                   not isinstance(m.get("content"), str) for m in messages):
                raise ValueError(f"{path}:{line_number}: this recipe accepts text-only conversations")
            if require_provenance:
                if not row.get("provenance") or not row.get("group_id") or row.get("supervised_tokens", 0) <= 0:
                    raise ValueError(f"{path}:{line_number}: missing audited provenance/length/labels")
                if not isinstance(row.get("length"), int) or not 0 < row["length"] <= max_length:
                    raise ValueError(f"{path}:{line_number}: sample exceeds the complete-sequence length budget")
                prompts.add("group:" + row["group_id"])
            prompt = json.dumps([m for m in messages if m["role"] != "assistant"], ensure_ascii=False, sort_keys=True)
            prompts.add(hashlib.sha256(prompt.encode()).hexdigest())
    if not prompts:
        raise ValueError(f"Empty dataset: {path}")
    return prompts


def resolve_recipe(args):
    recipe = json.loads(absolute(args.config).read_text())
    if recipe.get("schema_version") != 1:
        raise ValueError("Unsupported training recipe schema")
    recipe = copy.deepcopy(recipe)
    recipe["precision"] = args.precision or recipe["precision"]
    if recipe["precision"] not in {"bf16", "hif8_qat"}:
        raise ValueError("Precision must be bf16 or hif8_qat")
    swift = recipe["swift"]
    chunk_size = recipe.get("loss_chunk_size", 0)
    if not isinstance(chunk_size, int) or chunk_size < 0:
        raise ValueError("loss_chunk_size must be a nonnegative integer")
    if chunk_size and swift.get("loss_scale") not in {"default", "default+ignore_empty_think"}:
        raise ValueError("Chunked loss currently supports only binary default assistant loss masks")
    if args.profile == "smoke":
        swift.update(max_steps=4, max_length=256, gradient_accumulation_steps=1,
                     save_steps=2, eval_steps=2, dataloader_num_workers=0)
        recipe["observer_steps"] = 1
    if args.max_steps is not None:
        if args.max_steps <= 0:
            raise ValueError("Explicit max_steps must be positive")
        swift["max_steps"] = args.max_steps
    audited = args.profile in {"pilot", "sft", "qat"}
    swift["model"] = str(absolute(args.model or swift["model"]))
    model = Path(swift["model"])
    if not (model / "config.json").is_file() and (model / "snapshots/master/config.json").is_file():
        model = model / "snapshots/master"
        swift["model"] = str(model)
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen3_5" or config.get("quantization_config"):
        raise ValueError("This recipe requires unquantized Qwen3_5 BF16 source weights")
    if (model / "quant_model_description.json").exists():
        raise ValueError("Use the original BF16 checkpoint, not an inference HiF8 export")
    for option, override in (("dataset", args.train_data), ("val_dataset", args.val_data)):
        if override:
            swift[option] = [override]
        swift[option] = [str(absolute(p)) for p in swift[option]]
    train_prompts, val_prompts = set(), set()
    for path in swift["dataset"]:
        train_prompts.update(validate_dataset(Path(path), max_length=swift["max_length"], require_provenance=audited))
    for path in swift["val_dataset"]:
        val_prompts.update(validate_dataset(Path(path), max_length=swift["max_length"], require_provenance=audited))
    if train_prompts & val_prompts:
        raise ValueError("Train and validation prompts overlap; use independent splits")
    if audited:
        manifest_path = absolute(recipe["data_manifest"])
        manifest = json.loads(manifest_path.read_text())
        if not manifest.get("complete"):
            raise ValueError("Data preparation is incomplete")
        if args.profile in {"sft", "qat"} and not manifest.get("formal_training_ready"):
            raise ValueError("Formal training requires completed data quality review")
        for path in swift["dataset"] + swift["val_dataset"]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        recipe["data_manifest"] = str(manifest_path)
        if swift.get("packing") or swift.get("padding_free"):
            raise ValueError("Packing needs independent GDN sample-boundary verification first")
        if swift.get("enable_thinking") is False:
            raise ValueError("Mixed training must preserve per-sample thinking settings")
    devices = recipe["devices"].split(",")
    if len(set(devices)) != len(devices) or any(not d.isdigit() for d in devices):
        raise ValueError("Invalid or duplicate NPU device IDs")
    recipe["accelerate_config"] = str(absolute(recipe["accelerate_config"]))
    parallel = json.loads(Path(recipe["accelerate_config"]).read_text())
    if parallel["num_processes"] != len(devices):
        raise ValueError("Device count must equal distributed process count")
    max_steps = swift.get("max_steps", -1)
    if max_steps <= 0 and swift.get("num_train_epochs", 0) <= 0:
        raise ValueError("Set positive max_steps or num_train_epochs")
    if args.resume:
        checkpoint = absolute(args.resume)
        if not (checkpoint / "trainer_state.json").is_file():
            raise ValueError("Resume requires a complete training checkpoint")
        complete = json.loads((checkpoint / "checkpoint_complete.json").read_text())
        if complete["precision"] != recipe["precision"] or complete["world_size"] != len(devices):
            raise ValueError("Resume precision and distributed world size must match the checkpoint")
        if any(not (checkpoint / name).is_file() for name in complete["files"]):
            raise ValueError("Resume checkpoint is missing optimizer/RNG/model state")
        for rank in range(len(devices)):
            health_path = checkpoint / f"optimizer_health_rank{rank}.json"
            if not health_path.is_file():
                raise ValueError("Resume requires validated optimizer state on every rank")
            health = json.loads(health_path.read_text())
            if (health["rank"] != rank or health["step"] != complete["step"]
                    or health["state_tensors"] != health["parameter_tensors"] or health["state_tensors"] <= 0):
                raise ValueError(f"Invalid optimizer state on rank {rank}")
        if recipe["precision"] == "hif8_qat" and not (checkpoint / "hif8_qat.json").is_file():
            raise ValueError("QAT resume requires its saved scale/observer sidecar")
        swift["resume_from_checkpoint"] = str(checkpoint)
        if max_steps > 0 and max_steps <= complete["step"]:
            raise ValueError("Total max_steps must exceed the resumed checkpoint step")
        if audited:
            previous = json.loads((checkpoint.parent / "recipe.json").read_text())
            for key in ("precision", "loss_chunk_size"):
                if previous.get(key) != recipe.get(key):
                    raise ValueError(f"Resume changed {key}")
            for key in ("model", "dataset", "val_dataset", "max_length", "gradient_accumulation_steps",
                        "per_device_train_batch_size", "learning_rate", "seed", "data_seed"):
                if previous["swift"].get(key) != swift.get(key):
                    raise ValueError(f"Resume changed training semantics: {key}")
    if recipe["precision"] == "hif8_qat" and (max_steps <= 0 or max_steps <= recipe["observer_steps"]):
        raise ValueError("QAT requires explicit steps including steps after activation scales freeze")
    run_id = uuid4().hex
    run = absolute(args.run_dir or f"training/runs/{run_id}-{recipe['precision']}-{args.profile}")
    swift["output_dir"] = str(run)
    swift["logging_dir"] = str(run / "tensorboard")
    recipe["profile"] = args.profile
    return recipe, run


def npu_snapshot():
    result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10, check=True)
    rows = []
    for line in result.stdout.splitlines():
        fields = [f.strip() for f in line.split("|")[1:-1]]
        if len(fields) in (3, 5) and fields[1].startswith("0000:"):
            chip, device = map(int, fields[0].split())
            if len(fields) == 3:
                values = re.fullmatch(r"(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)", fields[2])
                if values is None:
                    continue
                utilization, _, _, used, total = map(int, values.groups())
            else:
                used, total = [int(v.strip()) for v in fields[4].split("/")]
                utilization = int(fields[2])
            rows.append({"device": device, "chip": chip, "utilization_percent": utilization,
                         "hbm_used_mib": used, "hbm_total_mib": total})
    return {"devices": rows}


def run_training(recipe, run):
    run.mkdir(parents=True, exist_ok=False)
    path = run / "recipe.json"
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n")
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=recipe["devices"])
    # A running job uses an immutable copy even if the next experiment is
    # being edited in the workspace at the same time.
    snapshot = run / "source" / "hif8_training"
    shutil.copytree(ROOT / "training/hif8_training", snapshot, ignore=shutil.ignore_patterns("__pycache__"))
    hashes = {str(p.relative_to(snapshot.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob("*.py")}
    (run / "source_manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
    cann_paths = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p.startswith("/usr/local/Ascend/")]
    env["PYTHONPATH"] = os.pathsep.join([str(snapshot.parent), str(ROOT / "src"), *cann_paths])
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [sys.executable, "-m", "accelerate.commands.launch", "--config_file", recipe["accelerate_config"],
               "--main_process_port", str(port), "--module", "hif8_training.train", "--recipe", str(path)]
    (run / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (run / "environment.txt").write_text(freeze.stdout)
    locks = ExitStack()
    process = None
    try:
        for device in sorted(map(int, recipe["devices"].split(","))):
            lock = locks.enter_context(Path(f"/tmp/hif8-training-device-{device}.lock").open("a"))  # noqa: SIM115
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (run / "train.log").open("w") as log:
            process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            (run / "process.json").write_text(json.dumps({"pid": process.pid, "launcher_pid": os.getpid()}) + "\n")
            def stop(signum, frame):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            signal.signal(signal.SIGINT, stop)
            signal.signal(signal.SIGTERM, stop)
            print(f"Training started: {run}", flush=True)
            while process.poll() is None:
                try:
                    snapshot = npu_snapshot()
                    (run / "devices.json").write_text(json.dumps(snapshot, indent=2) + "\n")
                    with (run / "devices.jsonl").open("a") as file:
                        file.write(json.dumps(snapshot) + "\n")
                except (subprocess.SubprocessError, ValueError, OSError) as error:
                    (run / "monitor_error.txt").write_text(str(error))
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            result = {"exit_code": process.returncode,
                      "precision": recipe["precision"], "profile": recipe["profile"]}
            (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            return process.returncode
    except Exception as error:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        (run / "result.json").write_text(json.dumps({
            "exit_code": 1, "error": str(error),
            "precision": recipe["precision"], "profile": recipe["profile"],
        }, indent=2) + "\n")
        raise
    finally:
        locks.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default="training/configs/qwen38_27b.json")
    result.add_argument("--precision", choices=["bf16", "hif8_qat"])
    result.add_argument("--profile", choices=["smoke", "demo", "pilot", "sft", "qat"], default="smoke")
    result.add_argument("--model")
    result.add_argument("--train-data")
    result.add_argument("--val-data")
    result.add_argument("--max-steps", type=int)
    result.add_argument("--resume")
    result.add_argument("--run-dir")
    result.add_argument("--dry-run", action="store_true")
    return result


def main():
    args = parser().parse_args()
    recipe, run = resolve_recipe(args)
    if args.dry_run:
        print(json.dumps(recipe, ensure_ascii=False, indent=2))
        return
    raise SystemExit(run_training(recipe, run))


if __name__ == "__main__":
    main()
