"""Shared recipe, pilot and training verification helpers."""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

from .benchmark_sources import ROOT, sha, write


def load_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def status(root, stage, **kwargs):
    record = {"stage": stage, "pid": os.getpid(), **kwargs}
    write(root / "status.json", record)
    with (root / "history.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def command(root, label, args):
    write(root / f"command-{label}.json", args)
    with (root / f"{label}.log").open("a") as stream:
        result = subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label} failed with code {result.returncode}; see {root / (label + '.log')}")


def recipe(data, output, micro_batch, *, pilot=False):
    spec = json.loads((ROOT / "training/configs/qwen38_27b_sft.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    steps = 8 if pilot else math.ceil(manifest["train_rows"] / 128)
    longest = max((r["length_percentiles"]["1.0"] for r in manifest.get("datasets", {}).values()),
                  default=manifest["max_length"])
    complete_length = min(manifest["max_length"], 2 ** math.ceil(math.log2(longest)))
    spec.update(precision="hif8_qat", observer_steps=2 if pilot else 16, loss_chunk_size=0,
                stage="benchmark8-hif8-pilot" if pilot else "benchmark8-hif8-qat",
                data_manifest=str(data / "manifest.json"))
    spec["swift"].update(dataset=[str(data / "train.jsonl")], val_dataset=[str(data / "val.jsonl")],
                         max_length=complete_length, per_device_train_batch_size=micro_batch,
                         per_device_eval_batch_size=1 if pilot else micro_batch,
                         gradient_accumulation_steps=1 if pilot else 128 // (16 * micro_batch),
                         learning_rate=2e-5, warmup_ratio=.03, max_steps=steps, num_train_epochs=1.0,
                         eval_steps=4 if pilot else 200, save_steps=4 if pilot else 200,
                         save_total_limit=2 if pilot else 3, load_best_model_at_end=False if pilot else True,
                         group_by_length=True, dataloader_num_workers=2)
    write(output, spec)
    return spec


def prepare_pilot(data, output):
    output.mkdir(parents=True, exist_ok=False)
    rows, validation = load_rows(data / "train.jsonl"), load_rows(data / "val.jsonl")
    # Stress actual long examples and retain all eight families in the same pilot.
    selected = {r["id"]: r for r in sorted(rows, key=lambda r: r["length"], reverse=True)[:128]}
    for task in sorted({r["dataset"] for r in rows}):
        for row in [r for r in rows if r["dataset"] == task][:16]:
            selected[row["id"]] = row
    for row in rows:
        if len(selected) >= 256:
            break
        selected[row["id"]] = row
    selected = list(selected.values())[:256]
    val = []
    for task in sorted({r["dataset"] for r in validation}):
        val.extend([r for r in validation if r["dataset"] == task][:4])
    files = []
    for name, records in (("train.jsonl", selected), ("val.jsonl", val)):
        path = output / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        files.append({"name": name, "sha256": sha(path), "rows": len(records)})
    longest = max(r["length"] for r in selected + val)
    write(output / "manifest.json", {"complete": True, "formal_training_ready": False,
                                      "parent_manifest_sha256": sha(data / "manifest.json"), "files": files,
                                      "train_rows": len(selected), "max_length": 2 ** math.ceil(math.log2(longest)),
                                      "selection": "128 longest complete eligible training samples plus all eight families; no held-out benchmark prompts."})


def verify_training(run, *, expected_steps):
    result = json.loads((run / "result.json").read_text())
    if result["exit_code"] != 0:
        raise ValueError("Training did not finish successfully")
    for rank in range(16):
        records = load_rows(run / f"rank-{rank:02d}.jsonl")
        if records[-1]["step"] != expected_steps or records[-1]["qat/scales_frozen"] != 1:
            raise ValueError(f"Rank {rank} did not finish the QAT schedule")
        if any(not math.isfinite(float(v)) for r in records for v in r.values() if isinstance(v, (float, int))):
            raise ValueError("Non-finite training metrics")
    checkpoints = sorted(run.glob("checkpoint-*/checkpoint_complete.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
    if not checkpoints:
        raise ValueError("No complete checkpoint")
    last = checkpoints[-1].parent
    state = json.loads((last / "trainer_state.json").read_text())
    best = Path(state["best_model_checkpoint"]) if state.get("best_model_checkpoint") else last
    complete = json.loads((best / "checkpoint_complete.json").read_text())
    if complete["world_size"] != 16 or any(not (best / name).is_file() for name in complete["files"]):
        raise ValueError("Incomplete selected checkpoint")
    if not json.loads((best / "hif8_qat.json").read_text())["frozen"]:
        raise ValueError("Selected checkpoint has unfrozen quantization scales")
    return best
