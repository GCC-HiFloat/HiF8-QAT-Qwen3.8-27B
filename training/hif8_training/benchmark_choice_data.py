"""Version 2: six retained tasks plus SciQ/SocialIQA; math stays held out."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .benchmark_data import EXPECTED, build
from .benchmark_sources import ROOT, download_one, sha, write

RAW = ROOT / "training/data/benchmark8/v2-choice/raw"
TRAINING = {**{k: v for k, v in EXPECTED.items() if k not in {"gsm8k", "math"}}, "sciq": 11679, "socialiqa": 33410}
PRIMARY = ("mmlu", "arc", "hellaswag", "piqa", "winogrande", "boolq", "sciq", "socialiqa")
REGRESSION = ("gsm8k", "math500")
EVALUATION = {"mmlu": 14042, "arc": 3548, "hellaswag": 10042, "piqa": 1838, "winogrande": 1267,
              "boolq": 3270, "sciq": 1000, "socialiqa": 1954, "gsm8k": 1319, "math500": 500}
SOURCES = (("sciq", "allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815"),
           ("socialiqa", "allenai/social_i_qa", "8835ceb9141d7896d9d968634a9b21ae440e3ec5"))


def prepare_sources(raw):
    raw.mkdir(parents=True, exist_ok=True)
    base = ROOT / "training/data/benchmark8/v1/raw"
    original = json.loads((base / "manifest.json").read_text())
    if not original["complete"]:
        raise ValueError("Incomplete original raw sources")
    files = []
    for entry in original["files"]:
        source, target = base / entry["name"], raw / entry["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(os.path.relpath(source, target.parent))
        files.append({**entry, "inherited_from": str(source)})
    existing = raw / "download-manifest.json"
    available = {x["name"]: x for x in json.loads(existing.read_text())["files"]} if existing.exists() else {}
    specs = []
    for slug, repo, revision in SOURCES:
        base_url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
        common = {"dataset": slug, "repo": repo, "revision": revision}
        specs.append({**common, "split": "documentation", "name": slug + "/README.md", "url": base_url + "README.md"})
        if slug == "sciq":
            specs.extend({**common, "config": "default", "split": split, "name": f"sciq/{split}.parquet",
                          "url": base_url + f"data/{split}-00000-of-00001.parquet"} for split in ("train", "validation", "test"))
        else:
            specs.append({**common, "config": "default", "split": "train-validation-archive",
                          "name": "socialiqa/socialiqa-train-dev.zip",
                          "url": "https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip"})
    for spec in specs:
        saved = available.get(spec["name"])
        if saved and all(saved.get(k) == v for k, v in spec.items()) and sha(raw / spec["name"]) == saved["sha256"]:
            files.append(saved)
        else:
            files.append(download_one(raw, spec))
    manifest = {"complete": True, "files": files, "original_manifest_sha256": sha(base / "manifest.json"),
                "training_counts": TRAINING, "evaluation_counts": EVALUATION,
                "licenses": {"sciq": "CC-BY-NC-3.0", "socialiqa": "CC-BY-4.0"},
                "scope": "GSM8K/MATH train excluded; their held-out splits retained for exclusion and regression only."}
    target = raw / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError("Existing version-2 raw manifest changed")
    write(target, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare_sources(args.raw.resolve())
    build(args.raw.resolve(), args.output.resolve(), args.workers, 4096,
          expected_training=TRAINING, expected_evaluation=EVALUATION,
          metadata={"version": "benchmark8-v2-choice", "primary_tasks": PRIMARY, "regression_tasks": REGRESSION,
                    "source_sha256": sha(__file__), "all_training_tasks": "non-thinking option-letter SFT",
                    "sciq": "Closed-book, omit support; fixed hash-seeded option shuffle.",
                    "socialiqa": "Keep context clusters together; exclude held-out contexts.",
                    "raw_rows_before_filtering": sum(TRAINING.values())})


if __name__ == "__main__":
    main()
