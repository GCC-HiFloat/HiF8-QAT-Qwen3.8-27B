"""Download the eight approved datasets as data only, at recorded revisions."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "training/data/benchmark8/v1/raw"
AUDIT = ROOT / "training/plans/benchmark-sources.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def specifications():
    sources = json.loads(AUDIT.read_text())["sources"]
    configs = {
        "cais/mmlu": ("mmlu", ["all"], ["auxiliary_train", "dev", "validation", "test"]),
        "openai/gsm8k": ("gsm8k", ["main"], ["train", "test"]),
        "allenai/ai2_arc": ("arc", ["ARC-Easy", "ARC-Challenge"], ["train", "validation", "test"]),
        "Rowan/hellaswag": ("hellaswag", ["data"], ["train", "validation", "test"]),
        "allenai/winogrande": ("winogrande", ["winogrande_xl"], ["train", "validation", "test"]),
        "google/boolq": ("boolq", ["data"], ["train", "validation"]),
        "EleutherAI/hendrycks_math": ("math", [x["config"] for x in sources[-1]["selected_splits"]], ["train", "test"]),
    }
    result = []
    for source in sources:
        repo, revision = source["repository"], source["revision"]
        if repo == "ybisk/piqa":
            slug, groups, splits = "piqa", [], []
            result.append({"dataset": slug, "repo": repo, "revision": revision, "split": "train-validation-archive",
                           "name": "piqa/physicaliqa-train-dev.zip",
                           "url": "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip"})
        else:
            slug, groups, splits = configs[repo]
        for group in groups:
            for split in splits:
                filename = f"{group}/{split}-00000-of-00001.parquet"
                result.append({"dataset": slug, "repo": repo, "revision": revision,
                               "config": group, "split": split, "name": f"{slug}/{filename}",
                               "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"})
        result.append({"dataset": slug, "repo": repo, "revision": revision, "split": "documentation",
                       "name": f"{slug}/README.md",
                       "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/README.md"})
    result.append({"dataset": "math500", "repo": "HuggingFaceH4/MATH-500",
                   "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "split": "test",
                   "name": "math500/test.jsonl",
                   "url": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"})
    return result


def download_one(raw, spec):
    path = raw / spec["name"]
    sidecar = path.with_suffix(path.suffix + ".download.json")
    if path.exists() and sidecar.exists():
        previous = json.loads(sidecar.read_text())
        if all(previous.get(k) == v for k, v in spec.items()) and previous["sha256"] == sha(path):
            return previous
        raise ValueError(f"Existing downloaded source changed: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            request = urllib.request.Request(spec["url"], headers={"User-Agent": "hif8-benchmark-training/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response, partial.open("wb") as output:
                for block in iter(lambda: response.read(1 << 20), b""):
                    output.write(block)
            partial.replace(path)
            entry = {**spec, "bytes": path.stat().st_size, "sha256": sha(path)}
            write(sidecar, entry)
            print(f"Downloaded {spec['name']} ({entry['bytes']} bytes)", flush=True)
            return entry
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    specs = specifications()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        entries = list(pool.map(lambda spec: download_one(raw, spec), specs))
    manifest = {"complete": True, "selection_sha256": sha(AUDIT), "files": entries,
                "data_loader_code_executed": False,
                "piqa_note": "Publisher archive URL from pinned ybisk/piqa loader; downloaded bytes frozen by SHA256."}
    write(raw / "manifest.json", manifest)
    print(json.dumps({"complete": True, "files": len(entries), "bytes": sum(x['bytes'] for x in entries)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    args = parser.parse_args()
    download(args.raw.resolve())


if __name__ == "__main__":
    main()
