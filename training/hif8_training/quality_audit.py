"""Conservative source-answer agreement checks; never execute dataset code."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .data import BOUNDS, sha, split_for


def last_boxed(text):
    starts = list(re.finditer(r"\\boxed\s*\{", text or ""))
    for match in reversed(starts):
        depth = 1
        for index in range(match.end(), len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if depth == 0:
                return text[match.end():index].strip()
    return None


def rational(value):
    if value is None:
        return None
    value = value.replace("\\,", "").replace("\\!", "").replace(" ", "").strip("$")
    decimal = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
    fraction = re.fullmatch(r"\\(?:d?frac)\{(" + decimal + r")\}\{(" + decimal + r")\}", value)
    try:
        if fraction:
            return Fraction(fraction[1]) / Fraction(fraction[2])
        if re.fullmatch(decimal + r"(?:/" + decimal + r")?", value):
            parts = value.split("/")
            return Fraction(parts[0]) / (Fraction(parts[1]) if len(parts) == 2 else 1)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def classify(row):
    final = row.get("deepseek_solution") or ""
    truth = row.get("ground_truth_solution") or ""
    if row.get("domain") == "code":
        return "code_tests_pending"
    if row.get("domain") != "math":
        return "open_answer_review_pending"
    final_number, truth_number = rational(last_boxed(final)), rational(last_boxed(truth))
    if final_number is not None and truth_number is not None:
        return "numeric_answer_agrees_with_source" if final_number == truth_number else "numeric_answer_disagrees"
    return "math_answer_review_pending"


def screen(candidates, quality, output):
    """Apply source-answer labels without changing tokens or answer text."""
    manifest = json.loads((candidates / "manifest.json").read_text())
    audit = json.loads((quality / "report.json").read_text())
    if not manifest['complete'] or not audit['complete']:
        raise ValueError("Incomplete or changed quality inputs")
    labels = {}
    with (quality / "labels.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if not {'shard', 'row', 'status'} <= row.keys():
                raise ValueError('Malformed quality label')
            key = (row["shard"], row["row"])
            if key in labels:
                raise ValueError(f"Duplicate quality label: {key}")
            labels[key] = row["status"]
    output.mkdir(parents=True, exist_ok=False)
    files, counts = [], Counter()
    histogram, tokens, supervised, domains, ranges = Counter(), Counter(), Counter(), Counter(), {}
    groups = set()
    source_code_sha256 = sha(__file__)
    with (output / "quarantined-numeric-disagreement.jsonl").open("w") as rejected:
        for entry in manifest["files"]:
            path = candidates / entry["name"]
            if not path.name.startswith(("train-", "val-", "test-", "over-")):
                continue
            with path.open() as source, (output / path.name).open("w") as target:
                for line in source:
                    row = json.loads(line)
                    group = row["group_id"]
                    if group in groups or row["split"] != split_for(group):
                        raise ValueError(f"Duplicate question or changed split: {group}")
                    groups.add(group)
                    bound = next((value for value in BOUNDS if row["length"] <= value), None)
                    expected_name = f"{row['split']}-{bound}.jsonl" if bound else "over-16384.jsonl"
                    if path.name != expected_name or not 0 < row["supervised_tokens"] <= row["length"]:
                        raise ValueError(f"Incorrect length bucket or supervision: {path.name}")
                    provenance = row["provenance"]
                    status = labels[(provenance["shard"], provenance["row"])]
                    provenance["answer_verification"] = status
                    counts[status] += 1
                    text = json.dumps(row, ensure_ascii=False) + "\n"
                    if status == "numeric_answer_disagrees":
                        rejected.write(text)
                    else:
                        target.write(text)
                        key = f"{row['split']}-{bound or 'over16384'}"
                        histogram[key] += 1
                        tokens[key] += row["length"]
                        supervised[key] += row["supervised_tokens"]
                        domains[provenance["domain"]] += 1
                        low, high = ranges.get(key, (row["length"], row["length"]))
                        ranges[key] = (min(low, row["length"]), max(high, row["length"]))
            files.append({"name": path.name, "sha256": sha(output / path.name),
                          "bytes": (output / path.name).stat().st_size})
    report = {**manifest, "files": files, "formal_training_ready": False,
              "parent_manifest": str(candidates / "manifest.json"), "parent_sha256": sha(candidates / "manifest.json"),
              "quality_report": str(quality / "report.json"), "quality_report_sha256": sha(quality / "report.json"),
              "quality_counts_before_quarantine": dict(counts),
              "screening_code_sha256": source_code_sha256,
              "quarantine_sha256": sha(output / "quarantined-numeric-disagreement.jsonl"),
              "status": "numeric_disagreements_quarantined; broader_answer_quality_review_pending"}
    report.update(length_buckets=dict(histogram), input_tokens=dict(tokens), supervised_tokens=dict(supervised),
                  domains=dict(domains), length_ranges=ranges)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"retained": sum(histogram.values()), "counts": dict(counts)}), flush=True)


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("training/data/large/v1/raw/openthoughts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screen-candidates", type=Path)
    parser.add_argument("--quality", type=Path)
    args = parser.parse_args()
    if args.screen_candidates:
        if args.quality is None:
            parser.error("--screen-candidates requires --quality")
        return screen(args.screen_candidates, args.quality, args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    counts, sources = Counter(), []
    with (args.output / "labels.jsonl").open("w") as stream:
        for path in sorted((args.raw / "metadata").glob("*.parquet")):
            sources.append({"name": path.name, "sha256": sha(path)})
            offset = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    status = classify(row)
                    counts[status] += 1
                    stream.write(json.dumps({"shard": path.name, "row": offset, "status": status}) + "\n")
                    offset += 1
    report = {"complete": True, "counts": dict(counts), "sources": sources,
              "labels_sha256": sha(args.output / "labels.jsonl"), "code_sha256": sha(__file__),
              "meaning": "Exact rational agreement of final boxed numeric answers with publisher reference",
              "limits": "Does not verify reasoning, proofs, symbolic equivalence, reference correctness or code tests",
              "action": "Quarantine numeric disagreements; other statuses still require quality review"}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["counts"]), flush=True)


if __name__ == "__main__":
    main()
