import json

import pytest
from hif8_training.data import fingerprint, sha, split_for
from hif8_training.quality_audit import classify, last_boxed, rational, screen


def test_nested_box_and_exact_rational_agreement():
    text = r"Earlier \boxed{2}. The final answer is \boxed{\frac{1}{2}}."
    assert last_boxed(text) == r"\frac{1}{2}"
    assert rational(last_boxed(text)) == rational("0.5")
    assert classify({"domain": "math", "deepseek_solution": text,
                     "ground_truth_solution": r"Answer \boxed{0.5}"}) == "numeric_answer_agrees_with_source"


def test_disagreement_and_unverified_proofs_are_distinct():
    assert classify({"domain": "math", "deepseek_solution": r"\boxed{2}",
                     "ground_truth_solution": r"\boxed{3}"}) == "numeric_answer_disagrees"
    assert classify({"domain": "math", "deepseek_solution": "Therefore the proof is complete.",
                     "ground_truth_solution": "A proof."}) == "math_answer_review_pending"
    assert rational(r"\frac{1}{0}") is None
    assert rational("x = 4") is None


def screening_inputs(tmp_path):
    candidates, quality = tmp_path / "candidates", tmp_path / "quality"
    candidates.mkdir()
    quality.mkdir()
    rows, files, labels = [], [], []
    for i, (length, status) in enumerate(((20000, "math_answer_review_pending"),
                                        (500, "numeric_answer_disagrees"),
                                        (600, "numeric_answer_agrees_with_source"))):
        group = fingerprint(f"Question {i}")
        row = {"messages": [{"role": "assistant", "content": "Keep unicode\u2028line separators\u0085intact."}],
               "group_id": group, "split": split_for(group), "length": length, "supervised_tokens": length - 100,
               "provenance": {"shard": "metadata.parquet", "row": i, "domain": "math"}}
        name = "over-16384.jsonl" if length > 16384 else f"{row['split']}-2048.jsonl"
        with (candidates / name).open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        labels.append({"shard": "metadata.parquet", "row": i, "status": status})
    for path in candidates.glob("*.jsonl"):
        files.append({"name": path.name, "sha256": sha(path)})
    (candidates / "manifest.json").write_text(json.dumps({
        "complete": True, "files": files, "source_files": [{"path": "/raw/metadata/metadata.parquet", "sha256": "abc"}],
        "length_buckets": {"obsolete": 3}, "input_tokens": {"obsolete": 21100}, "supervised_tokens": {"obsolete": 20800}
    }))
    (quality / "labels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))
    (quality / "report.json").write_text(json.dumps({
        "complete": True, "labels_sha256": sha(quality / "labels.jsonl"),
        "sources": [{"name": "metadata.parquet", "sha256": "abc"}]}))
    return candidates, quality, rows


def test_screen_quarantines_and_recomputes_split_token_totals(tmp_path):
    candidates, quality, rows = screening_inputs(tmp_path)
    output = tmp_path / "screened"
    screen(candidates, quality, output)
    report = json.loads((output / "manifest.json").read_text())
    assert report["complete"] and not report["formal_training_ready"]
    assert sum(report["length_buckets"].values()) == 2
    assert sum(report["input_tokens"].values()) == 20600
    assert sum(report["supervised_tokens"].values()) == 20400
    assert report["length_buckets"][f"{rows[0]['split']}-over16384"] == 1
    assert "obsolete" not in report["length_buckets"]
    rejected = json.loads((output / "quarantined-numeric-disagreement.jsonl").read_text())
    assert rejected["provenance"]["row"] == 1
    with (output / "over-16384.jsonl").open() as stream:
        retained = json.loads(next(stream))
    assert retained["messages"] == rows[0]["messages"]


@pytest.mark.parametrize("tamper", ["candidate", "split", "labels"])
def test_screen_rejects_changed_inputs(tmp_path, tamper):
    candidates, quality, rows = screening_inputs(tmp_path)
    if tamper == "quality_source":
        report = json.loads((quality / "report.json").read_text())
        report["sources"][0]["sha256"] = "changed"
        (quality / "report.json").write_text(json.dumps(report))
    elif tamper == "labels":
        with (quality / "labels.jsonl").open("a") as stream:
            stream.write("{}\n")
    else:
        rows[0]["split"] = "val" if rows[0]["split"] != "val" else "train"
        path = candidates / "over-16384.jsonl"
        path.write_text(json.dumps(rows[0]) + "\n")
        if tamper == "split":
            manifest = json.loads((candidates / "manifest.json").read_text())
            for entry in manifest["files"]:
                if entry["name"] == path.name:
                    entry["sha256"] = sha(path)
            (candidates / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        screen(candidates, quality, tmp_path / "screened")
    assert not (tmp_path / "screened/manifest.json").exists()
