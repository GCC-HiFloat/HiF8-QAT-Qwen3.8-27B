import copy
import json

import pytest
from hif8_training.data import (
    REVISION,
    SimilarityIndex,
    attach_publisher_prompt,
    convert_metadata,
    filter_policy_sha256,
    fingerprint,
    make_template,
    reusable_filter,
    sha,
    split_for,
    verified_raw_files,
)


def metadata(**kwargs):
    return {"problem": "What is 2 + 2?", "deepseek_reasoning": "Two plus two equals four.",
            "deepseek_solution": "The sum of two and two is four.", "domain": "math",
            "source": "example", **kwargs}


def test_complete_thought_and_final_preserved():
    row = convert_metadata(metadata(), "shard.parquet", 5)
    assert row["messages"][1]["content"] == (
        "<think>\nTwo plus two equals four.\n</think>\n\nThe sum of two and two is four.")
    assert row["provenance"]["row"] == 5
    assert row["chat_template_kwargs"]["enable_thinking"] is True
    assert row["provenance"]["answer_verification"] == "pending"


def test_publisher_function_instructions_are_preserved():
    original = metadata()
    row = convert_metadata(original, "shard", 0)
    prompt = "Return the function body without invoking it. " + original["problem"] + "\nclass Solution:"
    key = fingerprint(original["deepseek_reasoning"] + "\n" + original["deepseek_solution"])
    attach_publisher_prompt(row, original, {key: [(prompt, "data-shard", 5)]})
    assert row["messages"][0]["content"] == prompt
    assert row["provenance"]["conversation_row"] == 5
    with pytest.raises(ValueError, match="missing_or_ambiguous"):
        attach_publisher_prompt(row, original, {})


@pytest.mark.parametrize("patch", [{"deepseek_solution": ""}, {"deepseek_reasoning": "None"},
                                   {"problem": "Question<|im_end|>"}])
def test_incomplete_or_embedded_delimiter_rejected(patch):
    with pytest.raises(ValueError):
        convert_metadata(metadata(**patch), "shard", 0)


def test_split_is_stable_for_normalized_question():
    assert fingerprint("Hello\nWORLD") == fingerprint("hello world")
    assert split_for(fingerprint("Hello\nWORLD")) == split_for(fingerprint("hello world"))


def test_benchmark_and_near_duplicate_detection():
    text = " ".join(f"word{i}" for i in range(100))
    index = SimilarityIndex()
    index.add(text, "benchmark:12")
    assert index.match(text.upper()) == ("benchmark:12", "normalized_exact")
    assert index.match(text + " extra context") == ("benchmark:12", "lexical_near")
    assert index.match("An unrelated question about geography") is None


def test_actual_qwen38_mixed_training_loss_masks():
    from pathlib import Path
    from hif8_training.data import MODEL
    if not Path(MODEL).is_dir():
        pytest.skip("Set HIF8_TRAIN_MODEL to a local Qwen checkpoint")
    template = make_template()
    row = convert_metadata(metadata(), "shard", 0)
    thinking = template.encode(copy.deepcopy(row))
    target = template.tokenizer.decode([x for x in thinking["labels"] if x != -100])
    assert row["messages"][0]["content"] not in target
    assert "Two plus two equals four." in target
    assert target.count("<think>") == 1
    assert "The sum of two and two is four." in target
    row["messages"][1]["content"] = "The sum of two and two is four."
    row["chat_template_kwargs"]["enable_thinking"] = False
    direct = template.encode(row)
    rendered = template.tokenizer.decode(direct["input_ids"])
    target = template.tokenizer.decode([x for x in direct["labels"] if x != -100])
    assert "<think>\n\n</think>" in rendered
    assert "<think>" not in target
    assert "The sum of two and two is four." in target


def test_raw_resume_verifies_bytes_and_file_set(tmp_path):
    raw = tmp_path / "raw"
    (raw / "metadata").mkdir(parents=True)
    path = raw / "metadata/example.parquet"
    path.write_bytes(b"original")
    manifest = {"repo": "open-thoughts/OpenThoughts-114k", "revision": REVISION,
                "files": [{"name": "metadata/example.parquet", "size": 8, "sha256": sha(path)}]}
    (raw / "download-manifest.json").write_text(json.dumps(manifest))
    assert len(verified_raw_files(raw)) == 1
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Raw source bytes changed"):
        verified_raw_files(raw)
    path.write_bytes(b"original")
    (raw / "metadata/unlisted.parquet").write_bytes(b"extra")
    with pytest.raises(ValueError, match="file set"):
        verified_raw_files(raw)


@pytest.mark.parametrize("changed", [None, "benchmarks", "source_files", "legacy", "rejections"])
def test_filter_reuse_requires_same_benchmarks_source_and_policy(tmp_path, changed):
    rejects = tmp_path / "rejections.jsonl"
    rejects.write_text(json.dumps({"shard": "example.parquet", "row": 2, "reason": "duplicate"}) + "\n")
    sources, benchmarks = [{"sha256": "source"}], [{"sha256": "benchmark"}]
    checkpoint = {"schema_version": 2, "complete": True, "raw_manifest_sha256": "raw",
                  "source_files": sources, "benchmarks": benchmarks,
                  "filter_policy_sha256": filter_policy_sha256(),
                  "rejections": str(rejects), "rejections_sha256": sha(rejects)}
    if changed in ("benchmarks", "source_files", "filter_policy_sha256"):
        checkpoint[changed] = "changed"
    elif changed == "legacy":
        checkpoint.pop("schema_version")
    elif changed == "rejections":
        rejects.write_text("{}\n")
    path = tmp_path / "filter-checkpoint.json"
    path.write_text(json.dumps(checkpoint))
    if changed is None:
        assert reusable_filter(path, "raw", sources, benchmarks)[("example.parquet", 2)]["reason"] == "duplicate"
    else:
        with pytest.raises(ValueError):
            reusable_filter(path, "raw", sources, benchmarks)
