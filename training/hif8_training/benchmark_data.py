"""Prepare the approved eight-family SFT corpus and independent evaluation data."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import math
import multiprocessing as mp
import random
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .benchmark_sources import DEFAULT_RAW, ROOT, sha, write

MODEL = os.environ.get("HIF8_TRAIN_MODEL", "models/qwen3.8-27b/bf16")
EXPECTED = {"mmlu": 99842, "gsm8k": 7473, "arc": 3370, "hellaswag": 39905,
            "piqa": 16113, "winogrande": 40398, "boolq": 9427, "math": 7500}
_template = None


def normalize(text):
    # Do not conflate mathematical case, superscripts, or changed numbers.
    return " ".join(unicodedata.normalize("NFC", text).split())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def identity(question, choices=()):
    return digest([normalize(question), sorted(normalize(x) for x in choices)])


def comparison_text(row):
    return normalize(row["question"]) + "\n" + "\n".join(sorted(normalize(x) for x in row["choices"]))


class QuestionIndex:
    """Exact and approximate lexical overlap search; no semantic guarantee."""
    def __init__(self):
        self.exact = {}
        self.stems = {}
        self.bands = defaultdict(list)
        self.rows = []

    @staticmethod
    def signature(text):
        tokens = re.findall(r"[\u3400-\u9fff]|[\w]+|[^\w\s]", normalize(text))
        grams = {hashlib.blake2b("\x1f".join(tokens[i:i + 5]).encode(), digest_size=8).digest()
                 for i in range(max(1, len(tokens) - 4))}
        bands = {}
        for gram in grams:
            band = gram[0] % 16
            bands[band] = min(bands.get(band, gram), gram)
        return grams, list(bands.items()), tuple(re.findall(r"\d+(?:\.\d+)?", text))

    def add(self, row, key):
        self.exact[identity(row["question"], row["choices"])] = key
        stem = normalize(row["question"])
        if len(stem) >= 80:
            self.stems[stem] = key
        grams, bands, numbers = self.signature(comparison_text(row))
        index = len(self.rows)
        self.rows.append((grams, numbers, key))
        for band in bands:
            self.bands[band].append(index)

    def match(self, row):
        key = self.exact.get(identity(row["question"], row["choices"]))
        if key is not None:
            return key, "exact_question_and_unordered_choices"
        stem = normalize(row["question"])
        if len(stem) >= 80 and stem in self.stems:
            return self.stems[stem], "same_long_question"
        grams, bands, numbers = self.signature(comparison_text(row))
        candidates = set()
        for band in bands:
            candidates.update(self.bands.get(band, ()))
        for index in sorted(candidates):
            other, other_numbers, key = self.rows[index]
            if numbers != other_numbers or min(len(grams), len(other)) / max(len(grams), len(other)) < .92:
                continue
            if len(grams & other) / len(grams | other) >= .92:
                return key, "lexical_near_0.92_same_numbers"
        return None


def convert(dataset, source, provenance, allow_unlabelled=False):
    choices, answer, solution = [], None, None
    if dataset == "mmlu":
        question, choices, answer = source["question"], source["choices"], source["answer"]
    elif dataset == "arc":
        question, choices = source["question"], source["choices"]["text"]
        labels = source["choices"]["label"]
        if source.get("answerKey") in labels:
            answer = labels.index(source["answerKey"])
    elif dataset == "hellaswag":
        question, choices = source["ctx"], source["endings"]
        answer = source.get("label")
    elif dataset == "piqa":
        question, choices, answer = source["goal"], [source["sol1"], source["sol2"]], source.get("label")
    elif dataset == "winogrande":
        question, choices = source["sentence"], [source["option1"], source["option2"]]
        if source.get("answer") in ("1", "2", 1, 2):
            answer = int(source["answer"]) - 1
    elif dataset == "boolq":
        question = source["passage"] + "\n\nQuestion: " + source["question"]
        choices = ["Yes", "No"]
        if isinstance(source.get("answer"), bool):
            answer = 0 if source["answer"] else 1
    elif dataset == "sciq":
        question = source["question"]
        original = [source["distractor1"], source["distractor2"], source["distractor3"], source["correct_answer"]]
        order = list(range(4))
        # Deterministic per question, never leave the gold answer always at D.
        random.Random(int(digest([42, question, original]), 16)).shuffle(order)
        choices, answer = [original[i] for i in order], order.index(3)
        # support often contains the answer; this protocol is closed-book.
    elif dataset == "socialiqa":
        question = source["context"] + "\n\nQuestion: " + source["question"]
        choices = [source["answerA"], source["answerB"], source["answerC"]]
        if str(source.get("label")) in {"1", "2", "3"}:
            answer = int(source["label"]) - 1
    elif dataset == "gsm8k":
        question, solution = source["question"], source["answer"]
        if not re.search(r"####\s*-?\d[\d,]*(?:\.\d+)?\s*$", solution):
            raise ValueError("invalid_gsm8k_final_answer")
        answer = solution.rsplit("####", 1)[-1].strip()
    elif dataset in {"math", "math500"}:
        question, solution = source["problem"], source["solution"]
        from .quality_audit import last_boxed
        answer = source.get("answer") or last_boxed(solution)
        if not answer:
            raise ValueError("missing_math_final_answer")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("empty_question")
    if choices:
        if not 2 <= len(choices) <= 26 or any(not isinstance(x, str) or not x.strip() for x in choices):
            raise ValueError("invalid_choices")
        if not allow_unlabelled and len(set(normalize(x) for x in choices)) != len(choices):
            raise ValueError("duplicate_choices")
        try:
            answer = int(answer)
        except (TypeError, ValueError):
            answer = -1
        if not 0 <= answer < len(choices):
            if not allow_unlabelled:
                raise ValueError("missing_choice_answer")
            answer = None
    fields = [question, *choices, solution or ""]
    if any(marker in text for marker in ("<|im_start|>", "<|im_end|>", "<think>", "</think>") for text in fields):
        raise ValueError("embedded_chat_marker")
    result = {"id": f"{dataset}/{provenance['config']}/{provenance['split']}/{provenance['row']}",
            "dataset": dataset, "question": question, "choices": choices, "answer": answer,
            "solution": solution, "provenance": provenance}
    if dataset == "socialiqa":
        result["context"] = source["context"]
    return result


def load_sources(raw, *, expected_training=None, expected_evaluation=None):
    import pyarrow.parquet as pq
    manifest = json.loads((raw / "manifest.json").read_text())
    if not manifest.get("complete"):
        raise ValueError("Incomplete download")
    training, reserved, evaluation, rejected = [], [], [], []
    raw_counts = Counter()
    expected_training = EXPECTED if expected_training is None else expected_training
    for entry in manifest["files"]:
        path = raw / entry["name"]
        if path.suffix == ".parquet":
            groups = [(entry["split"], pq.read_table(path).to_pylist())]
        elif path.suffix == ".zip":
            groups = []
            with zipfile.ZipFile(path) as archive:
                for prefix, split in [("train", "train"), ("dev", "validation")]:
                    base = ("socialiqa-train-dev/" if entry["dataset"] == "socialiqa" else "physicaliqa-train-dev/") + prefix
                    rows = [json.loads(x) for x in archive.read(base + ".jsonl").decode().splitlines() if x.strip()]
                    labels = archive.read(base + "-labels.lst").decode().splitlines()
                    if len(rows) != len(labels):
                        raise ValueError("PIQA label count mismatch")
                    groups.append((split, [{**r, "label": int(label)} for r, label in zip(rows, labels, strict=True)]))
        elif path.suffix == ".jsonl":
            with path.open() as stream:
                groups = [(entry["split"], [json.loads(line) for line in stream])]
        else:
            continue
        for split, rows in groups:
            is_train = split in {"train", "auxiliary_train"}
            if is_train and entry["dataset"] not in expected_training:
                continue
            if is_train:
                raw_counts[entry["dataset"]] += len(rows)
            for index, row in enumerate(rows):
                provenance = {k: entry[k] for k in ("repo", "revision")}
                provenance.update(file=entry["name"], file_sha256=entry["sha256"], config=entry.get("config", "default"),
                                  split=split, row=index, raw_record_sha256=digest(row), answer_source="publisher_original")
                try:
                    converted = convert(entry["dataset"], row, provenance, allow_unlabelled=not is_train)
                except ValueError as error:
                    if not is_train:
                        # Even malformed held-out rows must remain in the overlap exclusion index.
                        converted = convert_for_exclusion(entry["dataset"], row, provenance)
                        reserved.append(converted)
                    rejected.append({"provenance": provenance, "reason": str(error), "training": is_train})
                    continue
                if is_train:
                    training.append(converted)
                else:
                    reserved.append(converted)
                    desired = "test" if entry["dataset"] in {"mmlu", "gsm8k", "arc", "math500", "sciq"} else "validation"
                    if entry["dataset"] != "math" and split == desired and converted["answer"] is not None:
                        evaluation.append(converted)
    if dict(raw_counts) != expected_training:
        raise ValueError(f"Unexpected training source counts: {raw_counts}")
    if expected_evaluation is None:
        expected_evaluation = {"mmlu": 14042, "gsm8k": 1319, "arc": 3548, "hellaswag": 10042,
                               "piqa": 1838, "winogrande": 1267, "boolq": 3270, "math500": 500}
    counts = Counter(r["dataset"] for r in evaluation)
    if dict(counts) != expected_evaluation:
        raise ValueError(f"Incomplete evaluation coverage: {counts}; expected {expected_evaluation}")
    return training, reserved, evaluation, rejected, manifest


def convert_for_exclusion(dataset, source, provenance):
    # Preserve potentially problematic held-out questions, never admit them to train.
    fields = [source.get(k) for k in ("passage", "question", "problem", "ctx", "goal", "sentence")]
    question = "\n\n".join(x for x in fields if isinstance(x, str) and x)
    if not question:
        raise ValueError(f"Cannot exclude held-out question: {provenance}")
    return {"id": digest(provenance), "dataset": dataset, "question": question, "choices": []}


def external_reserved():
    import csv
    sources, rows = [], []
    frozen = ROOT / "evaluation/datasets/knowledge-reasoning-50k/questions.jsonl"
    sources.append({"path": str(frozen), "sha256": sha(frozen)})
    with frozen.open() as stream:
        for line in stream:
            row = json.loads(line)
            rows.append({"id": "regression50k/" + row["id"], "question": row["question"], "choices": row["options"]})
    cmmlu = Path("eval_data/qwen35_eight/cmmlu/raw")
    for path in sorted(cmmlu.rglob("*.csv")):
        sources.append({"path": str(path), "sha256": sha(path)})
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                rows.append({"id": f"cmmlu/{path.parent.name}/{path.stem}/{i}", "question": row["Question"],
                             "choices": [row[x] for x in "ABCD"]})
    return rows, sources


def make_prompt(row):
    if row["choices"]:
        choices = "\n".join(f"{chr(65 + i)}. {x}" for i, x in enumerate(row["choices"]))
        instruction = "Choose the best answer. Reply with only the option letter."
        if row["dataset"] == "hellaswag":
            instruction = "Choose the most plausible continuation. Reply with only the option letter."
        elif row["dataset"] == "winogrande":
            instruction = "Choose the option that correctly fills the blank. Reply with only the option letter."
        return row["question"] + "\n\n" + choices + "\n\n" + instruction
    if row["dataset"] == "gsm8k":
        return row["question"] + "\nSolve the problem. End your final answer with #### followed by the numeric answer."
    return row["question"] + "\nSolve the problem and put your final answer in \\boxed{}."


def training_row(row):
    target = chr(65 + row["answer"]) if row["choices"] else row["solution"]
    group = (digest(["socialiqa_context", normalize(row["context"])]) if row["dataset"] == "socialiqa"
             else identity(row["question"], row["choices"]))
    return {"messages": [{"role": "user", "content": make_prompt(row)}, {"role": "assistant", "content": target}],
            "chat_template_kwargs": {"enable_thinking": False}, "dataset": row["dataset"],
            "group_id": group, "provenance": row["provenance"],
            "id": row["id"], "quality": "original_publisher_label_and_structural_validation"}


def initialize_template():
    global _template
    from .data import make_template
    _template = make_template(MODEL)


def measure(row):
    encoded = _template.encode(copy.deepcopy({k: row[k] for k in ("messages", "chat_template_kwargs")}))
    ids, labels = encoded["input_ids"], encoded["labels"]
    target = _template.tokenizer.decode([x for x in labels if x != -100])
    if target != row["messages"][-1]["content"] + "<|im_end|>\n":
        raise ValueError(f"Training template changed supervised target: {row['id']}")
    if len(ids) != len(labels) or not any(x != -100 for x in labels):
        raise ValueError("Invalid loss mask")
    row.update(length=len(ids), supervised_tokens=sum(x != -100 for x in labels), token_ids_sha256=digest(ids))
    return row


def split_development(rows, fraction=.02):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    ordered = sorted(groups, key=lambda key: digest([42, key]))
    target = max(1, math.ceil(len(rows) * fraction))
    train, validation = [], []
    for key in ordered:
        (validation if len(validation) < target else train).extend(groups[key])
    return train, validation


def build(raw, output, workers, max_length, *, expected_training=None, expected_evaluation=None, metadata=None):
    output.mkdir(parents=True, exist_ok=False)
    expected_training = EXPECTED if expected_training is None else expected_training
    train, reserved, evaluation, rejections, raw_manifest = load_sources(
        raw, expected_training=expected_training, expected_evaluation=expected_evaluation)
    extra, extra_sources = external_reserved()
    reserved.extend(extra)
    exclusion = QuestionIndex()
    for row in reserved:
        exclusion.add(row, row["id"])
    reserved_contexts = {normalize(r["context"]): r["id"] for r in reserved if r.get("context")}
    print(f"Exclusion index ready: {len(reserved)} held-out records", flush=True)
    eligible, seen, conflicts = [], QuestionIndex(), set()
    # Prefer explicit source-specific train records over their auxiliary MMLU copies.
    train.sort(key=lambda row: (row["dataset"] == "mmlu", row["dataset"], row["id"]))
    for i, row in enumerate(train):
        if row.get("context") and normalize(row["context"]) in reserved_contexts:
            rejections.append({"provenance": row["provenance"], "reason": "heldout_social_context",
                               "match": reserved_contexts[normalize(row["context"])], "training": True})
            continue
        hit = exclusion.match(row)
        if hit:
            rejections.append({"provenance": row["provenance"], "reason": "evaluation_overlap", "match": hit, "training": True})
            continue
        hit = seen.match(row)
        if hit:
            previous = eligible[hit[0]]
            gold = lambda r: normalize(r["choices"][r["answer"]]) if r["choices"] else normalize(str(r["answer"]))
            if identity(row["question"], row["choices"]) == identity(previous["question"], previous["choices"]) and gold(row) != gold(previous):
                conflicts.add(hit[0])
                reason = "conflicting_publisher_answers"
            else:
                reason = "duplicate_training_question"
            rejections.append({"provenance": row["provenance"], "reason": reason, "match": previous["id"], "training": True})
            continue
        seen.add(row, len(eligible))
        eligible.append(row)
        if i % 10000 == 0:
            print(f"Filtered {i}/{len(train)}, retained {len(eligible)}", flush=True)
    retained = []
    for i, row in enumerate(eligible):
        if i in conflicts:
            rejections.append({"provenance": row["provenance"], "reason": "conflicting_publisher_answers", "training": True})
        else:
            retained.append(training_row(row))
    del exclusion, seen, train, reserved, extra, eligible
    with (output / "rejections.jsonl").open("w") as stream:
        for row in rejections:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "evaluation.jsonl").open("w") as stream:
        for row in sorted(evaluation, key=lambda r: (r["dataset"], r["id"])):
            row["prompt"] = make_prompt(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Tokenizing {len(retained)} clean candidates with {workers} workers", flush=True)
    measured = []
    with mp.get_context("spawn").Pool(workers, initializer=initialize_template) as pool:
        for i, row in enumerate(pool.imap(measure, retained, chunksize=128), 1):
            measured.append(row)
            if i % 10000 == 0:
                print(f"Tokenized {i}/{len(retained)}", flush=True)
    groups = defaultdict(list)
    for row in measured:
        groups[row["dataset"]].append(row)
    train_rows, val_rows, overflow = [], [], []
    breakdown = {}
    for dataset, rows in sorted(groups.items()):
        long = [r for r in rows if r["length"] > max_length]
        usable = [r for r in rows if r["length"] <= max_length]
        selected_train, selected_val = split_development(usable)
        val_count = len(selected_val)
        val_rows.extend(selected_val); train_rows.extend(selected_train); overflow.extend(long)
        lengths = sorted(r["length"] for r in rows)
        breakdown[dataset] = {"raw": expected_training[dataset], "clean": len(rows), "train": len(usable) - val_count,
                              "validation": val_count, "over_length": len(long),
                              "length_percentiles": {str(p): lengths[min(len(lengths) - 1, int(p * len(lengths)))] for p in (.5, .95, .99, 1.0)},
                              "train_input_tokens": sum(r["length"] for r in selected_train),
                              "train_supervised_tokens": sum(r["supervised_tokens"] for r in selected_train)}
    random.Random(42).shuffle(train_rows)
    random.Random(43).shuffle(val_rows)
    files = []
    for name, rows in [("train.jsonl", train_rows), ("val.jsonl", val_rows), ("overflow.jsonl", overflow)]:
        path = output / name
        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        files.append({"name": name, "rows": len(rows), "sha256": sha(path)})
    for name in ("evaluation.jsonl", "rejections.jsonl"):
        files.append({"name": name, "sha256": sha(output / name)})
    train_groups = {r["group_id"] for r in train_rows}
    if train_groups & {r["group_id"] for r in val_rows}:
        raise ValueError("Train/development overlap")
    # Eight dataset groups must survive preparation, otherwise do not launch.
    if set(breakdown) != set(expected_training) or any(x["train"] <= 0 for x in breakdown.values()):
        raise ValueError("Missing approved training family")
    manifest = {"schema_version": 1, "complete": True, "formal_training_ready": True,
                "quality_scope": "Original publisher gold labels/solutions; all label mappings, final-answer presence, chat template targets and loss masks validated. No claim of universal answer correctness or semantic decontamination.",
                "raw_manifest_sha256": sha(raw / "manifest.json"), "raw_sources": raw_manifest["files"],
                "external_exclusion_files": extra_sources, "source_sha256": sha(__file__), "model": MODEL,
                "max_length": max_length, "files": files, "datasets": breakdown,
                "train_rows": len(train_rows), "validation_rows": len(val_rows), "over_length_rows": len(overflow),
                "train_input_tokens": sum(r["length"] for r in train_rows),
                "train_supervised_tokens": sum(r["supervised_tokens"] for r in train_rows),
                "evaluation_counts": dict(Counter(r["dataset"] for r in evaluation)),
                "rejections": dict(Counter(r["reason"] for r in rejections if r["training"])),
                "deduplication": "NFC whitespace exact + unordered choices; long-stem match; minhash candidate search with 5-token shingle Jaccard >= 0.92 and unchanged numeric sequence. Lexical only.",
                "thinking": "Original worked solutions remain assistant responses; no synthetic reasoning; per-sample enable_thinking=false."}
    if metadata:
        manifest["experiment"] = metadata
    write(output / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("complete", "train_rows", "validation_rows", "train_input_tokens", "train_supervised_tokens", "datasets", "rejections")}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()
    build(args.raw.resolve(), args.output.resolve(), args.workers, args.max_length)


if __name__ == "__main__":
    main()
