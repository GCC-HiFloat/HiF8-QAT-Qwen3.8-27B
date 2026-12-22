"""Pinned OpenThoughts preparation, lexical decontamination and complete length buckets.

The output is a candidate corpus. Structural checks and lexical similarity do
not establish answer correctness or rule out semantic benchmark contamination.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import os
import multiprocessing as mp
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

MODEL = os.environ.get("HIF8_TRAIN_MODEL", "models/qwen3.8-27b/bf16")
REVISION = "bd093c3994fd54d2390985b66988ddf282a55eb6"
BOUNDS = (2048, 4096, 8192, 16384)
_template = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprint(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def words(text):
    # Keep numerals and mathematical operators; changing a number is not deduplication.
    return re.findall(r"[\u3400-\u9fff]|[\w]+|[^\w\s]", normalize(text))


def shingles(text, size=5):
    tokens = words(text)
    return {hashlib.blake2b("\x1f".join(tokens[i:i + size]).encode(), digest_size=8).digest()
            for i in range(max(1, len(tokens) - size + 1))}


def anchors(grams):
    buckets = {}
    for gram in grams:
        band = gram[0] % 16
        buckets[band] = min(buckets.get(band, gram), gram)
    return [(band, value) for band, value in buckets.items()]


class SimilarityIndex:
    """Partitioned min-hash candidates, checked with exact shingle Jaccard.

    This is an approximate lexical search, never a semantic guarantee.
    """

    def __init__(self):
        self.bands = defaultdict(list)
        self.grams = []
        self.ids = []
        self.exact = {}

    def add(self, text, key):
        grams = shingles(text)
        index = len(self.ids)
        self.ids.append(key)
        self.grams.append(grams)
        self.exact[fingerprint(text)] = key
        for anchor in anchors(grams):
            self.bands[anchor].append(index)

    def match(self, text, threshold=.9):
        exact = self.exact.get(fingerprint(text))
        if exact is not None:
            return exact, "normalized_exact"
        grams = shingles(text)
        candidates = set()
        for anchor in anchors(grams):
            candidates.update(self.bands.get(anchor, ()))
        for index in sorted(candidates):
            other = self.grams[index]
            overlap = len(grams & other)
            if overlap / len(grams | other) >= threshold:
                return self.ids[index], "lexical_near"
        return None


def split_for(group):
    # Same question receives the same split, independent of shard or row ordering.
    slot = int(hashlib.sha256(("20261012:" + group).encode()).hexdigest()[:16], 16) % 60
    return "val" if slot == 0 else "test" if slot == 1 else "train"


def convert_metadata(row, shard, offset):
    fields = [row.get(k) for k in ("problem", "deepseek_reasoning", "deepseek_solution")]
    if any(not isinstance(value, str) or not value.strip() or value.strip() == "None" for value in fields):
        raise ValueError("missing_question_reasoning_or_final")
    prompt, reasoning, final = [x.strip() for x in fields]
    if any(tag in value for value in fields for tag in
           ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|begin_of_thought|>")):
        raise ValueError("embedded_chat_or_thinking_delimiter")
    if len(final) < 20:
        raise ValueError("final_too_short_for_initial_reasoning_pilot")
    # Metadata is a publisher-provided configuration with separate thought/final.
    # Preserve code's original execution instructions in the problem itself.
    return {
        "messages": [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": f"<think>\n{reasoning}\n</think>\n\n{final}"}],
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
        "provenance": {"repo": "open-thoughts/OpenThoughts-114k", "revision": REVISION,
                       "config": "metadata", "shard": shard, "row": offset, "license": "Apache-2.0",
                       "domain": row.get("domain"), "upstream_source": row.get("source"),
                       "question_sha256": fingerprint(prompt), "final_sha256": fingerprint(final),
                       "has_ground_truth": row.get("ground_truth_solution") not in (None, "None", ""),
                       "has_test_cases": row.get("test_cases") not in (None, "None", ""),
                       "answer_verification": "pending", "language": "en"},
    }


def publisher_prompts(raw):
    """Join separate metadata by the full thought+final, preserving task instructions."""
    import pyarrow.parquet as pq
    pattern = re.compile(r"\s*<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*"
                         r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>\s*", re.DOTALL)
    result = defaultdict(list)
    files = sorted((raw / "data").glob("*.parquet"))
    if len(files) != 6:
        raise ValueError("Six complete publisher conversation shards are required")
    for path in files:
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                conversation = row["conversations"]
                if len(conversation) != 2 or conversation[0]["from"] != "user":
                    raise ValueError("Unexpected publisher conversation schema")
                match = pattern.fullmatch(conversation[1]["value"])
                if match is None:
                    raise ValueError("Publisher thought/final markers are incomplete")
                key = fingerprint(match[1] + "\n" + match[2])
                result[key].append((conversation[0]["value"].strip(), path.name, offset))
                offset += 1
        print(f"Indexed publisher prompts: {path.name}", flush=True)
    return result


def attach_publisher_prompt(row, original, prompts):
    key = fingerprint(original["deepseek_reasoning"] + "\n" + original["deepseek_solution"])
    problem = normalize(original["problem"])
    hits = [hit for hit in prompts.get(key, []) if problem in normalize(hit[0])]
    distinct = {hit[0] for hit in hits}
    if len(distinct) != 1:
        raise ValueError("missing_or_ambiguous_publisher_prompt")
    prompt, shard, offset = hits[0]
    row["messages"][0]["content"] = prompt
    row["provenance"].update(conversation_shard=shard, conversation_row=offset,
                             rendered_user_sha256=fingerprint(prompt))


def make_template(model=MODEL):
    from swift.model import get_model_processor
    from swift.template import get_template
    _, processor = get_model_processor(model, model_type="qwen3_5", load_model=False,
                                       download_model=False, use_hf=True)
    template = get_template(processor, template_type="qwen3_8", max_length=262144,
                            loss_scale="default+ignore_empty_think", enable_thinking=None,
                            preserve_thinking=True, add_non_thinking_prefix=True)
    template.set_mode("train")
    return template


def initialize_tokenizer(model):
    global _template
    _template = make_template(model)


def measure(row):
    encoded = _template.encode(copy.deepcopy({k: row[k] for k in ("messages", "chat_template_kwargs")}))
    ids, labels = encoded["input_ids"], encoded["labels"]
    supervised = [x for x in labels if x != -100]
    if not supervised or len(ids) != len(labels):
        raise ValueError("Invalid training labels")
    final = row["messages"][-1]["content"].partition("</think>\n\n")[2]
    target = _template.tokenizer.decode(supervised)
    if not target.endswith(final + "<|im_end|>\n"):
        return {"rejection": "template_final_text_or_mask_changed", "provenance": row["provenance"],
                "decoded_target_tail": target[-100:], "expected_final_tail": final[-100:]}
    row["length"] = len(ids)
    row["supervised_tokens"] = len(supervised)
    row["token_ids_sha256"] = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    return row


def benchmark_index(roots):
    import pyarrow.parquet as pq
    index = SimilarityIndex()
    sources = []
    fields = ("question", "sentence", "goal", "ctx", "Question", "text")
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.suffix not in {".parquet", ".csv"}:
                continue
            # Retain every local benchmark split, even its train/dev questions.
            if path.suffix == ".parquet":
                schema = pq.read_schema(path)
                field = next((x for x in fields if x in schema.names), None)
                if field is None:
                    raise ValueError(f"No recognized benchmark question column: {path}")
                data = pq.read_table(path, columns=[field]).to_pylist()
            else:
                with path.open() as stream:
                    data = list(csv.DictReader(stream))
                field = next((x for x in fields if data and x in data[0]), None)
                if field is None:
                    raise ValueError(f"No recognized benchmark CSV column: {path}")
            for offset, row in enumerate(data):
                index.add(str(row[field]), f"{path}:{offset}")
            sources.append({"path": str(path), "sha256": sha(path), "rows": len(data), "field": field})
    if not sources:
        raise ValueError("No benchmark exclusion data found")
    return index, sources


def verified_raw_files(raw):
    """Check source file names, sizes and revision before resuming."""
    manifest = json.loads((raw / "download-manifest.json").read_text())
    if manifest["revision"] != REVISION or manifest["repo"] != "open-thoughts/OpenThoughts-114k":
        raise ValueError("Unexpected raw data identity")
    files = []
    for entry in manifest["files"]:
        path = (raw / entry["name"]).resolve()
        if not path.is_relative_to(raw.resolve()):
            raise ValueError("Raw file is outside the download directory")
        if path.stat().st_size != entry['size']:
            raise ValueError(f"Raw source bytes changed: {path}")
        files.append({"path": str(path), "bytes": entry["size"]})
    actual = {str(p.resolve()) for folder in ("metadata", "data") for p in (raw / folder).glob("*.parquet")}
    if actual != {entry["path"] for entry in files} or len(files) != len(actual):
        raise ValueError("Raw parquet file set differs from download manifest")
    return files


def filter_policy_sha256():
    functions = (normalize, fingerprint, words, shingles, anchors, SimilarityIndex,
                 split_for, convert_metadata, publisher_prompts, attach_publisher_prompt, benchmark_index)
    source = REVISION + "\n" + "\n".join(inspect.getsource(func) for func in functions)
    return hashlib.sha256(source.encode()).hexdigest()


def reusable_filter(path, raw_manifest_sha256, source_files, benchmarks):
    checkpoint = json.loads(path.read_text())
    if (checkpoint.get('schema_version') != 2 or not checkpoint['complete'] or checkpoint['source_files'] != source_files or (checkpoint['benchmarks'] != benchmarks)):
        raise ValueError("Cannot reuse filter: source bytes, benchmarks or filtering policy differ/unverified")
    rejection_path = Path(checkpoint["rejections"])
    result = {}
    with rejection_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not {'shard', 'row', 'reason'} <= row.keys():
                raise ValueError('Malformed filter rejection')
            key = (row["shard"], row["row"])
            if key in result:
                raise ValueError("Duplicate filter rejection")
            result[key] = row
    return result


def prepare(args):
    import pyarrow.parquet as pq
    raw = args.raw.resolve()
    source_code_sha256 = sha(__file__)
    policy_sha256 = filter_policy_sha256()
    source = json.loads((raw / "source.json").read_text())
    if source["revision"] != REVISION:
        raise ValueError("Unexpected upstream revision")
    files = sorted((raw / "metadata").glob("*.parquet"))
    if len(files) != 12 and not args.allow_partial:
        raise ValueError("All twelve metadata shards are required")
    source_files = verified_raw_files(raw)
    raw_manifest_sha256 = sha(raw / "download-manifest.json")
    args.output.mkdir(parents=True, exist_ok=False)
    exclude, benchmarks = benchmark_index(args.benchmark_roots)
    print(f"Benchmark questions indexed: {len(exclude.ids)}", flush=True)
    counts = Counter()
    prompts = publisher_prompts(raw)
    accepted, groups = [], SimilarityIndex()
    previous_rejections = None
    if args.reuse_filter:
        previous_rejections = reusable_filter(args.reuse_filter, raw_manifest_sha256, source_files, benchmarks)
    with (args.output / "rejections.jsonl").open("w") as rejected:
        for path in files:
            offset = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for original in batch.to_pylist():
                    position = offset
                    offset += 1
                    if args.per_shard_limit and position >= args.per_shard_limit:
                        break
                    counts["read"] += 1
                    if previous_rejections is not None and (path.name, position) in previous_rejections:
                        rejected_row = previous_rejections[(path.name, position)]
                        counts[rejected_row["reason"]] += 1
                        rejected.write(json.dumps(rejected_row, ensure_ascii=False) + "\n")
                        continue
                    reason, match = None, None
                    try:
                        row = convert_metadata(original, path.name, position)
                        attach_publisher_prompt(row, original, prompts)
                    except ValueError as error:
                        reason = str(error)
                    if reason is None:
                        # Decontaminate the underlying problem without publisher instructions.
                        prompt = original["problem"].strip()
                        match = exclude.match(prompt) if previous_rejections is None else None
                        if match:
                            reason = "external_benchmark_" + match[1]
                    if reason is None:
                        match = groups.match(prompt) if previous_rejections is None else None
                        if match:
                            reason = "duplicate_" + match[1]
                        else:
                            group = row["provenance"]["question_sha256"]
                            if previous_rejections is None:
                                groups.add(prompt, group)
                            row["group_id"] = group
                            row["split"] = split_for(group)
                            accepted.append(row)
                    if reason:
                        counts[reason] += 1
                        rejected.write(json.dumps({"shard": path.name, "row": position, "reason": reason,
                                                   "match": match}, ensure_ascii=False) + "\n")
                if args.per_shard_limit and offset >= args.per_shard_limit:
                    break
            print(f"Filtered {path.name}: {dict(counts)}, retained {len(accepted)}", flush=True)
    (args.output / "filter-checkpoint.json").write_text(json.dumps({
        "schema_version": 2, "source_files": source_files, "benchmarks": benchmarks,
        "filter_policy_sha256": policy_sha256,
        "complete": len(files) == 12 and not args.per_shard_limit, "counts": dict(counts),
        "raw_manifest_sha256": raw_manifest_sha256,
        "rejections": str((args.output / "rejections.jsonl").resolve()),
        "rejections_sha256": sha(args.output / "rejections.jsonl"),
        "source_code_sha256": source_code_sha256, "reused_filter": str(args.reuse_filter) if args.reuse_filter else None,
    }, indent=2) + "\n")
    # Sorting by digest avoids source/shard ordering in the emitted candidate data.
    accepted.sort(key=lambda r: r["group_id"])
    histogram, domains, supervised_totals, token_totals = Counter(), Counter(), Counter(), Counter()
    lengths = defaultdict(list)
    with ExitStack() as stack:
        streams = {(split, bound): stack.enter_context((args.output / f"{split}-{bound}.jsonl").open("w"))
                   for split in ("train", "val", "test") for bound in BOUNDS}
        long_file = stack.enter_context((args.output / "over-16384.jsonl").open("w"))
        token_rejections = stack.enter_context((args.output / "tokenization-rejections.jsonl").open("w"))
        pool = stack.enter_context(mp.get_context("spawn").Pool(args.workers, initialize_tokenizer, (args.model,)))
        for i, row in enumerate(pool.imap(measure, accepted, chunksize=16), 1):
            if "rejection" in row:
                counts[row["rejection"]] += 1
                token_rejections.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            bound = next((b for b in BOUNDS if row["length"] <= b), None)
            split = row["split"]
            key = f"{split}-{bound or 'over16384'}"
            histogram[key] += 1
            domains[str(row["provenance"]["domain"])] += 1
            supervised_totals[key] += row["supervised_tokens"]
            token_totals[key] += row["length"]
            lengths[key].append(row["length"])
            stream = streams[(split, bound)] if bound else long_file
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 1000 == 0:
                print(f"Tokenized {i}/{len(accepted)}", flush=True)
    files_out = []
    for path in sorted(args.output.glob("*.jsonl")):
        files_out.append({"name": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
    report = {"schema_version": 1, "complete": len(files) == 12 and not args.per_shard_limit,
              "formal_training_ready": False,
              "status": "structurally_validated_candidates_for_pilot; answer_quality_review_pending",
              "source_revision": REVISION, "source_files": source_files, "benchmarks": benchmarks,
              "filters": dict(counts), "length_buckets": dict(histogram), "domains": dict(domains),
              "input_tokens": dict(token_totals), "supervised_tokens": dict(supervised_totals),
              "length_ranges": {k: [min(v), max(v)] for k, v in lengths.items()},
              "near_duplicate_method": "16-partition minhash candidates + exact 5-token shingle Jaccard >= 0.9",
              "limitations": ["lexical screening cannot exclude semantic paraphrases",
                              "answer correctness and code unit tests not verified",
                              "English OpenThoughts only; bilingual Infinity component pending access"],
              "model": args.model, "template": "qwen3_8", "loss_scale": "default+ignore_empty_think",
              "conversion": "publisher conversation user instructions + metadata thought/final -> one Qwen think block",
              "source_code_sha256": source_code_sha256, "filter_policy_sha256": policy_sha256, "files": files_out,
              "partial_raw": len(files) != 12, "per_shard_limit": args.per_shard_limit}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("filters", "length_buckets", "domains", "status")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("training/data/large/v1/raw/openthoughts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--per-shard-limit", type=int, default=0)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--reuse-filter", type=Path)
    parser.add_argument("--benchmark-roots", nargs="+", default=["eval_data/qwen35_ten",
                                                                "eval_data/qwen35_eight"])
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
