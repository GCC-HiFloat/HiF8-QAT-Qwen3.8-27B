"""Independent raw-response check, cross-validated by the final harness replay."""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from hif8_training.accuracy import BASE, MODELS, TASKS, digest, read, read_lines, verify_inputs, write
from hif8_training.accuracy_report import PRIMARY
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    verify_inputs(root)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    result = {}
    for task, count in TASKS.items():
        keys = read_lines(root / "captures" / f"{task}.jsonl.gz")
        docs = read(root / "captures" / f"{task}-documents.json")
        encoded_docs = []
        for sample in docs:
            encoded = []
            for context, continuation in sample["arguments"]:
                spaces = len(context) - len(context.rstrip())
                if spaces:
                    continuation, context = context[-spaces:] + continuation, context[:-spaces]
                ids = tokenizer.encode(context + continuation, add_special_tokens=False)
                ctx = len(tokenizer.encode(context, add_special_tokens=False))
                encoded.append((tuple(ids), ctx))
            encoded_docs.append(encoded)
        result[task] = {}
        for arm in MODELS:
            responses = {}
            for part in range(2):
                for row in read_lines(root / arm / f"part-{part}" / f"{task}.jsonl"):
                    if row["gid"] in responses or row["key_sha256"] != digest(keys[row["gid"]]):
                        raise ValueError("Response identity changed")
                    responses[row["gid"]] = row
            if set(responses) != set(range(len(keys))):
                raise ValueError(f"{arm} {task} has not completed")
            lookup = defaultdict(deque)
            for gid, key in enumerate(keys):
                for ids, ctx, value in zip(key["ids"], key["context_lengths"], responses[gid]["values"], strict=True):
                    lookup[(tuple(ids), ctx)].append(value[0])
            predictions, correct = [], []
            for sample, encoded in zip(docs, encoded_docs, strict=True):
                doc = sample["doc"]
                values = np.asarray([lookup[key].popleft() for key in encoded])
                lengths = np.ones(len(values))
                if task == "winogrande_complete":
                    gold = int(doc["answer"]) - 1
                elif task == "arc_challenge_ten":
                    gold = doc["choices"]["label"].index(doc["answerKey"])
                    lengths = [len(v) for v in doc["choices"]["text"]]
                elif task == "sciq_ten":
                    gold = 3
                else:
                    gold = int(doc["label"])
                    lengths = [len(doc["sol1"]), len(doc["sol2"])]
                prediction = int(np.argmax(values / lengths))
                predictions.append(prediction)
                correct.append(int(prediction == gold))
            if len(correct) != count or any(lookup.values()):
                raise ValueError("Scorer did not consume every captured response")
            result[task][arm] = {"doc_ids": [s["doc_id"] for s in docs], "predictions": predictions,
                                 "correct": correct, "accuracy": sum(correct) / count, "metric": PRIMARY[task]}
            print(task, arm, f"{sum(correct)}/{count} = {sum(correct) / count:.6f}", flush=True)
    write(root / "independent-mc-check.json", result)


if __name__ == "__main__":
    main()
