import json
import sys
from types import SimpleNamespace

from hif8_training import benchmark_eval
from hif8_training.benchmark_choice_data import PRIMARY, REGRESSION
from hif8_training.benchmark_choice_eval import score
from hif8_training.benchmark_data import digest
from hif8_training.benchmark_sources import sha, write


def test_preparation_keeps_math_seeds_independent_of_new_choice_tasks(tmp_path, monkeypatch):
    from hif8_training import benchmark_choice_eval as evaluation

    tasks = (*PRIMARY, *REGRESSION)
    monkeypatch.setattr(evaluation, "EVALUATION", {task: 1 for task in tasks})
    model, data, output = (tmp_path / name for name in ("model", "data", "evaluation"))
    model.mkdir()
    data.mkdir()
    monkeypatch.setattr(evaluation, "MODEL", str(model))
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
        encode=lambda prompt, **kwargs: [ord(c) for c in prompt])
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)))
    rows = [{"id": task, "dataset": task, "answer": "A", "choices": ["yes", "no"],
             "question": task, "prompt": task} for task in reversed(tasks)]
    (data / "evaluation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(data / "manifest.json", {"evaluation_counts": evaluation.EVALUATION,
          "files": [{"name": "evaluation.jsonl", "sha256": sha(data / "evaluation.jsonl")}]})
    evaluation.prepare(data, output, tmp_path / "hif8")
    batches = benchmark_eval.read_rows(output / "inputs.jsonl")
    assert [batch["task"] for batch in batches] == list(tasks)
    seeds = {batch["task"]: batch["rows"][0]["seed"] for batch in batches}
    assert seeds == dict(zip((*benchmark_eval.ORDER, "sciq", "socialiqa"), range(42, 52), strict=True))
    assert sum(row["thinking"] for batch in batches for row in batch["rows"]) == 2


def test_math_regressions_do_not_enter_primary_accuracy(tmp_path):
    output, report = tmp_path / "evaluation", tmp_path / "report"
    output.mkdir()
    tasks = (*PRIMARY, *REGRESSION)
    gold = [{"id": task, "dataset": task, "answer": 0 if task in PRIMARY else "2",
             "choices": ["right", "wrong"] if task in PRIMARY else [], "question": task} for task in tasks]
    (output / "inputs.jsonl").write_text("")
    (output / "gold.jsonl").write_text("".join(json.dumps(row) + "\n" for row in gold))
    protocol = {"source_sha256": sha(benchmark_eval.__file__), "inputs_sha256": sha(output / "inputs.jsonl"),
                "gold_sha256": sha(output / "gold.jsonl"), "count": len(gold), "datasets": {t: 1 for t in tasks}}
    write(output / "protocol.json", protocol)
    for arm in benchmark_eval.ARMS:
        parts = [[] for _ in range(4)]
        for index, task in enumerate(tasks):
            if task in PRIMARY:
                text = "A" if arm == "original_bf16" or index < 4 else "B"
            else:
                answer = "3" if arm == "original_bf16" else "2"
                text = "work</think>\n" + ("#### " + answer if task == "gsm8k" else "\\boxed{" + answer + "}")
            parts[index % 4].append({"gid": index, "task": task, "rows": [{"id": task, "text": text,
                "thinking": task in REGRESSION, "token_ids": [10, 11], "finish_reason": "stop"}]})
        for part, rows in enumerate(parts):
            directory = output / arm / f"part-{part}"
            directory.mkdir(parents=True)
            (directory / "responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            write(directory / "complete.json", {"complete": True, "protocol_sha256": digest(protocol),
                                                "responses_sha256": sha(directory / "responses.jsonl")})
    score(output, report)
    summary = json.loads((report / "accuracy.json").read_text())
    assert summary["macro_reference_pct"] == 100
    assert summary["macro_candidate_pct"] == 50
    assert summary["primary_question_weighted"]["count"] == 8
    assert summary["primary_question_weighted"]["candidate_pct"] == 50
    assert [r["candidate_pct"] for r in summary["regression"]] == [100, 100]
    assert [r["reference_pct"] for r in summary["regression"]] == [0, 0]
