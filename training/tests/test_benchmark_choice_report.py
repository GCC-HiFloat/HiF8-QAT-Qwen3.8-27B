import json

import pytest

from hif8_training.benchmark_choice_report import verify_scored_totals


def test_report_rejects_delta_substituted_for_candidate_accuracy(tmp_path):
    for arm, values in (("original_bf16", [1, 1, 0, 0]), ("posttrained_hif8", [1, 1, 1, 0])):
        rows = [{"id": str(i), "task": "mmlu", "correct": value} for i, value in enumerate(values)]
        rows.append({"id": "math", "task": "gsm8k", "correct": 1})
        (tmp_path / f"{arm}-scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = {"per_task": [{"task": "mmlu", "count": 4, "reference_pct": 50, "candidate_pct": 75}],
              "regression": [{"task": "gsm8k", "count": 1, "reference_pct": 100, "candidate_pct": 100}],
              "primary_question_weighted": {"count": 4, "reference_pct": 50, "candidate_pct": 75, "delta_pp": 25}}
    verify_scored_totals(result, tmp_path)
    result["primary_question_weighted"]["candidate_pct"] = 25
    with pytest.raises(ValueError, match="Pooled accuracy"):
        verify_scored_totals(result, tmp_path)
