import pytest

from hif8_training.benchmark_data import (
    QuestionIndex,
    convert,
    identity,
    initialize_template,
    measure,
    training_row,
)

PROVENANCE = {"config": "test", "split": "train", "row": 0}


def test_arc_maps_numeric_labels_to_correct_option():
    row = convert("arc", {"question": "Which?", "choices": {"text": ["red", "blue"], "label": ["1", "2"]},
                          "answerKey": "2"}, PROVENANCE)
    assert row["answer"] == 1
    assert training_row(row)["messages"][-1]["content"] == "B"


def test_missing_labels_cannot_become_training_targets():
    source = {"sentence": "The _ moved.", "option1": "box", "option2": "ball", "answer": ""}
    with pytest.raises(ValueError, match="missing_choice_answer"):
        convert("winogrande", source, PROVENANCE)
    assert convert("winogrande", source, PROVENANCE, allow_unlabelled=True)["answer"] is None


def test_math_notation_and_unordered_options_identity():
    assert identity("Solve x²", ["A", "B"]) != identity("Solve x2", ["A", "B"])
    assert identity("Solve X", ["A", "B"]) != identity("Solve x", ["A", "B"])
    assert identity("Question\n here", ["B", "A"]) == identity("Question here", ["A", "B"])


def test_heldout_overlap_with_reordered_choices_and_near_copy():
    text = " ".join(f"word{i}" for i in range(100))
    index = QuestionIndex()
    index.add({"question": text, "choices": ["Alpha", "Beta"]}, "held-out")
    assert index.match({"question": text, "choices": ["Beta", "Alpha"]})[0] == "held-out"
    assert index.match({"question": text + " additional word", "choices": ["Alpha", "Beta"]})[0] == "held-out"
    assert index.match({"question": text.replace("word50", "word8888"), "choices": ["Alpha", "Beta"]}) is None


def test_original_solution_and_actual_template_supervision():
    from pathlib import Path
    from hif8_training.data import MODEL
    if not Path(MODEL).is_dir():
        pytest.skip("Set HIF8_TRAIN_MODEL to a local Qwen checkpoint")
    source = {"question": "What is 2 plus 2?", "answer": "Add 2 and 2 to obtain 4.\n#### 4"}
    row = training_row(convert("gsm8k", source, PROVENANCE))
    assert row["messages"][-1]["content"] == source["answer"]
    initialize_template()
    measured = measure(row)
    assert measured["length"] > measured["supervised_tokens"] > 0
    mc = training_row(convert("piqa", {"goal": "Move water", "sol1": "Use a bucket", "sol2": "Use a sieve", "label": 0}, PROVENANCE))
    assert measure(mc)["supervised_tokens"] > 0


def test_evaluation_prompt_ids_are_plain_json_serializable_in_current_transformers():
    from pathlib import Path
    from hif8_training.data import MODEL
    if not Path(MODEL).is_dir():
        pytest.skip("Set HIF8_TRAIN_MODEL to a local Qwen checkpoint")
    import json
    from transformers import AutoTokenizer
    from hif8_training.benchmark_eval import prompt_ids
    from hif8_training.benchmark_data import MODEL
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    for thinking in (False, True):
        ids = prompt_ids(tokenizer, "What is 2 + 2?", thinking)
        assert ids and json.loads(json.dumps(ids)) == ids
        assert "What is 2 + 2?" in tokenizer.decode(ids)
