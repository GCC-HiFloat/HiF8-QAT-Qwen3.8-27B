from hif8_training.benchmark_data import convert, split_development, training_row

PROVENANCE = {"config": "default", "split": "train", "row": 0}


def test_sciq_shuffles_gold_and_never_includes_support():
    positions = set()
    for i in range(32):
        source = {"question": f"Which material is numbered {i}?", "distractor1": "wood", "distractor2": "paper",
                  "distractor3": "glass", "correct_answer": "gold", "support": "ANSWER LEAK gold"}
        row = convert("sciq", source, PROVENANCE)
        assert row == convert("sciq", source, PROVENANCE)
        assert row["choices"][row["answer"]] == "gold"
        assert "ANSWER LEAK" not in training_row(row)["messages"][0]["content"]
        positions.add(row["answer"])
    assert positions == {0, 1, 2, 3}


def test_social_labels_and_context_group_are_preserved():
    source = {"context": "Alex lent a book to Sam.", "question": "Why?", "answerA": "To help", "answerB": "To sleep",
              "answerC": "To eat", "label": "1"}
    first = convert("socialiqa", source, PROVENANCE)
    second = convert("socialiqa", {**source, "question": "How did Sam feel?", "label": "3"}, PROVENANCE)
    assert first["answer"] == 0 and second["answer"] == 2
    assert training_row(first)["group_id"] == training_row(second)["group_id"]
    assert "Alex lent a book to Sam." in training_row(first)["messages"][0]["content"]


def test_development_split_keeps_context_groups_together():
    rows = [{"group_id": str(i // 3), "id": i} for i in range(99)]
    train, development = split_development(rows)
    assert not {r["group_id"] for r in train} & {r["group_id"] for r in development}
    assert len(train) + len(development) == len(rows)
    assert {r["id"] for r in train + development} == set(range(99))
