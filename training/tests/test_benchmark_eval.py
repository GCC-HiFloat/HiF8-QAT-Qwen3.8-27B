from hif8_training.benchmark_eval import final_text, score_one


def response(text, thinking=False):
    return {"text": text, "thinking": thinking}


def test_no_answer_taken_from_unfinished_thinking():
    assert final_text("I think #### 42", True) is None
    gold = {"dataset": "gsm8k", "choices": [], "answer": "42"}
    assert score_one(gold, response("#### 42", True))[0] is False
    assert score_one(gold, response("#### 99</think>\n#### 42", True))[0] is True
    assert score_one(gold, response("#### 42</think>\n#### 99", True))[0] is False


def test_choice_format_and_range_are_enforced():
    gold = {"dataset": "piqa", "choices": ["first", "second"], "answer": 1}
    assert score_one(gold, response("B"))[0] is True
    assert score_one(gold, response("A"))[0] is False
    assert score_one(gold, response("C"))[1] == "invalid_option_format"
    assert score_one(gold, response("A or B"))[0] is False


def test_numeric_final_not_last_incidental_number():
    gold = {"dataset": "gsm8k", "choices": [], "answer": "1200"}
    assert score_one(gold, response("We computed 3 things. #### 1,200"))[0] is True
    assert score_one(gold, response("We computed 1200"))[0] is False
    assert score_one(gold, response("#### 1200/2"))[0] is False


def test_symbolically_equivalent_math_and_wrong_answer():
    gold = {"dataset": "math500", "choices": [], "answer": r"\frac{1}{2}"}
    assert score_one(gold, response(r"The result is \boxed{0.5}"))[0] is True
    assert score_one(gold, response(r"The result is \boxed{2}"))[0] is False
    assert score_one(gold, response("0.5"))[1] == "missing_boxed_final"
