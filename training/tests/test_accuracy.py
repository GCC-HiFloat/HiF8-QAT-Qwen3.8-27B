import pytest
from hif8_training.benchmark_data import digest
from hif8_training.accuracy_report import number, paired_accuracy, probe_difference


def test_paired_deltas_keep_wins_and_losses_separate():
    result = paired_accuracy([1, 1, 0, 0], [1, 0, 1, 1])
    assert result["delta_pp"] == 25
    assert result["gained"] == 2 and result["lost"] == 1
    assert result["paired_bootstrap_95ci_pp"][0] < 0
    assert result["paired_bootstrap_95ci_pp"][1] > 0
    same = paired_accuracy([1, 0, 1, 0], [1, 0, 1, 0])
    assert same["paired_bootstrap_95ci_pp"] == [0, 0]


def test_paired_accuracy_rejects_incomplete_or_invalid_observations():
    with pytest.raises(ValueError):
        paired_accuracy([1], [1, 0])
    with pytest.raises(ValueError):
        paired_accuracy([], [])
    with pytest.raises(ValueError):
        paired_accuracy([1, float("nan")], [1, 0])


@pytest.mark.parametrize("size", [16384, 32768, 36961, 40000])
def test_large_paired_accuracy_preserves_absolute_scores(size):
    # Python 3.14/NumPy 2.2.6 can reuse a large subtraction operand even
    # while it remains live, turning the candidate score into the delta.
    same = paired_accuracy([1] * size, [1] * size)
    assert same["reference_pct"] == same["candidate_pct"] == 100
    assert same["delta_pp"] == 0
    left = [int(i % 4 < 2) for i in range(size)]
    right = [int(i % 4 != 1) for i in range(size)]
    result = paired_accuracy(left, right)
    assert result["reference_pct"] == pytest.approx(sum(left) * 100 / size)
    assert result["candidate_pct"] == pytest.approx(sum(right) * 100 / size)
    assert result["delta_pp"] == pytest.approx((sum(right) - sum(left)) * 100 / size)


def test_answer_extraction_is_explicit_about_format():
    assert number("We started with 3. Final answer: #### 1,234.50") == number("#### 1234.5")
    assert number("The result is 42.") is None
    assert number("The result is 42.", strict=False) == number("#### 42")
    assert number("#### -0") == number("#### 0")
    assert number("No numerical answer") is None


def test_probe_scoring_checks_identity_and_answer_boundaries():
    inputs = [{"source": source, "ids": [[1, 2, 3]], "context_lengths": [2]} for source in
              ("arc_challenge_ten", "demo_validation")]
    left = [{"gid": gid, "key_sha256": digest(key), "rows": [{"token_logprobs": [-10., -1.], "top1": [2, 3]}]}
            for gid, key in enumerate(inputs)]
    right = [{"gid": gid, "key_sha256": digest(key), "rows": [{"token_logprobs": [-20., -2.], "top1": [2, 4]}]}
             for gid, key in enumerate(inputs)]
    result = probe_difference(inputs, left, right)
    assert result["external_answers"]["left_nll"] == 1
    assert result["external_answers"]["right_nll"] == 2
    assert result["all_tokens"]["top1_agreement_pct"] == 50
    right[0]["key_sha256"] = "different-example"
    with pytest.raises(ValueError, match="identity"):
        probe_difference(inputs, left, right)
