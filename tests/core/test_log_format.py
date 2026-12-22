import pytest

from vllm_ascend_hif8.log_format import without_log_timestamps


@pytest.mark.parametrize(("original", "expected"), [
    ("INFO 10-09 15:21:28 [engine.py:12] Ready\n", "INFO [engine.py:12] Ready\n"),
    ("(Worker pid=123) WARNING 10-09 15:21:28 Retry", "(Worker pid=123) WARNING Retry"),
    ("[2026-10-09 15:21:28,123] [INFO] Ready", "[INFO] Ready"),
    ("2026-10-09 15:21:28 - ERROR failure", "ERROR failure"),
    ("W1009 15:21:28.123456 123 worker.py:12] failure", "W 123 worker.py:12] failure"),
    ("[ERROR] 2026-10-09-15:09:01 (PID:123) failure", "[ERROR] (PID:123) failure"),
    ("[rank0]:W1009 15:21:28.123456 123 worker.py:12] failure", "[rank0]:W 123 worker.py:12] failure"),
    ("0/3 [00:00<?, ?it/s](Worker pid=123) INFO 10-09 15:21:28 Ready", "0/3 [00:00<?, ?it/s](Worker pid=123) INFO Ready"),
    ("INFO 10-09 15:21:28 tokens/s=123.45; seconds=0.42", "INFO tokens/s=123.45; seconds=0.42"),
    ("Question: What happened on 2026-10-09 at 15:21:28?", "Question: What happened on 2026-10-09 at 15:21:28?"),
    ('{"started_unix": 123.0, "ended_unix": 125.0}', '{"started_unix": 123.0, "ended_unix": 125.0}'),
])
def test_only_log_prefix_clock_is_removed(original, expected):
    assert without_log_timestamps(original) == expected
    assert without_log_timestamps(expected) == expected
