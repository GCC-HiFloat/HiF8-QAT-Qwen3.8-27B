import json
import pickle
import subprocess
import sys

import pytest

from hif8_training import benchmark_eval
from hif8_training.benchmark_data import digest
from hif8_training.benchmark_eval_runtime import validate_responses


def test_memory_callback_survives_a_fresh_process_and_second_pickle():
    # vLLM unpickles in EngineCore and pickles again for TP workers.
    program = "import pickle, sys; f = pickle.loads(sys.stdin.buffer.read()); sys.stdout.buffer.write(pickle.dumps(f))"
    result = subprocess.run([sys.executable, "-c", program], input=pickle.dumps(benchmark_eval.memory),
                            capture_output=True, check=True)
    assert pickle.loads(result.stdout) is benchmark_eval.memory


def test_changed_supporting_source_is_rejected_before_workers_start(tmp_path, monkeypatch):
    from hif8_training import benchmark_eval_runtime as runtime
    from hif8_training.benchmark_sources import sha
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    path = tmp_path / "scorer.py"
    path.write_text("original")
    protocol = {"additional_sources_sha256": {"scorer.py": sha(path)}}
    runtime.verify_sources(protocol)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        runtime.verify_sources(protocol)


def fixture_batch():
    return {"gid": 0, "task": "piqa", "rows": [{"id": "piqa:1", "thinking": False, "ids": [1, 2], "seed": 42}]}


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "input", "ids", "thinking"])
def test_finalization_rejects_incomplete_or_changed_evidence(tmp_path, corruption):
    batch = fixture_batch()
    row = {"gid": 0, "task": "piqa", "input_sha256": digest(batch),
           "rows": [{"id": "piqa:1", "thinking": False, "text": "A"}]}
    rows = [row]
    if corruption == "missing":
        rows = []
    elif corruption == "duplicate":
        rows *= 2
    elif corruption == "input":
        row["input_sha256"] = "changed"
    elif corruption == "ids":
        row["rows"][0]["id"] = "piqa:2"
    else:
        row["rows"][0]["thinking"] = True
    path = tmp_path / "responses.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        validate_responses(path, {0: batch})
