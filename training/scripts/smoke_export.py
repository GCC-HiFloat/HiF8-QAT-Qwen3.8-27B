"""Reload merged/HiF8 exports in the frozen vLLM environment (TP2, batch 4)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def worker(args):
    sys.path.insert(0, str(ROOT / "training"))
    import torch_npu  # noqa: F401
    from hif8_training.inference_audit import audit
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    args.output.mkdir(parents=True, exist_ok=False)
    report = {"model": str(args.model.resolve()), "precision": args.precision, "tp": 2, "batch_size": 4,
              "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"], "kv_cache": "bf16", "complete": False}
    path = args.output / "report.json"
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        questions = ["What is 2 + 2? Answer with the number only.",
                     "将 apple 翻译为中文，只回答译文。", "用一句中文解释什么是梯度下降。",
                     "Write a Python function add(a, b) that returns their sum."]
        rendered = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False) for q in questions]
        prompts = [{"prompt_token_ids": tokenizer.encode(p, add_special_tokens=False)} for p in rendered]
        started = time.monotonic()
        llm = LLM(model=str(args.model), dtype="bfloat16", tensor_parallel_size=2,
                  distributed_executor_backend="mp", enforce_eager=True, async_scheduling=False,
                  enable_prefix_caching=False, max_model_len=1024, max_num_seqs=4,
                  max_num_batched_tokens=512, kv_cache_memory_bytes=512 * 1024 ** 2,
                  gpu_memory_utilization=0.7, generation_config="vllm", seed=42)
        report["load_seconds"] = time.monotonic() - started
        before = llm.apply_model(audit)
        if args.precision == "hif8" and any(row["hif8_modules"] == 0 or row["activation_scales"] == 0 for row in before):
            raise RuntimeError("Export did not select static HiF8 modules")
        started = time.monotonic()
        outputs = llm.generate(prompts, SamplingParams(temperature=0, seed=42, max_tokens=96, logprobs=1),
                               use_tqdm=False)
        import math
        answers = []
        for question, result in zip(questions, outputs):
            output = result.outputs[0]
            if not output.text.strip() or not output.token_ids:
                raise RuntimeError("Reloaded checkpoint produced an empty answer")
            if not all(math.isfinite(row[token].logprob) for token, row in zip(output.token_ids, output.logprobs)):
                raise RuntimeError("Reloaded checkpoint produced non-finite token log probabilities")
            answers.append({"question": question, "text": output.text, "finish_reason": output.finish_reason,
                            "token_count": len(output.token_ids)})
        after = llm.apply_model(audit)
        if before != after:
            raise RuntimeError("Static scales changed during inference")
        report.update(complete=True, worker_audit=after, answers=answers,
                      generate_seconds=time.monotonic() - started)
    except Exception as error:
        report["error"] = repr(error)
        raise
    finally:
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--precision", choices=["bf16", "hif8"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-devices", action="store_true")
    parser.add_argument("--merged", type=Path)
    parser.add_argument("--quantized", type=Path)
    parser.add_argument("--only-precision", choices=["bf16", "hif8"], help="Retry one precision on its original 8 devices")
    args = parser.parse_args()
    if not args.all_devices:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    children = []
    for replica in range(8):
        precision = "bf16" if replica < 4 else "hif8"
        if args.only_precision and args.only_precision != precision:
            continue
        model = args.merged if precision == "bf16" else args.quantized
        output = args.output / f"{precision}-replica-{replica % 4}"
        devices = f"{2 * replica},{2 * replica + 1}"
        low = 51000 + replica * 200
        command = ["bash", "-c", ('source scripts/env_formal.sh qwen "$1"\n'
                   'export ASCEND_RT_VISIBLE_DEVICES="$2" HCCL_NPU_SOCKET_PORT_RANGE="$3" '
                   'HCCL_HOST_SOCKET_PORT_RANGE="$4" HIF8_KV_CACHE=0 HIF8_DISABLE_KV_CACHE=1\n'
                   'shift 4\nexec python training/scripts/smoke_export.py "$@"'),
                   "hif8-export-smoke", precision, devices, f"{low}-{low + 99}", f"{low + 100}-{low + 199}",
                   "--model", str(model.resolve()), "--precision", precision, "--output", str(output.resolve())]
        (args.output / f"command-{replica}.json").write_text(json.dumps(command, indent=2) + "\n")
        with (args.output / f"replica-{replica}.log").open("w") as log:
            children.append(subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
    codes = [child.wait() for child in children]
    (args.output / "result.json").write_text(json.dumps({
        "exit_codes": codes, "all_16_devices": len(children) == 8, "only_precision": args.only_precision,
    }, indent=2) + "\n")
    if any(codes):
        raise RuntimeError(f"Export reload failed: {codes}")


if __name__ == "__main__":
    main()
