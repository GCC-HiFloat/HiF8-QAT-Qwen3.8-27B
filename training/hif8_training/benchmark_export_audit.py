"""Audit the sole trained adapter, its intermediate merge, and final HiF8 export."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .benchmark_sources import sha, write


def inspect(args):
    base, adapter, merged, hif8, shard = args
    from . import parameter_audit as audit
    audit.BASE = Path(base)
    audit.ADAPTERS = {"qat_merged": Path(adapter)}
    audit.MODELS = {"base": Path(base), "qat_merged": Path(merged), "qat_hif8": Path(hif8)}
    result = audit.inspect_shard(shard)
    result["surviving_quantized_updates"] = audit.inspect_quantized_updates(shard)
    return result


def run(base, adapter, merged, hif8, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    shards = sorted(set(json.loads((base / "model.safetensors.index.json").read_text())["weight_map"].values()))
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(inspect, (str(base), str(adapter), str(merged), str(hif8), shard)) for shard in shards]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            write(output / (result["shard"] + ".json"), result)
            print(f"Verified export shard {len(results)}/{len(shards)}", flush=True)
    rows = [r for result in results for r in result["rows"]]
    merged_rows = [r["qat_merged"] for r in rows if r["qat_merged"].get("merge_bit_exact")]
    quantized = [r for result in results for r in result["surviving_quantized_updates"]["rows"]]
    counts = {"merged_modules_bit_exact": len(merged_rows), "quantized_tensors_bit_exact": sum("hif8" in r for r in rows),
              "nonzero_lora_b_tensors": sum(r["lora_b_nonzero"] > 0 for r in merged_rows),
              "changed_base_weight_elements": sum(r["update"]["changed"] for r in merged_rows),
              "changed_hif8_codes": sum(r["changed_codes"] for r in quantized),
              "hif8_tensors_with_changed_codes": sum(r["changed_codes"] > 0 for r in quantized)}
    if counts["merged_modules_bit_exact"] != 400 or counts["quantized_tensors_bit_exact"] != 401:
        raise ValueError("Incomplete parameter/export audit")
    if counts["nonzero_lora_b_tensors"] != 400 or counts["changed_base_weight_elements"] == 0 or counts["changed_hif8_codes"] == 0:
        raise ValueError("No complete effective training update")
    from . import parameter_audit
    write(output / "summary.json", {"complete": True, **counts, "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
                                    "source_sha256": {"wrapper": sha(__file__), "parameter_audit": sha(parameter_audit.__file__)},
                                    "scope": "Full saved-parameter merge and fixed-scale encoding equality; not HF/vLLM end-to-end equivalence."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "merged", "hif8", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.base.resolve(), args.adapter.resolve(), args.merged.resolve(), args.hif8.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
