"""Plot actual QAT telemetry and the completed two-arm accuracy comparison."""
import argparse
import json
from pathlib import Path


def plot(root, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    def rows(path):
        with path.open() as stream:
            return [json.loads(line) for line in stream]
    metrics = rows(root / "training/metrics.jsonl")
    ranks = [rows(root / "training" / f"rank-{rank:02d}.jsonl") for rank in range(16)]
    steps = sorted({r["step"] for r in ranks[0]})
    grouped = {step: [r for rank in ranks for r in rank if r["step"] == step] for step in steps}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, label in (("loss", "Train"), ("eval_loss", "Development")):
        selected = [r for r in metrics if key in r]
        axes[0].plot([r["step"] for r in selected], [r[key] for r in selected], label=label)
    axes[0].set(title="HiF8 QAT loss", xlabel="Optimizer step", ylabel="Loss")
    axes[0].legend()
    for key, label in (("peak_allocated_mib", "Allocated"), ("peak_reserved_mib", "Reserved")):
        axes[1].plot(steps, [max(r[key] for r in grouped[s]) / 1024 for s in steps], label=label)
    axes[1].set(title="Peak across all 16 NPUs", xlabel="Optimizer step", ylabel="GiB")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    for suffix in ("png", "svg"):
        fig.savefig(report / ("training." + suffix), dpi=160,
                    metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)
    summary = json.loads((report / "accuracy.json").read_text())
    table = summary["per_task"]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.bar(x - .2, [r["reference_pct"] for r in table], width=.4, label="Original BF16", color="#527fa3")
    ax.bar(x + .2, [r["candidate_pct"] for r in table], width=.4, label="Post-trained HiF8", color="#d68b45")
    ax.set(xticks=x, xticklabels=[r["task"] for r in table], ylabel="Accuracy (%)", ylim=(0, 100),
           title="Qwen3.8-27B: paired post-training evaluation")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    for suffix in ("png", "svg"):
        fig.savefig(report / ("accuracy." + suffix), dpi=160,
                    metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)
    with (report / "README.md").open("a") as stream:
        stream.write("\n![训练 loss 与逐卡峰值显存](training.png)\n\n![原始 BF16 与 HiF8 后训练准确率](accuracy.png)\n")
    if summary.get("regression"):
        rows = summary["regression"]
        positions = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for offset, key, label, color in ((-.2, "reference_pct", "Original BF16", "#527fa3"),
                                         (.2, "candidate_pct", "Post-trained HiF8", "#d68b45")):
            bars = ax.bar(positions + offset, [r[key] for r in rows], width=.4, label=label, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set(xticks=positions, xticklabels=[r["task"] for r in rows], ylabel="Accuracy (%)", ylim=(0, 105),
               title="Math regressions (outside the primary average)")
        ax.legend(loc="lower left")
        ax.grid(axis="y", alpha=.2)
        for suffix in ("png", "svg"):
            fig.savefig(report / ("regression." + suffix), dpi=160,
                        metadata={"Date": None} if suffix == "svg" else {})
        plt.close(fig)
        with (report / "README.md").open("a") as stream:
            stream.write("\n![独立数学回归，未计入主八项平均](regression.png)\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    plot(args.root, args.report)


if __name__ == "__main__":
    main()
