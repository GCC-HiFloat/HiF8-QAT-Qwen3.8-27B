"""Small local control panel for the verified ms-swift HiF8 entry point."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from uuid import uuid4
from pathlib import Path

from .launch import ROOT, resolve_recipe
from .launch import parser as launch_parser

RUNS = ROOT / "training/runs"
_OWNED = {}


def list_runs():
    return sorted((str(p.parent) for p in RUNS.rglob("recipe.json")
                   if "source" not in p.relative_to(RUNS).parts), reverse=True)


def launch_arguments(precision, profile, steps, model, train_data, val_data, resume, config, directory):
    if steps is None or steps < 0 or int(steps) != steps:
        raise ValueError("总步数应为非负整数；0 表示按配方的 epoch 或步数训练")
    if not config.strip():
        raise ValueError("请选择训练配方 JSON；正式训练需包含通过审查的数据 manifest")
    argv = ["--precision", precision, "--profile", profile, "--config", config.strip(), "--run-dir", str(directory)]
    if steps:
        argv.extend(["--max-steps", str(int(steps))])
    for option, value in (("--model", model), ("--train-data", train_data), ("--val-data", val_data), ("--resume", resume)):
        if value.strip():
            argv.extend([option, value.strip()])
    return argv


def profile_defaults(profile):
    if profile == "sft":
        return 0, str(ROOT / "training/configs/qwen38_27b_sft.json"), "hif8_qat", "", ""
    if profile in {"pilot", "qat"}:
        return 0, "", "bf16" if profile == "pilot" else "hif8_qat", "", ""
    return (4 if profile == "smoke" else 100, str(ROOT / "training/configs/qwen38_27b.json"), "hif8_qat",
            str(ROOT / "training/data/demo_train.jsonl"), str(ROOT / "training/data/demo_val.jsonl"))


def start(precision, profile, steps, model, train_data, val_data, resume, config):
    run_id = uuid4().hex
    directory = RUNS / f"{run_id}-{precision}-ui"
    argv = launch_arguments(precision, profile, steps, model, train_data, val_data, resume, config, directory)
    resolve_recipe(launch_parser().parse_args(argv))
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / f"ui-launch-{run_id}.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", "hif8_training.launch", *argv], cwd=ROOT,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    _OWNED[str(directory)] = process
    import gradio as gr
    return f"已提交 {precision} 训练，使用配置中的全部 16 个设备。", gr.Dropdown(
        choices=[str(directory), *list_runs()], value=str(directory))


def stop(directory):
    process = _OWNED.get(directory)
    if process is None or process.poll() is not None:
        return "该任务不是当前页面启动的活动任务。CLI 任务请在对应终端停止。"
    process.send_signal(signal.SIGTERM)
    return "已请求停止任务。可从最近一次完整 checkpoint 恢复。"


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def inspect_run(directory):
    import pandas as pd
    empty = pd.DataFrame({"step": [], "loss": []})
    if not directory:
        return "请选择任务。", [], empty, ""
    run = Path(directory).resolve()
    if not run.is_relative_to(RUNS.resolve()) or run == RUNS.resolve():
        raise ValueError("Only this demo's run directories can be displayed")
    recipe = read_json(run / "recipe.json", {})
    result = read_json(run / "result.json", {})
    latest = read_json(run / "latest_metrics.json", {})
    device_snapshot = read_json(run / "devices.json", {})
    status = "已结束" if result.get("exit_code") == 0 else "失败" if result else "运行中" if latest else "正在初始化"
    qat = latest.get("qat")
    quantization = "BF16 基线"
    if qat:
        quantization = (f"Scale：{'已冻结' if qat['qat/scales_frozen'] else '观察中'} · "
                        f"量化权重：{qat['qat/weight_count']} · 激活组：{qat['qat/activation_group_count']} · "
                        f"激活 NMSE：{qat['qat/activation_nmse']:.6f}")
    summary = (f"状态：{status} · 精度：{recipe.get('precision', '—')} · step：{latest.get('step', '—')}\n\n"
               f"总吞吐：{latest.get('global_tokens_per_second', 0):.1f} tokens/s · "
               f"训练步耗时：{latest.get('step_seconds', 0):.2f} s\n\n"
               f"{quantization}")
    rank_rows = latest.get("ranks", [])
    devices = [int(i) for i in recipe.get("devices", "").split(",") if i]
    snapshots = {row["device"]: row for row in device_snapshot.get("devices", [])}
    rows = []
    for rank, device in enumerate(devices):
        snapshot = snapshots.get(device, {})
        memory = rank_rows[rank][2] if rank < len(rank_rows) else None
        rows.append([rank, device, snapshot.get("utilization_percent"), snapshot.get("hbm_used_mib"), memory])
    records = []
    if (run / "metrics.jsonl").exists():
        for line in (run / "metrics.jsonl").read_text().splitlines():
            try:
                record = json.loads(line)
                if "loss" in record:
                    records.append({"step": record["step"], "loss": record["loss"]})
            except json.JSONDecodeError:
                continue
    log = ""
    if (run / "train.log").exists():
        with (run / "train.log").open("rb") as file:
            file.seek(0, os.SEEK_END)
            file.seek(max(0, file.tell() - 12000))
            log = file.read().decode(errors="replace")
    return summary, rows, pd.DataFrame(records) if records else empty, log


def build_demo(tensorboard_port=6006):
    import gradio as gr
    with gr.Blocks(title="Qwen HiF8 后训练", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Qwen HiF8 后训练\n16 卡 Ascend · ms-swift / FSDP2 · LoRA")
        gr.Markdown("HiF8 QAT 用量化误差参与训练，矩阵计算保持 BF16/FP32。内置样例仅用于验证流程。")
        with gr.Row():
            precision = gr.Radio(["bf16", "hif8_qat"], value="hif8_qat", label="训练精度")
            profile = gr.Radio(["smoke", "demo", "pilot", "sft", "qat"], value="smoke", label="训练用途")
            steps = gr.Number(value=4, minimum=0, precision=0, label="总训练步数（0 使用配方；恢复时含已完成步数）")
        config = gr.Textbox(value=str(ROOT / "training/configs/qwen38_27b.json"), label="训练配方 JSON")
        gr.Markdown("正式 SFT/QAT 需通过数据审查；数据路径留空时使用配方中的完整列表。")
        model = gr.Textbox(value="models/qwen3.8-27b/bf16", label="BF16 模型目录")
        with gr.Row():
            train_data = gr.Textbox(value=str(ROOT / "training/data/demo_train.jsonl"), label="训练 JSONL")
            val_data = gr.Textbox(value=str(ROOT / "training/data/demo_val.jsonl"), label="验证 JSONL")
        resume = gr.Textbox(label="恢复 checkpoint（可留空）")
        with gr.Row():
            start_button = gr.Button("启动训练", variant="primary")
            refresh = gr.Button("刷新任务列表")
            stop_button = gr.Button("停止当前页面启动的任务")
        action_status = gr.Markdown()
        runs = list_runs()
        run = gr.Dropdown(runs, value=runs[0] if runs else None, label="任务")
        status = gr.Markdown()
        devices = gr.Dataframe(headers=["rank", "NPU 设备", "利用率 %", "整卡 HBM MiB", "训练步峰值 MiB"], interactive=False)
        plot = gr.LinePlot(x="step", y="loss", title="训练 Loss", height=250)
        gr.Markdown(f"[打开 TensorBoard 查看验证 Loss、梯度、吞吐与量化曲线](http://127.0.0.1:{tensorboard_port})")
        log = gr.Textbox(label="最近日志", lines=12, interactive=False)
        start_button.click(start, [precision, profile, steps, model, train_data, val_data, resume, config], [action_status, run])
        profile.change(profile_defaults, [profile], [steps, config, precision, train_data, val_data])
        stop_button.click(stop, [run], [action_status])
        refresh.click(lambda: gr.Dropdown(choices=list_runs()), outputs=run)
        run.change(inspect_run, [run], [status, devices, plot, log])
        gr.Timer(5).tick(inspect_run, [run], [status, devices, plot, log])
        demo.load(inspect_run, [run], [status, devices, plot, log])
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--tensorboard-port", type=int, default=6006)
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "tensorboard.log").open("a") as log:
        tensorboard = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", str(RUNS),
                                        "--host", args.host, "--port", str(args.tensorboard_port)],
                                       stdout=log, stderr=subprocess.STDOUT)
        try:
            build_demo(args.tensorboard_port).queue().launch(server_name=args.host, server_port=args.port, share=False)
        finally:
            tensorboard.terminate()
            tensorboard.wait(timeout=10)


if __name__ == "__main__":
    main()
