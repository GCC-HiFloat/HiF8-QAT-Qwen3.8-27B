# Qwen3.8-27B · HiFloat8 QAT

在 16 张 Ascend 910C 上使用 ms-swift、PEFT LoRA 和 FSDP2 完成八类选择题的量化感知后训练。对照组为原始 BF16，实验组为合并 LoRA 后导出的 HiF8 模型。下表反映训练与量化的合并效果，推理阶段两侧都使用 BF16 KV 缓存。

| 统计口径 | 题数 | 原始 BF16 | HiF8 后训练 | 差值（pp） |
| --- | ---: | ---: | ---: | ---: |
| 八项等权平均 | 36,961 | 89.36% | 92.78% | +3.42 |
| 八项按题数加权 | 36,961 | 87.67% | 91.29% | +3.63 |
| GSM8K 独立回归 | 1,319 | 97.04% | 97.27% | +0.23 |
| MATH500 独立回归 | 500 | 97.00% | 98.20% | +1.20 |

运行 `python check_results.py` 可配对核对 38,780 道题的 ID 与判分，重算任务分数和两种均分。仅需 Python 标准库。

![八项任务准确率](training/reports/benchmark8-v2-choice/accuracy.png)

[完整实验报告](training/reports/benchmark8-v2-choice/README.md) · [训练与控制台说明](training/README.md) · [逐项成绩](training/reports/benchmark8-v2-choice/accuracy.csv)

## 从训练到部署

1. **构造训练集**。对 MMLU、ARC、HellaSwag、PIQA、WinoGrande、BoolQ、SciQ 和 SocialIQA 的训练样本做排重与划分，得到 242,482 条训练数据。训练和主评测均关闭思考，监督目标为一个选项字母。两项数学回归单独计分。
2. **观察和冻结 scale**。[QAT 模块](training/hif8_training/qat.py)在前 16 步同步观察值，之后固定 scale。前向用 HiFloat8 量化和反量化模拟舍入，反向通过 STE 传递梯度，训练计算采用 BF16 / FP32。
3. **合并与导出**。完成 1,895 步训练后，按内部开发集损失选择 checkpoint-1600。[导出程序](training/hif8_training/export.py)合并 LoRA，[参数核验](training/hif8_training/benchmark_export_audit.py)检查 400 个合并模块与 401 个量化张量。
4. **同题对照**。[vLLM 评测](training/hif8_training/benchmark_eval_runtime.py)为每组启动 4 个 TP2 副本。每批 4 题，两组共用提示、逐题种子和输出预算。数学回归启用思考，最多生成 32,768 个 token。

## 准备环境

在独立的 Python 3.12 环境中准备 PyTorch / torch-npu 2.10、CANN 9.1 和适配 Ascend 910C 的 vLLM、vLLM-Ascend。各项目沿用相同的 Python 包名 `vllm_ascend_hif8`，请分别安装。下列命令在仓库根目录执行。

`ASCEND_ENV_FILE` 可指定 CANN 的环境脚本。依赖也可按源码放入 `.deps/vllm`、`.deps/vllm-ascend` 和 `.deps/lm-evaluation-harness`。校准和测评需要 transformers、safetensors、pyarrow 及 lm-evaluation-harness。

```bash
source scripts/env_common.sh
export HIF8_SOC=ascend910_93
bash csrc/opp/build.sh ascend910_93
python -m pip install --no-build-isolation -e .
```

训练基座默认位于 `models/qwen3.8-27b/bf16/`。准备 `evaluation/datasets/knowledge-reasoning-50k/questions.jsonl` 和 `eval_data/qwen35_eight/cmmlu/raw/` 中的 CMMLU CSV，用于[排除评测交集](training/hif8_training/benchmark_data.py)。权重、原始数据及训练检查点需自行准备。

```bash
python -m venv .venv-scoring
.venv-scoring/bin/python -m pip install -r training/requirements-benchmark-eval.txt
bash training/scripts/setup.sh
source training/scripts/env.sh
```

## 运行实验

数据准备需要访问相应数据源。实验入口先检查 16 卡小批量运行，再依次完成训练、合并、导出、参数核验、推理和绘图。请为每次实验指定独立的输出目录。

```bash
python -m hif8_training.benchmark_sources
python -m hif8_training.benchmark_choice_data \
  --output training/data/benchmark8/v2-choice/prepared --workers 12
python -m hif8_training.benchmark_choice_run \
  --data training/data/benchmark8/v2-choice/prepared \
  --root training/runs/benchmark8-new \
  --report training/reports/benchmark8-new
```

在已加载训练环境的另一终端执行 `python -m hif8_training.webui` 可打开训练控制台与 TensorBoard。具体配置和分环境测试命令见[训练指南](training/README.md)。

[源码与实验出处](https://github.com/GCC-HiFloat/GCC-HiFloat8-quantized-from-models/tree/87a18a26778c5d094f00da39161a3d1b4dabb3ec)
