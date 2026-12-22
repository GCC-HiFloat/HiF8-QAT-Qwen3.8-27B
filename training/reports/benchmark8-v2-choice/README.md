# Qwen3.8-27B：八类选择题 HiF8 后训练

使用 MMLU、ARC、HellaSwag、PIQA、WinoGrande、BoolQ、SciQ 和 SocialIQA 联合训练，仅比较原始 BF16 与 HiF8 后训练。

| 主任务 | 题数 | 原始 BF16 | HiF8 后训练 | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: |
| mmlu | 14042 | 82.38% | 84.83% | +2.45 |
| arc | 3548 | 98.11% | 98.34% | +0.23 |
| hellaswag | 10042 | 90.51% | 97.23% | +6.72 |
| piqa | 1838 | 93.09% | 94.83% | +1.74 |
| winogrande | 1267 | 81.14% | 92.03% | +10.89 |
| boolq | 3270 | 90.06% | 92.69% | +2.63 |
| sciq | 1000 | 97.30% | 96.90% | -0.40 |
| socialiqa | 1954 | 82.29% | 85.41% | +3.12 |

主八项等权平均：89.36% → 92.78%（+3.42pp）；按题数加权：87.67% → 91.29%（+3.63pp）。

## 独立数学回归检查

以下不参与主八项平均，也不参与选择 checkpoint；使用冻结提示和逐题 seed、32,768-token 思考预算与严格格式评分。

| 回归任务 | 题数 | 原始 BF16 | HiF8 后训练 | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: |
| gsm8k | 1319 | 97.04% | 97.27% | +0.23 |
| math500 | 500 | 97.00% | 98.20% | +1.20 |

本轮训练与主任务均关闭思考，选择题答案采用单字母。SciQ 不提供 support 段落，选项按固定种子打乱；SocialIQA 使用未参与训练的官方 validation。

主八项与数学回归分别统计。原始 BF16 与最终 HiF8 的差异包含训练和量化两种影响。逐题判分、格式错误、长度上限和配对 bootstrap 95% 区间见 accuracy.json。

![训练 loss 与逐卡峰值显存](training.png)

![原始 BF16 与 HiF8 后训练准确率](accuracy.png)

![独立数学回归，未计入主八项平均](regression.png)

## 训练、参数与显存

全部 16 个设备完成 1,895 步训练。按内部开发 loss 选择 `checkpoint-1600`。
400 个 LoRA 合并模块和 401 个 HiF8 张量的全量参数/编码校验通过。
HiF8 训练为 Q/DQ + STE，矩阵计算和梯度仍为 BF16/FP32。

| 阶段 | 单卡 HBM 采样峰值范围（GiB） |
| --- | ---: |
| training | 49.46–59.05 |
| original_bf16 | 37.79–38.06 |
| posttrained_hif8 | 30.21–31.15 |

HBM 取约 5 秒离散采样的最大值，包含驱动、模型和缓存等开销；allocator 与 HBM 分别统计。推理均为 TP2/BF16 KV、每片 8 GiB KV 预算、batch 4；框架峰值覆盖 worker 生命周期。

部署目录：`./training/runs/benchmark8-v2-choice/hif8-model`。

[数据与划分](data-manifest.json) · [训练配方](recipe.json) · [固定协议](evaluation-protocol.json) · [参数审计](export-audit.json) · [逐卡显存](memory.csv) · [完整证据摘要](completion.json)

汇总修正：原 Python 3.14.7 / NumPy 2.2.6 评分环境在大数组减法时覆盖了候选观测，将主任务加权候选准确率误写为差值 3.63%。改用 Python 3.12.14、相同 NumPy 与 math-verify 版本重放冻结评分代码，正确值为 **91.29%**。两组全部 77,560 条逐题判分、各任务分数、宏平均、差值区间和图表的内容均未改变。10 项检查通过，并增加独立整数计数复核，详见[评分环境与修正证据](scoring-correction.json)。
