# Qwen3.8-27B HiF8 后训练

当前方案使用 **ms-swift + PEFT LoRA + FSDP2**，在全部 **16 个 Ascend 910C 设备**上训练。
从原始 Qwen3.8-27B BF16 开始，联合训练 MMLU、ARC、HellaSwag、PIQA、WinoGrande、BoolQ、SciQ 和 SocialIQA，
最后只比较原始 BF16 与导出的 HiF8 后训练模型。

[完整结果与图表](reports/benchmark8-v2-choice/README.md)已经完成：242,482 条训练数据，1,895 步，
按内部开发集 loss 选择 `checkpoint-1600`。八项主任务共 36,961 题，等权平均 **89.36% → 92.78%（+3.42pp）**，
按题数加权 **87.67% → 91.29%（+3.63pp）**。七项提高，SciQ 下降 0.40pp。
独立数学回归中，GSM8K 为 **97.04% → 97.27%**，MATH500 为 **97.00% → 98.20%**；这两项不计入主任务均分。

HiF8 QAT 在前向使用 HiFloat8 量化/反量化，并以 STE 传递梯度；矩阵计算和梯度仍为 BF16/FP32。
vLLM 负责导出后的推理，训练优化器由 ms-swift 管理。训练、参数合并、编码核验与任务准确率分别报告。

## 数据与训练配方

原始候选共 254,144 条，清理时排除评测交集、跨来源重复及 SocialIQA 重复故事上下文，
再划分训练集与内部开发集。SciQ 不提供含答案线索的 support 段落，选项按固定种子打乱。
训练和主任务都关闭思考，以单个选项字母为监督目标。

数学题只用于独立回归，启用思考、输出预算 32,768 token。全部评测题的输入、标签、逐题 seed 和评分规则被冻结，
不用于调参或选择 checkpoint。数据 manifest、配方、参数审计和逐卡显存都可从[完整报告](reports/benchmark8-v2-choice/README.md)进入。

模型路径在 `training/configs/qwen38_27b.json` 中设置，
架构为 `Qwen3_5ForConditionalGeneration`，含 48 层 GDN 和 16 层完整注意力。
训练环境与推理环境分开，依赖版本见 [requirements.txt](requirements.txt) 和 [requirements-benchmark-eval.txt](requirements-benchmark-eval.txt)。

### 数据来源与候选规模

| 训练类别 | 原始候选数 |
| --- | ---: |
| MMLU auxiliary | 99,842 |
| ARC Easy + Challenge | 3,370 |
| HellaSwag | 39,905 |
| PIQA | 16,113 |
| WinoGrande XL | 40,398 |
| BoolQ | 9,427 |
| SciQ | 11,679 |
| SocialIQA | 33,410 |
| **合计，清理前** | **254,144** |

SciQ 提供物理、化学、生物等科学选择题；SocialIQA 提供人物意图、情绪和行为后果的三选一题，补充已有的物理常识、指代及场景续写。两者标签可直接核对，不需要为原本没有推理过程的标签合成解释。它们更适合本轮选择题目标，实际提升以独立评测结果为准。

来源于已核对的发布方数据卡与实际文件：

- [SciQ 固定 revision](https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815)：train 11,679 / validation 1,000 / test 1,000；训练字段元数据约 6.55 MB。许可证 CC-BY-NC-3.0。
- [SocialIQA 固定 revision](https://huggingface.co/datasets/allenai/social_i_qa/tree/8835ceb9141d7896d9d968634a9b21ae440e3ec5)：train 33,410 / validation 1,954；训练字段元数据约 6.39 MB，原始 train/dev ZIP 2,198,056 字节。按数据卡 CC-BY-4.0；官方隐藏 test 不充作已知标签集。
- SocialIQA 直接读取发布方 [ZIP](https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip) 的 JSONL 与标签文件，已检查 train/dev 行数和 1/2/3 标签一一对应，不执行远程数据集代码。

数据来源见 `training/data/benchmark8/v2-choice/raw/manifest.json`，共有来源使用固定 revision 的原始文件。本轮选择后重新对所有八类清理，原始 254,144 条不等于净训练数。

### 数据隔离与评价设置

1. 排除所有相关非训练划分、数学回归集、CMMLU dev/test 和既有五万题回归集。八类跨来源去重，尤其处理 MMLU auxiliary 与其他来源的重复；保留排除原因及来源。
2. SciQ 训练与评测均不提供常含答案的 `support` 段落，选项按固定规则打乱，避免正确答案恒在 D。这是 closed-book 零样本聊天生成协议，不与带 support 的 SciQ 似然评分直接比较。
3. SocialIQA 训练排除与官方 validation 相同的故事上下文；内部开发集按上下文成组留出约 2%，不让同一个故事的不同问题分布在训练和开发两边。
4. 八类训练均为非思考单选标签，内部开发集与主评测使用相同模式。实际 tokenizer 检查所有完整提示、监督目标和 loss mask，不截掉答案。

主评测 **36,961 题**：MMLU 14,042、ARC 3,548、HellaSwag 10,042、PIQA 1,838、WinoGrande 1,267、BoolQ 3,270、SciQ 1,000、SocialIQA 1,954。

另保留 **1,819 道数学回归题**：GSM8K 1,319 + MATH500 500。题目、标签、提示 token 和逐题 seed 在生成前冻结。数学开启思考、预算 32,768 token，格式错误仍按原规则计错；数学不参与新八项均分或 checkpoint 选择。数学成绩单列，按相同冻结协议对照。

### 训练参数与导出检查

- 原始 BF16 初始化，ms-swift + PEFT LoRA rank 16 / alpha 32，16 NPU / FSDP2。
- 学习率为 `1e-5`、warmup 5%、一轮曝光、global batch 128；控制更新幅度以减少能力漂移。
- 实际训练长度上限为 2,048 token；先在 16 卡完成最长样本小试，每卡 micro batch 2，梯度累积 4 次。
- 正式训练前 16 步观察激活并全卡同步，之后固定 scale。HiF8 使用 Q/DQ + STE，矩阵计算及梯度使用 BF16/FP32。
- 每 200 步验证和保存，按内部开发 loss 选最佳完整检查点；独立主评测和数学回归均不用于调参、观察 scale 或选 checkpoint。
- 训练结束后全量核验 400 个 LoRA 合并模块、401 个量化张量、有效参数更新和编码变化。
- 仅两组模型：原始 BF16 / 本轮 HiF8 后训练。每组 4 个 TP2 副本，共 16 个设备；BF16 KV、batch 4、相同题目和输出预算。

### 流程验证数据

由 `training/scripts/prepare_demo_data.py` 原创生成，train 256 条、val 32 条，问题互不重复，用于验证训练、保存恢复和量化链路。
流程验证数据与现有测评集分开；正式训练入口读取独立的业务 train/val JSONL。

## 运行方式

从仓库根目录执行。当前训练已经完成，以下命令用于新实验，应使用新的运行目录和报告目录。
准备数据需要能够访问相应的公开数据源；本机已有完整数据时无需再次下载。

```bash
bash training/scripts/setup.sh
source training/scripts/env.sh
python -m hif8_training.benchmark_sources
python -m hif8_training.benchmark_choice_data \
  --output training/data/benchmark8/v2-choice/prepared --workers 12
python -m hif8_training.benchmark_choice_run \
  --data training/data/benchmark8/v2-choice/prepared \
  --root training/runs/benchmark8-new \
  --report training/reports/benchmark8-new
```

入口依次完成 16 卡最长样本小试、正式训练、LoRA 合并、HiF8 导出、参数校验、两组推理测评和绘图。
提示与逐题 seed 可独立生成，不需要上一轮运行目录。
导出核验已经完成后，可在同一命令中加入 `--resume-after-export` 继续评测；更改冻结输入或回答会被拒绝。

评分使用 Python 3.12，默认解释器为 `.venv-scoring/bin/python`，也可用 `--scoring-python` 指定。
准备评分环境：

```bash
python -m venv .venv-scoring
.venv-scoring/bin/python -m pip install -r training/requirements-benchmark-eval.txt
```

评分使用 Python 3.12。逐题整数计数与汇总结果可用根目录的 check_results.py 复核。

中文控制页面会同时启动 TensorBoard，用于查看训练、显存、loss 与断点状态：

```bash
source training/scripts/env.sh
python -m hif8_training.webui
```

控制页地址为 `http://127.0.0.1:7860`，TensorBoard 为 `http://127.0.0.1:6006`。
页面中的正式训练配方为 [qwen38_27b_sft.json](configs/qwen38_27b_sft.json)。新数据需先完成划分和模板检查，再更新配方。
权重、逐批回答和完整日志保存在本地 `runs/`，报告只保留当前结果。

## 代码在哪里

| 入口或模块 | 用途 |
| --- | --- |
| `benchmark_sources.py`、`benchmark_choice_data.py`、`benchmark_data.py` | 固定来源，准备八类数据，排除评测交集，检查模板和监督 mask |
| `benchmark_choice_run.py`、`benchmark_run.py` | 组织训练、导出和测评，共享配方、小试与完成校验 |
| `launch.py`、`train.py`、`qat.py`、`quantization.py` | 启动分布式训练，观察并固定 scale，执行 HiF8 Q/DQ 与 STE |
| `export.py`、`benchmark_export_audit.py` | 合并 LoRA、导出 HiF8，核对参数更新、编码字节与 scale |
| `benchmark_choice_eval.py`、`benchmark_eval.py`、`benchmark_eval_runtime.py` | 冻结输入，运行两组推理，分别统计八项主任务与数学回归 |
| `benchmark_choice_report.py`、`benchmark_plot.py` | 核对逐题计数，生成报告、精度图、训练曲线与逐卡显存 |
| `source_identity.py` | 定位评测依赖的源码文件 |
| `webui.py`、`monitoring.py` | 中文控制页、TensorBoard 指标与逐卡采样 |



## 测试

训练组件和数学评分使用各自的依赖环境。CPU 检查按以下两步运行：

```bash
source training/scripts/env.sh
HIF8_RUN_NPU_TESTS=0 python -m pytest training/tests \
  --ignore=training/tests/test_benchmark_eval.py \
  --ignore=training/tests/test_benchmark_choice_eval.py -q

PYTHONPATH=training:src .venv-scoring/bin/python -m pytest \
  training/tests/test_benchmark_eval.py training/tests/test_benchmark_choice_eval.py -q
```

数学评分依赖见 `training/requirements-benchmark-eval.txt`；评分环境的创建方式见前文。
NPU 用例通过 `HIF8_RUN_NPU_TESTS=1` 启用，需要空闲的 Ascend 设备。
