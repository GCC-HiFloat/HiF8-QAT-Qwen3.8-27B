#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/../../scripts/env_paths.sh"
# Source in a fresh shell. Training packages overlay the existing read-only
# torch/torch_npu installation; no inference source or package is modified.
training_repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export HIF8_TRAIN_ENV=${HIF8_TRAIN_ENV:-$training_repo_root/.venv-training}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export PYTHONPATH=
source "${ASCEND_ENV_FILE:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
export PATH=$HIF8_TRAIN_ENV/bin:$PATH
export PYTHONPATH=$training_repo_root/training:$training_repo_root/src:$PYTHONPATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_LOGGING_CONFIG_PATH=$training_repo_root/scripts/logging.json
export USE_HF=1
export TRITON_CACHE_DIR=${HIF8_TRAIN_TRITON_CACHE:-/tmp/hif8-training-triton-cache}
unset VLLM_PLUGINS VLLM_VERSION VLLM_ASCEND_GDN_CUSTOM_OP ASCEND_LAUNCH_BLOCKING
ulimit -n 65536
