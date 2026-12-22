#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/../../scripts/env_paths.sh"
set -euo pipefail
training_repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
training_base_python=${HIF8_BASE_PYTHON:-python}
training_environment=${HIF8_TRAIN_ENV:-$training_repo_root/.venv-training}
"$training_base_python" - <<'PY'
from importlib.metadata import version
assert version('torch') == '2.10.0+cpu', 'Requires the validated Ascend PyTorch base'
assert version('torch-npu') == '2.10.0.post4', 'Requires matching torch-npu'
PY
if [[ ! -x "$training_environment/bin/python" ]]; then
    "$training_base_python" -m venv --system-site-packages "$training_environment"
fi
"$training_environment/bin/python" -m pip install \
    'torch==2.10.0+cpu' 'torch-npu==2.10.0.post4' \
    -r "$training_repo_root/training/requirements.txt"
if [[ ! -f "$training_repo_root/training/data/demo_train.jsonl" ]]; then
    "$training_environment/bin/python" "$training_repo_root/training/scripts/prepare_demo_data.py"
fi
