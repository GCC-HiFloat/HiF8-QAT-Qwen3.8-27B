#!/usr/bin/env bash
# Load a user-selected CANN installation and optional source dependencies.
source "$(dirname -- "${BASH_SOURCE[0]}")/env_paths.sh"
ascend_env="${ASCEND_ENV_FILE:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
if [[ -f "$ascend_env" ]]; then
    source "$ascend_env"
fi
export PYTHONPATH="$ASCEND_HIF8_ROOT/src:$ASCEND_HIF8_ROOT/scripts:${PYTHONPATH:-}"
for ascend_dependency in "$ASCEND_HIF8_DEPS/vllm" "$ASCEND_HIF8_DEPS/vllm-ascend" "$ASCEND_HIF8_DEPS/lm-evaluation-harness"; do
    if [[ -d "$ascend_dependency" ]]; then
        export PYTHONPATH="$ascend_dependency:$PYTHONPATH"
    fi
done
if [[ -n "${SPARK_PLUGIN_PATH:-}" ]]; then
    export PYTHONPATH="$SPARK_PLUGIN_PATH:$PYTHONPATH"
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export VLLM_VERSION_OVERRIDE="${VLLM_VERSION_OVERRIDE:-0.26.0}"
