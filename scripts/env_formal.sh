#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/env_paths.sh"
# Source before importing torch/vLLM; no package installation or model mutation.
formal_family=$1
formal_precision=$2
formal_repo=$ASCEND_HIF8_ROOT
if [[ "$formal_family" != "qwen" || ! "$formal_precision" =~ ^(bf16|hif8)$ ]]; then
    echo "Expected qwen bf16|hif8" >&2
    return 2
fi
source "$formal_repo/scripts/env_910c.sh"
for formal_key in ${!HIF8_@}; do unset "$formal_key"; done
export HIF8_SOC=ascend910_93
export HIF8_OPP_BUILD_DIR=$formal_repo/csrc/opp/build/ascend910_93
export ASCEND_CUSTOM_OPP_PATH=$HIF8_OPP_BUILD_DIR/package/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/vllm_ascend_hif8
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$formal_repo/src:$formal_repo/scripts:$ASCEND_HIF8_DEPS/lm-evaluation-harness:$PYTHONPATH
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,ascend_hif8
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export HIF8_KV_CACHE=0
if [[ "$formal_precision" == hif8 ]]; then
    export HIF8_COMPUTE_BACKEND=soft_hif8 HIF8_KV_CACHE=1
    export HIF8_STATIC_FUSED_GENERATION=1 HIF8_STABLE_M_TILE=1
fi
export VLLM_ASCEND_GDN_CUSTOM_OP=1
export PYTHONPATH=$formal_repo/scripts:$PYTHONPATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
unset ASCEND_LAUNCH_BLOCKING
ulimit -n 65536
