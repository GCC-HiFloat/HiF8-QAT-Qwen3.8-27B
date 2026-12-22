#!/usr/bin/env bash
# Resolve project paths without relying on a specific checkout location.
export ASCEND_HIF8_ROOT="${ASCEND_HIF8_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export ASCEND_HIF8_DEPS="${ASCEND_HIF8_DEPS:-$ASCEND_HIF8_ROOT/.deps}"
export ASCEND_HIF8_MODELS="${ASCEND_HIF8_MODELS:-$ASCEND_HIF8_ROOT/models}"
export ASCEND_HIF8_CACHE="${ASCEND_HIF8_CACHE:-$ASCEND_HIF8_ROOT/cache}"
export ASCEND_HIF8_PYTHON="${ASCEND_HIF8_PYTHON:-python}"
