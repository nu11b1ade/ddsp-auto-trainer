#!/usr/bin/env bash
# Phase 0/1 GPU, checkpoint-compatibility, high-note, forward and resume-equivalence smoke run.
# Colab (default) allocates one managed GPU session and always releases it; Kaggle remains standby.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

TIMEOUT_ARGS=()
if [ -n "${SMOKE_TIMEOUT_SECONDS:-}" ]; then TIMEOUT_ARGS+=(--timeout-seconds "${SMOKE_TIMEOUT_SECONDS}"); fi
log "checking live ${DDSP_BACKEND:-config} GPU quota"
run_cli quota "${DDSP_CONFIG}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "launching GPU smoke run"
run_cli smoke-test "${DDSP_CONFIG}" "${TIMEOUT_ARGS[@]+"${TIMEOUT_ARGS[@]}"}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "smoke test passed; run scripts/04_preprocess.sh next"
