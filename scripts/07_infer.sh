#!/usr/bin/env bash
# Run fixed-test-set inference for every milestone checkpoint on a managed GPU.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

ARGS=()
if [ -n "${INFER_TIMEOUT_SECONDS:-}" ]; then ARGS+=(--timeout-seconds "${INFER_TIMEOUT_SECONDS}"); fi
if [ -n "${TRAIN_DIR:-}" ]; then ARGS+=(--train-dir "${TRAIN_DIR}"); fi
log "launching inference kernel"
run_cli infer "${DDSP_CONFIG}" "${ARGS[@]+"${ARGS[@]}"}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "inference complete; run scripts/08_evaluate.sh"
