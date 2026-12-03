#!/usr/bin/env bash
# Extract and cache DDSP-SVC features on a managed GPU, then stage the verified feature bundle.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

TIMEOUT_ARGS=()
if [ -n "${PREPROCESS_TIMEOUT_SECONDS:-}" ]; then TIMEOUT_ARGS+=(--timeout-seconds "${PREPROCESS_TIMEOUT_SECONDS}"); fi
log "launching feature preprocessing kernel"
run_cli preprocess "${DDSP_CONFIG}" "${TIMEOUT_ARGS[@]+"${TIMEOUT_ARGS[@]}"}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "features ready; run scripts/05_train.sh next"
