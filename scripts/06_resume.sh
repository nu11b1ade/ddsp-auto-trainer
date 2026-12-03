#!/usr/bin/env bash
# Continue from the verified resume chain (requires train state + optional MAX_STEPS).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

ARGS=()
if [ -n "${MAX_STEPS:-}" ]; then ARGS+=(--max-steps "${MAX_STEPS}"); fi
if [ -n "${TRAIN_TIMEOUT_SECONDS:-}" ]; then ARGS+=(--timeout-seconds "${TRAIN_TIMEOUT_SECONDS}"); fi
log "resuming from the last SHA-256 verified checkpoint"
run_cli resume "${DDSP_CONFIG}" "${ARGS[@]+"${ARGS[@]}"}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "resume round complete"
