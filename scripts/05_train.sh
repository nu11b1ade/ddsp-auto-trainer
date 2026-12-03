#!/usr/bin/env bash
# Fresh training from the base model (writes step_0, milestones and resume_latest.pt).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

ARGS=()
if [ -n "${MAX_STEPS:-}" ]; then ARGS+=(--max-steps "${MAX_STEPS}"); fi
if [ -n "${TRAIN_TIMEOUT_SECONDS:-}" ]; then ARGS+=(--timeout-seconds "${TRAIN_TIMEOUT_SECONDS}"); fi
log "launching fresh training kernel"
run_cli train "${DDSP_CONFIG}" "${ARGS[@]+"${ARGS[@]}"}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "training round complete; run scripts/06_resume.sh until max_steps, then scripts/07_infer.sh"
