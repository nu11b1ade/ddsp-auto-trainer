#!/usr/bin/env bash
# Four-dimensional evaluation + Markdown/CSV/HTML reports on the fixed singing test set.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

ARGS=()
if [ -n "${INFER_DIR:-}" ]; then ARGS+=(--infer-dir "${INFER_DIR}"); fi
if [ -n "${EVAL_OUTPUT:-}" ]; then ARGS+=(--output "${EVAL_OUTPUT}"); fi
log "running four-dimensional singing evaluation"
run_cli evaluate "${DDSP_CONFIG}" "${ARGS[@]+"${ARGS[@]}"}"
log "reports ready (metrics.json/csv, checkpoint_comparison.md, comparison.html, human_eval_rubric.csv)"
