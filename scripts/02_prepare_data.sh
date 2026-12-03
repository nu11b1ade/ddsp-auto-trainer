#!/usr/bin/env bash
# Clean/slice/QC the target corpus and stage it for the active backend.
# Colab: verified local staging only; Kaggle standby: also uploads the private data dataset.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

FORCE_ARGS=()
if [ "${FORCE_REBUILD:-0}" = "1" ]; then FORCE_ARGS+=(--force); fi
log "building dataset from ${DDSP_CONFIG}"
run_cli prepare-data "${DDSP_CONFIG}" --push "${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"}" "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "data dataset ready; run scripts/03_smoke_test.sh next"
