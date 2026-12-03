#!/usr/bin/env bash
# Download/verify pretrained assets and stage them for the active backend.
# Colab: verified local staging only; Kaggle standby: also uploads the private pretrain dataset.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

log "preparing pinned DDSP-SVC 6.3 pretrain assets"
run_cli prepare-pretrain "${DDSP_CONFIG}" --push "${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}"
log "pretrain dataset ready; run scripts/02_prepare_data.sh next"
