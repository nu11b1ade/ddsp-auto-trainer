#!/usr/bin/env bash
# End-to-end orchestration: setup -> pretrain -> data -> smoke -> preprocess -> train/resume -> infer -> evaluate.
# Every stage is repeatable; existing verified artifacts are reused where the CLI supports it.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"
require_config

SKIP_SMOKE="${SKIP_SMOKE:-0}"
MAX_RESUME_ROUNDS="${MAX_RESUME_ROUNDS:-8}"

verify_smoke_receipt() {
  "${UV_BIN}" run ddsp-trainer verify-smoke "${DDSP_CONFIG}" \
    ${BACKEND_ARGS[@]+"${BACKEND_ARGS[@]}"}
}

read_training_progress() {
  "${UV_BIN}" run python - "${DDSP_CONFIG}" "${MAX_STEPS:-}" <<'PY'
import sys
from pathlib import Path

from ddsp_auto_trainer.config import find_repo_root, load_project_config, resolve_paths
from ddsp_auto_trainer.state import load_or_create_state

config_path = Path(sys.argv[1])
override = sys.argv[2]
config = load_project_config(config_path)
paths = resolve_paths(config, find_repo_root(config_path.resolve().parent))
state = load_or_create_state(
    paths.work_dir, project=config.project.name, config_fingerprint=config.fingerprint()
)
chain = state.latest_resume() or {}
target = int(override) if override else int(config.train.max_steps)
print(int(chain.get("global_step", 0)), target)
PY
}

log "cloud backend: ${DDSP_BACKEND:-project YAML default (colab)}"
log "stage 0: local environment"
"${SCRIPT_DIR}/00_setup.sh"

log "stage 1: pretrain assets"
"${SCRIPT_DIR}/01_prepare_pretrain.sh"

log "stage 2: dataset"
"${SCRIPT_DIR}/02_prepare_data.sh"

if [ "${SKIP_SMOKE}" != "1" ]; then
  log "stage 3: GPU smoke test"
  "${SCRIPT_DIR}/03_smoke_test.sh"
else
  log "stage 3: SKIP_SMOKE=1, requiring an existing verified smoke receipt"
fi
verify_smoke_receipt || die "a passing, hash-verified smoke run is required before preprocess/training"

log "stage 4: feature preprocessing"
"${SCRIPT_DIR}/04_preprocess.sh"

log "stage 5: fresh training round"
"${SCRIPT_DIR}/05_train.sh"

log "stage 6: resume until the effective step budget"
read -r current target < <(read_training_progress)
for ((round = 1; round <= MAX_RESUME_ROUNDS; round++)); do
  read -r current target < <(read_training_progress)
  log "resume round ${round}: global_step=${current} target=${target}"
  if [ "${current}" -ge "${target}" ]; then
    log "effective training step target reached"
    break
  fi
  if [ "${round}" -eq "${MAX_RESUME_ROUNDS}" ]; then
    log "resume-round safety limit reached (MAX_RESUME_ROUNDS=${MAX_RESUME_ROUNDS})"
    break
  fi
  "${SCRIPT_DIR}/06_resume.sh" || die "resume round ${round} failed"
done
read -r current target < <(read_training_progress)
if [ "${current}" -lt "${target}" ]; then
  die "effective step target ${target} not reached (verified global_step=${current})"
fi

log "stage 7: checkpoint inference"
"${SCRIPT_DIR}/07_infer.sh"

log "stage 8: four-dimensional evaluation"
"${SCRIPT_DIR}/08_evaluate.sh"

log "pipeline complete"
