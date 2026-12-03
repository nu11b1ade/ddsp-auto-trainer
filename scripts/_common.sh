#!/usr/bin/env bash
# Shared helpers for the repeatable ddsp-auto-trainer pipeline scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DDSP_CONFIG="${DDSP_CONFIG:-}"
UV_BIN="${UV_BIN:-uv}"
# Cloud backend selection: unset = use the project YAML default (colab). Kaggle is the standby
# backend; set BACKEND=kaggle (or DDSP_BACKEND=kaggle) to force it for every stage.
DDSP_BACKEND="${DDSP_BACKEND:-${BACKEND:-}}"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

require_config() {
  [ -n "${DDSP_CONFIG}" ] || die "DDSP_CONFIG is not set (e.g. configs/projects/<voice>.yaml)"
  [ -f "${DDSP_CONFIG}" ] || die "project config not found: ${DDSP_CONFIG} (set DDSP_CONFIG)"
}

BACKEND_ARGS=()
if [ -n "${DDSP_BACKEND}" ]; then
  case "${DDSP_BACKEND}" in
    colab | kaggle) BACKEND_ARGS=(--backend "${DDSP_BACKEND}") ;;
    *) die "invalid BACKEND '${DDSP_BACKEND}' (expected colab or kaggle)" ;;
  esac
fi

run_cli() {
  "${UV_BIN}" run ddsp-trainer "$@"
}
