#!/usr/bin/env bash
# UV environment sync + tests + lint (repeatable; safe to run often).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

log "syncing locked dependencies"
"${UV_BIN}" sync --locked
log "running unit tests"
"${UV_BIN}" run pytest
log "running ruff check"
"${UV_BIN}" run ruff check src tests
log "running ruff format check"
"${UV_BIN}" run ruff format --check src tests
log "CLI available:"
"${UV_BIN}" run ddsp-trainer --help >/dev/null
log "setup complete"
