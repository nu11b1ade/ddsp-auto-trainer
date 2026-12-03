"""Shell-script regressions: Bash 3.2 (macOS) must run the empty-array stage commands."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BASH = Path("/bin/bash")
CONFIG = REPO_ROOT / "configs" / "projects" / "smoke_test.yaml"

pytestmark = pytest.mark.skipif(not BASH.is_file(), reason="/bin/bash is not available")


def _run(script: str, *, backend: str) -> subprocess.CompletedProcess[str]:
    environment = {
        **os.environ,
        "BACKEND": backend,
        "DDSP_CONFIG": str(CONFIG),
        "UV_BIN": "/usr/bin/true",
    }
    return subprocess.run(
        [str(BASH), str(REPO_ROOT / "scripts" / script)],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_common_sources_cleanly_with_an_empty_backend() -> None:
    command = (
        "set -euo pipefail; BACKEND=; source scripts/_common.sh; "
        'printf "%s|%s\\n" "${DDSP_BACKEND}" "${#BACKEND_ARGS[@]}"'
    )
    result = subprocess.run(
        [str(BASH), "-c", command],
        cwd=REPO_ROOT,
        env={**os.environ, "BACKEND": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "|0"


@pytest.mark.parametrize(
    "script",
    [
        "01_prepare_pretrain.sh",
        "02_prepare_data.sh",
        "03_smoke_test.sh",
        "04_preprocess.sh",
        "05_train.sh",
        "06_resume.sh",
        "07_infer.sh",
        "08_evaluate.sh",
    ],
)
def test_stage_scripts_expand_empty_arrays_under_bash_3_2(script: str) -> None:
    result = _run(script, backend="")
    assert result.returncode == 0, result.stderr


def test_stage_scripts_forward_an_explicit_backend() -> None:
    result = _run("03_smoke_test.sh", backend="kaggle")
    assert result.returncode == 0, result.stderr
