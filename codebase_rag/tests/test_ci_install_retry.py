"""Exercise the unit matrix's dependency install without the network (#3668)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
STUBS = """
attempt=0
uv() {
  echo "uv $*"
  attempt=$((attempt + 1))
  if ((attempt <= failures)); then return 17; fi
}
sleep() { echo "delay $1"; }
"""


@pytest.mark.parametrize(
    ("failures", "attempts", "status"), [(0, 1, 0), (1, 2, 0), (2, 2, 17)]
)
def test_unit_install_retries_once_and_propagates_failure(
    failures: int, attempts: int, status: int
) -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["test-unit"]["steps"]
    step = next(s for s in steps if s.get("name") == "Install dependencies")
    assert step.get("shell") == "bash"
    assert step["env"]["PYTHON_VERSION"] == "${{ matrix.python-version }}"
    if not (bash := shutil.which("bash")):
        pytest.skip("bash unavailable")
    result = subprocess.run(
        [bash, "-eo", "pipefail", "-c", STUBS + step["run"]],
        env={**os.environ, "PYTHON_VERSION": "3.12", "failures": str(failures)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == status, result.stderr
    lines = result.stdout.splitlines()
    installs = [line for line in lines if line.startswith("uv ")]
    assert len(installs) == attempts
    assert len(set(installs)) == 1
    assert installs[0].startswith("uv sync --python 3.12 --extra treesitter-full")
    assert lines.count("delay 10") == attempts - 1
