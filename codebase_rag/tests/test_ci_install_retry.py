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


def test_all_treesitter_full_install_steps_retry_once_and_propagate_failure() -> None:
    workflows_dir = WORKFLOW.parent
    workflow_jobs = (
        ("ci", yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]),
        (
            "sonarcloud",
            yaml.safe_load(
                (workflows_dir / "sonarcloud.yml").read_text(encoding="utf-8")
            )["jobs"],
        ),
    )
    install_steps = [
        (f"{wf}:{job_name}", step)
        for wf, jobs in workflow_jobs
        for job_name, job in jobs.items()
        for step in job.get("steps", [])
        if step.get("name") == "Install dependencies"
        and "--extra treesitter-full" in (step.get("run") or "")
    ]
    assert len(install_steps) == 8
    if not (bash := shutil.which("bash")):
        pytest.skip("bash unavailable")
    for label, step in install_steps:
        assert step.get("shell") == "bash", f"{label} must set shell: bash"
        for failures, attempts, status in ((0, 1, 0), (1, 2, 0), (2, 2, 17)):
            result = subprocess.run(
                [bash, "-eo", "pipefail", "-c", STUBS + step["run"]],
                env={
                    **os.environ,
                    "PYTHON_VERSION": "3.12",
                    "failures": str(failures),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == status, f"{label}: {result.stderr}"
            lines = result.stdout.splitlines()
            installs = [line for line in lines if line.startswith("uv ")]
            assert len(installs) == attempts, label
            assert len(set(installs)) == 1, label
            assert lines.count("delay 10") == attempts - 1, label
