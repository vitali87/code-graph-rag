"""Keep CI's optional worker pool away from privileged and platform-specific jobs."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
HOSTED = "ubuntu-latest"


def test_only_linux_builds_and_tests_can_use_the_optional_pool() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    pool = jobs["lint"]["runs-on"]
    assert "vars.CI_LINUX_POOL == 'cgr-aci'" in pool
    assert "github.actor == github.repository_owner" in pool
    assert "github.event.pull_request.head.repo.full_name == github.repository" in pool
    assert "github.run_id, github.run_attempt" in pool
    assert f"|| '{HOSTED}'" in pool
    for name, job in jobs.items():
        if name == "test-unit":
            continue
        if job["runs-on"] == pool:
            assert "permissions" not in job
            for step in job["steps"]:
                assert "secrets." not in str(step)
                assert "docker " not in step.get("run", "")
        else:
            assert job["runs-on"] == HOSTED


def test_unit_runner_override_applies_only_to_ubuntu() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    unit = jobs["test-unit"]
    overrides = [
        item for item in unit["strategy"]["matrix"]["include"] if "runner" in item
    ]
    assert overrides == [{"os": HOSTED, "runner": jobs["lint"]["runs-on"]}]
    assert unit["runs-on"] == "${{ matrix.runner || matrix.os }}"
    assert unit["timeout-minutes"] == (
        "${{ startsWith(matrix.runner, 'cgr-aci-') && 55 || 45 }}"
    )


def test_semantic_jobs_avoid_archiving_large_wheels_on_disposable_workers() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    for name in ("typecheck", "test-unit"):
        setup = next(
            step["with"]
            for step in jobs[name]["steps"]
            if step.get("uses", "").startswith("astral-sh/setup-uv@")
        )
        assert setup["enable-cache"] is True
        assert setup["save-cache"] == "${{ runner.environment != 'self-hosted' }}"


def test_go_timeout_follows_runner_selection() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    go = jobs["go-frontend"]
    gate, separator, _ = go["runs-on"].partition("format('cgr-aci-")
    assert separator
    assert go["timeout-minutes"] == gate + "30 || 15 }}"


def test_reference_timeout_follows_runner_selection() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    reference = jobs["reference-graphs"]
    gate, separator, _ = reference["runs-on"].partition("format('cgr-aci-")
    assert separator
    assert reference["timeout-minutes"] == gate + "45 || 30 }}"


def test_newer_python_versions_run_the_installed_wheel_checks() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    job = jobs["wheel-fresh-resolution"]
    setup = next(
        step["with"]
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert setup["python-version"] == "${{ matrix.python-version }}"
    versions = job["strategy"]["matrix"]["python-version"]
    assert {"3.12", "3.14", "3.15"} <= set(versions)
    commands = [step["run"] for step in job["steps"] if "run" in step]
    assert any("python -m venv .fresh-venv" in command for command in commands)
    assert any(
        ".fresh-venv/bin/python scripts/smoke_wheel.py" in command
        for command in commands
    )
    assert "wheel-fresh-resolution" in jobs["all-checks-pass"]["needs"]


def test_pre_merge_verifier_recognizes_legacy_and_versioned_wheel_smoke() -> None:
    from scripts.check_pr_gated import aggregated_job_for, missing_aggregated_jobs

    for name in (
        "Wheel Smoke (unlocked resolution)",
        "Wheel Smoke (py3.12, unlocked resolution)",
        "Wheel Smoke (py3.14, unlocked resolution)",
        "Wheel Smoke (py3.15, unlocked resolution)",
    ):
        assert aggregated_job_for(name) == "Wheel Smoke"
        assert "Wheel Smoke" not in missing_aggregated_jobs([{"name": name}])
    assert aggregated_job_for("Wheel Smoke Imposter") is None
    assert "Wheel Smoke" in missing_aggregated_jobs([{"name": "Wheel Smoke Imposter"}])
