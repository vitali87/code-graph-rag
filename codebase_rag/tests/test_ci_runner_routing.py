"""Keep CI's optional worker pool away from privileged and platform-specific jobs."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
HOSTED = "ubuntu-latest"
HOSTED_SCAN = "ubuntu-24.04-arm"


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
            assert set(job.get("permissions", {}).values()) <= {"read"}
            for step in job["steps"]:
                assert "secrets." not in str(step)
                assert "docker " not in step.get("run", "")
        else:
            assert name == "test-integration"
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


def test_unit_suite_jobs_use_dist_load_and_ubuntu_py313_uses_quarters() -> None:
    workflows_dir = WORKFLOW.parent
    ci_jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    sonar_jobs = yaml.safe_load(
        (workflows_dir / "sonarcloud.yml").read_text(encoding="utf-8")
    )["jobs"]

    unit_steps = [
        (name, step.get("run", ""))
        for name, job in (
            ("ci:test-unit", ci_jobs["test-unit"]),
            ("ci:test-unit-base", ci_jobs["test-unit-base"]),
            ("sonarcloud", sonar_jobs["sonarcloud"]),
        )
        for step in job["steps"]
        if 'pytest -n auto -m "not integration"' in (step.get("run") or "")
    ]
    assert len(unit_steps) == 4
    for name, script in unit_steps:
        assert "--dist=load" in script, (
            f"{name} must pass --dist=load so xdist loadgroup cannot deadlock on worker crashes"
        )

    exclude = ci_jobs["test-unit"]["strategy"]["matrix"]["exclude"]
    for half in ("1/2", "2/2"):
        assert {
            "os": HOSTED,
            "python-version": "3.13",
            "shard": half,
        } in exclude
    for quarter in ("1/4", "2/4", "3/4", "4/4"):
        assert {
            "os": HOSTED,
            "python-version": "3.13",
            "shard": quarter,
        } not in exclude


def test_other_workflows_use_the_same_trust_check_and_limit_write_access() -> None:
    pool = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["lint"][
        "runs-on"
    ]
    for workflow, expected in {
        "breaking-change-notes": {"breaking-change-notes"},
        "cflite_pr": {"corpora", "seed-corpora"},
        "codeql": {"analyze"},
        "docs": {"build"},
        "require-ci-at-head": {"require-ci-at-head"},
        "sonarcloud": {"sonarcloud"},
    }.items():
        path = WORKFLOW.with_name(f"{workflow}.yml")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        jobs = config["jobs"]
        assert {k for k, job in jobs.items() if job["runs-on"] == pool} == expected
        for name, job in jobs.items():
            if name not in expected:
                assert job["runs-on"] == (
                    HOSTED_SCAN if workflow == "sonarcloud" else HOSTED
                )
                continue
            assert "secrets." not in str(job)
            permissions = job.get("permissions", config["permissions"])
            writes = {k for k, v in permissions.items() if v == "write"}
            assert writes == ({"security-events"} if workflow == "codeql" else set())


def test_only_the_coverage_report_crosses_into_the_hosted_scan() -> None:
    path = WORKFLOW.with_name("sonarcloud.yml")
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    scan = jobs["scan"]
    assert scan["needs"] == "sonarcloud"
    assert scan["name"] == "SonarCloud Analysis"
    assert scan["runs-on"] == HOSTED_SCAN
    assert "secrets.SONAR_TOKEN" in str(scan["steps"][-1])
    upload = jobs["sonarcloud"]["steps"][-1]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["path"] == "coverage.xml"
    assert upload["with"]["if-no-files-found"] == "error"
    download = next(
        step
        for step in scan["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    )
    assert download["with"]["name"] == upload["with"]["name"]
    assert download["with"]["path"].startswith("${{ runner.temp }}/")
    assert "run-id" not in download["with"]


def test_platform_and_release_jobs_stay_hosted() -> None:
    for workflow, job in (("build-binaries", "build"), ("rust-wheels", "test")):
        path = WORKFLOW.with_name(f"{workflow}.yml")
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        matrix = jobs[job]["strategy"]["matrix"]["include"]
        assert jobs[job]["runs-on"] == "${{ matrix.runner || matrix.os }}"
        assert [item["os"] for item in matrix if "runner" in item] == [HOSTED]
        route = next(item["runner"] for item in matrix if "runner" in item)
        assert "github.ref_type != 'tag'" in route
        assert "github.actor == github.repository_owner" in route
        assert (
            "github.event.pull_request.head.repo.full_name == github.repository"
            in route
        )
        assert "github.run_id, github.run_attempt" in route
        if workflow == "rust-wheels":
            assert "github.workflow == 'Rust Wheels' && !inputs.ref" in route
            assert jobs["version"]["runs-on"] == jobs["linux"]["runs-on"] == route
            assert jobs["test-musl"]["runs-on"] == "${{ matrix.os }}"
        else:
            assert jobs["build"]["permissions"] == {"contents": "read"}
            assert jobs["sign-release"]["runs-on"] == HOSTED
            assert "gh release upload" not in str(jobs["build"])
