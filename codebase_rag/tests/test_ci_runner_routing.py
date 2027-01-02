"""Keep CI's optional worker pool away from privileged jobs and untrusted changes."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
HOSTED = "ubuntu-latest"
BOTH_SHARDS = 8
WINDOWS = "windows-latest"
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
        elif name == "integration-coverage":
            assert job["runs-on"] == HOSTED_SCAN
            assert job["needs"] == "test-integration"
            assert "secrets.CODECOV_TOKEN" in str(job)
        else:
            assert name == "test-integration"
            _assert_vm_route(job["runs-on"])
            assert "secrets." not in str(job)
            assert "docker run" in str(job)


def _windows_route(linux: str) -> str:
    return (
        linux.replace("CI_LINUX_POOL", "CI_WINDOWS_POOL")
        .replace("'cgr-aci'", "'cgr-aci-win'")
        .replace("cgr-aci-{0}-{1}", "cgr-aci-{0}-w{1}")
        .replace(HOSTED, WINDOWS)
    )


def _both_cells(linux: str) -> list[dict[str, str]]:
    """The Ubuntu 3.13 cells, which index each repository on both engines and
    so run in more shards than the matrix's own: each is a cell of its own,
    with every key the matrix gives the others."""
    return [
        {
            "os": HOSTED,
            "runner": linux,
            "python-version": "3.13",
            "engine-mode": "both",
            "shard": f"{shard}/{BOTH_SHARDS}",
        }
        for shard in range(1, BOTH_SHARDS + 1)
    ]


def test_unit_runner_override_applies_only_to_ubuntu() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    unit = jobs["test-unit"]
    overrides = [
        item for item in unit["strategy"]["matrix"]["include"] if "runner" in item
    ]
    linux = jobs["lint"]["runs-on"]
    assert [item for item in overrides if item["runner"] == linux] == [
        {"os": HOSTED, "runner": linux},
        *_both_cells(linux),
    ]
    assert overrides == [
        {"os": HOSTED, "runner": linux},
        {"os": WINDOWS, "runner": _windows_route(linux)},
        *_both_cells(linux),
    ]
    for step in unit["steps"]:
        if "secrets." in str(step):
            assert step["uses"].startswith("codecov/codecov-action@")
            assert step["if"] == (
                "always() && matrix.os == 'macos-latest' && matrix.python-version == '3.12'"
            )
    assert set(unit.get("permissions", {}).values()) <= {"read"}
    assert unit["runs-on"] == "${{ matrix.runner || matrix.os }}"
    assert unit["timeout-minutes"] == (
        "${{ startsWith(matrix.runner, 'cgr-aci-') &&\n"
        "    (matrix.os == 'windows-latest' && 120 || 55) || 45 }}"
    )


def test_semantic_jobs_avoid_archiving_large_wheels_on_disposable_workers() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    sonar_jobs = yaml.safe_load(
        WORKFLOW.with_name("sonarcloud.yml").read_text(encoding="utf-8")
    )["jobs"]
    for name, job, expected in (
        (
            "typecheck",
            jobs["typecheck"],
            "${{ runner.environment != 'self-hosted' && github.ref == 'refs/heads/main' }}",
        ),
        (
            "test-unit",
            jobs["test-unit"],
            "${{ runner.environment != 'self-hosted' && github.ref == 'refs/heads/main' }}",
        ),
        (
            "test-integration",
            jobs["test-integration"],
            "${{ runner.environment != 'self-hosted' && github.ref == 'refs/heads/main' }}",
        ),
        (
            "sonarcloud",
            sonar_jobs["sonarcloud"],
            "${{ runner.environment != 'self-hosted' && github.ref == 'refs/heads/main' }}",
        ),
    ):
        setup = next(
            step["with"]
            for step in job["steps"]
            if step.get("uses", "").startswith("astral-sh/setup-uv@")
        )
        assert setup["enable-cache"] is True, name
        assert setup["save-cache"] == expected, name


def test_go_timeout_follows_runner_selection() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    go = jobs["go-frontend"]
    gate, separator, _ = go["runs-on"].partition("format('cgr-aci-")
    assert separator
    assert go["timeout-minutes"] == gate + "45 || 15 }}"
    uv = next(step["with"] for step in go["steps"] if step["name"] == "Install uv")
    assert uv["enable-cache"] is True
    assert uv["save-cache"] == "${{ runner.environment != 'self-hosted' }}"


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


def test_pre_merge_verifier_requires_each_wheel_smoke_matrix_result() -> None:
    from scripts.check_pr_gated import AGGREGATED_JOBS, missing_aggregated_jobs

    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    wheel = jobs["wheel-fresh-resolution"]
    names = [
        wheel["name"].replace("${{ matrix.python-version }}", version)
        for version in wheel["strategy"]["matrix"]["python-version"]
    ]
    others = [{"name": job} for job in AGGREGATED_JOBS if job != "Wheel Smoke"]
    legacy = {"name": "Wheel Smoke (unlocked resolution)"}
    matrix = [{"name": name} for name in names]
    assert missing_aggregated_jobs([*others, legacy]) == []
    assert missing_aggregated_jobs([*others, *matrix]) == []
    for i, omitted in enumerate(names):
        partial = matrix[:i] + matrix[i + 1 :]
        assert missing_aggregated_jobs([*others, *partial]) == [omitted]
    reruns = [*others, legacy, matrix[0], matrix[0], {"context": names[0]}]
    assert missing_aggregated_jobs(reruns) == names[1:]


def test_unit_suite_jobs_use_dist_load_and_only_the_both_cells_run_in_eighths() -> None:
    workflows_dir = WORKFLOW.parent
    ci_jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    sonar_jobs = yaml.safe_load(
        (workflows_dir / "sonarcloud.yml").read_text(encoding="utf-8")
    )["jobs"]

    xdist_steps = [
        (f"{wf}:{job_name}", step.get("run", ""))
        for wf, jobs in (("ci", ci_jobs), ("sonarcloud", sonar_jobs))
        for job_name, job in jobs.items()
        for step in job.get("steps", [])
        if "pytest -n " in (step.get("run") or "")
    ]
    assert len(xdist_steps) == 6
    limited = [script for _, script in xdist_steps if "pytest -n auto" not in script]
    assert len(limited) == 1
    assert (
        "pytest -n ${{ matrix.os == 'windows-latest' && "
        "startsWith(matrix.runner, 'cgr-aci-') && 3 || 'auto' }}" in limited[0]
    )
    for name, script in xdist_steps:
        assert "--dist=load" in script, (
            f"{name} must pass --dist=load so xdist loadgroup cannot deadlock on worker crashes"
        )

    matrix = ci_jobs["test-unit"]["strategy"]["matrix"]
    assert matrix["shard"] == ["1/4", "2/4", "3/4", "4/4"]
    assert matrix["exclude"] == [{"os": HOSTED, "python-version": "3.13"}]
    both = [cell for cell in matrix["include"] if cell.get("engine-mode") == "both"]
    assert both == _both_cells(ci_jobs["lint"]["runs-on"])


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
            if workflow == "cflite_pr" and name == "fuzzing":
                _assert_vm_route(job["runs-on"])
                continue
            if name not in expected:
                assert job["runs-on"] == (
                    HOSTED_SCAN if workflow == "sonarcloud" else HOSTED
                )
                continue
            assert "secrets." not in str(job)
            permissions = job.get("permissions", config["permissions"])
            writes = {k for k, v in permissions.items() if v == "write"}
            assert writes == ({"security-events"} if workflow == "codeql" else set())


def _assert_vm_route(route: str, *, arm: bool = False) -> None:
    assert "vars.CI_DOCKER_POOL == 'cgr-aci-docker'" in route
    assert "github.actor == github.repository_owner" in route
    assert "github.event.pull_request.head.repo.full_name == github.repository" in route
    assert "github.ref_type != 'tag'" in route
    assert "github.run_id, github.run_attempt" in route
    assert ("cgr-aci-{0}-a{1}" if arm else "cgr-aci-{0}-d{1}") in route
    assert f"|| '{HOSTED_SCAN if arm else HOSTED}'" in route
    if "'schedule'" in route:
        assert (
            "github.event_name == 'schedule' && github.ref == 'refs/heads/main'"
            in route
        )


def test_docker_jobs_keep_release_and_persistent_tokens_off_vms() -> None:
    for name in (
        "docker-publish",
        "osv-scanner",
        "cflite_build",
        "cflite_cron",
        "cflite_batch",
        "cflite_pr",
    ):
        jobs = yaml.safe_load(
            WORKFLOW.with_name(name + ".yml").read_text(encoding="utf-8")
        )["jobs"]
        for job_id, job in jobs.items():
            if job_id == "build-and-push":
                assert job["runs-on"] == HOSTED
                continue
            if name == "cflite_pr" and job_id != "fuzzing":
                continue
            route = job["with"]["runs-on"] if name == "osv-scanner" else job["runs-on"]
            _assert_vm_route(route)
            assert "secrets." not in str(job).replace("secrets.GITHUB_TOKEN", "")
            assert all(
                key == "security-events" or permission != "write"
                for key, permission in job.get("permissions", {}).items()
            )


def test_only_integration_reports_are_sent_to_hosted_upload() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    upload = next(
        step
        for step in jobs["test-integration"]["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert upload["with"]["path"] == "coverage.xml"
    assert upload["with"]["name"] == "integration-coverage-${{ strategy.job-index }}"
    steps = jobs["integration-coverage"]["steps"]
    assert steps[1]["with"] == {
        "pattern": "integration-coverage-*",
        "path": "${{ runner.temp }}/reports",
    }
    assert steps[2]["with"]["disable_search"] is True


def test_native_alpine_runners_exclude_release_builds() -> None:
    jobs = yaml.safe_load(
        WORKFLOW.with_name("rust-wheels.yml").read_text(encoding="utf-8")
    )["jobs"]
    targets = jobs["test-musl"]["strategy"]["matrix"]["include"]
    assert {row["arch"] for row in targets} == {"aarch64", "x86_64"}
    for row in targets:
        _assert_vm_route(row["os"], arm=row["arch"] == "aarch64")
        assert "github.workflow == 'Rust Wheels' && !inputs.ref" in row["os"]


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
        assert [item["os"] for item in matrix if "runner" in item] == [HOSTED, WINDOWS]
        route = next(item["runner"] for item in matrix if "runner" in item)
        windows = next(item["runner"] for item in matrix if item["os"] == WINDOWS)
        assert windows == _windows_route(route)
        assert "secrets." not in str(jobs[job])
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
            assert jobs["windows"]["runs-on"] == windows
            assert "secrets." not in str(jobs["windows"])
            assert jobs["test-musl"]["runs-on"] == "${{ matrix.os }}"
        else:
            assert jobs["build"]["permissions"] == {"contents": "read"}
            assert jobs["sign-release"]["runs-on"] == HOSTED
            assert "gh release upload" not in str(jobs["build"])


def test_windows_pool_is_opt_in_and_limited_to_read_only_jobs() -> None:
    expected = {
        "ci": {"test-unit"},
        "build-binaries": {"build"},
        "rust-wheels": {"windows", "test"},
    }
    for workflow, names in expected.items():
        path = WORKFLOW.with_name(f"{workflow}.yml")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        routed = {
            name: job
            for name, job in config["jobs"].items()
            if "CI_WINDOWS_POOL" in str(job)
        }
        assert set(routed) == names
        for job in routed.values():
            permissions = job.get("permissions", config["permissions"])
            assert permissions == {"contents": "read"}
            if "strategy" in job:
                matrix = job["strategy"]["matrix"]["include"]
                route = next(row["runner"] for row in matrix if row["os"] == WINDOWS)
            else:
                route = job["runs-on"]
            assert "vars.CI_WINDOWS_POOL == 'cgr-aci-win'" in route
            assert (
                "format('cgr-aci-{0}-w{1}', github.run_id, github.run_attempt)" in route
            )
            assert f"|| '{WINDOWS}'" in route
            assert "CI_LINUX_POOL" not in route


def test_windows_cache_parity_stays_in_the_required_unit_matrix() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    unit = jobs["test-unit"]
    assert "test-unit" in jobs["all-checks-pass"]["needs"]
    assert unit["env"]["WINDOWS_CACHE_CASE"] == (
        "codebase_rag/tests/test_engine_change_detection.py::"
        "test_a_cache_written_by_either_is_the_other_s_byte_for_byte"
    )
    rows = unit["strategy"]["matrix"]["include"]
    hosted = [row for row in rows if row.get("shard") == "platform"]
    assert hosted == [
        {
            "os": WINDOWS,
            "python-version": version,
            "engine-mode": engine,
            "shard": "platform",
        }
        for version, engine in (("3.12", "python"), ("3.13", "rust"))
    ]
    steps = {step["name"]: step for step in unit["steps"]}
    other = steps["Run unit tests (parallel, no coverage)"]
    assert "matrix.shard != 'platform'" in other["if"]
    hosted_step = steps["Check Windows timestamps and process startup"]
    assert hosted_step["if"] == "matrix.shard == 'platform'"
    assert (
        "pytest --tb=short --engine-mode ${{ matrix.engine-mode }}"
        in hosted_step["run"]
    )
    assert unit["env"]["WINDOWS_PROBE_CASE"] == (
        "codebase_rag/tests/test_stack_mgclient_child.py::"
        "test_real_probe_child_frozen_entrypoint_and_refusing_memgraph"
    )
    assert unit["env"]["WINDOWS_IMPORT_CASE"] == (
        "codebase_rag/tests/test_cli_startup_imports.py::"
        "test_embedder_and_vector_store_defer_heavy_ml_and_backend_imports"
    )
    assert unit["env"]["WINDOWS_SEARCH_CASE"] == (
        "codebase_rag/tests/test_mcp_read_traversal_diagnostics.py::TestFindFilesAndSearchText::"
        "test_find_files_and_search_text_respect_ignores_and_secrets"
    )
    assert unit["env"]["WINDOWS_REGEX_CASE"] == (
        "codebase_rag/tests/test_mcp_read_traversal_diagnostics.py::TestDiagnosticsReviewEdgeCases::"
        "test_regex_worker_isolates_checkout_imports_and_supports_frozen_entry_point"
    )
    assert unit["env"]["WINDOWS_FRAME_CASE"] == (
        "codebase_rag/tests/test_engine_merge.py::"
        "test_every_existing_hand_off_and_naming_test_agrees_with_the_frame"
    )
    cases = (
        "WINDOWS_CACHE_CASE",
        "WINDOWS_PROBE_CASE",
        "WINDOWS_IMPORT_CASE",
        "WINDOWS_SEARCH_CASE",
        "WINDOWS_REGEX_CASE",
        "WINDOWS_FRAME_CASE",
    )
    assert other["run"].count("--deselect") == len(cases)
    for key in cases:
        assert (
            "matrix.os == 'windows-latest' && format('--deselect={0}', env." + key + ")"
            in other["run"]
        )
        assert hosted_step["run"].count("${{ env." + key + " }}") == 1


def test_a_crash_leaves_a_traceback_in_linux_unit_tests_only() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    # Windows' handler also reports exceptions that the code goes on to handle.
    assert jobs["test-unit"]["env"]["PYTHONFAULTHANDLER"] == (
        f"${{{{ matrix.os == '{HOSTED}' && '1' || '' }}}}"
    )
