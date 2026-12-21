"""Pull requests exercise the release Dockerfile without publishing (#3560)."""

from pathlib import Path

import yaml

_WORKFLOW = ".github/workflows/docker-publish.yml"
_CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / _WORKFLOW).read_text(encoding="utf-8")
)
_EVENTS = _CONFIG[True]  # PyYAML's YAML 1.1 loader reads unquoted on as True.
_JOBS = _CONFIG["jobs"]


def test_image_inputs_trigger_a_read_only_pull_request_build() -> None:
    assert {
        "Dockerfile",
        ".dockerignore",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "rust/cgr_graph_rs/**",
        "scripts/distrust_ca_roots.sh",
        _WORKFLOW,
    } <= set(_EVENTS["pull_request"]["paths"])
    job = _JOBS["build-pr"]
    assert job["if"] == "github.event_name == 'pull_request'"
    assert job["permissions"] == {"contents": "read"}
    checkout, setup, build = job["steps"]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["persist-credentials"] is False
    assert setup["uses"].startswith("docker/setup-buildx-action@")
    assert build["uses"].startswith("docker/build-push-action@")
    assert build["with"] == {"context": ".", "platforms": "linux/amd64", "push": False}
    assert not job.get("continue-on-error")
    assert not build.get("continue-on-error")
    assert "secrets." not in str(job)


def test_only_release_events_and_manual_runs_can_publish_an_image() -> None:
    assert _EVENTS["release"]["types"] == ["published"]
    assert _EVENTS["push"]["tags"] == ["v*"]
    assert "workflow_dispatch" in _EVENTS
    publish = _JOBS["build-and-push"]
    assert publish["if"] == "github.event_name != 'pull_request'"
    steps = publish["steps"]
    assert any("require_green_ci.py" in step.get("run", "") for step in steps)
    assert any(
        step.get("uses", "").startswith("docker/login-action@") for step in steps
    )
    build = next(
        step
        for step in steps
        if step.get("uses", "").startswith("docker/build-push-action@")
    )
    assert build["with"]["push"] is True
    assert build["with"]["platforms"] == "linux/amd64,linux/arm64"
    assert build["with"]["sbom"] is True
    assert steps[-1]["with"]["push-to-registry"] is True
