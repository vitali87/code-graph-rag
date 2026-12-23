"""Every workflow that runs the unit suite must cache the embedding model.

`sonarcloud.yml` runs the same `pytest -m "not integration"` as `ci.yml`, so a
fix applied to only one of them leaves the other downloading weights mid-suite
(issue #1092) — which is exactly how it failed on PR #1113.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from codebase_rag.utils import dependencies

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"


UNIT_SUITE_MARKER = 'pytest -n auto -m "not integration"'
EMBEDDING_MODEL = "microsoft/unixcoder-base"


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml")])


def _step_script(step: dict) -> str:
    return step.get("run", "") or ""


def _installs_semantic_extra(steps: list[dict]) -> bool:
    # Only a job that installs the semantic extra can reach the hub: without
    # sentence-transformers the embedding tests importorskip, so the
    # base-install job (issue #1410) has nothing to prefetch or cache and
    # could not even run the huggingface_hub prefetch script.
    return any("--extra semantic" in _step_script(step) for step in steps)


def _jobs_running_the_unit_suite() -> list[tuple[str, str, list[dict]]]:
    found = []
    for path in _workflow_files():
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in (workflow.get("jobs") or {}).items():
            steps = job.get("steps") or []
            if any(
                UNIT_SUITE_MARKER in _step_script(step) for step in steps
            ) and _installs_semantic_extra(steps):
                found.append((path.name, job_name, steps))
    return found


def _steps_for(workflow: str, job: str) -> list[dict]:
    return next(
        steps
        for name, job_name, steps in _jobs_running_the_unit_suite()
        if name == workflow and job_name == job
    )


@pytest.mark.parametrize(
    ("workflow", "job"),
    [(w, j) for w, j, _ in _jobs_running_the_unit_suite()],
)
def test_unit_suite_jobs_prefetch_this_model_before_pytest(
    workflow: str, job: str
) -> None:
    steps = _steps_for(workflow, job)
    prefetch_at = [
        index
        for index, step in enumerate(steps)
        if f'snapshot_download("{EMBEDDING_MODEL}")' in _step_script(step)
        or f"snapshot_download('{EMBEDDING_MODEL}')" in _step_script(step)
    ]
    pytest_at = [
        index
        for index, step in enumerate(steps)
        if UNIT_SUITE_MARKER in _step_script(step)
    ]

    assert prefetch_at, (
        f"{workflow}:{job} does not prefetch {EMBEDDING_MODEL}, so a hub "
        "failure surfaces mid-pytest instead of in a named step"
    )
    assert min(prefetch_at) < min(pytest_at), (
        f"{workflow}:{job} prefetches after running the suite, which defeats it"
    )


@pytest.mark.parametrize(
    ("workflow", "job"),
    [(w, j) for w, j, _ in _jobs_running_the_unit_suite()],
)
def test_unit_suite_jobs_check_local_cache_before_downloading(
    workflow: str, job: str
) -> None:
    steps = _steps_for(workflow, job)
    scripts = [
        _step_script(step)
        for step in steps
        if f'snapshot_download("{EMBEDDING_MODEL}")' in _step_script(step)
        or f"snapshot_download('{EMBEDDING_MODEL}')" in _step_script(step)
    ]
    assert scripts, f"{workflow}:{job} has no prefetch step"
    script = scripts[0]
    probe_pos = script.find("has_local_embedding_weights()")
    download_pos = script.find("snapshot_download(")
    assert probe_pos != -1, (
        f"{workflow}:{job} calls snapshot_download without checking "
        "has_local_embedding_weights() first, hitting HuggingFace on warm caches"
    )
    assert probe_pos < download_pos, (
        f"{workflow}:{job} checks local weights after snapshot_download"
    )


@pytest.mark.parametrize(
    ("workflow", "job"),
    [(w, j) for w, j, _ in _jobs_running_the_unit_suite()],
)
def test_unit_suite_jobs_write_hf_cache_only_on_main_and_jitter_retries(
    workflow: str, job: str
) -> None:
    steps = _steps_for(workflow, job)
    hf_cache_steps = [
        step
        for step in steps
        if (step.get("with") or {}).get("path") == "~/.cache/huggingface"
    ]
    save_steps = [
        step
        for step in hf_cache_steps
        if step.get("uses", "").startswith("actions/cache@")
    ]
    restore_steps = [
        step
        for step in hf_cache_steps
        if step.get("uses", "").startswith("actions/cache/restore@")
    ]
    assert len(save_steps) == 1, f"{workflow}:{job} must have one main cache save step"
    assert save_steps[0].get("if") == "github.ref == 'refs/heads/main'", (
        f"{workflow}:{job} saves unshareable per-PR HuggingFace caches that evict main's cache"
    )
    assert len(restore_steps) == 1, (
        f"{workflow}:{job} must restore main's HuggingFace cache on non-main refs"
    )
    assert restore_steps[0].get("if") == "github.ref != 'refs/heads/main'"
    assert (
        save_steps[0]["with"]["key"]
        == restore_steps[0]["with"]["key"]
        == "hf-unixcoder-base-${{ runner.os }}-v1"
    )

    prefetch = next(
        _step_script(step)
        for step in steps
        if f"snapshot_download('{EMBEDDING_MODEL}')" in _step_script(step)
        or f'snapshot_download("{EMBEDDING_MODEL}")' in _step_script(step)
    )
    assert "RANDOM" in prefetch, (
        f"{workflow}:{job} retries HuggingFace in lockstep without jitter"
    )


class TestLocalWeightsProbe:
    """`has_local_embedding_weights()` must answer without touching the network.

    In CI the weights are prefetched, so the negative branches never execute
    there; they are exercised here explicitly.
    """

    def test_false_when_ml_dependencies_are_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dependencies, "has_torch", lambda: False)

        assert dependencies.has_local_embedding_weights() is False

    def test_true_when_every_artifact_resolves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        transformers = pytest.importorskip("transformers")
        monkeypatch.setattr(dependencies, "has_torch", lambda: True)
        monkeypatch.setattr(dependencies, "has_transformers", lambda: True)
        for name in ("AutoConfig", "AutoTokenizer", "AutoModel"):
            monkeypatch.setattr(
                getattr(transformers, name),
                "from_pretrained",
                lambda *_a, **_k: object(),
            )

        assert dependencies.has_local_embedding_weights() is True

    def test_the_probe_never_asks_the_network(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Every resolution must pass local_files_only, or the probe becomes the
        # very download it exists to prevent.
        transformers = pytest.importorskip("transformers")
        monkeypatch.setattr(dependencies, "has_torch", lambda: True)
        monkeypatch.setattr(dependencies, "has_transformers", lambda: True)
        seen: list[dict[str, object]] = []

        def _record(*_args: object, **kwargs: object) -> object:
            seen.append(kwargs)
            return object()

        for name in ("AutoConfig", "AutoTokenizer", "AutoModel"):
            monkeypatch.setattr(getattr(transformers, name), "from_pretrained", _record)

        dependencies.has_local_embedding_weights()

        assert len(seen) == 3
        assert all(kwargs.get("local_files_only") is True for kwargs in seen), seen
