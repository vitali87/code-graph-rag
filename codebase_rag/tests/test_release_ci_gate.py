import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TypedDict

import pytest
import yaml

from codebase_rag import constants as cs
from codebase_rag.tests.time_bounds import STEP_TIMEOUT_S

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "version-bump.yml"
)
REPO = "vitali87/code-graph-rag"
SHA = "58670b840701c5c4212ee20d622705548da1c164"
WORKFLOW_ID = 229278790
GATE_NAME = "Require successful CI for the release source"
RELEASE_PUSHED = (
    "steps.decide.outputs.release == 'true' && steps.commit.outputs.pushed == 'true'"
)
STUBS = r"""
git() {
  if [[ "$*" == 'rev-parse HEAD^' ]]; then
    printf '%s\n' "$PARENT_SHA"
  else
    printf 'git: %s\n' "$*"
  fi
}
gh() {
  if [[ "$1" == api &&
        "$2" == "repos/$GITHUB_REPOSITORY/actions/workflows/ci.yml" &&
        "$3" == --jq ]]; then
    printf '%s\n' "$GH_WORKFLOW" | jq "$4" || return
    return "${GH_WORKFLOW_EXIT:-0}"
  fi
  if [[ "$1" != api || "$2" != --paginate || "$3" != --slurp ||
        "$4" != "repos/$GITHUB_REPOSITORY/actions/workflows/$EXPECTED_WORKFLOW_ID/runs?head_sha=$GITHUB_SHA&event=push&branch=main&per_page=100" ]]; then
    echo 'Unexpected gh invocation' >&2
    return 97
  fi
  printf '%s\n' "$GH_PAGES"
  return "${GH_RUNS_EXIT:-0}"
}
sleep() {
  printf 'wait: %s\n' "$*"
  GH_PAGES="${GH_NEXT_PAGES:-$GH_PAGES}"
}
"""


class Repository(TypedDict):
    full_name: str


class WorkflowRun(TypedDict, total=False):
    id: int
    workflow_id: int
    run_attempt: int
    name: str
    path: str
    head_sha: str
    head_branch: str
    head_repository: Repository | None
    repository: Repository | None
    status: str
    conclusion: str | None
    event: str


class Step(TypedDict, total=False):
    name: str
    run: str
    env: dict[str, str | int]


def _make_ci_run(**updates: str | int | None | Repository) -> WorkflowRun:
    run = WorkflowRun(
        id=34741154226,
        workflow_id=WORKFLOW_ID,
        run_attempt=1,
        name="CI",
        path=".github/workflows/ci.yml",
        head_sha=SHA,
        head_branch="main",
        head_repository=Repository(full_name=REPO),
        repository=Repository(full_name=REPO),
        status="completed",
        conclusion="success",
        event="push",
    )
    run.update(updates)
    return run


def _pages(*runs: list[WorkflowRun]) -> str:
    count = sum(map(len, runs))
    return json.dumps([dict(total_count=count, workflow_runs=page) for page in runs])


def _steps() -> list[Step]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["bump-version"][
        "steps"
    ]


MARKER = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["env"][
    "DEFERRED_RELEASE_MARKER"
]
COUNT_MARKER = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["env"][
    "MERGE_COUNT_MARKER"
]


def _execute(
    pages: str,
    *,
    release: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if bash is None or shutil.which("jq") is None:
        pytest.skip("the Ubuntu workflow requires bash and jq")
    steps = _steps()
    names = [step["name"] for step in steps]
    scripts = []
    for step in steps[
        names.index("Commit version bump") : names.index("Create git tag") + 1
    ]:
        condition = step.get("if")
        if condition == RELEASE_PUSHED and not release:
            continue
        assert condition in {
            "steps.check_manual.outputs.skip == 'false'",
            "steps.commit.outputs.pushed == 'true'",
            RELEASE_PUSHED,
        }
        assert "${{" not in step["run"]
        script = "(\n" + step["run"] + "\n)\n"
        if step["name"] == GATE_NAME:
            # continue-on-error, as GitHub runs it: the gate's failure is
            # recorded as its outcome rather than ending the job. Not `if (…)`
            # or `|| …`: bash ignores `set -e` inside a subshell used as a
            # condition, so the gate's own error handling would stop working.
            script = (
                "set +e\n"
                + script
                + "gate_status=$?\n"
                + "set -e\n"
                + "CI_GATE=failure\n"
                + 'if [ "$gate_status" -eq 0 ]; then CI_GATE=success; fi\n'
            )
        scripts.append(script)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        return subprocess.run(
            [
                bash,
                "--noprofile",
                "--norc",
                "-e",
                "-o",
                "pipefail",
                "-c",
                STUBS + "\n".join(scripts),
            ],
            cwd=tmp_dir,
            env={
                **os.environ,
                "GITHUB_REPOSITORY": REPO,
                "GITHUB_REF": "refs/heads/main",
                "GITHUB_SHA": SHA,
                "GITHUB_TOKEN": "unused-test-token",
                "PARENT_SHA": SHA,
                "EXPECTED_WORKFLOW_ID": str(WORKFLOW_ID),
                "CI_WAIT_ATTEMPTS": "2",
                "GH_WORKFLOW": json.dumps(
                    dict(
                        id=WORKFLOW_ID,
                        name="CI",
                        path=".github/workflows/ci.yml",
                        state="active",
                    )
                ),
                "GH_PAGES": pages,
                "GH_RUNS_EXIT": "0",
                "GH_WORKFLOW_EXIT": "0",
                "GH_NEXT_PAGES": "",
                "NEW_VERSION": "0.0.951",
                "RELEASE": str(release).lower(),
                "CI_GATE": "skipped",
                "DEFERRED_RELEASE_MARKER": MARKER,
                "MERGE_COUNT_MARKER": COUNT_MARKER,
                "MERGE_COUNT": "",
                "MERGE_COUNT_FROM": "",
                "GITHUB_OUTPUT": "github_output",
                "GITHUB_STEP_SUMMARY": "github_step_summary",
                **(env or {}),
            },
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=STEP_TIMEOUT_S,
        )


def _assert_deferred(result: subprocess.CompletedProcess[str]) -> None:
    """The bump keeps its tag, pushed over GITHUB_TOKEN so nothing publishes;
    only the release waits for a bump whose CI is proven. The annotation is
    what keeps that release due on the next run."""
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "git: commit --allow-empty -m chore: bump version to 0.0.951" in result.stdout
    )
    assert "git: push\n" in result.stdout
    assert (
        f"git: tag -a v0.0.951 -m {MARKER}: CI is not proven for {SHA}" in result.stdout
    )
    assert (
        f"git: push https://x-access-token:unused-test-token@github.com/{REPO}.git"
        " v0.0.951"
    ) in result.stdout
    assert "git: push origin v" not in result.stdout
    assert "::warning::CI is not proven" in result.stdout


def test_successful_ci_releases_the_pushed_bump() -> None:
    result = _execute(_pages([_make_ci_run()]))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "git: tag v0.0.951\n" in result.stdout
    assert "git: push origin v0.0.951" in result.stdout
    assert "git: push https://x-access-token:" not in result.stdout
    assert "::warning::" not in result.stdout
    assert "wait:" not in result.stdout


@pytest.mark.parametrize("name", ["Continuous integration", None])
def test_workflow_display_name_does_not_affect_identity(name: str | None) -> None:
    workflow = dict(id=WORKFLOW_ID, path=".github/workflows/ci.yml", state="active")
    if name is not None:
        workflow["name"] = name
    run = _make_ci_run()
    run.pop("name")
    result = _execute(_pages([run]), env={"GH_WORKFLOW": json.dumps(workflow)})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "git: push origin v0.0.951" in result.stdout


def test_interim_tag_does_not_wait_for_ci() -> None:
    result = _execute(_pages([]), release=False, env={"GH_RUNS_EXIT": "1"})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "git: tag v0.0.951\n" in result.stdout
    assert "git: push https://x-access-token:" in result.stdout
    assert "::warning::" not in result.stdout
    assert "wait:" not in result.stdout


@pytest.mark.parametrize(
    "conclusion",
    [
        "failure",
        "cancelled",
        "timed_out",
        "skipped",
        "neutral",
        "action_required",
        "stale",
        None,
    ],
)
def test_unsuccessful_ci_tags_the_bump_without_a_release(
    conclusion: str | None,
) -> None:
    _assert_deferred(_execute(_pages([_make_ci_run(conclusion=conclusion)])))


@pytest.mark.parametrize(
    "status", ["queued", "in_progress", "pending", "waiting", "requested"]
)
def test_unfinished_ci_cannot_release(status: str) -> None:
    _assert_deferred(_execute(_pages([_make_ci_run(status=status, conclusion=None)])))


@pytest.mark.parametrize(
    "initial", [[], [_make_ci_run(status="queued", conclusion=None)]]
)
def test_delayed_ci_can_finish_successfully(initial: list[WorkflowRun]) -> None:
    result = _execute(_pages(initial), env={"GH_NEXT_PAGES": _pages([_make_ci_run()])})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "wait: 30" in result.stdout
    assert "git: push origin v0.0.951" in result.stdout


def test_no_run_times_out_into_an_interim_tag() -> None:
    result = _execute(_pages([]))

    _assert_deferred(result)
    assert "Timed out" in result.stdout


@pytest.mark.parametrize(
    "run",
    [
        _make_ci_run(head_sha="a" * 40),
        _make_ci_run(head_branch="feature"),
        _make_ci_run(
            head_repository=Repository(full_name="contributor/code-graph-rag")
        ),
        _make_ci_run(repository=Repository(full_name="contributor/code-graph-rag")),
        _make_ci_run(event="pull_request"),
        _make_ci_run(event="workflow_dispatch"),
        _make_ci_run(path=".github/workflows/unrelated.yml"),
        _make_ci_run(workflow_id=WORKFLOW_ID + 1),
    ],
    ids=[
        "sha",
        "branch",
        "head-repo",
        "run-repo",
        "pr",
        "dispatch",
        "path",
        "workflow",
    ],
)
def test_unrelated_green_run_is_not_release_evidence(run: WorkflowRun) -> None:
    _assert_deferred(_execute(_pages([run])))


@pytest.mark.parametrize(
    "field",
    [
        "head_sha",
        "head_branch",
        "head_repository",
        "repository",
        "event",
        "path",
        "workflow_id",
        "id",
        "run_attempt",
    ],
)
def test_missing_run_identity_fails_closed(field: str) -> None:
    run = _make_ci_run()
    run.pop(field)

    _assert_deferred(_execute(_pages([run])))


@pytest.mark.parametrize(
    "status, conclusion", [("completed", "failure"), ("in_progress", None)]
)
@pytest.mark.parametrize("rerun", [False, True])
@pytest.mark.parametrize("newer_first", [False, True])
def test_newer_run_or_attempt_overrides_old_success(
    status: str, conclusion: str | None, rerun: bool, newer_first: bool
) -> None:
    newer = _make_ci_run(
        id=34741154226 if rerun else 34741154227,
        run_attempt=2 if rerun else 1,
        status=status,
        conclusion=conclusion,
    )

    pages = [[newer], [_make_ci_run()]]
    if not newer_first:
        pages.reverse()
    _assert_deferred(_execute(_pages(*pages)))


def test_success_on_later_page_is_accepted() -> None:
    result = _execute(_pages([_make_ci_run(head_sha="b" * 40)], [_make_ci_run()]))

    assert result.returncode == 0, result.stdout + result.stderr


def test_successful_rerun_supersedes_old_failure() -> None:
    result = _execute(
        _pages([_make_ci_run(conclusion="failure")], [_make_ci_run(run_attempt=2)])
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_ci_that_fails_after_waiting_defers_the_release() -> None:
    result = _execute(
        _pages([_make_ci_run(status="in_progress", conclusion=None)]),
        env={"GH_NEXT_PAGES": _pages([_make_ci_run(conclusion="failure")])},
    )

    _assert_deferred(result)
    assert "wait: 30" in result.stdout


def test_incomplete_pagination_cannot_authorize_a_release() -> None:
    pages = json.dumps([dict(total_count=2, workflow_runs=[_make_ci_run()])])

    result = _execute(pages)

    _assert_deferred(result)
    assert (
        f"::error::Could not validate complete CI run evidence for {SHA}"
        in result.stdout
    )
    assert "Incomplete CI workflow runs response" in result.stderr


@pytest.mark.parametrize("field", ["GH_WORKFLOW_EXIT", "GH_RUNS_EXIT"])
def test_api_failure_cannot_authorize_a_release_even_with_success_output(
    field: str,
) -> None:
    _assert_deferred(_execute(_pages([_make_ci_run()]), env={field: "1"}))


@pytest.mark.parametrize(
    "pages",
    [
        "broken json",
        "null",
        "[]",
        "{}",
        '[{"message":"Forbidden"}]',
        '[{"workflow_runs":null}]',
    ],
)
def test_malformed_responses_fail_closed(pages: str) -> None:
    result = _execute(pages)

    _assert_deferred(result)
    assert (
        f"::error::Could not validate complete CI run evidence for {SHA}"
        in result.stdout
    )
    assert "jq:" in result.stderr


@pytest.mark.parametrize(
    "workflow",
    [
        dict(
            id=WORKFLOW_ID,
            name="CI",
            path=".github/workflows/other.yml",
            state="active",
        ),
        dict(
            id=WORKFLOW_ID,
            name="CI",
            path=".github/workflows/ci.yml",
            state="disabled_manually",
        ),
        dict(id=None, name="CI", path=".github/workflows/ci.yml", state="active"),
    ],
)
def test_workflow_identity_must_be_verified(
    workflow: dict[str, str | int | None],
) -> None:
    _assert_deferred(
        _execute(_pages([_make_ci_run()]), env={"GH_WORKFLOW": json.dumps(workflow)})
    )


@pytest.mark.parametrize(
    "env", [{"PARENT_SHA": "b" * 40}, {"GITHUB_REF": "refs/heads/feature"}]
)
def test_release_source_must_be_the_bump_parent_on_main(env: dict[str, str]) -> None:
    _assert_deferred(_execute(_pages([_make_ci_run()]), env=env))


def test_gate_is_required_between_bump_push_and_release_side_effects() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = workflow["jobs"]["bump-version"]
    steps = job["steps"]
    names = [step["name"] for step in steps]
    gate = steps[names.index(GATE_NAME)]
    tag = steps[names.index("Create git tag")]
    release = steps[names.index("Create release")]

    assert names.index("Commit version bump") < names.index(GATE_NAME)
    assert (
        names.index(GATE_NAME)
        < names.index("Create git tag")
        < names.index("Create release")
    )
    assert gate["if"] == RELEASE_PUSHED
    # The gate's failure must defer the release, not end the job before the
    # tag: _execute stands in for continue-on-error with the CI_GATE variable,
    # so the tag step has to read exactly that outcome.
    assert gate["continue-on-error"] is True
    assert gate["id"] == "ci_gate"
    assert tag["if"] == "steps.commit.outputs.pushed == 'true'"
    assert tag["env"]["CI_GATE"] == "${{ steps.ci_gate.outcome }}"
    # A release the gate did not pass goes up as a draft, which publishes
    # nothing; the tests below cover the draft.
    assert release["if"] == RELEASE_PUSHED
    assert release["env"]["CI_GATE"] == "${{ steps.ci_gate.outcome }}"
    assert gate["timeout-minutes"] == 50
    assert gate["env"]["CI_WAIT_ATTEMPTS"] == 90
    assert job["timeout-minutes"] >= 90
    assert job["permissions"]["actions"] == "read"
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "workflow_run" not in workflow.get("on", workflow.get(True, {}))


# gh lists the drafts from a fixture through the real jq, so the filter that
# picks which ones to delete is exercised too. jq on Windows ends each line
# with CRLF, which gh on the Ubuntu runner never does: left in, the CR sticks
# to the tag name and the step deletes its own draft as an older one.
RELEASE_STUBS = r"""
gh() {
  printf 'gh %s\n' "$*" >> calls
  case "$1 $2" in
    "release create" | "api -X") return 0 ;;
    "api repos/$GITHUB_REPOSITORY/releases?per_page=100") jq -r "$4" releases.json | tr -d '\r' ;;
    *) return 1 ;;
  esac
}
"""
BOT = "github-actions[bot]"


def _release(
    release_id: int, tag: str, *, draft: bool = True, author: str = BOT
) -> dict[str, int | str | bool | dict[str, str]]:
    return {
        "id": release_id,
        "tag_name": tag,
        "draft": draft,
        "author": {"login": author},
    }


def _create_release(
    tmp_path: Path, gate: str, releases: list
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bash = shutil.which("bash")
    if bash is None or shutil.which("jq") is None:
        pytest.skip("the Ubuntu workflow requires bash and jq")
    (tmp_path / "notes.md").write_text("notes\n", encoding="utf-8")
    (tmp_path / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    step = next(step for step in _steps() if step["name"] == "Create release")
    result = subprocess.run(
        [
            bash,
            "--noprofile",
            "--norc",
            "-e",
            "-c",
            RELEASE_STUBS + step["run"].replace("/tmp/", "./"),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_REPOSITORY": REPO,
            "NEW_VERSION": "0.0.951",
            "CI_GATE": gate,
        },
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
        timeout=STEP_TIMEOUT_S,
    )
    calls = (tmp_path / "calls").read_text(encoding="utf-8").splitlines()
    return result, calls


@pytest.mark.parametrize("gate, draft", [("success", "false"), ("failure", "true")])
def test_a_release_whose_ci_is_not_proven_is_created_as_a_draft(
    tmp_path: Path, gate: str, draft: str
) -> None:
    result, calls = _create_release(tmp_path, gate, [])

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "gh release create v0.0.951 --title v0.0.951 --notes-file ./body.md"
        f" --verify-tag --draft={draft}"
    ) in calls


def test_a_new_release_deletes_the_drafts_it_supersedes(tmp_path: Path) -> None:
    result, calls = _create_release(
        tmp_path,
        "failure",
        [
            _release(5, "v0.0.950"),
            _release(6, "v0.0.951"),
            _release(4, "v0.0.940", author="vitali87"),
            _release(3, "v0.0.930", draft=False),
        ],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    deleted = [call for call in calls if "-X DELETE" in call]
    # Only the bump job's own older draft: a person's draft, a published
    # release and this version's own draft stay.
    assert deleted == [f"gh api -X DELETE repos/{REPO}/releases/5"]


# A bump that carries a version set by hand records how many merges its tag
# stands for, so the cadence counts those instead of the numbers the version
# skipped (issue #3573).


def test_an_interim_tag_set_by_hand_records_its_merges() -> None:
    result = _execute(
        _pages([]),
        release=False,
        env={"MERGE_COUNT": "3", "MERGE_COUNT_FROM": "v0.0.900"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        f"git: tag -a v0.0.951 -m {COUNT_MARKER}: 3 since v0.0.900\n" in result.stdout
    )
    assert "git: push https://x-access-token:" in result.stdout
    assert "git: push origin v" not in result.stdout


def test_a_release_tag_set_by_hand_stays_plain() -> None:
    # The next count starts after a release, and the publish workflows start
    # from its plain tag as from any other.
    result = _execute(
        _pages([_make_ci_run()]),
        env={"MERGE_COUNT": "3", "MERGE_COUNT_FROM": "v0.0.900"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "git: tag v0.0.951\n" in result.stdout
    assert "git: push origin v0.0.951" in result.stdout


def test_a_deferred_tag_set_by_hand_carries_only_the_deferral() -> None:
    # A deferred release stays due whatever the count reads.
    result = _execute(
        _pages([]), env={"MERGE_COUNT": "3", "MERGE_COUNT_FROM": "v0.0.900"}
    )

    _assert_deferred(result)
    assert COUNT_MARKER not in result.stdout


@pytest.mark.parametrize(
    ("count", "since"),
    [
        ("0", "v0.0.900"),
        ("x", "v0.0.900"),
        ("3; touch pwned", "v0.0.900"),
        ("3\n4", "v0.0.900"),
        ("-1", "v0.0.900"),
        ("3", ""),
        ("3", "main"),
        ("3", "v0.0.900; touch pwned"),
        ("3", "v0.0.900\nv0.0.901"),
    ],
)
def test_a_malformed_merge_count_tags_without_it(
    tmp_path: Path, count: str, since: str
) -> None:
    pwned = str(tmp_path / "pwned")
    result = _execute(
        _pages([]),
        release=False,
        env={
            "MERGE_COUNT": count.replace("pwned", pwned),
            "MERGE_COUNT_FROM": since.replace("pwned", pwned),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "git: tag v0.0.951\n" in result.stdout
    assert "refusing malformed merge count" in result.stdout
    assert not (tmp_path / "pwned").exists()


def test_the_tag_step_reads_the_count_from_decide() -> None:
    steps = _steps()
    tag = next(step for step in steps if step["name"] == "Create git tag")
    assert tag["env"]["MERGE_COUNT"] == "${{ steps.decide.outputs.merge_count }}"
    assert (
        tag["env"]["MERGE_COUNT_FROM"] == "${{ steps.decide.outputs.merge_count_from }}"
    )
