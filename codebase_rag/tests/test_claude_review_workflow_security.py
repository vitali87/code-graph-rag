"""Security invariants for `.github/workflows/claude-code-review.yml`."""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW_PATH = (
    Path(__file__).resolve().parents[2]
    / ".github"
    / "workflows"
    / "claude-code-review.yml"
)


def _load_workflow() -> dict[str, object]:
    loaded = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_claude_review_workflow_drops_oidc_and_restricts_tools() -> None:
    workflow = _load_workflow()
    assert workflow.get("permissions") == {}

    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    job = jobs["claude-review"]
    assert isinstance(job, dict)

    condition = str(job.get("if", ""))
    assert "head.repo.full_name == github.repository" in condition

    perms = job.get("permissions")
    assert isinstance(perms, dict)
    assert "id-token" not in perms
    assert perms.get("contents") == "read"
    assert perms.get("pull-requests") == "write"

    steps = job.get("steps")
    assert isinstance(steps, list)
    review_steps = [
        step
        for step in steps
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("anthropics/claude-code-action@")
    ]
    assert len(review_steps) == 1
    with_block = review_steps[0].get("with")
    assert isinstance(with_block, dict)
    assert with_block.get("github_token") == "${{ secrets.GITHUB_TOKEN }}"

    claude_args = str(with_block.get("claude_args", ""))
    assert "--allowedTools" in claude_args
    for allowed_tool in (
        "Read",
        "Glob",
        "Grep",
        "mcp__github__get_pull_request",
        "mcp__github__get_pull_request_files",
        "mcp__github__get_pull_request_diff",
        "mcp__github__add_issue_comment",
        "mcp__github_inline_comment__create_inline_comment",
    ):
        assert allowed_tool in claude_args
    assert "merge_pull_request" not in claude_args
    assert "create_and_submit_pull_request_review" not in claude_args

    assert "--disallowedTools" in claude_args
    for tool in ("Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch"):
        assert tool in claude_args
