"""Review Markdown against the current files, then apply the exact preview."""

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parsers.document_tier import document_tier_available


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[MCPToolsRegistry]:
    server = MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=MagicMock(), cypher_gen=MagicMock()
    )
    yield server
    server.project_files.close()


def test_authoring_is_an_explicit_writer(registry: MCPToolsRegistry) -> None:
    from codebase_rag import constants as cs

    assert registry.get_tool_handler("author_markdown")
    assert "author_markdown" not in cs.MCP_READ_ONLY_TOOLS


@pytest.fixture
def plans(tmp_path: Path) -> Path:
    if not document_tier_available():
        pytest.skip("requires the Markdown grammar")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/plan.md").write_bytes(
        b"---\r\nscope: API\r\n---\r\n# Payments plan\r\n\r\n- [ ] Ship cards\r\n"
    )
    (tmp_path / "TODO.md").write_text(
        "---\nscope: API\n---\n# TODO\n\n* [ ] Ship cards\n\n"
        "```md\n- [ ] Ship cards\n```\n"
    )
    (tmp_path / "summary.markdown").write_text(
        "---\npurpose: planning\nscope: API\n---\n# Summary\n\n- [ ] Ship refunds\n"
    )
    (tmp_path / "spec.md").write_text(
        "---\nscope: UI\n---\n# Payments plan\n\n- [ ] Ship cards\n"
    )
    return tmp_path


async def test_review_suggests_an_existing_plan_and_shows_shared_tasks(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    result = await registry.author_markdown(
        purpose="plan", scope="api", topic="payments"
    )
    assert result["target"] == "docs/plan.md"
    assert result["related_plans"] == ["summary.markdown"]
    assert result["duplicates"] == [
        {"text": "Ship cards", "locations": ["TODO.md:6", "docs/plan.md:6"]}
    ]
    assert "preview_id" not in result


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.suffix in {".md", ".markdown"}
    }


async def test_declarations_win_inference_and_topic_breaks_ties(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    (plans / "notes.md").write_text("# Design specification\n")
    (plans / "status.md").write_text("# Weekly summary\n")
    (plans / "action.md").write_text("- [ ] Release\n")
    result = await registry.author_markdown()
    by_path = {d["path"]: (d["purpose"], d["declared"]) for d in result["documents"]}
    assert by_path["notes.md"] == ("spec", False)
    assert by_path["status.md"] == ("summary", False)
    assert by_path["action.md"] == ("todo", False)
    assert by_path["summary.markdown"] == ("planning", True)
    assert (await registry.author_markdown(purpose="spec", topic="design"))[
        "target"
    ] == "notes.md"
    assert (await registry.author_markdown(purpose="missing"))["target"] is None


async def test_append_refuses_redundancy_even_when_markers_differ(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    before = _snapshot(plans)
    duplicate = await registry.author_markdown(
        action="append", target="summary.markdown", content="+ [x] SHIP    cards"
    )
    assert duplicate["status"] == "duplicate"
    assert duplicate["files"] == ["TODO.md", "docs/plan.md"]
    assert "preview_id" not in duplicate
    assert _snapshot(plans) == before


async def test_append_to_recommended_plan_needs_exact_approval(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    before = _snapshot(plans)
    run = partial(
        registry.author_markdown, action="append", topic="payments", scope="api"
    )
    line = "- [ ] Add debit cards"
    preview = await run(content=line)
    assert preview["status"] == "preview"
    assert preview["files"] == ["docs/plan.md"]
    token = preview["preview_id"]
    assert "error" in await run(content="Another item", apply_preview=token)
    assert _snapshot(plans) == before
    result = await run(content=line, apply_preview=token)
    assert result["status"] == "applied"
    assert (plans / "docs/plan.md").read_bytes() == (
        before["docs/plan.md"] + b"\r\n- [ ] Add debit cards\r\n"
    )
    assert "error" in await run(content=line, apply_preview=token)


async def test_sync_replaces_just_the_matching_tasks_and_undo_restores_both(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    from codebase_rag.editing.transaction import load_history, undo_transaction

    before = _snapshot(plans)
    run = partial(
        registry.author_markdown,
        action="sync",
        target="docs/plan.md",
        previous="- [ ] Ship cards",
        content="- [x] Ship cards",
    )
    preview = await run()
    assert preview["files"] == ["TODO.md", "docs/plan.md"]
    assert "+* [x] Ship cards" in preview["diff"]
    assert "+- [x] Ship cards" in preview["diff"]
    assert _snapshot(plans) == before
    assert not load_history(plans)
    result = await run(apply_preview=preview["preview_id"])
    assert result["status"] == "applied"
    assert result["diff"] == preview["diff"]
    assert len(load_history(plans)) == 1
    assert _snapshot(plans) == {
        path: raw.replace(b"[ ]", b"[x]", 1) if path in preview["files"] else raw
        for path, raw in before.items()
    }
    undo_transaction(plans, result["transaction_id"])
    assert _snapshot(plans) == before


async def test_changed_base_or_new_peer_invalidates_a_preview(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    run = partial(
        registry.author_markdown,
        action="sync",
        target="docs/plan.md",
        previous="- [ ] Ship cards",
        content="- [x] Ship cards",
    )
    preview = await run()
    todo = plans / "TODO.md"
    initial = todo.read_bytes()
    todo.write_bytes(initial + b"\n\n\n\n\nLater instructions.\n")
    current = _snapshot(plans)
    assert "error" in await run(apply_preview=preview["preview_id"])
    assert current == _snapshot(plans)
    todo.write_bytes(initial)
    (plans / "other.md").write_text("---\nscope: API\n---\n- [ ] Ship cards\n")
    current = _snapshot(plans)
    assert "error" in await run(apply_preview=preview["preview_id"])
    assert current == _snapshot(plans)


async def test_consolidate_moves_only_portable_items_and_keeps_both_links(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    source = plans / "extra plan.md"
    note = (
        "---\nscope: API\n---\n# Next plan\n\nKeep the rationale.\n\n"
        "- [ ] Ship cards\n- [x] Ship bank transfers\n"
        "- [ ] See [terms](terms.md)\n- Parent\n  - Child\n\n"
        "> - Copied material\n\n    - Code sample\n"
    )
    source.write_text(note)
    merge = partial(
        registry.author_markdown,
        action="consolidate",
        target="docs/plan.md",
        paths=[source.name, "summary.markdown"],
    )
    preview = await merge()
    assert set(preview["files"]) == {source.name, "summary.markdown", "docs/plan.md"}
    assert source.read_text() == note
    result = await merge(apply_preview=preview["preview_id"])
    assert result["status"] == "applied"
    combined = (plans / "docs/plan.md").read_text()
    assert combined.count("Ship cards") == 1
    assert "- [x] Ship bank transfers" in combined
    assert "- [ ] Ship refunds" in combined
    assert "(../extra%20plan.md)" in combined
    assert source.read_text() == note.replace(
        "- [ ] Ship cards\n- [x] Ship bank transfers\n",
        "[Consolidated plan](docs/plan.md)\n\n",
    )
    assert "terms" not in combined
    assert "Parent" not in combined


async def test_conflicting_status_does_not_get_overwritten_or_consolidated(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    (plans / "other plan.md").write_text("---\nscope: API\n---\n- [x] Ship cards\n")
    before = _snapshot(plans)
    assert "error" in await registry.author_markdown(
        action="sync",
        target="docs/plan.md",
        previous="- [ ] Ship cards",
        content="- [ ] Ship payments",
    )
    assert "error" in await registry.author_markdown(
        action="consolidate", target="docs/plan.md", paths=["other plan.md"]
    )
    assert _snapshot(plans) == before


async def test_hidden_external_and_unrelated_paths_are_never_candidates(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    (plans / ".ssh").mkdir()
    (plans / ".ssh/plan.md").write_text("sensitive")
    (plans / ".gitignore").write_text("private.md\n")
    (plans / "private.md").write_text("ignored")
    alias = plans / "another.md"
    alias.symlink_to(plans / "private.md")
    result = await registry.author_markdown()
    for name in ("private.md", ".ssh/plan.md", "../outside.md", alias.name):
        assert name not in str(result)
        assert "error" in await registry.author_markdown(
            action="append", target=name, content="- New"
        )
    assert "error" in await registry.author_markdown(directory="..")
    assert "error" in await registry.author_markdown(
        action="consolidate", target="docs/plan.md", paths=["spec.md"]
    )


@pytest.mark.parametrize(
    "line", ["# Delete", "- Two\n- Lines", "    code", "", "> - quote", "~~~", "- "]
)
async def test_an_edit_must_be_one_standalone_entry(
    plans: Path, registry: MCPToolsRegistry, line: str
) -> None:
    assert "error" in await registry.author_markdown(
        action="append",
        target="docs/plan.md",
        content=line,
    )


async def test_no_unseen_content_in_an_unterminated_fence(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    (plans / "fence.md").write_text("# New plan\n\n~~~\n- a\n")
    assert "error" in await registry.author_markdown(
        action="append",
        target="fence.md",
        content="- Outside example",
    )


async def test_without_grammar_explains_the_extra(
    registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.tools import markdown_authoring

    monkeypatch.setattr(markdown_authoring, "_load_parser", lambda: None)
    assert "treesitter-full" in (await registry.author_markdown())["error"]


async def test_unscoped_tasks_are_related_only_within_their_directory(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    for name in ("plan.md", "tasks.md", "docs/tasks.md"):
        (plans / name).write_text("- [ ] Deploy\n")
    proposal = await registry.author_markdown(
        action="sync", target="plan.md", previous="- [ ] Deploy", content="- [x] Deploy"
    )
    assert proposal["files"] == ["plan.md", "tasks.md"]


async def test_sync_refuses_to_create_a_second_copy_of_another_goal(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    result = await registry.author_markdown(
        action="sync",
        target="summary.markdown",
        previous="- [ ] Ship refunds",
        content="- [ ] Ship cards",
    )
    assert "error" in result


async def test_consolidation_checks_every_existing_copy_in_target(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    with (plans / "docs/plan.md").open("ab") as handle:
        handle.write(b"- [x] Ship refunds\r\n- [ ] Ship refunds\r\n")
    result = await registry.author_markdown(
        action="consolidate", target="docs/plan.md", paths=["summary.markdown"]
    )
    assert "error" in result


async def test_ambiguous_sync_and_invalid_actions_never_write(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    with (plans / "TODO.md").open("ab") as handle:
        handle.write(b"- [ ] Ship cards\n")
    before = _snapshot(plans)
    result = await registry.author_markdown(
        action="sync",
        target="docs/plan.md",
        previous="- [ ] Ship cards",
        content="- [x] Ship cards",
    )
    assert "error" in result
    assert "error" in await registry.author_markdown(action="delete")
    assert "error" in await registry.author_markdown(action="review", apply_preview="1")
    assert _snapshot(plans) == before


async def test_consolidate_rechecks_unchanged_target_before_commit(
    plans: Path, registry: MCPToolsRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.editing.transaction import EditTransaction

    (plans / "dup.md").write_text(
        "---\nscope: API\n---\n# Dup plan\n\n- [ ] Ship cards\n"
    )
    merge = partial(
        registry.author_markdown,
        action="consolidate",
        target="docs/plan.md",
        paths=["dup.md"],
    )
    preview = await merge()
    assert preview["files"] == ["dup.md"]

    target_file = plans / "docs/plan.md"
    source_before = (plans / "dup.md").read_bytes()
    real_commit = EditTransaction.commit

    def _edit_target_before_commit(self: EditTransaction, *args, **kwargs):
        target_file.write_bytes(b"---\r\nscope: API\r\n---\r\n# Payments plan\r\n")
        return real_commit(self, *args, **kwargs)

    monkeypatch.setattr(EditTransaction, "commit", _edit_target_before_commit)
    result = await merge(apply_preview=preview["preview_id"])
    assert "error" in result
    assert (plans / "dup.md").read_bytes() == source_before


async def test_code_span_literals_stay_distinct_while_prose_normalizes(
    plans: Path, registry: MCPToolsRegistry
) -> None:
    (plans / "alpha.md").write_text(
        "---\nscope: Code\n---\n# Alpha plan\n\n- [ ] Test `Foo()`\n- [ ] Check `a  b`\n"
    )
    (plans / "beta.md").write_text(
        "---\nscope: Code\n---\n# Beta plan\n\n- [ ] Test `foo()`\n- [ ] Check `a b`\n"
        "- [ ]   TEST   `Foo()`\n"
    )
    merge = partial(
        registry.author_markdown,
        action="consolidate",
        target="alpha.md",
        paths=["beta.md"],
    )
    preview = await merge()
    assert preview["status"] == "preview"
    result = await merge(apply_preview=preview["preview_id"])
    assert result["status"] == "applied"
    combined = (plans / "alpha.md").read_text()
    assert "- [ ] Test `Foo()`" in combined
    assert "- [ ] Test `foo()`" in combined
    assert "- [ ] Check `a  b`" in combined
    assert "- [ ] Check `a b`" in combined
    assert combined.count("`Foo()`") == 1

    sync_preview = await registry.author_markdown(
        action="sync",
        target="alpha.md",
        previous="- [ ] Test `Foo()`",
        content="- [x] Test `Foo()`",
    )
    assert sync_preview["status"] == "preview"
    sync_result = await registry.author_markdown(
        action="sync",
        target="alpha.md",
        previous="- [ ] Test `Foo()`",
        content="- [x] Test `Foo()`",
        apply_preview=sync_preview["preview_id"],
    )
    assert sync_result["status"] == "applied"
    synced = (plans / "alpha.md").read_text()
    assert "- [x] Test `Foo()`" in synced
    assert "- [ ] Test `foo()`" in synced
