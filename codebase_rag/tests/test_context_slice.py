# context(target, budget_tokens) (issue #1536): a graph-ranked slice within a
# token budget. The graph is the in-memory stateful ingestor over a real
# index of a fixture with a target, callers, callees, a returned type, a
# reaching test, an unrelated module and a document linking to the file.

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.context_slice import _doc_pieces, _hotness, _piece_tokens, context
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.utils.token_utils import count_tokens
from evals.cgr_graph import _StatefulIngestor


# The doc-section reasons come from DocumentTier, which builds its own markdown
# parser and degrades to plain File nodes when the grammar is absent
# (`document_tier._load_parser` returns None, `handles()` then False). The
# grammar ships in the `treesitter-full` extra, so on a base install these two
# tests would raise KeyError/ValueError on CONTEXT_WHY_DOC rather than skip --
# which ci.yml's base-install job exists to prevent (issues #1371, #1410).
# Scoped to the two tests that assert on a doc reason: the other three must
# keep running there, so a module-level importorskip would hide them.
#
# Ask the production loaders rather than testing importability: `find_spec` only
# proves the module is FINDABLE, while `_load_parser` also fails when
# `Language(...)` cannot be constructed from an installed-but-unusable wheel. On
# Windows the import succeeded and the construction did not, so the skip never
# fired and the test raised ValueError on a missing doc piece instead. Both
# loaders are needed: the block grammar builds the sections and the inline one
# builds the link edge that puts a section in the slice.
def _markdown_unavailable() -> bool:
    from codebase_rag.parsers import document_tier

    return document_tier._load_parser() is None or (
        document_tier._load_inline_parser() is None
    )


_needs_markdown = pytest.mark.skipif(
    _markdown_unavailable(),
    reason="markdown grammar unusable (treesitter-full extra)",
)

PROJECT = "context_fixture"
FIXTURE: dict[str, str] = {
    "pkg/__init__.py": "",
    "pkg/models.py": "class Total:\n    def __init__(self, value: int):\n        self.value = value\n",
    "pkg/util.py": (
        "from pkg.models import Total\n\n\n"
        "def scale(a: int) -> int:\n    return a * 2\n\n\n"
        "def helper(items: list[int]) -> Total:\n"
        '    """Sum the scaled items."""\n'
        "    result = 0\n"
        "    for item in items:\n"
        "        result += scale(item)\n"
        "    return Total(result)\n"
    ),
    "pkg/app.py": (
        "from pkg.util import helper\n\n\n"
        "def run():\n    return helper([1, 2]).value\n\n\n"
        "def run_twice():\n    first = helper([3])\n    return first.value * 2\n\n\n"
        "def run_again():\n    return helper([4]).value\n"
    ),
    "pkg/unrelated.py": "def alone():\n    return 'nothing to do with helper'\n",
    "tests/__init__.py": "",
    "tests/test_app.py": (
        "from pkg.app import run\n\n\ndef test_run():\n    assert run() == 6\n"
    ),
    "docs/guide.md": (
        "# Guide\n\nIntroduction.\n\n## Summing\n\n"
        "`helper` sums the scaled items; see [util](../pkg/util.py).\n\n"
        "## Other\n\nNothing here.\n"
    ),
}


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(temp_repo: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    root.mkdir()
    for rel, text in FIXTURE.items():
        _write(root, rel, text)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return root, store, updater


def _qn(rel: str) -> str:
    return f"{PROJECT}.{rel}"


def _by_why(slice_: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for piece in slice_["pieces"]:
        out.setdefault(piece["why_included"], []).append(piece)
    return out


@_needs_markdown
def test_four_thousand_token_budget_returns_the_neighbourhood_and_nothing_else(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, _updater = repo
    slice_ = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), 4000, root)
    assert slice_["resolved"] == _qn("pkg.util.helper")
    grouped = _by_why(slice_)
    target = grouped[cs.CONTEXT_WHY_TARGET]
    assert len(target) == 1
    assert target[0]["source"].startswith("def helper(items: list[int]) -> Total:")
    assert target[0]["file"] == "pkg/util.py"
    assert target[0]["span"] == [8, 13]
    callers = grouped[cs.CONTEXT_WHY_CALLER]
    assert {(c["qualified_name"], c["source"]) for c in callers} == {
        (_qn("pkg.app.run"), "return helper([1, 2]).value"),
        (_qn("pkg.app.run_twice"), "first = helper([3])"),
        (_qn("pkg.app.run_again"), "return helper([4]).value"),
    }
    callees = grouped[cs.CONTEXT_WHY_CALLEE]
    assert {(c["qualified_name"], c["source"]) for c in callees} >= {
        (_qn("pkg.util.scale"), "def scale(a: int) -> int:"),
    }
    assert [t["qualified_name"] for t in grouped[cs.CONTEXT_WHY_RETURNS]] == [
        _qn("pkg.models.Total")
    ]
    tests = grouped[cs.CONTEXT_WHY_TEST.format(depth=2, through=_qn("pkg.app.run"))]
    assert [t["qualified_name"] for t in tests] == [_qn("tests.test_app.test_run")]
    assert tests[0]["source"] == "def test_run():\n    assert run() == 6"
    docs = grouped[cs.CONTEXT_WHY_DOC]
    assert len(docs) == 1
    assert docs[0]["file"] == "docs/guide.md"
    assert "`helper` sums the scaled items" in docs[0]["source"]
    # Nothing from the unrelated module, in any role.
    assert all("unrelated" not in p["qualified_name"] for p in slice_["pieces"])
    assert slice_["omitted"] == []
    assert not slice_["truncated"]
    assert slice_["used_tokens"] == sum(p["tokens"] for p in slice_["pieces"])
    assert slice_["used_tokens"] <= 4000


def test_token_count_never_exceeds_the_budget(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, _updater = repo
    full = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), 4000, root)
    # A piece's fields count against the budget too (issue #3243): the
    # target with an empty source is the floor any slice of it starts at.
    target = full["pieces"][0]
    floor = _piece_tokens(
        target["qualified_name"],
        target["file"],
        target["span"],
        target["why_included"],
        "",
    )
    for budget in (full["used_tokens"] - 1, floor + 40, floor + 15, 5):
        slice_ = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), budget, root)
        assert slice_["used_tokens"] <= budget
        assert sum(count_tokens(p["source"]) for p in slice_["pieces"]) <= budget
        assert slice_["omitted"] or slice_["truncated"]
    shrunk = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), floor + 15, root)
    # The target keeps as many of its lines as fit and comes first.
    assert shrunk["truncated"]
    assert shrunk["pieces"][0]["why_included"] == cs.CONTEXT_WHY_TARGET
    assert shrunk["pieces"][0]["source"].startswith("def helper(")
    tiny = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), 5, root)
    # Too small for even the first line: the target is named as omitted
    # rather than padded with nothing, and the budget still holds.
    assert tiny["truncated"]
    assert tiny["used_tokens"] <= 5
    assert tiny["omitted"][0].startswith(_qn("pkg.util.helper"))


def _first_line_tokens(slice_: dict) -> int:
    # What the target costs holding only its first line, its fields
    # included (issue #3243).
    (target,) = _by_why(slice_)[cs.CONTEXT_WHY_TARGET]
    return _piece_tokens(
        target["qualified_name"],
        target["file"],
        target["span"],
        target["why_included"],
        target["source"].split("\n")[0],
    )


def test_a_target_too_large_for_the_budget_leaves_the_slice_empty(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    """Neighbours without the target would read as context for it, so a
    budget too small for its first line returns no pieces (issue #3005)."""
    root, store, _updater = repo
    full = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), 4000, root)
    budget = _first_line_tokens(full) - 1
    # The trigger: a neighbour small enough to take the space the target
    # could not use.
    assert any(
        p["tokens"] <= budget
        for p in full["pieces"]
        if p["why_included"] != cs.CONTEXT_WHY_TARGET
    )

    slice_ = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), budget, root)

    assert slice_["resolved"] == _qn("pkg.util.helper")
    assert slice_["pieces"] == []
    assert slice_["used_tokens"] == 0
    assert slice_["truncated"]
    assert slice_["omitted"] == [f"{_qn('pkg.util.helper')} ({cs.CONTEXT_WHY_TARGET})"]


@pytest.mark.parametrize(("fits", "exit_code"), [(True, 0), (False, 1)])
def test_cli_context_exits_nonzero_when_the_target_does_not_fit(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
    monkeypatch: pytest.MonkeyPatch,
    fits: bool,
    exit_code: int,
) -> None:
    from codebase_rag import graph_cli
    from codebase_rag.cli import app

    root, store, _updater = repo
    monkeypatch.setattr(
        graph_cli,
        "_project_and_fetch",
        lambda project, repo_path: (PROJECT, store.fetch_all, contextlib.nullcontext()),
    )
    full = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), 4000, root)
    budget = _first_line_tokens(full) - (0 if fits else 1)

    result = CliRunner().invoke(
        app,
        [
            "context",
            _qn("pkg.util.helper"),
            "--repo-path",
            str(root),
            "--budget",
            str(budget),
        ],
    )

    assert result.exit_code == exit_code, result.output
    pieces = json.loads(result.stdout)["pieces"]
    message = cs.CONTEXT_TARGET_OVER_BUDGET.format(
        target=_qn("pkg.util.helper"), budget=budget
    )
    if fits:
        assert pieces[0]["why_included"] == cs.CONTEXT_WHY_TARGET
        assert message not in result.stderr
    else:
        assert pieces == []
        assert message in result.stderr


@_needs_markdown
def test_ranking_prefers_distance_then_trace_hotness(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, _updater = repo
    edge = next(
        e
        for e in store.edge_props
        if e[1] == _qn("pkg.app.run_twice")
        and e[2] == "CALLS"
        and e[4] == _qn("pkg.util.helper")
    )
    store.edge_props.setdefault(edge, {})[cs.TRACE_PROP_CALL_COUNT] = 40
    slice_ = context(store.fetch_all, PROJECT, _qn("pkg.util.helper"), 4000, root)
    order = [(p["why_included"], p["qualified_name"]) for p in slice_["pieces"]]
    assert order[0] == (cs.CONTEXT_WHY_TARGET, _qn("pkg.util.helper"))
    first_callers = [q for why, q in order if why == cs.CONTEXT_WHY_CALLER]
    assert first_callers[0] == _qn("pkg.app.run_twice")
    distances = [p["why_included"] for p in slice_["pieces"]]
    assert distances.index(cs.CONTEXT_WHY_DOC) > distances.index(cs.CONTEXT_WHY_CALLER)


def test_targets_by_bare_name_location_and_free_text(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    root, store, _updater = repo
    assert context(store.fetch_all, PROJECT, "helper", 500, root)["resolved"] == _qn(
        "pkg.util.helper"
    )
    assert context(store.fetch_all, PROJECT, "pkg/util.py:11", 500, root)[
        "resolved"
    ] == _qn("pkg.util.helper")
    # Free-text resolves from graph names + docstrings without embeddings (#3159).
    lexical = context(store.fetch_all, PROJECT, "sum the scaled items", 500, root)
    assert lexical["resolved"] == _qn("pkg.util.helper")
    assert lexical["resolved_by"] == cs.CONTEXT_RESOLVED_BY_LEXICAL
    missing = context(store.fetch_all, PROJECT, "quantum flux capacitor", 500, root)
    assert missing["resolved"] is None
    assert missing["pieces"] == []
    assert missing["reason"] == cs.CONTEXT_REASON_NO_EMBEDDING

    def search(text: str) -> list:
        return [
            {
                "node_id": 1,
                "qualified_name": _qn("pkg.util.helper"),
                "name": "helper",
                "type": "Function",
                "score": 0.9,
            },
            {
                "node_id": 2,
                "qualified_name": _qn("pkg.app.run_twice"),
                "name": "run_twice",
                "type": "Function",
                "score": 0.7,
            },
        ]

    found = context(
        store.fetch_all, PROJECT, "sum the scaled items", 4000, root, search=search
    )
    assert found["resolved"] == _qn("pkg.util.helper")
    callers = [
        p["qualified_name"]
        for p in found["pieces"]
        if p["why_included"] == cs.CONTEXT_WHY_CALLER
    ]
    # Similarity breaks the tie among callers: run_twice scored, run did not.
    assert callers[0] == _qn("pkg.app.run_twice")


async def test_mcp_context_tool(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    from unittest.mock import MagicMock

    from codebase_rag.mcp.tools import MCPToolsRegistry

    root, store, _updater = repo
    ingestor = MagicMock()
    ingestor.fetch_all = store.fetch_all
    ingestor.list_projects.return_value = [PROJECT]
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
    )
    schema = next(
        s for s in registry.get_tool_schemas() if s.name == cs.MCPToolName.CONTEXT
    )
    assert schema.inputSchema["required"] == [cs.MCPParamName.TARGET]
    payload = await registry.context(
        target=_qn("pkg.util.helper"), budget_tokens=300, project=PROJECT
    )
    assert isinstance(payload, dict)
    assert payload["resolved"] == _qn("pkg.util.helper")
    assert payload["used_tokens"] <= 300


async def test_mcp_context_tool_rejects_a_budget_below_one(
    repo: tuple[Path, _StatefulIngestor, GraphUpdater],
) -> None:
    from unittest.mock import MagicMock

    from codebase_rag.mcp.tools import MCPToolsRegistry

    root, store, _updater = repo
    ingestor = MagicMock()
    ingestor.fetch_all = store.fetch_all
    ingestor.list_projects.return_value = [PROJECT]
    registry = MCPToolsRegistry(
        project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
    )
    for budget in (0, -5):
        payload = await registry.context(
            target=_qn("pkg.util.helper"), budget_tokens=budget, project=PROJECT
        )
        assert payload == {
            cs.DICT_KEY_ERROR: cs.MCP_CONTEXT_BUDGET_INVALID.format(budget=budget)
        }


# A broken skip guard is invisible: if `_markdown_unavailable` silently returned
# a constant, the two tests it gates would SKIP or would run without the grammar,
# and a skip reads as green in every summary while also being the legitimate
# state on a base install. So there is no baseline that looks wrong.
#
# Reading whatever THIS machine has cannot catch it. Both grammars load here, so
# `not (block and inline)` is False and a guard hard-wired to `return False`
# agrees on every full install -- and that is the worse mutant, because it means
# "never skip", so a base install runs the doc tests without the grammar and
# they FAIL rather than skip, which is #1591 in its original form. Only the
# stuck-True twin disagrees on this machine, so testing one mutant makes the
# assertion look sound.
#
# Drive all four loader states instead. No environment assumption, both stuck
# mutants fail at least one row, and the `and` is pinned: a guard using `or`
# passes the both-load row and differs on the mixed ones.
@pytest.mark.parametrize(
    ("block_ok", "inline_ok"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_the_markdown_skip_guard_tracks_the_real_loaders(
    monkeypatch: pytest.MonkeyPatch, block_ok: bool, inline_ok: bool
) -> None:
    from codebase_rag.parsers import document_tier

    monkeypatch.setattr(
        document_tier, "_load_parser", lambda: object() if block_ok else None
    )
    monkeypatch.setattr(
        document_tier, "_load_inline_parser", lambda: object() if inline_ok else None
    )

    assert _markdown_unavailable() == (not (block_ok and inline_ok)), (
        f"guard says unavailable={_markdown_unavailable()} with "
        f"block={block_ok} inline={inline_ok}"
    )


# --- doc sections, driven directly ------------------------------------------------
#
# A fake query feeds `_doc_pieces` section rows over real files, so the choice
# of section is pinned without the markdown grammar.

_GUIDE = (
    "# Intro\n"
    "Nothing to see.\n"
    "# Usage\n"
    "Call `helper` to sum.\n"
    "# Elsewhere\n"
    "obj.helper and helpers are other names.\n"
)
_NOTES = "# First\nNo mention.\n# Second\nStill none.\n"


def _section(doc: str, path: str, start: object, end: object) -> dict:
    return {
        cs.KEY_FROM_QN: doc,
        cs.KEY_QUALIFIED_NAME: f"{doc}#{start}",
        cs.KEY_PATH: path,
        cs.KEY_START_LINE: start,
        cs.KEY_END_LINE: end,
    }


def _doc_slice(tmp_path: Path, rows: list[dict]) -> list:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/guide.md").write_text(_GUIDE, encoding="utf-8")
    (tmp_path / "docs/notes.md").write_text(_NOTES, encoding="utf-8")
    return _doc_pieces(
        lambda _query, _params=None: rows, PROJECT, "pkg/util.py", "helper", tmp_path
    )


def test_only_the_doc_sections_naming_the_target_are_kept(tmp_path: Path) -> None:
    pieces = _doc_slice(
        tmp_path,
        [
            _section("guide", "docs/guide.md", 5, 6),
            _section("guide", "docs/guide.md", 1, 2),
            _section("guide", "docs/guide.md", 3, 4),
        ],
    )

    assert [(p.qualified_name, p.span, p.source) for p in pieces] == [
        ("guide#3", (3, 4), "# Usage\nCall `helper` to sum.")
    ]


def test_a_doc_that_never_names_the_target_offers_its_first_section(
    tmp_path: Path,
) -> None:
    pieces = _doc_slice(
        tmp_path,
        [
            _section("notes", "docs/notes.md", 3, 4),
            _section("notes", "docs/notes.md", 1, 2),
        ],
    )

    assert [(p.qualified_name, p.span) for p in pieces] == [("notes#1", (1, 2))]


def test_a_section_without_an_end_line_spans_its_start(tmp_path: Path) -> None:
    pieces = _doc_slice(tmp_path, [_section("guide", "docs/guide.md", 4, None)])

    assert [(p.span, p.source) for p in pieces] == [((4, 4), "Call `helper` to sum.")]


def test_a_section_row_without_a_start_line_is_skipped(tmp_path: Path) -> None:
    pieces = _doc_slice(
        tmp_path,
        [
            _section("notes", "docs/notes.md", None, 2),
            _section("notes", "docs/notes.md", 3, 4),
        ],
    )

    assert [p.qualified_name for p in pieces] == ["notes#3"]


def test_hotness_counts_a_traced_pair_once_however_many_sites_it_has() -> None:
    # Trace confirmation writes a pair's observation onto each of its sites
    # (issue #2429), so a caller's rows repeat one count (issue #3532).
    rows = [
        {cs.KEY_QUALIFIED_NAME: f"{PROJECT}.app.run", cs.TRACE_PROP_CALL_COUNT: 5},
        {cs.KEY_QUALIFIED_NAME: f"{PROJECT}.app.run", cs.TRACE_PROP_CALL_COUNT: 5},
        {cs.KEY_QUALIFIED_NAME: f"{PROJECT}.app.other", cs.TRACE_PROP_CALL_COUNT: 7},
    ]

    hotness = _hotness(lambda query, params=None: rows, PROJECT, _qn("pkg.util.helper"))

    # Negative: two call sites do not make `run` hotter than a caller the
    # trace observed more often.
    assert hotness == {f"{PROJECT}.app.run": 5, f"{PROJECT}.app.other": 7}
