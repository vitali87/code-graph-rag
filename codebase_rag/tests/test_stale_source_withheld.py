"""A definition's source is read by recorded line numbers, so only while the
file is the one the graph was synced with.

The graph stores where a definition starts and ends, not its text. Edited
outside the server, a file keeps its old line numbers in the graph until the
next sync, and `definition`, `get_code_snippet`, `get_function_source` and
`context` returned whatever stood on those lines, as the definition asked for.

These tests index a small repository into an embedded graph, edit it on disk
and drive the real MCP server through the SDK's in-memory client.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_dir
from codebase_rag.config import settings
from codebase_rag.context_slice import ContextSlice, context
from codebase_rag.graph_dialects import DIALECT_SQLITE
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp import server as mcp_server
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.utils.path_utils import derive_project_name

PRICE = """def total(items):
    return sum(items)


def discount(value):
    return value * 0.9
"""
CART = """from pkg.price import total


def checkout(items):
    return total(items)
"""
# Pushes every definition of the file down by four lines, so `total`'s
# recorded lines hold `audit`.
INSERTED = """def audit(items):
    print("audited", items)


"""
PRICE_PATH = "pkg/price.py"
CART_PATH = "pkg/cart.py"
BUDGET = 4000

pytestmark = [pytest.mark.anyio]


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_bytes(b"")
    (root / PRICE_PATH).write_bytes(PRICE.encode())
    (root / CART_PATH).write_bytes(CART.encode())
    monkeypatch.setattr(settings, "GRAPH_BACKEND", DIALECT_SQLITE)
    monkeypatch.setenv(cs.MCPEnvVar.TARGET_REPO_PATH, str(root))
    _index(root)
    with patch.object(mcp_server, "LazyCypherGenerator", MagicMock()):
        yield root


def _qn(root: Path, name: str) -> str:
    return f"{derive_project_name(root)}.{name}"


def _edit(path: Path) -> None:
    path.write_bytes(INSERTED.encode() + path.read_bytes())


def _text(result: CallToolResult) -> str:
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


async def _calls(*calls: tuple[str, dict[str, object]]) -> list[CallToolResult]:
    server, ingestor = mcp_server.create_server()
    with ingestor:
        async with Client(server, mode="legacy") as client:
            return [await client.call_tool(name, args) for name, args in calls]


async def _source_answers(root: Path) -> list[CallToolResult]:
    """What each tool answers for `total`'s source."""
    total = _qn(root, "pkg.price.total")
    return await _calls(
        (cs.MCPToolName.DEFINITION, {"qualified_name": total}),
        (cs.MCPToolName.GET_CODE_SNIPPET, {"qualified_name": total}),
        (cs.MCPToolName.GET_FUNCTION_SOURCE, {"qualified_name": total}),
        (cs.MCPToolName.CONTEXT, {"target": total, "budget_tokens": BUDGET}),
    )


def _assert_served(answers: list[CallToolResult]) -> None:
    for answer in answers:
        assert "return sum(items)" in _text(answer), _text(answer)
        assert answer.is_error is not True
    assert "warning" not in json.loads(_text(answers[0]))
    assert json.loads(_text(answers[3]))["warning"] is None


async def test_no_tool_quotes_another_definition_from_an_edited_file(
    repo: Path,
) -> None:
    _edit(repo / PRICE_PATH)

    for answer in await _source_answers(repo):
        assert "audited" not in _text(answer), _text(answer)
        assert PRICE_PATH in _text(answer)
        assert "changed" in _text(answer)


async def test_definition_keeps_what_the_graph_knows_of_an_edited_file(
    repo: Path,
) -> None:
    _edit(repo / PRICE_PATH)

    (answer,) = await _calls(
        (
            cs.MCPToolName.DEFINITION,
            {"qualified_name": _qn(repo, "pkg.price.total")},
        )
    )

    row = json.loads(_text(answer))
    assert row["found"] is True
    assert (row["path"], row["start_line"], row["end_line"]) == (PRICE_PATH, 1, 2)
    assert row["source"] is None
    assert PRICE_PATH in row["warning"]


async def test_the_source_only_tools_report_an_edited_file_as_an_error(
    repo: Path,
) -> None:
    _edit(repo / PRICE_PATH)

    _definition, snippet, function_source, _context = await _source_answers(repo)

    assert snippet.is_error is True
    assert json.loads(_text(snippet))["found"] is False
    assert function_source.is_error is True


async def test_context_leaves_out_a_caller_whose_file_was_edited(repo: Path) -> None:
    _edit(repo / CART_PATH)

    (answer,) = await _calls(
        (
            cs.MCPToolName.CONTEXT,
            {"target": _qn(repo, "pkg.price.total"), "budget_tokens": BUDGET},
        )
    )

    slice_ = json.loads(_text(answer))
    assert {piece["file"] for piece in slice_["pieces"]} == {PRICE_PATH}
    assert "return sum(items)" in slice_["pieces"][0]["source"]
    assert any(_qn(repo, "pkg.cart.checkout") in name for name in slice_["omitted"])
    assert CART_PATH in slice_["warning"]
    assert slice_["source_unavailable"] is False


async def test_context_from_another_checkout_is_held_to_the_indexed_text(
    repo: Path, tmp_path: Path
) -> None:
    # The lines are those of the checkout that was indexed, whatever the one
    # being read has recorded for itself.
    other = tmp_path / "other"
    shutil.copytree(repo, other)
    _edit(other / PRICE_PATH)

    with MemgraphIngestor(
        host=settings.MEMGRAPH_HOST, port=settings.MEMGRAPH_PORT
    ) as ingestor:
        slice_ = context(
            ingestor.fetch_all,
            derive_project_name(repo),
            _qn(repo, "pkg.price.total"),
            BUDGET,
            other,
        )

    assert "audited" not in json.dumps(slice_)
    assert PRICE_PATH in (slice_["warning"] or "")


def _with_line_endings(path: Path, ending: bytes) -> None:
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", ending))


def _index(root: Path) -> None:
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host=settings.MEMGRAPH_HOST, port=settings.MEMGRAPH_PORT
    ) as ingestor:
        GraphUpdater(
            ingestor=ingestor,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=derive_project_name(root),
            skip_embeddings=True,
        ).run(force=True)


LINE_ENDINGS = pytest.mark.parametrize(
    ("indexed", "checked_out"),
    [(b"\n", b"\r\n"), (b"\r\n", b"\n")],
    ids=["lf-indexed", "crlf-indexed"],
)


def _slice_from_other_checkout(
    repo: Path, other: Path, indexed: bytes, checked_out: bytes, *, edited: bool
) -> ContextSlice:
    # What `core.autocrlf` does to a worktree beside the indexed checkout: one
    # commit, two sets of bytes.
    _with_line_endings(repo / PRICE_PATH, indexed)
    _with_line_endings(repo / CART_PATH, indexed)
    _index(repo)
    shutil.copytree(repo, other)
    if edited:
        _edit(other / PRICE_PATH)
    _with_line_endings(other / PRICE_PATH, checked_out)
    _with_line_endings(other / CART_PATH, checked_out)
    with MemgraphIngestor(
        host=settings.MEMGRAPH_HOST, port=settings.MEMGRAPH_PORT
    ) as ingestor:
        return context(
            ingestor.fetch_all,
            derive_project_name(repo),
            _qn(repo, "pkg.price.total"),
            BUDGET,
            other,
        )


@LINE_ENDINGS
async def test_a_checkout_with_other_line_endings_is_served(
    repo: Path, tmp_path: Path, indexed: bytes, checked_out: bytes
) -> None:
    slice_ = _slice_from_other_checkout(
        repo, tmp_path / "other", indexed, checked_out, edited=False
    )

    assert slice_["warning"] is None
    assert slice_["source_unavailable"] is False
    assert {piece["file"] for piece in slice_["pieces"]} == {PRICE_PATH, CART_PATH}
    assert "return sum(items)" in slice_["pieces"][0]["source"]


@LINE_ENDINGS
async def test_an_edit_under_other_line_endings_is_still_seen(
    repo: Path, tmp_path: Path, indexed: bytes, checked_out: bytes
) -> None:
    slice_ = _slice_from_other_checkout(
        repo, tmp_path / "other", indexed, checked_out, edited=True
    )

    assert "audited" not in json.dumps(slice_)
    assert PRICE_PATH in (slice_["warning"] or "")


async def test_line_endings_converted_twice_are_an_edit(
    repo: Path, tmp_path: Path
) -> None:
    # CR CR LF is two line breaks, so every line below the first moves. Its
    # second half is the indexed CR LF, which must not read as the same text.
    slice_ = _slice_from_other_checkout(
        repo, tmp_path / "other", b"\r\n", b"\r\r\n", edited=False
    )

    assert slice_["source_unavailable"] is True
    assert PRICE_PATH in (slice_["warning"] or "")


async def test_a_reingest_brings_the_source_back(repo: Path) -> None:
    _edit(repo / PRICE_PATH)

    (reingested,) = await _calls((cs.MCPToolName.REINGEST, {"paths": [PRICE_PATH]}))
    assert PRICE_PATH in json.loads(_text(reingested))["reparsed"]

    _assert_served(await _source_answers(repo))


# Negative: a file that still holds the synced text, or one nothing is known
# about, is answered as before.


async def test_a_rewritten_file_with_the_same_text_is_served(repo: Path) -> None:
    path = repo / PRICE_PATH
    _edit(path)
    path.write_bytes(PRICE.encode())
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 60))

    _assert_served(await _source_answers(repo))


@pytest.mark.parametrize("recorded", ["missing", "unreadable", "not json"])
async def test_a_file_without_a_recorded_hash_is_served(
    repo: Path, recorded: str
) -> None:
    cache = state_dir(repo) / cs.HASH_CACHE_FILENAME
    assert json.loads(cache.read_text(encoding="utf-8"))[PRICE_PATH]
    if recorded == "missing":
        cache.unlink()
    elif recorded == "unreadable":
        cache.write_text(
            json.dumps({PRICE_PATH: cs.HASH_CACHE_UNREADABLE}), encoding="utf-8"
        )
    else:
        cache.write_text("{", encoding="utf-8")

    _assert_served(await _source_answers(repo))
