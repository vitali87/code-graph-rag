"""LuaLS positions, workspace boundaries and fallback (#1189)."""

from __future__ import annotations

import io
import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import unquote

import pytest
from pydantic import JsonValue

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.frontends.protocol import SemanticFacts
from codebase_rag.parsers.lua_frontend import client, frontend
from codebase_rag.parsers.lua_frontend.client import Client, Location
from codebase_rag.parsers.lua_frontend.symbols import SourceIndex
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.tests.test_incremental_deleted_dependents import _snapshot
from evals.cgr_graph import _StatefulIngestor

_LUA = cs.SupportedLanguage.LUA
_FILES = {
    "red.lua": """---@class Red
local M = {}
function M:show() return 1 end
M.paint = function(self) return 2 end
return M
""",
    "blue.lua": """---@class Blue
local Blue = {}
function Blue:show() return 2 end
function Blue:paint() return 3 end
return Blue
""",
    "main.lua": """---@param w Red
local function draw(w)
  local tag = '🪶'; w:show()
  w:paint()
  return string.len(tag)
end
---@return Blue
local function choose() return opaque() end
local function render()
  local item = choose()
  item:show()
  choose():show()
  ---@type Red
  local other = opaque()
  other:show()
end
""",
    "plain.lua": """local function read(v) return v:show() end
""",
}
_PREFIX = len("  local tag = '🪶'; ".encode())


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if _LUA not in load_parsers()[0]:
        pytest.skip("Lua parser unavailable")
    monkeypatch.setattr(settings, "LUA_FRONTEND", cs.LuaFrontend.LUALS)
    root = tmp_path / "proj"
    root.mkdir()
    for name, source in _FILES.items():
        (root / name).write_bytes(source.encode())
    return root


def _targets(repo: Path) -> dict[str, set[str]]:
    graph = MagicMock()
    run_updater(repo, graph, skip_if_missing="lua")
    result: dict[str, set[str]] = {}
    for call in get_relationships(graph, "CALLS"):
        result.setdefault(call.args[0][2], set()).add(call.args[2][2])
    return result


@contextmanager
def _session(binary: str, root: Path, meta: Path) -> Generator[Client]:
    assert {f.name for f in root.rglob("*")} == set(_FILES)
    assert not (root / ".luarc.lua").exists()
    assert (root / "main.lua").read_bytes() == _FILES["main.lua"].encode()
    red = unquote((root / "red.lua").as_uri())
    answers = {
        (client.DEFINITION, 2, _PREFIX + 2): Location(red, 2, 11),
        (client.TYPE_DEFINITION, 2, _PREFIX): Location(red, 0, 10),
        (client.TYPE_DEFINITION, 3, 2): Location(red, 0, 10),
        (client.DEFINITION, 4, 16): Location((meta / "string.lua").as_uri(), 10, 0),
    }

    class _Recorded(Client):
        def lookup(
            self, method: str, uri: str, row: int, column: int
        ) -> tuple[Location, ...]:
            answer = answers.get((method, row, column))
            return (answer,) if answer and uri.endswith("/main.lua") else ()

    yield _Recorded(io.BytesIO(), io.BytesIO())


def test_frontend_joins_declaration_and_table_by_position(repo: Path) -> None:
    adapter = FRONTENDS[_LUA]
    assert isinstance(adapter, LanguageFrontend)
    (repo / ".luarc.lua").write_text("error('unexpected')")
    (repo / ".luarc.json").write_text('{"runtime.plugin": "other.lua"}')
    (repo / "bad.lua").write_bytes(b"\xff")
    with (
        patch.object(frontend, "_binary", return_value=sys.executable),
        patch.object(client, "session", _session),
    ):
        assert adapter.applies(repo)
        assert adapter.available()
        facts = adapter.run(repo, [])
        assert facts.checked_files == {"main.lua", "red.lua", "blue.lua"}
        site = facts.resolved_call_sites["main.lua", 3, _PREFIX + 2, "show"]
        assert (site.target_file, site.target_line, site.target_col) == (
            "red.lua",
            3,
            0,
        )
        assert facts.expression_types["main.lua", 4, 2].name == "M"
        assert facts.external_sites == {("main.lua", 5, 16, "len")}
        assert _targets(repo)["proj.main.draw"] == {
            "proj.red.M:show",
            "proj.red.M.paint",
        }


def test_disabled_missing_unannotated_and_failed_are_heuristic(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = FRONTENDS[_LUA]
    monkeypatch.setattr(settings, "LUA_FRONTEND", cs.LuaFrontend.HEURISTIC)
    with patch.object(frontend, "_binary", side_effect=AssertionError):
        assert not adapter.applies(repo)
        assert adapter.run(repo, []).is_empty()
        assert not list(frontend.lua_fingerprint())
    baseline = _targets(repo)
    monkeypatch.setattr(settings, "LUA_FRONTEND", cs.LuaFrontend.LUALS)
    monkeypatch.setattr(settings, "CGR_HOME", repo.parent / "missing")
    with patch.object(frontend, "_binary", return_value=None):
        assert frontend.resolve_lua_frontend() == cs.LuaFrontend.HEURISTIC
        assert _targets(repo) == baseline
    monkeypatch.setattr(settings, "CGR_HOME", repo.parent / "failed")
    with (
        patch.object(frontend, "_binary", return_value=sys.executable),
        patch.object(client, "session", side_effect=EOFError) as failed,
    ):
        assert adapter.run(repo, [repo / "plain.lua"]).is_empty()
        failed.assert_not_called()
        assert _targets(repo) == baseline
        assert failed.called


def test_only_selected_regular_sources_enter_the_workspace(
    repo: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.lua"
    outside.write_text("---@class Outside")
    link = repo / "linked.lua"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks unavailable")
    selected = [
        outside,
        link,
        Path("../outside.lua"),
        Path("red.lua"),
        repo / "plain.lua",
    ]
    assert [rel.as_posix() for rel, _ in frontend._sources(repo, selected)] == [
        "red.lua",
        "plain.lua",
    ]


def test_lua_annotation_edits_revisit_unlinked_files(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    updater = GraphUpdater(MagicMock(), repo, *load_parsers())
    keys = [*_FILES, "caller.py"]
    assert not updater._lua_annotation_waiters(["caller.py"], keys)
    assert updater._lua_annotation_waiters(["added.lua"], keys) == set(_FILES)
    assert updater._lua_annotation_waiters(["gone.lua"]) == set(_FILES)
    monkeypatch.setattr(settings, "LUA_FRONTEND", cs.LuaFrontend.HEURISTIC)
    assert not updater._lua_annotation_waiters(["added.lua"], keys)


def _frame(message: dict[str, JsonValue]) -> bytes:
    data = json.dumps(message).encode()
    return b"Content-Length: %d\r\n\r\n" % len(data) + data


def test_stdio_interleaved_requests_and_uncertain_locations(tmp_path: Path) -> None:
    uri = (tmp_path / "a b.lua").as_uri()
    point: dict[str, JsonValue] = {"start": {"line": 2, "character": 5}}
    target: dict[str, JsonValue] = {"targetUri": uri, "targetSelectionRange": point}
    stream = io.BytesIO(
        _frame(
            {"method": "workspace/configuration", "id": 1, "params": {"items": [{}]}}
        )
        + _frame({"method": "window/logMessage", "params": {}})
        + _frame({"id": 1, "result": {"capabilities": {"offsetEncoding": "utf-16"}}})
        + _frame({"id": 2, "result": [target]})
        + _frame({"id": 3, "result": [target, target]})
        + _frame(
            {
                "id": 4,
                "result": {
                    "uri": uri,
                    "range": {"start": {"line": 2, "character": -1}},
                },
            }
        )
        + _frame({"id": 5, "result": None})
    )
    output = io.BytesIO()
    connection = Client(output, stream)
    connection.initialize(tmp_path)
    connection.open_document(uri, "print('🪶')\n\nabcde")
    place = Location(unquote(uri), 2, 5)
    assert connection.lookup(client.DEFINITION, uri, 0, 0) == (place,)
    assert connection.lookup(client.DEFINITION, uri, 0, 0) == (place, place)
    assert connection.lookup(client.TYPE_DEFINITION, uri, 0, 0) == ()
    connection.shutdown()
    output.seek(0)
    frames = Client(io.BytesIO(), output)
    assert frames._read()["method"] == "initialize"
    assert frames._read()["result"] == [{}]
    assert frames._read()["method"] == "initialized"
    assert frames._read()["method"] == "textDocument/didOpen"
    assert frames._read()["method"] == client.DEFINITION


@pytest.mark.parametrize(
    "data",
    [
        b"Content-Length: 9000000\r\n\r\n",
        _frame({"id": 1, "result": {"capabilities": {"offsetEncoding": "utf-8"}}}),
        _frame({"id": 1, "error": {"code": -32603}}),
    ],
)
def test_rejects_bad_server_response(tmp_path: Path, data: bytes) -> None:
    connection = Client(io.BytesIO(), io.BytesIO(data))
    with pytest.raises(ValueError):
        connection.initialize(tmp_path)


def test_eof_terminates_process_and_cleans_workspace(repo: Path) -> None:
    with patch.object(client.subprocess, "Popen") as popen:
        process = popen.return_value.__enter__.return_value
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO()
        process.poll.return_value = None
        with patch.object(frontend, "_binary", return_value=sys.executable):
            assert FRONTENDS[_LUA].run(repo, []).is_empty()
        process.kill.assert_called_once_with()
        assert not popen.call_args.kwargs["cwd"].exists()


def test_a_server_that_stays_after_exit_keeps_its_answers(tmp_path: Path) -> None:
    # PR #4240 review: LuaLS does not end on `exit`, and the timeout of the
    # wait for it threw away every answer it had given.
    with patch.object(client.subprocess, "Popen") as popen:
        process = popen.return_value.__enter__.return_value
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(
            _frame({"id": 1, "result": {"capabilities": {}}})
            + _frame({"id": 2, "result": None})
        )
        process.wait.side_effect = client.subprocess.TimeoutExpired("luals", 1)
        process.poll.return_value = None
        with client.session("luals", tmp_path / "src", tmp_path / "meta") as server:
            assert server.number == 1
        assert server.number == 2
        process.kill.assert_called_once_with()


_NESTED = """---@class Top
local M = { stroke = function(self) return 1 end }
M.paint = function(self) return 1 end
function M:show() return 1 end

local function factory()
  local ready = true
  ---@class Inner
  local M = { stroke = function(self) return 2 end }
  M.paint = function(self) return 2 end
  function M:show() return 2 end
  return M
end
local make = function()
  ---@class Unnamed
  local M = {}
  M.paint = function(self) return 3 end
  return M
end

---@param top Top
local function draw_top(top) top:paint(); top:show(); top:stroke() end
---@param inner Inner
local function draw_inner(inner) inner:paint(); inner:show(); inner:stroke() end
---@param other Unnamed
local function draw_unnamed(other) other:paint() end
"""


def _nested_facts(root: Path) -> SemanticFacts:
    """What LuaLS 3.18 answers for `_NESTED`: a method by its name, a function
    assigned to a member by the name and by the function, a class by the word
    in its `---@class` line."""
    uri = unquote((root / "nested.lua").as_uri())
    lines = _NESTED.splitlines()

    def at(row: int, text: str) -> Location:
        return Location(uri, row, lines[row].index(text))

    def member(row: int, name: str) -> tuple[Location, ...]:
        return at(row, name), at(row, "function(")

    top, inner, unnamed = 21, 23, 25
    answers = {
        (client.TYPE_DEFINITION, at(top, "top:paint")): (at(0, "Top"),),
        (client.DEFINITION, at(top, "paint")): member(2, "paint"),
        (client.TYPE_DEFINITION, at(top, "top:show")): (at(0, "Top"),),
        (client.DEFINITION, at(top, "show")): (at(3, "show"),),
        (client.TYPE_DEFINITION, at(top, "top:stroke")): (at(0, "Top"),),
        (client.DEFINITION, at(top, "stroke")): member(1, "stroke"),
        (client.TYPE_DEFINITION, at(inner, "inner:paint")): (at(7, "Inner"),),
        (client.DEFINITION, at(inner, "paint")): (),
        (client.TYPE_DEFINITION, at(inner, "inner:show")): (at(7, "Inner"),),
        (client.DEFINITION, at(inner, "show")): (at(10, "show"),),
        (client.TYPE_DEFINITION, at(inner, "inner:stroke")): (at(7, "Inner"),),
        (client.DEFINITION, at(inner, "stroke")): member(8, "stroke"),
        (client.TYPE_DEFINITION, at(unnamed, "other:paint")): (at(14, "Unnamed"),),
        (client.DEFINITION, at(unnamed, "paint")): member(16, "paint"),
    }
    server = MagicMock()
    server.lookup.side_effect = lambda method, _uri, row, column: answers.get(
        (method, Location(uri, row, column)), ()
    )
    index = SourceIndex()
    parser = load_parsers()[0][_LUA]
    index.add("nested.lua", uri, parser.parse(_NESTED.encode()).root_node)
    return index.facts(server, root / "meta")


_NESTED_CALLS = {
    "proj.nested.draw_top": {
        "proj.nested.M.paint",
        "proj.nested.M:show",
        "proj.nested.M.stroke",
    },
    "proj.nested.draw_inner": {
        "proj.nested.factory.M.paint",
        "proj.nested.M:show@11",
        "proj.nested.factory.M.stroke",
    },
    "proj.nested.draw_unnamed": {"proj.nested.make.M.paint"},
}


def test_a_nested_class_table_keeps_its_own_functions(repo: Path) -> None:
    # PR #4240 review: the table's bare name led to the file's own `M.paint`,
    # recorded as exact.
    (repo / "nested.lua").write_text(_NESTED, encoding="utf-8")
    facts = _nested_facts(repo)
    with patch.object(FRONTENDS[_LUA], "run", return_value=facts):
        calls = _targets(repo)
    assert {caller: calls[caller] for caller in _NESTED_CALLS} == _NESTED_CALLS


@pytest.mark.parametrize("scoped", [False, True], ids=["sync", "reingest"])
def test_a_reused_updater_forgets_luals_once_it_is_switched_off(
    repo: Path, monkeypatch: pytest.MonkeyPatch, scoped: bool
) -> None:
    # PR #4240 review: neither path cleared the answers of the run before.
    nested = repo / "nested.lua"
    nested.write_text(_NESTED, encoding="utf-8")
    store = _StatefulIngestor()
    parsers = load_parsers()
    with patch.object(FRONTENDS[_LUA], "run", return_value=_nested_facts(repo)):
        updater = GraphUpdater(store, repo, *parsers)
        updater.run(force=True)
    monkeypatch.setattr(settings, "LUA_FRONTEND", cs.LuaFrontend.HEURISTIC)
    nested.write_text(_NESTED.replace("top:show()", "top:stay()"), encoding="utf-8")
    if scoped:
        updater.reingest(["nested.lua"])
    else:
        updater.run(force=False)
    clean = _StatefulIngestor()
    GraphUpdater(clean, repo, *parsers).run(force=True)
    assert _snapshot(store) == _snapshot(clean)


@pytest.fixture
def luals(monkeypatch: pytest.MonkeyPatch) -> None:
    binary = os.getenv("CGR_TEST_LUALS")
    if not binary:
        pytest.skip("Set CGR_TEST_LUALS to the lua-language-server executable")
    monkeypatch.setenv(
        "PATH", str(Path(binary).parent) + os.pathsep + os.environ["PATH"]
    )


@pytest.mark.usefixtures("luals")
def test_luals_live_nested_tables(repo: Path) -> None:
    (repo / "nested.lua").write_text(_NESTED, encoding="utf-8")
    calls = _targets(repo)
    assert {caller: calls[caller] for caller in _NESTED_CALLS} == _NESTED_CALLS


@pytest.mark.usefixtures("luals")
def test_luals_live(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert list(frontend.lua_fingerprint())
    adapter = FRONTENDS[_LUA]
    facts = adapter.run(repo, [])
    calls = facts.resolved_call_sites
    assert calls["main.lua", 3, _PREFIX + 2, "show"].target_file == "red.lua"
    assert calls["main.lua", 11, 7, "show"].target_file == "blue.lua"
    assert calls["main.lua", 12, 11, "show"].target_file == "blue.lua"
    assert calls["main.lua", 15, 8, "show"].target_file == "red.lua"
    assert facts.expression_types["main.lua", 3, _PREFIX].name == "M"
    assert ("main.lua", 5, 16, "len") in facts.external_sites
    graph = _targets(repo)
    assert graph["proj.main.draw"] == {"proj.red.M:show", "proj.red.M.paint"}
    assert graph["proj.main.render"] == {
        "proj.main.choose",
        "proj.red.M:show",
        "proj.blue.Blue:show",
    }
    monkeypatch.setattr(settings, "LUA_FRONTEND", cs.LuaFrontend.HEURISTIC)
    assert graph["proj.plain.read"] == _targets(repo)["proj.plain.read"]
