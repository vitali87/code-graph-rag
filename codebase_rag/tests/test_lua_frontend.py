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
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.lua_frontend import client, frontend
from codebase_rag.parsers.lua_frontend.client import Client, Location
from codebase_rag.tests.conftest import get_relationships, run_updater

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
        ) -> Location | None:
            if uri.endswith("/main.lua"):
                return answers.get((method, row, column))
            return None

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
        assert adapter.applies(repo) and adapter.available()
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
    from codebase_rag.graph_updater import GraphUpdater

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
    assert connection.lookup(client.DEFINITION, uri, 0, 0) == Location(
        unquote(uri), 2, 5
    )
    assert connection.lookup(client.DEFINITION, uri, 0, 0) is None
    assert connection.lookup(client.TYPE_DEFINITION, uri, 0, 0) is None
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
    with pytest.raises(ValueError):
        Client(io.BytesIO(), io.BytesIO(data)).initialize(tmp_path)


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


def test_luals_live(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    binary = os.getenv("CGR_TEST_LUALS")
    if not binary:
        pytest.skip("Set CGR_TEST_LUALS to the lua-language-server executable")
    monkeypatch.setenv(
        "PATH", str(Path(binary).parent) + os.pathsep + os.environ["PATH"]
    )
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
