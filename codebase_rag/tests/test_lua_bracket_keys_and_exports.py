"""Lua `t["key"] = function` bodies keep their calls, and a module's returned
value roots dead-code (issue #2578).

Two gaps made `cgr dead-code` report most of a Lua library's public API:

1. A function assigned to a bracket-indexed target (`tests["clamp"] =
   function() ... end`) was registered as `anonymous_<row>_<col>` and the
   call pass skipped its body, so every call in it was lost. The dotted form
   (`tests.dotted = function`) and `local function named()` were linked, and
   are the controls here.
2. The value a module returns (`return M`, `return named`, `return { ... }`)
   is its public API, but nothing in it was a reachability root, so a public
   function with no in-repo caller (or whose callers were themselves
   unrooted) was reported as dead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.dead_code import dead_code_from_graph, default_dead_code_config
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _capture

PROJECT = "proj"


MOD_LUA = """\
local M = {}
local function private_helper(x) return x end
local function unused_private() return 0 end
function M.clamp(x, lo, hi) return private_helper(math.min(math.max(x, lo), hi)) end
function M.unused_public(x) return x end
function M:describe() return self end
M.assigned = function() return 1 end
M["bracketed"] = function() return 2 end
M["x.y"] = function() return 3 end
return M
"""


USE_LUA = """\
local mod = require "mod"
local tests = {}
tests["clamp"] = function()
  assert(mod.clamp(8, 5, 10) == 8)
end
tests.dotted = function()
  return mod.clamp(1, 2, 3)
end
local function named()
  return mod.clamp(4, 5, 6)
end
tests["a"]["b"] = function() return mod.clamp(0, 0, 0) end
tests['quoted'] = function() return mod.clamp(1, 1, 1) end
for _, t in pairs(tests) do t() end
return named
"""


KEYS_LUA = """\
local lume = require "mod"
local tests = {}
tests["lume.clamp"] = function()
  return lume.clamp(1, 2, 3)
end
tests["has space"] = function() return lume.clamp(0, 0, 0) end
tests["end"] = function() return lume.clamp(0, 0, 1) end
tests[1] = function() return lume.clamp(0, 1, 1) end
tests["x.y"] = function()
  pcall(function() lume.clamp(3, 3, 3) end)
end
tests["ok"] = 42
"""


RET_TABLE_LUA = """\
local function helper() return 1 end
local function local_fn() return helper() end
local function private() return 2 end
local function outer()
  local function local_fn() return 3 end
  return { inner = function() return 4 end }
end
return {
  name = function() return helper() end,
  alias = local_fn,
  nested = { deep = function() return 5 end },
  function() return helper() end,
}
"""


RET_FN_LUA = """\
local function helper() return 1 end
return function() return helper() end
"""


SCRIPT_LUA = """\
local function lonely() return 1 end
lonely_table = {}
"""


CFG_LUA = """\
local cfg = { a = 1, b = "x", ["c"] = true, nested = { d = 2 }, [k] = false }
cfg["e"] = 42
cfg.f = "s"
return cfg
"""


ALIAS_LUA = """\
local M = {}
function M.f() return 1 end
local api = M
local other = {}
local other_alias = other
function other_alias.h() return 3 end
return api
"""


ALIAS_BACK_LUA = """\
local M = {}
local api = M
function api.g() return 2 end
return M
"""


SHADOW_LUA = """\
local M = {}
function M.used() return 1 end
local function build()
  local M = {}
  function M.other() return 2 end
  M.assigned = function() return 3 end
  M["bracketed"] = function() return 4 end
  return M
end
local function extend(M)
  function M.added() return 5 end
end
local function install()
  function M.late() return 6 end
end
install()
do
  local M = {}
  function M.scoped() return 7 end
end
for _, M in ipairs({}) do
  function M.looped() return 8 end
end
function M.after() return 9 end
return M
"""


FILES = {
    "mod.lua": MOD_LUA,
    "use.lua": USE_LUA,
    "keys.lua": KEYS_LUA,
    "ret_table.lua": RET_TABLE_LUA,
    "ret_fn.lua": RET_FN_LUA,
    "script.lua": SCRIPT_LUA,
    "cfg.lua": CFG_LUA,
    "alias.lua": ALIAS_LUA,
    "alias_back.lua": ALIAS_BACK_LUA,
    "shadow.lua": SHADOW_LUA,
}


class _Graph:
    def __init__(self, root: Path) -> None:
        ingestor = _capture(root, PROJECT)
        self.functions: dict[str, dict[str, object]] = {
            str(uid).removeprefix(f"{PROJECT}."): dict(props)
            for (label, uid), props in ingestor.nodes.items()
            if label == cs.NodeLabel.FUNCTION.value
        }
        self.calls: set[tuple[str, str]] = {
            (
                str(src).removeprefix(f"{PROJECT}."),
                str(dst).removeprefix(f"{PROJECT}."),
            )
            for (_sl, src, rel, _tl, dst) in ingestor.rels
            if rel == cs.RelationshipType.CALLS.value
        }
        self.dead = {
            qn.removeprefix(f"{PROJECT}.")
            for qn in dead_code_from_graph(
                ingestor.nodes,
                list(ingestor.rels),
                f"{PROJECT}.",
                default_dead_code_config(include_tests=False, include_classes=False),
            )
        }

    def callees(self, caller: str) -> set[str]:
        return {dst for src, dst in self.calls if src == caller}

    def qn_at(self, module: str, line: int) -> str:
        """The function defined on 1-based `line` of `module`, whatever
        duplicate-name suffix its qn carries."""
        return next(
            qn
            for qn, props in self.functions.items()
            if qn.startswith(f"{module}.") and props[cs.KEY_START_LINE] == line
        )


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> _Graph:
    parsers, _queries = load_parsers()
    if cs.SupportedLanguage.LUA not in parsers:
        pytest.skip("lua parser not available")
    root = tmp_path_factory.mktemp("lua2578") / PROJECT
    root.mkdir()
    for name, body in FILES.items():
        (root / name).write_text(body, encoding="utf-8")
    return _Graph(root)


class TestBracketKeyFunctions:
    def test_string_key_names_the_function_like_the_dotted_form(
        self, graph: _Graph
    ) -> None:
        # `tests["clamp"] = function` is `tests.clamp = function`: same qn,
        # same name the dotted assignment form gets.
        assert "use.tests.clamp" in graph.functions, sorted(graph.functions)
        assert graph.functions["use.tests.clamp"][cs.KEY_NAME] == "tests.clamp"
        assert graph.functions["use.tests.dotted"][cs.KEY_NAME] == "tests.dotted"

    def test_string_key_body_keeps_its_calls(self, graph: _Graph) -> None:
        assert graph.callees("use.tests.clamp") == {"mod.M.clamp"}

    def test_bracket_key_on_module_table_is_its_member(self, graph: _Graph) -> None:
        assert graph.functions["mod.M.bracketed"][cs.KEY_NAME] == "M.bracketed"


class TestModuleExports:
    def test_exported_members_of_the_module_table_are_roots(
        self, graph: _Graph
    ) -> None:
        for qn in (
            "mod.M.clamp",
            "mod.M.unused_public",
            "mod.M:describe",
            "mod.M.assigned",
            "mod.M.bracketed",
        ):
            assert graph.functions[qn][cs.KEY_IS_EXPORTED] is True, qn
            assert qn not in graph.dead, qn
        # Called only from exported `M.clamp`: live through it.
        assert "mod.private_helper" not in graph.dead

    def test_returned_function_is_a_root(self, graph: _Graph) -> None:
        # `return named`: the module's value IS this function.
        assert graph.functions["use.named"][cs.KEY_IS_EXPORTED] is True
        assert "use.named" not in graph.dead

    def test_returned_table_constructor_roots_its_entries(self, graph: _Graph) -> None:
        # `return { name = function ... end, alias = local_fn, nested = {...} }`
        for qn in ("ret_table.name", "ret_table.local_fn", "ret_table.nested.deep"):
            assert graph.functions[qn][cs.KEY_IS_EXPORTED] is True, qn
            assert qn not in graph.dead, qn
        assert "ret_table.helper" not in graph.dead


class TestAliasesAndShadowing:
    def test_module_table_returned_through_a_local_alias_roots_its_members(
        self, graph: _Graph
    ) -> None:
        # `local api = M; return api`: `require` hands out `M` itself.
        qn = graph.qn_at("alias", 2)
        assert graph.functions[qn][cs.KEY_IS_EXPORTED] is True, qn
        assert qn not in graph.dead, qn


class TestNegative:
    """What must NOT change, and what must still be reported."""

    def test_functions_outside_the_returned_value_are_still_dead(
        self, graph: _Graph
    ) -> None:
        for qn in (
            "mod.unused_private",
            "ret_table.private",
            "ret_table.outer",
            # A local shadowing an exported name is a different binding.
            graph.qn_at("ret_table", 5),
            # A `return` inside a function returns from that function, not
            # from the module.
            "ret_table.outer.inner",
            # A file that returns nothing exports nothing.
            "script.lonely",
        ):
            assert qn in graph.functions, (qn, sorted(graph.functions))
            assert graph.functions[qn][cs.KEY_IS_EXPORTED] is not True, qn
            assert qn in graph.dead, qn
