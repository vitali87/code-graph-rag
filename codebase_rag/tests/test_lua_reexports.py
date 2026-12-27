"""Lua tables can expose a local or imported function under a new name (#3325)."""

from pathlib import Path

from codebase_rag.tests.test_inherited_bare_calls import _callees, _calls


def test_lua_reexported_functions_keep_their_definition(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "app/core/util.lua": """local lib = {}
function lib.warning(text) print(text) end
return lib
""",
            "app/util.lua": """local core = require("app.core.util")
local function helper() end
local util = { warn = core.warning, renamed = helper }
util.warning = core.warning
util.direct = require("app.core.util").warning
function util.inside() util.warning("careful") end
return util
""",
            "proxy.lua": """local util = require("app.util")
return { notify = util.warning }
""",
            "aaa.lua": """local patch = {}
function patch.warning() end
function patch.warn() end
return patch
""",
            "main.lua": """local api = require("app.util")
local proxy = require("proxy")
local function forward() api.warning("test") end
local function field() api.warn("test") end
local function direct() api.direct("test") end
local function through() proxy.notify("test") end
local function local_func() api.renamed() end
local function inner()
  local nested = require("app.util")
  nested.warning("test")
end
local function shadow(api) api.warning("test") end
return { forward, field, direct, through, local_func, inner, shadow }
""",
        },
        "lua",
    )
    for caller in (
        "main.forward",
        "main.field",
        "main.direct",
        "main.through",
        "main.inner",
        "app.util.util.inside",
    ):
        assert _callees(calls, caller) == {"app.core.util.lib.warning": "exact"}
    assert not _callees(calls, "main.shadow")
    assert _callees(calls, "main.local_func") == {"app.util.helper": "exact"}


def test_lua_reexport_cycles_external_members_and_replacement(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "a.lua": """local b = require("b")
local a = {}
a.loop = b.loop
a.inspect = require("inspect").inspect
a.replaced = b.loop
function a.replaced() end
return a
""",
            "b.lua": """local a = require("a")
local b = { loop = a.loop }
return b
""",
            "other.lua": """function inspect() end
function loop() end
""",
            "main.lua": """local a = require("a")
local function run() a.loop(); a.inspect(); a.replaced() end
return run
""",
        },
        "lua",
    )
    assert _callees(calls, "main.run") == {"a.a.replaced": "exact"}


def test_parentheses_preserve_lua_reexport_targets(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "core.lua": """local function show() end
return ({ display = ((show)) })
""",
            "proxy.lua": """local core = require("core")
local proxy = {}
proxy.render = ((core.display))
return proxy
""",
            "main.lua": """local proxy = require("proxy")
local function run() proxy.render() end
return run
""",
        },
        "lua",
    )
    assert _callees(calls, "main.run") == {"core.show": "exact"}


def test_saved_field_keeps_the_original_function(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "lib.lua": """local function first() end
local function second() end
local M = { run = first }
M.saved = M.run
M.run = second
return M
""",
            "main.lua": """local lib = require("lib")
local function run() lib.saved() end
local function latest() lib.run() end
""",
        },
        "lua",
    )
    assert _callees(calls, "main.run") == {"lib.first": "exact"}
    assert _callees(calls, "main.latest") == {"lib.second": "exact"}


def test_local_require_does_not_replace_a_chunk_import(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "a.lua": "local A = {}; function A.run() end; return A",
            "b.lua": "local B = {}; function B.run() end; return B",
            "lib.lua": """local dep = require("a")
local M = { run = dep.run }
local function nested()
    local dep = require("b")
    return dep.run()
end
return M
""",
            "main.lua": """local lib = require("lib")
local function run() lib.run() end
""",
        },
        "lua",
    )
    assert _callees(calls, "main.run") == {"a.A.run": "exact"}


def test_a_copied_field_keeps_a_function_declared_on_the_table(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "lib.lua": """local function second() end
local M = {}
function M.run() end
function M:walk() end
M.stop = function() end
M.saved = M.run
M.again = M.saved
M.strolled = M.walk
M.halted = M.stop
M.run = second
M.walk = second
M.stop = second
function M.inside() M.saved() end
return M
""",
            "main.lua": """local lib = require("lib")
local function run() lib.saved() end
local function twice() lib.again() end
local function walk() lib.strolled() end
local function stop() lib.halted() end
local function latest() lib.run() end
""",
        },
        "lua",
    )
    for caller in ("main.run", "main.twice", "lib.M.inside"):
        assert _callees(calls, caller) == {"lib.M.run": "exact"}
    assert _callees(calls, "main.walk") == {"lib.M:walk": "exact"}
    assert _callees(calls, "main.stop") == {"lib.M.stop": "exact"}
    assert _callees(calls, "main.latest") == {"lib.second": "exact"}


def test_a_statement_reads_every_value_before_it_writes(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "lib.lua": """local function first() end
local function second() end
local M = { run = first, late = first }
M.run, M.saved = second, M.run
M.late = second
M.after = M.late
return M
""",
            "main.lua": """local lib = require("lib")
local function saved() lib.saved() end
local function run() lib.run() end
local function after() lib.after() end
return { saved, run, after }
""",
        },
        "lua",
    )
    assert _callees(calls, "main.saved") == {"lib.first": "exact"}
    assert _callees(calls, "main.run") == {"lib.second": "exact"}
    assert _callees(calls, "main.after") == {"lib.second": "exact"}
