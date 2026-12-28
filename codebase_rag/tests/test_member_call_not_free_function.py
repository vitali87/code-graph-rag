"""Member syntax alone cannot reach an unrelated free function.

`recv.name()` / `p->name()` can only call a method. When cgr could not type
the receiver, its name fallbacks still offered free functions, so
`s.is_none()` bound a `#[test] fn is_none` in another crate and
`h->swap(x)` the file's namespace-level `swap` (issue #3176; helix 404,
ripgrep 315, aria2 282 such edges).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from evals.cgr_graph import _StatefulIngestor

_RUST = {
    "Cargo.toml": '[package]\nname = "rsm2f"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": """\
pub mod util;

pub struct Stats;
pub struct SearchResult;

impl SearchResult {
    pub fn stats(&self) -> Option<Stats> { None }
}

pub struct Writer;

impl Writer {
    pub fn flush(&self) {}
}

fn stats(n: usize) -> Option<Stats> { if n > 0 { None } else { None } }

pub fn run(r: &SearchResult, digits: &str) -> bool {
    let s = r.stats();
    let _ = stats(digits.len());
    s.is_none() && digits.len() > 0
}

pub fn drain() {
    let w = external::make();
    w.flush();
}

pub fn path_call() -> u32 {
    util::helper()
}
""",
    "src/util.rs": "pub fn helper() -> u32 {\n    1\n}\n",
    "tests/basic.rs": "#[test]\nfn is_none() {}\n\n#[test]\nfn len() {}\n",
}
_CPP = {
    "a.cpp": """\
void swap(int& a, int& b) { int t = a; a = b; b = t; }
int data() { return 1; }
namespace ns { int helper() { return 2; } }
struct Holder { int v; };

void use(Holder* h, Holder obj, int x, int y) {
    h->swap(x);
    obj.data();
    swap(x, y);
    ns::helper();
}
""",
    # C++ calls a free function through a callable data member just as C
    # does: a function-pointer field or a `std::function`.
    "cb.cpp": """\
#include <functional>

int open_dev() { return 37; }
int on_close() { return 0; }
struct Ops { int (*open_dev)(); std::function<int()> on_close; };

int start(Ops* o) { return o->open_dev(); }
int stop(Ops& o) { return o.on_close(); }
""",
    # A typed receiver reaches a free function only through a callable
    # member its own type, or a base, declares.
    "typed.cpp": """\
#include <string>

int size() { return 1; }
struct Table { int (*size)(); };
struct Sub : Table {};
struct Plain { int v; };

int on_std(std::string s) { return s.size(); }
int on_plain(Plain p) { return p.size(); }
int on_base(Sub* t) { return t->size(); }
""",
    # Two types share a name; the receiver's qualifier is lost in typing.
    "ns.cpp": """\
struct Dev { int x; };
namespace b { struct Dev { int (*ns_cb)(); }; }

int ns_cb() { return 1; }
int ns_run(b::Dev* o) { return o->ns_cb(); }
""",
    "ops.c": """\
int open_dev(void) { return 0; }
struct ops { int (*open_dev)(void); };

int start(struct ops* o) {
    return o->open_dev();
}
""",
}

_Calls = dict[tuple[str, str], str]


def _calls(root: Path, files: dict[str, str], grammar: str) -> _Calls:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing=grammar)
    out: _Calls = {}
    for c in get_relationships(mock, cs.RelationshipType.CALLS):
        props = c.kwargs.get("properties") or {}
        key = (str(c.args[0][2]).split(".", 1)[1], str(c.args[2][2]).split(".", 1)[1])
        out[key] = str(props.get(cs.KEY_RESOLUTION))
    return out


@pytest.fixture(scope="module")
def rust(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(tmp_path_factory.mktemp("rs3176") / "rsm2f", _RUST, "rust")


@pytest.fixture(scope="module")
def cpp(tmp_path_factory: pytest.TempPathFactory) -> _Calls:
    return _calls(tmp_path_factory.mktemp("cpp3176") / "cxx", _CPP, "cpp")


def test_a_rust_method_call_skips_free_functions(rust: _Calls) -> None:
    callees = {to for (src, to) in rust if src == "src.lib.run"}
    assert not callees & {"tests.basic.is_none", "tests.basic.len"}, rust


def test_compound_cpp_calls_do_not_resolve_as_bare_names(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path / "compound",
        {
            "site.cpp": """#include <string>
void swap(std::string&, std::string&) {}
int data() { return 1; }
int read() { return 0; }
struct Channel { int read() { return 2; } };
struct Info { std::string socket; Channel channel; };
void send(Info* info, std::string other) {
    info->socket.swap(other);
    (info->socket).data();
    info->channel.read();
}
auto make() { return std::string(); }
void chained() { make().data(); }
void direct(std::string& a, std::string& b) { swap(a, b); data(); }
struct Derived: std::string { void check() { this->data(); } };
struct Device: Channel { int parse() { return this->read(); } };
template<class T> int relay(T* info) { return info->channel.read(); }
int run() { return 1; }
struct Callback { int (*run)(); };
struct App { Callback cb; };
int invoke(App* app) { return app->cb.run(); }
void clear() {}
struct A { void clear() {} };
struct B { void clear() {} };
void reset(Info* info) { info->socket.clear(); }
"""
        },
        "cpp",
    )
    for source in ("send", "chained", "Derived.check"):
        for name in ("swap", "data", "read"):
            assert (f"site.{source}", f"site.{name}") not in calls, calls
    assert calls[("site.send", "site.Channel.read")] == "exact"
    assert calls[("site.relay", "site.Channel.read")] == "heuristic"
    assert calls[("site.Device.parse", "site.Channel.read")] == "exact"
    assert ("site.invoke", "site.run") in calls
    assert not [to for src, to in calls if src == "site.reset"]
    assert ("site.chained", "site.make") in calls
    assert calls[("site.direct", "site.swap")] == "exact"
    assert calls[("site.direct", "site.data")] == "exact"


def test_rust_generic_and_chained_member_calls_skip_free_functions(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path / "rust",
        {
            "Cargo.toml": _RUST["Cargo.toml"],
            "src/lib.rs": """fn parse() {}
fn is_none() {}
pub fn check(digits: &str) -> bool {
    let _ = digits.parse::<u64>();
    digits.chars().next().is_none()
}
""",
            "examples/run.rs": "struct Local; impl Local { fn chars(&self) {} }",
            "tests/check.rs": "struct Local; impl Local { fn parse(&self) {} }",
            "benches/run.rs": "struct Local; impl Local { fn next(&self) {} }",
        },
        "rust",
    )
    assert not [to for src, to in calls if src == "src.lib.check"], calls


def test_a_cpp_member_call_skips_free_functions(cpp: _Calls) -> None:
    callees = {to for (src, to) in cpp if src == "a.use"}
    assert "a.data" not in callees, cpp
    assert cpp.get(("a.use", "a.swap")) == "exact", cpp


@pytest.mark.parametrize("caller", ["typed.on_std", "typed.on_plain"])
def test_a_callable_member_of_another_type_does_not_exempt_a_typed_receiver(
    cpp: _Calls, caller: str
) -> None:
    # `Table` declares `int (*size)()`, but a `std::string` or a `Plain`
    # receiver holds no such member, so `s.size()` is not the free `size`.
    assert (caller, "typed.size") not in cpp, cpp


@pytest.mark.parametrize(
    ("caller", "callee", "resolution"),
    [
        ("src.lib.run", "src.lib.SearchResult.stats", "exact"),
        ("src.lib.run", "src.lib.stats", "exact"),
        ("src.lib.path_call", "src.util.helper", "exact"),
        ("src.lib.drain", "src.lib.Writer.flush", "heuristic"),
    ],
    ids=["typed-method", "bare-free-fn", "path-free-fn", "untyped-to-a-method"],
)
def test_rust_calls_that_can_reach_their_target_still_do(
    rust: _Calls, caller: str, callee: str, resolution: str
) -> None:
    # Negatives: a typed call, a bare or path call to a free function, and an
    # untyped member call to a same-named method keep their edges.
    assert rust.get((caller, callee)) == resolution, rust


@pytest.mark.parametrize(
    ("caller", "callee"),
    [
        ("a.use", "a.ns.helper"),
        ("ops.start", "ops.open_dev"),
        ("cb.start", "cb.open_dev"),
        ("cb.stop", "cb.on_close"),
        ("typed.on_base", "typed.size"),
        ("ns.ns_run", "ns.ns_cb"),
    ],
    ids=[
        "qualified-free-fn",
        "c-function-pointer-table",
        "cpp-function-pointer-field",
        "cpp-std-function-field",
        "cpp-inherited-function-pointer-field",
        "cpp-function-pointer-field-of-a-same-named-type",
    ],
)
def test_cpp_and_c_calls_that_can_reach_a_free_function_still_do(
    cpp: _Calls, caller: str, callee: str
) -> None:
    # Negatives: `ns::helper()` names a free function, and `o->open_dev()`
    # through a function-pointer table names one too, in C and in C++.
    assert (caller, callee) in cpp, cpp


_OPS_HEADER = """\
#include <functional>

struct Ops { int (*cb)(); std::function<int()> fn; };
"""
_OPS_CALLER = """\
#include "ops.h"

int cb() { return 1; }
int fn() { return 2; }
int other() { return 3; }

int run(Ops* o) { return o->cb() + o->fn() + o->other(); }
"""


def _stored_calls(store: _StatefulIngestor, caller: str) -> set[str]:
    return {
        str(target)
        for _, source, rel, _, target in store.edges
        if rel == cs.RelationshipType.CALLS.value and str(source) == caller
    }


def test_an_incremental_run_keeps_callable_members_of_an_unchanged_header(
    tmp_path: Path,
) -> None:
    # Re-parsing only the caller leaves the struct's header to rehydration
    # from the graph, so its callable members have to survive the round trip
    # (#3220 review). `o->other()` names no callable member and stays unbound.
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.CPP not in parsers:
        pytest.skip("cpp parser not available")
    root = tmp_path / "cbinc"
    root.mkdir()
    (root / "ops.h").write_text(_OPS_HEADER, encoding="utf-8")
    (root / "main.cpp").write_text(_OPS_CALLER, encoding="utf-8")
    expected = {"cbinc.main.cb", "cbinc.main.fn"}
    store = _StatefulIngestor()

    def sync(force: bool) -> set[str]:
        GraphUpdater(
            ingestor=store, repo_path=root, parsers=parsers, queries=queries
        ).run(force=force)
        return _stored_calls(store, "cbinc.main.run")

    assert sync(force=True) == expected
    (root / "main.cpp").write_text(_OPS_CALLER + "// touched\n", encoding="utf-8")
    assert sync(force=False) == expected


def test_a_deleted_type_takes_its_callable_members_with_it(tmp_path: Path) -> None:
    # Watch mode deletes or re-parses a header: the names its types declared
    # stop letting `o->cb()` reach a free `cb`, unless another type still
    # declares them (Greptile, PR #3220).
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.CPP not in parsers:
        pytest.skip("cpp parser not available")
    root = tmp_path / "cbdel"
    root.mkdir()
    (root / "ops.h").write_text(_OPS_HEADER, encoding="utf-8")
    (root / "hooks.h").write_text("struct Hooks { int (*cb)(); };\n", encoding="utf-8")
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=root, parsers=parsers, queries=queries
    )
    updater.run()
    fields = updater.factory.definition_processor.cpp_callable_fields
    resolver = updater.factory.call_processor._resolver
    assert resolver.cpp_callable_fields is fields
    assert set(fields) == {"cb", "fn"}, fields

    (root / "ops.h").unlink()
    updater.remove_file_from_state(root / "ops.h")
    assert set(fields) == {"cb"}, fields
    assert not resolver._cpp_callable_member(cs.SupportedLanguage.CPP, "fn")

    (root / "hooks.h").write_text("struct Hooks { int cb; };\n", encoding="utf-8")
    updater.remove_file_from_state(root / "hooks.h")
    assert not fields, fields


_PYTHON_MEMBERS = {
    "filters.py": """\
def lower(value):
    return value.lower()

def join(value, sep):
    return sep.join(value)
""",
    "util.py": """\
def close(): pass
""",
    "views.py": """\
import util as helper

def flush(): pass
def request(): pass
def render(): pass

def norm(value): return value.lower()
def csv(items): return ", ".join(items)
def done(stream): stream.flush()
def shut(stream): stream.close()
def real(): helper.close()
def run(x): return x.render()
def local(): return flush()

class Widget:
    def render(self): pass

class Client:
    def request(self): pass
    def send(self): self.request()
""",
}

_PHP_MEMBERS = {
    "helpers.php": """\
<?php
namespace App;
function close() {}
""",
    "Views.php": """\
<?php
namespace App;
function flush() {}
class Views {
    public function shut($conn) { $conn->close(); }
    public function optional($conn) { $conn?->flush(); }
    public function local() { flush(); }
}
""",
}

_LUA_MEMBERS = {
    "util.lua": """\
local function flush() end
return {}
""",
    "views.lua": """\
local function close() end
local function done(stream) stream.flush() end
local function shut(stream) stream.close() end
local function real() close() end
local M = {}
function M.flushTable() end
function M.dispatch() M.flushTable() end
function M.untyped(other) other.flushTable() end
return M
""",
}


def test_python_member_lookups_skip_free_functions(tmp_path: Path) -> None:
    calls = _calls(tmp_path, _PYTHON_MEMBERS, "python")
    external = {
        "filters.lower",
        "filters.join",
        "views.norm",
        "views.csv",
        "views.done",
        "views.shut",
    }
    assert not {src for src, _ in calls} & external
    assert calls.get(("views.real", "util.close")) == "exact"
    assert calls.get(("views.local", "views.flush")) == "exact"
    assert ("views.run", "views.render") not in calls
    assert {dst for src, dst in calls if src == "views.Client.send"} == {
        "views.Client.request"
    }


def test_script_import_uses_its_sibling_and_does_not_borrow_other_modules(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        {
            "tasks/tool.py": (
                "import helper as local\nimport external\n"
                "def main():\n    local.run()\n    external.flush()\n"
            ),
            "tasks/helper.py": "def run(): pass\n",
            "other/helper.py": "def run(): pass\n",
            "other/external.py": "def flush(): pass\n",
            "other/client.py": "class Client:\n    def run(self): pass\n",
        },
        "python",
    )
    assert {dst for src, dst in calls if src == "tasks.tool.main"} == {
        "tasks.helper.run"
    }


def test_php_member_lookups_skip_free_functions(tmp_path: Path) -> None:
    calls = _calls(tmp_path, _PHP_MEMBERS, "php")
    assert not {dst for src, dst in calls if src.endswith((".shut", ".optional"))}
    assert any(src.endswith(".local") and dst.endswith(".flush") for src, dst in calls)


def test_lua_member_lookups_skip_free_functions(tmp_path: Path) -> None:
    calls = _calls(tmp_path, _LUA_MEMBERS, "lua")
    assert not {dst for src, dst in calls if src in {"views.done", "views.shut"}}
    assert calls.get(("views.real", "views.close")) == "exact"
    assert calls.get(("views.M.dispatch", "views.M.flushTable")) == "exact"
    assert calls.get(("views.M.untyped", "views.M.flushTable")) == "heuristic"


def test_a_returned_lua_table_offers_its_own_functions(tmp_path: Path) -> None:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.LUA not in parsers:
        pytest.skip("lua parser not available")
    root = tmp_path / "luaret"
    root.mkdir()
    (root / "plugin.lua").write_text(
        """local function named() end
local function hidden() end
function global() hidden() end
return { setup = function() end, named = named }
""",
        encoding="utf-8",
    )
    caller = """local M = {}
function M.start(value)
  value.setup()
  value.named()
  value.hidden()
  value.global()
end
return M
"""
    (root / "main.lua").write_text(caller, encoding="utf-8")
    store = _StatefulIngestor()

    def sync(force: bool) -> set[str]:
        GraphUpdater(
            ingestor=store, repo_path=root, parsers=parsers, queries=queries
        ).run(force=force)
        return _stored_calls(store, "luaret.main.M.start")

    expected = {"luaret.plugin.setup", "luaret.plugin.named"}
    assert sync(force=True) == expected
    # The caller alone is read again; the table's file comes from the graph.
    (root / "main.lua").write_text(caller + "-- touched\n", encoding="utf-8")
    assert sync(force=False) == expected
