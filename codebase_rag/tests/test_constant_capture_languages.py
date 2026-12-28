"""Opt-in constants, their owners, and their declared types (#1806)."""

from pathlib import Path

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.test_parameter_nodes_end_to_end import _edges, _nodes
from evals.cgr_graph import _StatefulIngestor

_JAVA = """class Token {}
class Flags {
    /** Shared timeouts. */
    public static final int MAX_SIZE = 128, MIN_SIZE = 2;
    static final Token DEFAULT = new Token();
    final int perObject = 1;
    static int mutable = 0;
    interface Nested { int BATCH = 12; }
    void run() { final int local = 2; }
}
"""
_GO = """package limits

type Limit int

// Limits on the worker queue.
const (
    Small Limit = iota
    Large
    // Special limits.
    Read, Write = 3, 4
    _, Max = 5, 6
)
const MaxSize = 128
func size() int { const Local = 8; return Local }
"""
_RUST = """pub struct Size(u32);
/// Maximum size.
pub const MAX_SIZE: Size = Size(128);
pub static LABEL: &str = "job";
pub static mut CHANGED: u8 = 0;
const _: () = ();
pub fn size() -> u32 { const LOCAL: u32 = 2; LOCAL }
mod nested { pub const MAX_SIZE: u32 = 512; }
"""
_TYPESCRIPT = """export class Settings {}
/** Default configuration. */
export const CONFIG: Settings = new Settings(), MAX_SIZE: number = 128;
const { name: title, age } = {name:'x', age:2};
declare const FLAGS: number;
let mutable = 1;
export function size() { const LOCAL = 2; return LOCAL; }
"""


def _index(tmp_path: Path, sources: dict[str, str], *tokens: str) -> _StatefulIngestor:
    repo = tmp_path / "proj"
    repo.mkdir()
    for name, source in sources.items():
        (repo / name).write_text(source, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture(list(tokens)),
    ).run(force=True)
    return store


def test_class_constants_are_independent_of_field_capture(tmp_path: Path) -> None:
    store = _index(tmp_path, {"Flags.java": _JAVA}, "+constants")
    constants = _nodes(store, "Constant")
    owner = "proj.Flags.Flags"
    assert _edges(store, "DEFINES_CONSTANT") == {
        (owner, f"{owner}.MAX_SIZE"),
        (owner, f"{owner}.MIN_SIZE"),
        (owner, f"{owner}.DEFAULT"),
        (f"{owner}.Nested", f"{owner}.Nested.BATCH"),
    }
    assert len(constants) == 4
    first = constants[f"{owner}.MAX_SIZE"]
    assert first["value"] == "128"
    assert first["start_line"] == 4
    assert first["start_col"] == _JAVA.splitlines()[3].index("MAX_SIZE")
    assert first["path"] == "Flags.java"
    assert first["docstring"] == "Shared timeouts."
    assert constants[f"{owner}.MIN_SIZE"]["value"] == "2"
    assert constants[f"{owner}.DEFAULT"]["type_name"] == "Token"
    assert not _nodes(store, "Field")
    assert not _edges(store, "OF_TYPE")


def test_static_final_field_can_be_queried_as_either_label(tmp_path: Path) -> None:
    store = _index(
        tmp_path, {"Flags.java": _JAVA}, "+fields", "+constants", "+parameters"
    )
    qn = "proj.Flags.Flags.DEFAULT"
    assert qn in _nodes(store, "Field")
    assert qn in _nodes(store, "Constant")
    assert {
        label
        for label, source, rel, _, target in store.edges
        if source == qn and rel == "OF_TYPE" and target == "proj.Flags.Token"
    } == {"Field", "Constant"}


def test_go_group_pairs_names_values_and_shared_docs(tmp_path: Path) -> None:
    store = _index(tmp_path, {"limits.go": _GO}, "+constants", "+parameters")
    constants = _nodes(store, "Constant")
    assert {p["name"] for p in constants.values()} == {
        "Small",
        "Large",
        "Read",
        "Write",
        "Max",
        "MaxSize",
    }
    for name in ("Small", "Large", "Read", "Write", "Max"):
        assert "Limits on the worker queue." in str(
            constants[f"proj.limits.{name}"]["docstring"]
        )
    assert "Special limits." in str(constants["proj.limits.Read"]["docstring"])
    assert constants["proj.limits.Read"]["value"] == "3"
    assert constants["proj.limits.Write"]["value"] == "4"
    assert constants["proj.limits.Max"]["value"] == "6"
    assert constants["proj.limits.Small"]["value"] == "iota"
    assert "value" not in constants["proj.limits.Large"]
    assert constants["proj.limits.Large"]["type_name"] == "Limit"
    assert "docstring" not in constants["proj.limits.MaxSize"]
    assert ("proj.limits", "proj.limits.Small") in _edges(store, "DEFINES_CONSTANT")


def test_rust_module_ownership_and_static_mutability(tmp_path: Path) -> None:
    store = _index(tmp_path, {"options.rs": _RUST}, "+constants", "+parameters")
    constants = _nodes(store, "Constant")
    assert _edges(store, "DEFINES_CONSTANT") == {
        ("proj.options", "proj.options.MAX_SIZE"),
        ("proj.options", "proj.options.LABEL"),
        ("proj.options.nested", "proj.options.nested.MAX_SIZE"),
    }
    assert constants["proj.options.LABEL"]["type_name"] == "&str"
    assert constants["proj.options.MAX_SIZE"]["docstring"] == "Maximum size."
    assert constants["proj.options.nested.MAX_SIZE"]["value"] == "512"
    assert ("proj.options.MAX_SIZE", "proj.options.Size") in _edges(store, "OF_TYPE")


def test_only_module_bindings_in_js_ts_and_tsx(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "app.js": "export const MAX_SIZE = 128; const ID = 'id'; { const local = 1; }",
            "client.ts": _TYPESCRIPT,
            "view.tsx": "export const Label = <div/>;",
        },
        "+constants",
        "+parameters",
    )
    constants = _nodes(store, "Constant")
    assert set(constants) == {
        "proj.app.MAX_SIZE",
        "proj.app.ID",
        "proj.client.CONFIG",
        "proj.client.MAX_SIZE",
        "proj.client.title",
        "proj.client.age",
        "proj.client.FLAGS",
        "proj.view.Label",
    }
    assert constants["proj.app.ID"]["value"] == "'id'"
    assert constants["proj.view.Label"]["value"] == "<div/>"
    assert constants["proj.client.CONFIG"]["docstring"] == "Default configuration."
    assert constants["proj.client.CONFIG"]["type_name"] == "Settings"
    assert constants["proj.client.MAX_SIZE"]["type_name"] == "number"
    assert "value" not in constants["proj.client.age"]
    assert "value" not in constants["proj.client.FLAGS"]
    assert ("proj.client.CONFIG", "proj.client.Settings") in _edges(store, "OF_TYPE")


def test_long_values_stay_absent_and_default_capture_is_unchanged(
    tmp_path: Path,
) -> None:
    sources = {
        "app.js": f"const DATA = '{'x' * cs.CONSTANT_VALUE_MAX_CHARS}';",
        "Flags.java": _JAVA,
        "limits.go": _GO,
        "options.rs": _RUST,
    }
    default = _index(tmp_path, sources)
    assert not _nodes(default, "Constant")
    assert not _edges(default, "DEFINES_CONSTANT")
    enabled = tmp_path / "enabled"
    enabled.mkdir()
    store = _index(enabled, sources, "+constants")
    assert "value" not in _nodes(store, "Constant")["proj.app.DATA"]


def test_shared_constant_docs_survive_canonical_export(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "limits.go").write_text(_GO, encoding="utf-8")
    out = tmp_path / "out"
    ingestor = ProtobufFileIngestor(output_path=str(out), repo_path=str(repo))
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=resolve_capture(["+constants"]),
    ).run(force=True)
    ingestor.flush_all()
    index = pb.GraphCodeIndex.FromString((out / "index.bin").read_bytes())
    rows = {
        n.constant.name: n.constant
        for n in index.nodes
        if n.WhichOneof("payload") == "constant"
    }
    assert (
        rows["Small"].docstring
        == rows["Large"].docstring
        == "Limits on the worker queue."
    )


def test_class_and_file_constants_in_csharp_php_and_dart(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "Rules.cs": """namespace App;
public class Rules {
    public const int Max = 10, Min = 2;
    public static int Mutable = 3;
    int Read() { const int Local = 1; return Local; }
}
""",
            "server.php": """<?php
const MAX = 7, MIN = 2;
class Config {
    public const TIME = 3;
    private const string HOST = 'localhost';
    static public $size = 2;
}
""",
            "thing.dart": """const int maxSize = 128, minSize = 1;
const other = 2;
final mutable = 3;
class Flags {
    static const int limit = 5, id = 2;
    static final width = 3;
    final int count = 0;
    int run(){ const local = 4; return local; }
}
""",
        },
        "+constants",
    )
    rows = _nodes(store, "Constant")
    assert {r["name"]: r.get("value") for r in rows.values()} == {
        "Max": "10",
        "Min": "2",
        "MAX": "7",
        "MIN": "2",
        "TIME": "3",
        "HOST": "'localhost'",
        "maxSize": "128",
        "minSize": "1",
        "other": "2",
        "limit": "5",
        "id": "2",
        "width": "3",
    }
    assert rows["proj.server.Config.HOST"]["type_name"] == "string"
    assert rows["proj.thing.maxSize"]["type_name"] == "int"
    assert "type_name" not in rows["proj.thing.other"]
    assert rows["proj.thing.Flags.limit"]["type_name"] == "int"
    assert len(_edges(store, "DEFINES_CONSTANT")) == 12


def test_declarations_that_cannot_be_reassigned(tmp_path: Path) -> None:
    store = _index(
        tmp_path,
        {
            "colors.cpp": """constexpr int MAX = 10, MIN = 5;
const char* mutable_ptr = "a";
static const int LIMIT = 5;
struct Box { static constexpr int ID = 5; };
""",
            "style.c": """static const int DARK = 5, LIGHT = 2;
const int SIZE = 7;
const int* pointer;
void f(void) { const int local = 1; }
""",
            "params.scala": """object Settings {
    final val Max: Int = 5
    val min = 1
}
final val Key = "ok"
""",
            "foo.lua": """local max <const> = 5
local n, min <const> = 1, 3
function f() local shift <const> = 9 end
""",
            "rates.jl": """const COUNT = 4
const RATE::Float64 = 5.0
function work()
  local tmp = 1
end
""",
        },
        "+constants",
    )
    rows = _nodes(store, "Constant")
    assert {r["name"]: r.get("value") for r in rows.values()} == {
        "MAX": "10",
        "MIN": "5",
        "LIMIT": "5",
        "ID": "5",
        "DARK": "5",
        "LIGHT": "2",
        "SIZE": "7",
        "Max": "5",
        "Key": '"ok"',
        "max": "5",
        "min": "3",
        "COUNT": "4",
        "RATE": "5.0",
    }
    assert rows["proj.colors.Box.ID"]["type_name"] == "int"
    assert rows["proj.rates.RATE"]["type_name"] == "Float64"
    assert len(_edges(store, "DEFINES_CONSTANT")) == 13


def test_incremental_sync_requeues_types_and_removes_old_constants(
    tmp_path: Path,
) -> None:
    from codebase_rag.tests.test_constant_nodes_end_to_end import _reindex

    store = _index(
        tmp_path,
        {"Flags.java": _JAVA, "limits.go": _GO, "client.ts": _TYPESCRIPT},
        "+constants",
        "+parameters",
    )
    repo = tmp_path / "proj"
    typed = _edges(store, "OF_TYPE")
    assert ("proj.limits.Large", "proj.limits.Limit") in typed
    assert ("proj.Flags.Flags.DEFAULT", "proj.Flags.Token") in typed

    (repo / "other.py").write_text("def unrelated(): pass\n", encoding="utf-8")
    _reindex(store, repo)
    assert _edges(store, "OF_TYPE") == typed

    (repo / "Flags.java").write_text(
        _JAVA.replace("static final Token", "static Token"), encoding="utf-8"
    )
    (repo / "limits.go").write_text(_GO.replace("    Large\n", ""), encoding="utf-8")
    (repo / "client.ts").unlink()
    _reindex(store, repo)
    names = set(_nodes(store, "Constant"))
    assert "proj.Flags.Flags.DEFAULT" not in names
    assert "proj.limits.Large" not in names
    assert not any(name.startswith("proj.client.") for name in names)
    assert names == {target for _, target in _edges(store, "DEFINES_CONSTANT")}
    assert _edges(store, "OF_TYPE") == {("proj.limits.Small", "proj.limits.Limit")}


def test_a_constant_s_type_is_read_from_its_class_first(tmp_path: Path) -> None:
    # PR #4225 review: the nested `Item` hides the file's.
    store = _index(
        tmp_path,
        {
            "Flags.java": """class Item {}
class Flags {
    static class Item {}
    static final Item DEFAULT = new Item();
}
class Other { static final Item DEFAULT = new Item(); }
"""
        },
        "+parameters",
        "+constants",
    )
    assert {
        (source.removeprefix("proj."), target.removeprefix("proj."))
        for source, target in _edges(store, "OF_TYPE")
    } == {
        ("Flags.Flags.DEFAULT", "Flags.Flags.Item"),
        ("Flags.Other.DEFAULT", "Flags.Item"),
    }


def test_constants_in_a_namespace_carry_its_name(tmp_path: Path) -> None:
    # PR #4225 review: a namespace's body was never read.
    store = _index(
        tmp_path,
        {
            "limits.cpp": """namespace limits { constexpr int MAX = 10; }
namespace a::b {
const int MAX = 11;
int size() { const int LOCAL = 1; return LOCAL; }
}
namespace { const int HIDDEN = 1; }
const int MAX = 3;
""",
            "blocks.php": """<?php
namespace App { const LIMIT = 10; function size() { return LIMIT; } }
namespace Lib { const LIMIT = 11; }
namespace { const LIMIT = 12; }
""",
            "file.php": "<?php\nnamespace App;\nconst LIMIT = 13;\n",
        },
        "+constants",
    )
    constants = _nodes(store, "Constant")
    assert {qn: node["value"] for qn, node in constants.items()} == {
        "proj.limits.limits.MAX": "10",
        "proj.limits.a.b.MAX": "11",
        "proj.limits.HIDDEN": "1",
        "proj.limits.MAX": "3",
        "proj.blocks.App.LIMIT": "10",
        "proj.blocks.Lib.LIMIT": "11",
        "proj.blocks.LIMIT": "12",
        "proj.file.LIMIT": "13",
    }
    assert {node["name"] for node in constants.values()} == {"MAX", "HIDDEN", "LIMIT"}
    assert {owner for owner, _ in _edges(store, "DEFINES_CONSTANT")} == {
        "proj.limits",
        "proj.blocks",
        "proj.file",
    }
    # Beside the function of the same namespace.
    assert "proj.limits.a.b.size" in _nodes(store, "Function")
