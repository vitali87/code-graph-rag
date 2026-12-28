# Dead-code rooted a TS/JS class's public members only when the class
# declaration itself carried `export`. A class exported separately --
# `export { X }`, `export { X as Y }`, `export default X`, CommonJS
# `module.exports = X` / `exports.X = X` -- was recognised as exported, but its
# methods were reported dead. Issue #2591.
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import export_detection
from codebase_rag.types_defs import PropertyDict, PropertyParams, ResultRow

PROJECT = "p"
_PREFIX = PROJECT + cs.SEPARATOR_DOT
_DEAD_CODE_LABELS = frozenset(
    {
        cs.NodeLabel.FUNCTION.value,
        cs.NodeLabel.METHOD.value,
        cs.NodeLabel.CLASS.value,
        cs.NodeLabel.MODULE.value,
    }
)


class _Graph:
    """What the parser writes, served back to dead-code the way Memgraph
    would answer its two scans (a node's sparse updates merge into it)."""

    def __init__(self) -> None:
        self.nodes: dict[str, ResultRow] = {}
        self.rels: list[ResultRow] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        qn = properties.get(cs.KEY_QUALIFIED_NAME)
        if qn is None:
            return
        row = self.nodes.setdefault(str(qn), {cs.KEY_LABEL: str(label)})
        row.update(properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, str],
        rel_type: str,
        to_spec: tuple[str, str, str],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append(
            {
                cs.KEY_FROM_LABEL: str(from_spec[0]),
                cs.KEY_FROM_QN: str(from_spec[2]),
                cs.KEY_REL_TYPE: str(rel_type),
                cs.KEY_TO_LABEL: str(to_spec[0]),
                cs.KEY_TO_QN: str(to_spec[2]),
            }
        )

    def flush_all(self) -> None:
        return None

    def execute_write(self, query: str, params: PropertyParams | None = None) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        if query == cq.CYPHER_DEAD_CODE_NODES:
            return [
                row
                for row in self.nodes.values()
                if row[cs.KEY_LABEL] in _DEAD_CODE_LABELS
            ]
        if query == cq.CYPHER_DEAD_CODE_RELS:
            return self.rels
        return []

    def exported(self, qn: str) -> bool:
        row = self.nodes.get(_PREFIX + qn)
        assert row is not None, f"no node {qn!r}; have {sorted(self.nodes)}"
        return row.get(cs.KEY_IS_EXPORTED) is True

    def members(self, class_qn: str) -> dict[str, bool]:
        prefix = _PREFIX + class_qn + cs.SEPARATOR_DOT
        return {
            qn.removeprefix(prefix): row.get(cs.KEY_IS_EXPORTED) is True
            for qn, row in self.nodes.items()
            if qn.startswith(prefix)
        }


def _index(tmp_path: Path, files: dict[str, str]) -> _Graph:
    for name, src in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    graph = _Graph()
    GraphUpdater(
        ingestor=graph,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return graph


def _dead(graph: _Graph) -> set[str]:
    config = default_dead_code_config(include_tests=True, include_classes=True)
    return {
        str(row[cs.KEY_QUALIFIED_NAME]).removeprefix(_PREFIX)
        for row in collect_dead_code(graph, PROJECT, config)
    }


ISSUE_REPRO_TS = """\
class Direct0 { m(): number { return 0 } }
export class Direct { m(): number { return 1 } }

class Clause { m(): number { return 2 } }
export { Clause }

class Aliased { m(): number { return 3 } }
export { Aliased as Renamed }

class Defaulted { m(): number { return 4 } }
export default Defaulted

function fnClause(): number { return 5 }
function fnAliased(): number { return 6 }
export { fnClause, fnAliased as fnRenamed }
"""

HONO_TS = """\
class Hono {
  fire(): void {}
  mount(path: string): Hono { return this }
  notFound(handler: () => void): Hono { return this }
  onError(handler: () => void): Hono { return this }
}

export { Hono as HonoBase }
"""

_WIDGET_BODY = """\
class Widget {
  constructor() {}
  render() { return 1 }
  static create() { return 2 }
  get size() { return 3 }
  onClick = () => 4
}
"""
_WIDGET_MEMBERS = frozenset({"constructor", "render", "create", "size"})

_SEPARATE_EXPORT_FORMS = [
    ("ts-clause", "w.ts", _WIDGET_BODY + "export { Widget }\n"),
    ("ts-alias", "w.ts", _WIDGET_BODY + "export { Widget as Public }\n"),
    ("ts-default", "w.ts", _WIDGET_BODY + "export default Widget\n"),
    ("ts-export-assign", "w.ts", _WIDGET_BODY + "export = Widget\n"),
    ("js-clause", "w.js", _WIDGET_BODY + "export { Widget }\n"),
    ("cjs-direct", "w.js", _WIDGET_BODY + "module.exports = Widget\n"),
    ("cjs-object", "w.js", _WIDGET_BODY + "module.exports = { Widget }\n"),
    ("cjs-object-pair", "w.js", _WIDGET_BODY + "module.exports = { Public: Widget }\n"),
    ("cjs-exports", "w.js", _WIDGET_BODY + "exports.Widget = Widget\n"),
    (
        "cjs-module-exports-member",
        "w.js",
        _WIDGET_BODY + "module.exports.Widget = Widget\n",
    ),
]


def test_issue_repro_hono_class_expr_and_reexport(tmp_path: Path) -> None:
    graph = _index(
        tmp_path,
        {
            "src/a.ts": ISSUE_REPRO_TS,
            "src/hono-base.ts": HONO_TS,
            "src/expr.ts": "const Widget = class { render() { return 1 } }\nexport { Widget }\n",
            "src/impl.ts": "class Store { read() { return 1 } }\nexport { Store }\n",
            "src/index.ts": "export { Store } from './impl'\nexport * from './impl'\n",
        },
    )
    assert _dead(graph) == {"src.a.Direct0", "src.a.Direct0.m"}
    assert graph.exported("src.expr.Widget.render") is True
    assert graph.exported("src.impl.Store.read") is True


def test_separately_exported_class_matches_export_class(tmp_path: Path) -> None:
    inline_by_file = {
        file_name: _index(
            tmp_path / f"inline_{file_name}", {file_name: "export " + _WIDGET_BODY}
        ).members(Path(file_name).stem + ".Widget")
        for file_name in ("w.ts", "w.js")
    }
    for file_name, inline_members in inline_by_file.items():
        assert _WIDGET_MEMBERS <= inline_members.keys(), file_name
        assert all(inline_members.values()), inline_members

    for case_id, file_name, source in _SEPARATE_EXPORT_FORMS:
        class_qn = Path(file_name).stem + ".Widget"
        separate = _index(tmp_path / f"sep_{case_id}", {file_name: source})
        assert separate.exported(class_qn) is True, case_id
        assert separate.members(class_qn) == inline_by_file[file_name], case_id
        assert _dead(separate) == set(), case_id


def test_commonjs_function_export_and_unexported_boundaries(tmp_path: Path) -> None:
    graph = _index(
        tmp_path,
        {
            "m.js": (
                "function run() { return 1 }\n"
                "function idle() { return 2 }\n"
                "module.exports = { run }\n"
            ),
            "u.ts": (
                "function helper() { return 1 }\n"
                "class Unrelated { helper() { return 2 } m() { return 3 } }\n"
                "export { helper }\n"
            ),
            "esm.ts": (
                "class Internal { m() { return 1 } }\n"
                "class Public { m() { return 2 } }\n"
                "export { Public }\n"
            ),
            "cjs.js": (
                "class Internal { m() { return 1 } }\n"
                "class Public { m() { return 2 } }\n"
                "module.exports = { Public }\n"
            ),
            "src/impl.ts": "export class Store { read() { return 1 } }\n",
            "src/index.ts": (
                "class Store { read() { return 2 } }\nexport { Store } from './impl'\n"
            ),
        },
    )
    assert graph.exported("m.run") is True
    assert graph.exported("m.idle") is False
    assert graph.exported("u.helper") is True
    assert graph.exported("u.Unrelated.helper") is False
    assert graph.exported("src.index.Store") is False
    assert graph.exported("src.index.Store.read") is False
    dead = _dead(graph)
    assert {
        "u.Unrelated",
        "u.Unrelated.helper",
        "u.Unrelated.m",
        "esm.Internal",
        "esm.Internal.m",
        "cjs.Internal",
        "cjs.Internal.m",
    } <= dead


_PRIVATE_BODY = """\
class Store {
  read() { return this.#load() + this.secret() }
  #load() { return 1 }
  private secret() { return 2 }
}
"""


def test_private_type_only_and_function_scoped_boundaries(tmp_path: Path) -> None:
    for case_id, source in (
        ("export-class", "export " + _PRIVATE_BODY),
        ("clause", _PRIVATE_BODY + "export { Store }\n"),
        ("default", _PRIVATE_BODY + "export default Store\n"),
        ("cjs", _PRIVATE_BODY + "module.exports = Store\n"),
    ):
        graph = _index(tmp_path / f"priv_{case_id}", {"s.ts": source})
        assert graph.exported("s.Store.#load") is False, case_id
        assert graph.exported("s.Store.secret") is False, case_id

    for case_id, export_line in (
        ("type-clause", "export type { Shape }\n"),
        ("type-specifier", "export { type Shape }\n"),
    ):
        graph = _index(
            tmp_path / f"type_{case_id}",
            {"t.ts": "class Shape { area() { return 1 } }\n" + export_line},
        )
        assert graph.exported("t.Shape") is True, case_id
        assert graph.exported("t.Shape.area") is True, case_id

    scoped = _index(
        tmp_path / "scoped",
        {
            "o.ts": (
                "function outer() {\n"
                "  class Inner { m() { return 1 } }\n"
                "  return new Inner()\n"
                "}\n"
                "export { outer }\n"
            ),
            "f1.ts": (
                "const factory = () => class Local { method() { return 1 } }\n"
                "export { factory }\n"
            ),
            "f2.ts": (
                "export const factory = () => class Local { method() { return 1 } }\n"
            ),
            "w.js": (
                "class Widget { render() { return 1 } }\n"
                "function install() { module.exports = Widget }\n"
                "install()\n"
            ),
        },
    )
    assert scoped.exported("o.outer") is True
    assert scoped.exported("o.outer.Inner.m") is False
    for mod in ("f1", "f2"):
        assert scoped.exported(f"{mod}.factory") is True
        assert scoped.exported(f"{mod}.factory.Local") is False
        assert scoped.exported(f"{mod}.factory.Local.method") is False
        assert f"{_PREFIX}{mod}.Local" not in scoped.nodes
    assert scoped.exported("w.Widget") is False
    assert scoped.exported("w.Widget.render") is False


_ARROW_BODY = """\
class Panel {
  private hide = () => 1
  private static reset = () => 2
  #toggle = () => 3
  protected paint = () => 4
  protected layout() { return 5 }
  public show = () => 6
  open = () => 7
}
"""


def test_property_arrows_visibility_matches_methods(tmp_path: Path) -> None:
    for case_id, source in (
        ("export-class", "export " + _ARROW_BODY),
        ("clause", _ARROW_BODY + "export { Panel }\n"),
    ):
        members = _index(tmp_path / case_id, {"p.ts": source}).members("p.Panel")
        assert members["hide"] is False, case_id
        assert members["reset"] is False, case_id
        assert members.get("#toggle", False) is False, case_id
        assert members["paint"] is members["layout"] is True, case_id
        assert members["show"] is True, case_id
        assert members["open"] is True, case_id


def test_export_name_scan_runs_once_per_file() -> None:
    parsers, _ = load_parsers()
    tree = parsers[cs.SupportedLanguage.JS].parse(
        b"function a() {}\nfunction b() {}\nfunction c() {}\nmodule.exports = { a }\n"
    )
    declarations = [
        (c, c.child_by_field_name(cs.FIELD_NAME))
        for c in tree.root_node.children
        if c.type == cs.TS_FUNCTION_DECLARATION
    ]
    with patch.object(
        export_detection,
        "_commonjs_export_local_names",
        wraps=export_detection._commonjs_export_local_names,
    ) as spy:
        exported = [
            export_detection._named_by_module_export(
                node, name.text.decode() if name is not None and name.text else ""
            )
            for node, name in declarations
        ]
    assert exported == [True, False, False]
    assert spy.call_count == 1
