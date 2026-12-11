# Direct CommonJS function/arrow/IIFE exports (`module.exports = function ...`)
# link to consumers, respect module-scope boundaries, and survive reindex
# without leaving stale aliases or resurrecting sparse nodes (issue #991).
from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "p"


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []
        self.exported_nodes: list[str] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if properties.get(cs.KEY_IS_EXPORTED) and (
            qn := properties.get(cs.KEY_QUALIFIED_NAME)
        ):
            self.exported_nodes.append(str(qn))

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append((from_spec[2], str(rel_type), to_spec[2]))

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def _run(tmp_path: Path, name: str, files: dict[str, str]) -> _Capture:
    repo = tmp_path / name
    repo.mkdir(parents=True, exist_ok=True)
    for fname, src in files.items():
        (repo / fname).write_text(src)
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return cap


def _linked(cap: _Capture, caller_leaf: str, target_qn: str) -> bool:
    return any(
        str(frm).rsplit(cs.SEPARATOR_DOT, 1)[-1] == caller_leaf
        and str(to) == target_qn
        and rel != str(cs.RelationshipType.DEFINES)
        for frm, rel, to in cap.rels
    )


def test_direct_function_arrow_and_object_exports_link(tmp_path: Path) -> None:
    fn_cap = _run(
        tmp_path,
        "direct_fn",
        {
            "ser.js": "'use strict'\nmodule.exports = function anonymous (v) { return String(v) }\n",
            "b.js": "'use strict'\nconst serialize = require('./ser')\nfunction main () { return serialize(1) }\nmodule.exports = { main }\n",
        },
    )
    assert _linked(fn_cap, "main", "p.ser.anonymous")

    arrow_cap = _run(
        tmp_path,
        "direct_arrow",
        {
            "ser.js": "'use strict'\nmodule.exports = (v) => String(v)\n",
            "b.js": "'use strict'\nconst serialize = require('./ser')\nfunction main () { return serialize(1) }\nmodule.exports = { main }\n",
        },
    )
    assert any(
        str(frm).rsplit(cs.SEPARATOR_DOT, 1)[-1] == "main"
        and str(to).startswith("p.ser.")
        and rel != str(cs.RelationshipType.DEFINES)
        for frm, rel, to in arrow_cap.rels
    )

    obj_cap = _run(
        tmp_path,
        "obj_export",
        {
            "lib.js": "'use strict'\nfunction fn (v) { return v }\nmodule.exports = { fn }\n",
            "b.js": "'use strict'\nconst { fn } = require('./lib')\nfunction main () { return fn(1) }\nmodule.exports = { main }\n",
        },
    )
    assert _linked(obj_cap, "main", "p.lib.fn")


def test_iife_and_parenthesized_iife_module_exports_link(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)

    iife_cap = _run(
        tmp_path,
        "iife_wrap",
        {
            "ser.js": (
                "'use strict'\nconst validator = null\nconst serializer = null\n"
                "module.exports = function anonymous(validator, serializer) {\n"
                "  function anonymous0 (input) { return String(input) }\n"
                "  const main = anonymous0\n  return main\n}(validator, serializer)\n"
            )
        },
    )
    assert any(
        str(to) == "p.ser.anonymous" and rel == calls for _f, rel, to in iife_cap.rels
    )

    coll_cap = _run(
        tmp_path,
        "iife_coll",
        {
            "ser.js": (
                "'use strict'\nfunction build (v) { return v }\n"
                "module.exports = function build (validator) {\n"
                "  function inner (x) { return x }\n  return inner\n}(1)\n"
            )
        },
    )
    mod_calls = {
        str(to)
        for frm, rel, to in coll_cap.rels
        if rel == calls and str(frm) == "p.ser"
    }
    assert "p.ser.build" not in mod_calls and any(
        t.startswith("p.ser.build") for t in mod_calls
    )

    paren_fn_cap = _run(
        tmp_path,
        "paren_fn",
        {
            "ser.js": "'use strict'\nmodule.exports = (function wrapped (v) { return v })(1)\n"
        },
    )
    assert any(
        rel == calls and str(frm) == "p.ser" and str(to).endswith(".wrapped")
        for frm, rel, to in paren_fn_cap.rels
    )

    paren_arrow_cap = _run(
        tmp_path,
        "paren_arrow",
        {"ser.js": "'use strict'\nmodule.exports = ((v) => v)(1)\n"},
    )
    assert any(
        rel == calls and str(frm) == "p.ser" and str(to).startswith("p.ser.")
        for frm, rel, to in paren_arrow_cap.rels
    )


def test_inside_function_exports_emit_no_module_call_or_alias(tmp_path: Path) -> None:
    calls = str(cs.RelationshipType.CALLS)
    iife_cap = _run(
        tmp_path,
        "fn_iife",
        {
            "ser.js": (
                "'use strict'\nfunction setup () {\n"
                "  module.exports = function wrapped (v) { return v }(1)\n}\nsetup()\n"
            )
        },
    )
    assert not any(
        rel == calls and str(frm) == "p.ser" and "wrapped" in str(to)
        for frm, rel, to in iife_cap.rels
    )

    alias_cap = _run(
        tmp_path,
        "fn_alias",
        {
            "m.js": (
                "'use strict'\nfunction handler (v) { return 'top' }\n"
                "function setup () { module.exports = function handler (v) { return 'inner' } }\n"
                "setup()\n"
            ),
            "b.js": "'use strict'\nconst h = require('./m')\nfunction main () { return h(1) }\nmodule.exports = { main }\n",
        },
    )
    assert not any(
        str(frm).endswith(".main") and str(to) == "p.m.handler"
        for frm, _r, to in alias_cap.rels
    )


def test_reindex_clears_direct_export_map_and_avoids_sparse_resurrection(
    tmp_path: Path,
) -> None:
    parsers, queries = load_parsers()

    r1 = tmp_path / "clear"
    r1.mkdir()
    (r1 / "ser.js").write_text(
        "'use strict'\nmodule.exports = function serialize (v) { return String(v) }\n"
    )
    (r1 / "b.js").write_text(
        "'use strict'\nconst s = require('./ser')\nfunction main () { return s(1) }\nmodule.exports = { main }\n"
    )
    cap1 = _Capture()
    upd1 = GraphUpdater(
        ingestor=cap1,
        repo_path=r1,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    upd1.run(force=True)
    (r1 / "ser.js").write_text(
        "'use strict'\nfunction serialize (v) { return String(v) }\nmodule.exports = { other: (v) => v }\n"
    )
    cap1.rels.clear()
    upd1.run(force=True)
    assert not any(
        str(frm).endswith(".main") and str(to) == "p.ser.serialize"
        for frm, _r, to in cap1.rels
    )

    r2 = tmp_path / "sparse"
    r2.mkdir()
    (r2 / "ser.js").write_text("module.exports = (v) => String(v)\n")
    (r2 / "b.js").write_text(
        "'use strict'\nconst s = require('./ser')\nfunction main () { return s(1) }\nmodule.exports = { main }\n"
    )
    cap2 = _Capture()
    upd2 = GraphUpdater(
        ingestor=cap2,
        repo_path=r2,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    upd2.run(force=True)
    (r2 / "ser.js").write_text("module.exports = (v) => String(v) + ''\n")
    upd2.remove_file_from_state(r2 / "ser.js")
    cap2.exported_nodes.clear()
    upd2.run(force=True)
    registry = upd2.factory.call_processor._resolver.function_registry
    for qn in cap2.exported_nodes:
        assert qn in registry
