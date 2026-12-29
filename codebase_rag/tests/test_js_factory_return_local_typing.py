# Static factory return-type inference through reassigned locals, IIFEs,
# scoping/shadowing, and conflicting-construction vetoes (issue #992).
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "p"

CT = """'use strict'
const cache = new Map()
class ContentType {
  #parameters = new Map()
  static from (headerValue) {
    let contentType = cache.get(headerValue)
    if (contentType !== undefined) return contentType
    contentType = new ContentType(headerValue)
    cache.set(headerValue, contentType)
    return contentType
  }
  get parameters () { return this.#parameters }
}
module.exports = ContentType
"""

REPLY = """'use strict'
const ContentType = require('./content-type.js')
function send (header) {
  const contentType = ContentType.from(header)
  return contentType.parameters.has('charset')
}
module.exports = { send }
"""


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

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


def _send_targets(cap: _Capture) -> set[str]:
    return {str(to) for frm, _rel, to in cap.rels if str(frm).endswith(".send")}


def test_reassigned_local_other_class_and_iife_factory_returns(tmp_path: Path) -> None:
    assert "p.content-type.ContentType.parameters" in _send_targets(
        _run(tmp_path, "reassigned", {"content-type.js": CT, "reply.js": REPLY})
    )

    other_cls = _send_targets(
        _run(
            tmp_path,
            "diff_cls",
            {
                "w.js": (
                    "'use strict'\n"
                    "class Widget { get parameters () { return new Map() } }\n"
                    "class Factory {\n"
                    "  static build (h) { const w = new Widget(h); return w }\n"
                    "  get parameters () { return new Map() }\n"
                    "}\nmodule.exports = { Factory, Widget }\n"
                ),
                "reply.js": (
                    "'use strict'\nconst { Factory } = require('./w.js')\n"
                    "function send (h) { const o = Factory.build(h); return o.parameters.has('c') }\n"
                    "module.exports = { send }\n"
                ),
            },
        )
    )
    assert any(t.endswith("Widget.parameters") for t in other_cls)
    assert not any(t.endswith("Factory.parameters") for t in other_cls)

    for case_id, method in (
        (
            "sync_iife",
            "static from (v) { return (function () { return new ContentType(v) })() }",
        ),
        (
            "async_iife",
            "static async from (v) { return await (async function () { return new ContentType(v) })() }",
        ),
    ):
        src = (
            f"'use strict'\nclass ContentType {{\n  {method}\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        )
        assert "p.content-type.ContentType.parameters" in _send_targets(
            _run(tmp_path, case_id, {"content-type.js": src, "reply.js": REPLY})
        ), case_id


def test_conflicting_and_unextractable_constructions_veto(tmp_path: Path) -> None:
    cases = {
        "conflicting": (
            "'use strict'\n"
            "class Other { get parameters () { return new Map() } }\n"
            "class ContentType {\n"
            "  static from (v) { let x = new Other(v); x = new ContentType(v); return x }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
        "destructuring_conflict": (
            "'use strict'\n"
            "class Other { get parameters () { return new Map() } }\n"
            "class ContentType {\n"
            "  static from (v) {\n"
            "    let x = new ContentType(v)\n"
            "    if (v) { const { a = x } = v; x = new Other(v) }\n"
            "    return x\n  }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
        "unextractable": (
            "'use strict'\n"
            "class ContentType {\n"
            "  static from (v) {\n"
            "    let x = new v.registry.Cached(v)\n"
            "    if (!v) x = new ContentType(v)\n"
            "    return x\n  }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
    }
    for case_id, src in cases.items():
        targets = _send_targets(
            _run(tmp_path, case_id, {"content-type.js": src, "reply.js": REPLY})
        )
        assert not any("parameters" in t for t in targets), (case_id, targets)


def test_nested_closure_callback_and_generator_isolation(tmp_path: Path) -> None:
    # Unrelated same-named local inside a callback does not veto outer inference.
    no_veto_src = CT.replace(
        "cache.set(headerValue, contentType)",
        "cache.set(headerValue, contentType)\n"
        "    setTimeout(function () { let contentType = new Map(); return contentType }, 0)",
    )
    assert "p.content-type.ContentType.parameters" in _send_targets(
        _run(
            tmp_path, "closure_ok", {"content-type.js": no_veto_src, "reply.js": REPLY}
        )
    )

    # Constructions/returns inside callbacks or generators must not type outer return.
    isolated_cases = {
        "closure_ctor": (
            "'use strict'\nfunction run (cb) { return cb() }\n"
            "class ContentType {\n"
            "  static from (x) {\n"
            "    run(function () { let x = new ContentType('a'); return x.toString() })\n"
            "    return x\n  }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
        "map_callback": (
            "'use strict'\nclass Other { get parameters () { return new Map() } }\n"
            "class ContentType {\n"
            "  static from (v) {\n"
            "    const list = v.split(',').map(function (p) { const y = new Other(p); return y })\n"
            "    return list\n  }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
        "cb_direct_return": (
            "'use strict'\nfunction run (cb) { return cb() }\n"
            "class ContentType {\n"
            "  static from (v) { run(function () { return new ContentType('a') }); return v }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
        "generator_var": (
            "'use strict'\nclass Other { get parameters () { return new Map() } }\n"
            "class ContentType {\n"
            "  static from (list) {\n"
            "    const g = function* () { var list = new Other(1); yield list }\n"
            "    g().next(); return list\n  }\n"
            "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
        ),
    }
    for case_id, src in isolated_cases.items():
        targets = _send_targets(
            _run(tmp_path, case_id, {"content-type.js": src, "reply.js": REPLY})
        )
        assert not any("parameters" in t for t in targets), (case_id, targets)


def test_block_scoped_shadowing_rules(tmp_path: Path) -> None:
    # Block-scoped shadow does not type outer parameter; non-new shadow stays untyped.
    for case_id, body in (
        (
            "shadow_param",
            "static from (x) { if (x) { let x = new Other('a'); x.warm() } return x }",
        ),
        (
            "non_new_shadow",
            "static from (v) { let x = new ContentType(v); x.toString(); if (v) { let x = v.parse(); return x } return null }",
        ),
    ):
        src = (
            "'use strict'\nclass Other { get parameters () { return new Map() } warm () { return 1 } }\n"
            f"class ContentType {{\n  {body}\n  get parameters () {{ return new Map() }}\n}}\n"
            "module.exports = ContentType\n"
        )
        assert not any(
            "parameters" in t
            for t in _send_targets(
                _run(tmp_path, case_id, {"content-type.js": src, "reply.js": REPLY})
            )
        ), case_id

    # Outer construction survives nested shadow; return inside shadow block types shadow.
    outer_src = (
        "'use strict'\nclass Other { get parameters () { return new Map() } warm () { return 1 } }\n"
        "class ContentType {\n"
        "  static from (v) { let x = new ContentType(v); if (v) { let x = new Other(v); x.warm() } return x }\n"
        "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
    )
    outer_targets = _send_targets(
        _run(
            tmp_path,
            "outer_survives",
            {"content-type.js": outer_src, "reply.js": REPLY},
        )
    )
    assert "p.content-type.ContentType.parameters" in outer_targets
    assert not any(t.endswith("Other.parameters") for t in outer_targets)

    inner_src = (
        "'use strict'\nclass Other { get parameters () { return new Map() } }\n"
        "class ContentType {\n"
        "  static from (v) { let x = new ContentType(v); x.toString(); if (v) { let x = new Other(v); return x } return null }\n"
        "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
    )
    inner_targets = _send_targets(
        _run(tmp_path, "inner_types", {"content-type.js": inner_src, "reply.js": REPLY})
    )
    assert any(t.endswith("Other.parameters") for t in inner_targets)
    assert "p.content-type.ContentType.parameters" not in inner_targets


def test_destructuring_reads_do_not_shadow(tmp_path: Path) -> None:
    src = (
        "'use strict'\nfunction use (v) { return v }\n"
        "class ContentType {\n"
        "  static from (v) {\n"
        "    let x = new ContentType(v)\n"
        "    if (v === 1) { const { a = x } = v; use(a); return x }\n"
        "    if (v === 2) { const { [x]: b } = v; use(b); return x }\n"
        "    if (v === 3) { const [ c = x ] = v; use(c); return x }\n"
        "    return null\n  }\n"
        "  get parameters () { return new Map() }\n}\nmodule.exports = ContentType\n"
    )
    assert "p.content-type.ContentType.parameters" in _send_targets(
        _run(tmp_path, "destr", {"content-type.js": src, "reply.js": REPLY})
    )


FACTORY = """class Widget {
  render() { return 1 }
}
class Shop {
  render() { return 2 }
  static make() { const made = new Widget(); return made }
  static direct() { return new Widget() }
  static self() { return this }
}
"""

SEND = """function send() {
  const made = Shop.make()
  return made.render()
}
function sendDirect() {
  const direct = Shop.direct()
  return direct.render()
}
function sendSelf() {
  const own = Shop.self()
  return own.render()
}
"""


@pytest.mark.parametrize("suffix", [".js", ".ts", ".tsx"])
def test_unannotated_factory_types_its_local_in_every_grammar(
    tmp_path: Path, suffix: str
) -> None:
    # The returns were searched with the JavaScript grammar's query, whose
    # node ids name other nodes in TypeScript's and TSX's trees, so a
    # TypeScript factory with no return annotation typed nothing.
    cap = _run(tmp_path, "grammar", {f"shop{suffix}": FACTORY + SEND})
    calls = {(str(frm), str(to)) for frm, rel, to in cap.rels if rel == "CALLS"}
    assert ("p.shop.send", "p.shop.Widget.render") in calls
    assert ("p.shop.sendDirect", "p.shop.Widget.render") in calls
    assert ("p.shop.sendSelf", "p.shop.Shop.render") in calls
