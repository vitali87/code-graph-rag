# Method dispatch through symbol-keyed computed members (`obj[kSymbol].method()`)
# across modules, install forms, scoping, prototype constructors, and ambiguity
# degradation (issue #989).
from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "p"

SYMBOLS = "'use strict'\nmodule.exports = { kCtrl: Symbol('ctrl') }\n"

CTRL = """'use strict'
class Ctrl {
  ping () { return 'pong' }
}
function createCtrl (options) { return new Ctrl() }
module.exports = { Ctrl, createCtrl }
"""

CTRL_WITH_OTHER = CTRL.replace(
    "module.exports = { Ctrl, createCtrl }",
    "class Other { ping () { return 'nope' } }\nmodule.exports = { Ctrl, Other, createCtrl }\n",
)

MAIN = """'use strict'
const { kCtrl } = require('./symbols.js')
const { createCtrl } = require('./ctrl.js')
function build (options) {
  const ctrl = createCtrl(options)
  return { [kCtrl]: ctrl }
}
function use (server) {
  return server[kCtrl].ping()
}
module.exports = { build, use }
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


def _has(
    cap: _Capture, rel: cs.RelationshipType, caller_suffix: str, target: str
) -> bool:
    return any(
        r == str(rel) and str(frm).endswith(caller_suffix) and str(to) == target
        for frm, r, to in cap.rels
    )


def _has_call_ending(cap: _Capture, caller_suffix: str, target_suffix: str) -> bool:
    return any(
        r == str(cs.RelationshipType.CALLS)
        and str(frm).endswith(caller_suffix)
        and str(to).endswith(target_suffix)
        for frm, r, to in cap.rels
    )


def test_symbol_keyed_install_forms_and_prototype_constructor_link(
    tmp_path: Path,
) -> None:
    cases = {
        "object_literal": {"symbols.js": SYMBOLS, "ctrl.js": CTRL, "main.js": MAIN},
        "subscript": {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL,
            "main.js": MAIN.replace(
                "  return { [kCtrl]: ctrl }",
                "  const server = {}\n  server[kCtrl] = ctrl\n  return server",
            ),
        },
        "symbol_for": {
            "symbols.js": SYMBOLS.replace("Symbol('ctrl')", "Symbol.for('app.ctrl')"),
            "ctrl.js": CTRL,
            "main.js": MAIN,
        },
        "class_field": {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL,
            "main.js": (
                "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
                "const { Ctrl } = require('./ctrl.js')\n"
                "class Server { [kCtrl] = new Ctrl() }\n"
                "function use (server) { return server[kCtrl].ping() }\n"
                "module.exports = { Server, use }\n"
            ),
        },
    }
    for case_id, files in cases.items():
        cap = _run(tmp_path, case_id, files)
        assert _has(cap, cs.RelationshipType.CALLS, ".use", "p.ctrl.Ctrl.ping"), case_id

    proto_cap = _run(
        tmp_path,
        "proto_ctor",
        {
            "symbols.js": SYMBOLS,
            "parser.js": (
                "'use strict'\nfunction Parser (opts) { this.opts = opts }\n"
                "Parser.prototype.ping = function () { return 'pong' }\n"
                "module.exports = Parser\n"
            ),
            "main.js": (
                "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
                "const Parser = require('./parser.js')\n"
                "function build (o) { return { [kCtrl]: new Parser(o) } }\n"
                "function use (server) { return server[kCtrl].ping() }\n"
                "module.exports = { build, use }\n"
            ),
        },
    )
    assert _has(proto_cap, cs.RelationshipType.CALLS, ".use", "p.parser.Parser.ping")


def test_ambiguous_and_parameter_installs_degrade_to_references(tmp_path: Path) -> None:
    cases = {
        "two_classes": MAIN.replace(
            "const { createCtrl } = require('./ctrl.js')",
            "const { createCtrl, Other } = require('./ctrl.js')",
        ).replace(
            "module.exports = { build, use }",
            "function shadow (o) { return { [kCtrl]: new Other() } }\nmodule.exports = { build, use, shadow }",
        ),
        "param_obj": (
            "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
            "const { Other } = require('./ctrl.js')\nconst ctrl = new Other()\n"
            "function install (server, ctrl) { return { [kCtrl]: ctrl } }\n"
            "function use (server) { return server[kCtrl].ping() }\n"
            "module.exports = { install, use, ctrl }\n"
        ),
        "param_sub": (
            "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
            "const { Other } = require('./ctrl.js')\nconst controller = new Other()\n"
            "function decorate (instance, controller) { instance[kCtrl] = controller }\n"
            "function use (server) { return server[kCtrl].ping() }\n"
            "module.exports = { decorate, use, controller }\n"
        ),
    }
    for case_id, main in cases.items():
        cap = _run(
            tmp_path,
            case_id,
            {"symbols.js": SYMBOLS, "ctrl.js": CTRL_WITH_OTHER, "main.js": main},
        )
        assert not _has_call_ending(cap, ".use", ".ping"), case_id
        for target in ("p.ctrl.Ctrl.ping", "p.ctrl.Other.ping"):
            assert _has(cap, cs.RelationshipType.REFERENCES, ".use", target), (
                case_id,
                target,
            )


def test_an_install_nobody_knows_reaches_no_other_languages_method(
    tmp_path: Path,
) -> None:
    # Nothing says what `server` holds under the key, so the call refers to
    # every `ping` its own language family defines: a Python method of that
    # name is none it can run.
    use = (
        "const { kCtrl } = require('./symbols.js')\n"
        "function use (server) { return server[kCtrl].ping() }\n"
    )
    cap = _run(
        tmp_path,
        "unknown_install",
        {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL,
            "main.js": use,
            "net.py": "class Net:\n    def ping(self):\n        return 1\n",
        },
    )

    assert {
        (rel, target) for frm, rel, target in cap.rels if str(frm).endswith(".use")
    } == {(str(cs.RelationshipType.REFERENCES), "p.ctrl.Ctrl.ping")}


def test_prototype_evidence_is_per_member_and_excludes_plain_functions(
    tmp_path: Path,
) -> None:
    plain_cap = _run(
        tmp_path,
        "plain_fn",
        {
            "symbols.js": SYMBOLS,
            "factory.js": (
                "'use strict'\nfunction makeThing (o) {\n"
                "  function ping () { return 'private' }\n  ping(); return {}\n"
                "}\nmodule.exports = makeThing\n"
            ),
            "main.js": (
                "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
                "const makeThing = require('./factory.js')\n"
                "function build () { return { [kCtrl]: new makeThing() } }\n"
                "function use (s) { return s[kCtrl].ping() }\nmodule.exports = { build, use }\n"
            ),
        },
    )
    assert not _has(
        plain_cap, cs.RelationshipType.CALLS, ".use", "p.factory.makeThing.ping"
    )

    proto_cap = _run(
        tmp_path,
        "proto_helper",
        {
            "symbols.js": SYMBOLS,
            "parser.js": (
                "'use strict'\nfunction Parser (x) {\n"
                "  function ping () { return 'private' }\n  ping(); this.x = x\n}\n"
                "Parser.prototype.other = function () { return 'proto' }\n"
                "module.exports = Parser\n"
            ),
            "main.js": (
                "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
                "const Parser = require('./parser.js')\n"
                "function build () { return { [kCtrl]: new Parser(1) } }\n"
                "function use (s) { return s[kCtrl].ping() }\nmodule.exports = { build, use }\n"
            ),
        },
    )
    assert not _has(
        proto_cap, cs.RelationshipType.CALLS, ".use", "p.parser.Parser.ping"
    )


def test_scoping_block_shadow_for_of_var_and_local_symbol_pair(tmp_path: Path) -> None:
    # Function-local symbol pair is not a constant; fallback resolves Ctrl.ping.
    local_sym_cap = _run(
        tmp_path,
        "local_sym",
        {
            "ctrl.js": CTRL,
            "main.js": (
                "'use strict'\nconst { Ctrl } = require('./ctrl.js')\n"
                "function make () { return { kCtrl: Symbol('local') } }\n"
                "function use (server, kCtrl) { return server[kCtrl].ping() }\n"
                "module.exports = { make, use }\n"
            ),
        },
    )
    assert _has(local_sym_cap, cs.RelationshipType.CALLS, ".use", "p.ctrl.Ctrl.ping")

    # `for (var ctrl of list)` hoists to function scope, hiding outer `const ctrl`.
    for_var_cap = _run(
        tmp_path,
        "for_var",
        {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL_WITH_OTHER,
            "main.js": (
                "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
                "const { Other } = require('./ctrl.js')\nconst ctrl = new Other()\n"
                "function sink (v) { return v }\n"
                "function build (list) { for (var ctrl of list) { sink(ctrl) } return { [kCtrl]: ctrl } }\n"
                "function use (server) { return server[kCtrl].ping() }\n"
                "module.exports = { build, use, ctrl }\n"
            ),
        },
    )
    assert not _has_call_ending(for_var_cap, ".use", ".ping")

    # Block shadow (before or after) never replaces outer `const ctrl = new Ctrl()`.
    for shadow_first in (True, False):
        install = "  const ctrl = new Ctrl()\n"
        shadow = "  if (options) { const ctrl = new Other(); ctrl.ping() }\n"
        body = (shadow + install) if shadow_first else (install + shadow)
        cap = _run(
            tmp_path,
            f"shadow_{shadow_first}",
            {
                "symbols.js": SYMBOLS,
                "ctrl.js": CTRL_WITH_OTHER,
                "main.js": (
                    "'use strict'\nconst { kCtrl } = require('./symbols.js')\n"
                    "const { Ctrl, Other } = require('./ctrl.js')\n"
                    f"function build (options) {{\n{body}  return {{ [kCtrl]: ctrl }}\n}}\n"
                    "function use (server) { return server[kCtrl].ping() }\n"
                    "module.exports = { build, use }\n"
                ),
            },
        )
        assert _has(cap, cs.RelationshipType.CALLS, ".use", "p.ctrl.Ctrl.ping")
        assert not any(
            str(frm).endswith(".use") and str(to).endswith("Other.ping")
            for frm, _r, to in cap.rels
        )


def test_non_symbol_static_divergent_and_unknown_method_boundaries(
    tmp_path: Path,
) -> None:
    # Non-symbol computed key never joins the symbol index.
    non_sym_cap = _run(
        tmp_path,
        "non_sym",
        {
            "rows.js": (
                "'use strict'\n"
                "class Row { render () { return 1 } }\n"
                "class Panel { render () { return 2 } }\n"
                "function fill (rows, cells, i) { rows[i] = new Row(); return cells[i].render() }\n"
                "function decorate (p) { return new Panel().render() }\n"
                "module.exports = { Row, Panel, fill, decorate }\n"
            )
        },
    )
    assert not any(
        str(frm).endswith(".fill") and str(to) == "p.rows.Row.render"
        for frm, _r, to in non_sym_cap.rels
    )

    # Real static method never falls back to free function; divergent destructured returns don't guess.
    static_cap = _run(
        tmp_path,
        "real_static",
        {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL.replace(
                "module.exports = { Ctrl, createCtrl }",
                "class Other { ping () { return 'nope' } }\n"
                "class Registry { static build (o) { return o.cached } }\n"
                "function build (o) { return new Other() }\n"
                "module.exports = { Ctrl, Other, Registry, build, createCtrl }\n",
            ),
            "main.js": MAIN.replace(
                "const { createCtrl } = require('./ctrl.js')",
                "const { Registry } = require('./ctrl.js')",
            ).replace(
                "  const ctrl = createCtrl(options)\n  return { [kCtrl]: ctrl }",
                "  return { [kCtrl]: Registry.build(options) }",
            ),
        },
    )
    assert not _has_call_ending(static_cap, ".use", ".ping")

    div_cap = _run(
        tmp_path,
        "divergent",
        {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL.replace(
                "module.exports = { Ctrl, createCtrl }",
                "class Other { ping () { return 'nope' } }\n"
                "function makeCtrl (o) { if (o.legacy) { return { ctrl: new Other() } } return { ctrl: new Ctrl() } }\n"
                "module.exports = { Ctrl, Other, makeCtrl, createCtrl }\n",
            ),
            "main.js": MAIN.replace(
                "const { createCtrl } = require('./ctrl.js')",
                "const { makeCtrl } = require('./ctrl.js')",
            ).replace(
                "  const ctrl = createCtrl(options)",
                "  const { ctrl } = makeCtrl(options)",
            ),
        },
    )
    assert not _has_call_ending(div_cap, ".use", ".ping")

    unk_cap = _run(
        tmp_path,
        "unknown_method",
        {
            "symbols.js": SYMBOLS,
            "ctrl.js": CTRL,
            "main.js": MAIN.replace("server[kCtrl].ping()", "server[kCtrl].vanish()"),
        },
    )
    assert not any(
        str(frm).endswith(".use") and "vanish" in str(to)
        for frm, _r, to in unk_cap.rels
    )
