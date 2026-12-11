# A JS/TS class expression with no name and no binding to take one from
# (`export default class {...}`, `module.exports = class extends Base {...}`,
# `module.exports = [class extends Base {...}]`, `register(class {...})`,
# `return class {...}`) got no Class node, no Method nodes, no INHERITS and no
# CALLS from its members. Issue #2567.
from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.language_spec import get_language_for_extension
from codebase_rag.parser_loader import load_parsers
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
_CALLS = str(cs.RelationshipType.CALLS)
_INHERITS = str(cs.RelationshipType.INHERITS)
_OVERRIDES = str(cs.RelationshipType.OVERRIDES)
_DEFINES = str(cs.RelationshipType.DEFINES)
_DEFINES_METHOD = str(cs.RelationshipType.DEFINES_METHOD)


class _Graph:
    """What the parser writes, merged per qn the way Memgraph would, and served
    back to dead-code as its two scans."""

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

    def label(self, qn: str) -> str | None:
        row = self.nodes.get(_PREFIX + qn)
        return None if row is None else str(row[cs.KEY_LABEL])

    def exported(self, qn: str) -> bool:
        row = self.nodes.get(_PREFIX + qn)
        assert row is not None, f"no node {qn!r}; have {sorted(self.nodes)}"
        return row.get(cs.KEY_IS_EXPORTED) is True

    def has(self, frm: str, rel_type: str, to: str) -> bool:
        return any(
            r[cs.KEY_FROM_QN] == _PREFIX + frm
            and r[cs.KEY_REL_TYPE] == rel_type
            and r[cs.KEY_TO_QN] == _PREFIX + to
            for r in self.rels
        )

    def out(self, frm: str, rel_type: str) -> set[str]:
        return {
            str(r[cs.KEY_TO_QN]).removeprefix(_PREFIX)
            for r in self.rels
            if r[cs.KEY_FROM_QN] == _PREFIX + frm and r[cs.KEY_REL_TYPE] == rel_type
        }

    def qns(self, label: cs.NodeLabel) -> set[str]:
        return {
            qn.removeprefix(_PREFIX)
            for qn, row in self.nodes.items()
            if row[cs.KEY_LABEL] == label.value
        }


def _index(tmp_path: Path, files: dict[str, str]) -> _Graph:
    for name, src in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    missing = sorted(
        {
            language.value
            for name in files
            if (language := get_language_for_extension(Path(name).suffix)) is not None
            and language not in parsers
        }
    )
    if missing:
        pytest.skip(f"{', '.join(missing)} parser not available")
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


BASE_JS = """\
class Base { require(cond) { if (!cond) throw new Error('x'); } }
module.exports = { Base };
"""

RULES_JS = """\
const { Base } = require('./base');
module.exports = [
  class extends Base {
    check(node) { this.require(node.ok); return [1].map(x => x + 1); }
  },
  class NamedRule extends Base {
    check(node) { this.require(node.fine); }
  },
];
"""

SINGLE_JS = """\
const { Base } = require('./base');
module.exports = class extends Base {
  run(node) { this.require(node.a); }
};
"""

HELPER_MJS = "export function helper() { return 1; }\n"

ESM_MJS = """\
import { helper } from './helper.mjs';
export default class {
  go() { return helper(); }
}
export const Anon = class {
  stop() { return helper(); }
};
"""

PAGE_TS = """\
import { helper } from './helper.mjs'
class Component { render(): number { return 0 } }
export default class extends Component {
  render(): number { return helper() }
}
"""

ISSUE_FILES = {
    "base.js": BASE_JS,
    "rules.js": RULES_JS,
    "single.js": SINGLE_JS,
    "helper.mjs": HELPER_MJS,
    "esm.mjs": ESM_MJS,
    "page.ts": PAGE_TS,
}


@pytest.fixture(scope="module")
def issue_graph(tmp_path_factory: pytest.TempPathFactory) -> _Graph:
    return _index(tmp_path_factory.mktemp("issue2567"), ISSUE_FILES)


class TestIssueRepro:
    def test_anonymous_class_exports_heritage_calls_and_liveness(
        self, issue_graph: _Graph
    ) -> None:
        cls = "rules.anonymous_2_2"
        assert issue_graph.label(cls) == cs.NodeLabel.CLASS.value
        assert issue_graph.label(f"{cls}.check") == cs.NodeLabel.METHOD.value
        assert issue_graph.has("rules", _DEFINES, cls)
        assert issue_graph.has(cls, _DEFINES_METHOD, f"{cls}.check")
        assert issue_graph.has(cls, _INHERITS, "base.Base")
        assert issue_graph.has(f"{cls}.check", _CALLS, "base.Base.require")

        # Named sibling keeps its name; nested arrow hangs off the method.
        rules = {
            q for q in issue_graph.qns(cs.NodeLabel.CLASS) if q.startswith("rules.")
        }
        assert rules == {"rules.NamedRule", cls}
        assert issue_graph.has("rules.NamedRule", _INHERITS, "base.Base")
        functions = issue_graph.qns(cs.NodeLabel.FUNCTION)
        assert "rules.anonymous_2_2.check.anonymous_3_56" in functions
        assert "rules.check.anonymous_3_56" not in functions

        # Direct CommonJS and ESM/TS default-exported anonymous classes.
        single = "single.anonymous_1_17"
        assert issue_graph.label(single) == cs.NodeLabel.CLASS.value
        assert issue_graph.label(f"{single}.run") == cs.NodeLabel.METHOD.value
        assert issue_graph.has(single, _INHERITS, "base.Base")
        assert issue_graph.has(f"{single}.run", _CALLS, "base.Base.require")

        assert issue_graph.label("esm.default") == cs.NodeLabel.CLASS.value
        assert issue_graph.label("esm.default.go") == cs.NodeLabel.METHOD.value
        assert issue_graph.has("esm.default.go", _CALLS, "helper.helper")

        assert issue_graph.label("page.default") == cs.NodeLabel.CLASS.value
        assert issue_graph.has("page.default", _INHERITS, "page.Component")
        assert issue_graph.has(
            "page.default.render", _OVERRIDES, "page.Component.render"
        )
        assert issue_graph.has("page.default.render", _CALLS, "helper.helper")
        assert "helper.helper" not in issue_graph.out("esm", _CALLS)
        assert "helper.helper" not in issue_graph.out("page", _CALLS)

        for qn in (
            "esm.default",
            "esm.default.go",
            "page.default",
            "page.default.render",
            single,
            f"{single}.run",
            cls,
            f"{cls}.check",
        ):
            assert issue_graph.exported(qn), qn

        dead = _dead(issue_graph)
        assert not {qn for qn in dead if "anonymous_2_2" in qn}
        assert not {qn for qn in dead if "anonymous_1_17" in qn}
        assert not {qn for qn in dead if qn.startswith(("esm.default", "page.default"))}


SHAPES_JS = """\
const { Base } = require('./base');
register(class extends Base {
  run() { this.require(1); }
});
function makeRule() {
  return class extends Base {
    check() { this.require(2); }
  };
}
module.exports = { makeRule };
"""


class TestOtherUnboundShapes:
    def test_argument_and_factory_returned_anonymous_classes(
        self, tmp_path: Path
    ) -> None:
        graph = _index(tmp_path, {"base.js": BASE_JS, "shapes.js": SHAPES_JS})

        arg_cls = "shapes.anonymous_1_9"
        assert graph.label(arg_cls) == cs.NodeLabel.CLASS.value
        assert graph.has(arg_cls, _INHERITS, "base.Base")
        assert graph.has(f"{arg_cls}.run", _CALLS, "base.Base.require")
        assert not graph.exported(arg_cls)
        assert not graph.exported(f"{arg_cls}.run")

        ret_cls = "shapes.makeRule.anonymous_5_9"
        assert graph.label(ret_cls) == cs.NodeLabel.CLASS.value
        assert graph.has("shapes.makeRule", _DEFINES, ret_cls)
        assert graph.has(ret_cls, _INHERITS, "base.Base")
        assert graph.has(f"{ret_cls}.check", _CALLS, "base.Base.require")


class TestDefaultImportTarget:
    def test_default_import_resolves_to_the_default_class(self, tmp_path: Path) -> None:
        graph = _index(
            tmp_path,
            {
                "page.mjs": "export default class { render() { return 0; } }\n",
                "home.mjs": (
                    "import Page from './page.mjs';\n"
                    "export class Home extends Page { render() { return 1; } }\n"
                ),
            },
        )
        assert graph.has("home.Home", _INHERITS, "page.default")
        assert graph.has("home.Home.render", _OVERRIDES, "page.default.render")


DECORATOR_FACTORY_TS = """\
function Stamp<T extends { new (...args: any[]): {} }>(constructor: T) {
  return class Stamped extends constructor { ts = 1; };
}
function Tag<T extends { new (...args: any[]): {} }>(constructor: T) {
  return class extends constructor { tag = 2; };
}
export class User { constructor(public name: string) {} }
"""


class TestHeritageNeverResolvesToAMethod:
    def test_parameter_base_does_not_bind_a_same_named_method(
        self, tmp_path: Path
    ) -> None:
        graph = _index(tmp_path, {"deco.ts": DECORATOR_FACTORY_TS})
        onto_methods = [
            r
            for r in graph.rels
            if r[cs.KEY_REL_TYPE] == _INHERITS
            and r[cs.KEY_TO_LABEL] == cs.NodeLabel.METHOD.value
        ]
        assert not onto_methods
        for child in ("deco.Stamp.Stamped", "deco.Tag.anonymous_4_9"):
            assert graph.label(child) == cs.NodeLabel.CLASS.value
            assert "deco.User.constructor" not in graph.out(child, _INHERITS)


NAMED_MJS = """\
import { helper } from './helper.mjs';
export default class Widget { draw() { return helper(); } }
export const Aliased = class Inner { go() { return helper(); } };
const Bound = class { run() { return helper(); } };
export { Bound };
"""

OBJECT_EXPORT_JS = """\
const { helper } = require('./h');
module.exports = {
  run() { return helper(); },
  named: function () { return helper(); },
  arrow: () => helper(),
};
"""


class TestNamedAndObjectExportsUnchanged:
    def test_named_classes_and_object_literal_exports_stay_unchanged(
        self, tmp_path: Path
    ) -> None:
        named_graph = _index(
            tmp_path / "named",
            {"helper.mjs": HELPER_MJS, "named.mjs": NAMED_MJS},
        )
        assert named_graph.qns(cs.NodeLabel.CLASS) == {
            "named.Widget",
            "named.Inner",
            "named.Bound",
        }
        assert named_graph.has("named.Widget.draw", _CALLS, "helper.helper")
        assert named_graph.has("named.Inner.go", _CALLS, "helper.helper")
        assert named_graph.has("named.Bound.run", _CALLS, "helper.helper")

        obj_graph = _index(
            tmp_path / "obj",
            {
                "h.js": "exports.helper = function () { return 1; };\n",
                "obj.js": OBJECT_EXPORT_JS,
            },
        )
        assert not obj_graph.qns(cs.NodeLabel.CLASS)
        assert {"obj.run", "obj.named", "obj.arrow"} <= obj_graph.qns(
            cs.NodeLabel.FUNCTION
        )
        for qn in ("obj.run", "obj.named", "obj.arrow"):
            assert not obj_graph.exported(qn), qn


FUNCTION_SCOPE_MJS = """\
import { helper } from './helper.mjs';
export function outer() {
  const Local = class { m() { return helper(); } };
  return class extends Local { n() { return helper(); } };
}
export default function make() { return class { k() { return 1; } }; }
"""

FUNCTION_SCOPE_CJS = """\
const x = require('./dep');
function setup() {
  module.exports = class { m() { return 1; } };
}
module.exports.factory = () => class { k() { return 2; } };
setup();
"""


class TestClassInsideAFunction:
    def test_function_scoped_classes_keep_scope_and_stay_unexported(
        self, tmp_path: Path
    ) -> None:
        graph = _index(
            tmp_path,
            {
                "helper.mjs": HELPER_MJS,
                "fn.mjs": FUNCTION_SCOPE_MJS,
                "dep.js": "module.exports = {};\n",
                "cjs.js": FUNCTION_SCOPE_CJS,
            },
        )
        fn_classes = {q for q in graph.qns(cs.NodeLabel.CLASS) if q.startswith("fn.")}
        assert fn_classes == {
            "fn.outer.Local",
            "fn.outer.anonymous_3_9",
            "fn.make.anonymous_5_40",
        }
        assert graph.has("fn.outer", _DEFINES, "fn.outer.anonymous_3_9")
        assert graph.has("fn.outer.anonymous_3_9", _INHERITS, "fn.outer.Local")
        assert graph.has("fn.make", _DEFINES, "fn.make.anonymous_5_40")
        assert graph.label("fn.default") is None
        assert graph.exported("fn.make")

        for qn in (
            "fn.outer.anonymous_3_9",
            "fn.outer.anonymous_3_9.n",
            "fn.make.anonymous_5_40",
            "fn.make.anonymous_5_40.k",
            "cjs.setup.anonymous_2_19",
            "cjs.setup.anonymous_2_19.m",
            "cjs.anonymous_4_31",
            "cjs.anonymous_4_31.k",
        ):
            assert not graph.exported(qn), qn


CHAINED_AND_COMPUTED_CJS = """\
const x = require('./dep');
module.exports = exports.Rule = class { run() { return 1; } };
exports["Named"] = class { go() { return 2; } };
module.exports['Other'] = class { put() { return 3; } };
exports[pick()] = class { dyn() { return 4; } };
a = b = class { w() { return 5; } };
function pick() { return 'k'; }
"""

PRIVATE_MEMBER_JS = """\
const x = require('./dep');
module.exports = class {
  #secret() { return 1; }
  open() { return this.#secret(); }
};
"""

DEP_JS = "module.exports = {};\n"


class TestChainedAndComputedCommonJsExports:
    def test_chained_computed_and_private_member_export_rules(
        self, tmp_path: Path
    ) -> None:
        graph = _index(
            tmp_path,
            {
                "dep.js": DEP_JS,
                "rules.js": CHAINED_AND_COMPUTED_CJS,
                "priv.js": PRIVATE_MEMBER_JS,
            },
        )
        for cls in (
            "rules.anonymous_1_32",
            "rules.anonymous_2_19",
            "rules.anonymous_3_26",
        ):
            assert graph.label(cls) == cs.NodeLabel.CLASS.value
            assert graph.exported(cls)
            members = graph.out(cls, _DEFINES_METHOD)
            assert members
            for member in members:
                assert graph.exported(member), member

        for cls in ("rules.anonymous_4_18", "rules.anonymous_5_8"):
            assert graph.label(cls) == cs.NodeLabel.CLASS.value
            assert not graph.exported(cls)

        assert graph.exported("priv.anonymous_1_17.open")
        assert not graph.exported("priv.anonymous_1_17.#secret")


class TestCommonJsExportShapes:
    def test_published_and_module_making_export_shapes(self, tmp_path: Path) -> None:
        published_cases = [
            (
                "parenthesized",
                "module.exports = (exports.Rule = class { run() {} });\n",
                "m.anonymous_0_33",
            ),
            (
                "declarator",
                "const Rule = module.exports = class { run() {} };\n",
                "m.anonymous_0_30",
            ),
            (
                "block",
                "if (typeof module === 'object') {\n"
                "  module.exports = class { run() {} };\n"
                "}\n",
                "m.anonymous_1_19",
            ),
        ]
        for case_id, src, cls in published_cases:
            graph = _index(tmp_path / f"pub_{case_id}", {"m.js": src})
            assert graph.label(cls) == cs.NodeLabel.CLASS.value, case_id
            assert graph.exported(cls), case_id
            assert graph.exported(f"{cls}.run"), case_id
            dead = _dead(graph)
            assert cls not in dead, case_id
            assert f"{cls}.run" not in dead, case_id

        module_cases = [
            ("string_key", 'exports["Rule"] = class { run() {} };\n'),
            ("declarator", "const Rule = exports.Rule = class { run() {} };\n"),
            (
                "block",
                "if (typeof exports === 'object') {\n"
                "  exports['Rule'] = class { run() {} };\n"
                "}\n",
            ),
        ]
        for case_id, export in module_cases:
            graph = _index(
                tmp_path / f"mod_{case_id}",
                {"m.js": export + "class Unused { idle() {} }\n"},
            )
            assert not graph.exported("m.Unused"), case_id
            assert not graph.exported("m.Unused.idle"), case_id
            dead = _dead(graph)
            assert {"m.Unused", "m.Unused.idle"} <= dead, case_id

    def test_commonjs_export_boundaries_and_classic_script_globals(
        self, tmp_path: Path
    ) -> None:
        # Non-export assignment chains stay unexported and dead.
        chain_graph = _index(
            tmp_path / "chains",
            {
                "dep.js": DEP_JS,
                "m.js": (
                    "const dep = require('./dep');\n"
                    "let a, b;\n"
                    "a = (b = class { w() {} });\n"
                    "const R = b = class { v() {} };\n"
                ),
            },
        )
        chain_dead = _dead(chain_graph)
        for qn in (
            "m.anonymous_2_9",
            "m.anonymous_2_9.w",
            "m.anonymous_3_14",
            "m.anonymous_3_14.v",
        ):
            assert not chain_graph.exported(qn), qn
            assert qn in chain_dead, qn

        # Assignments inside a function export nothing.
        for case_id, body in (
            ("block", "  if (flag) {\n    module.exports = class { m() {} };\n  }\n"),
            (
                "string_key",
                "  if (flag) {\n    exports['Rule'] = class { m() {} };\n  }\n",
            ),
            ("declarator", "  const Rule = exports.Rule = class { m() {} };\n"),
        ):
            fn_graph = _index(
                tmp_path / f"fn_{case_id}",
                {
                    "dep.js": DEP_JS,
                    "m.js": (
                        "const dep = require('./dep');\n"
                        f"function setup(flag) {{\n{body}}}\n"
                        "setup(true);\n"
                    ),
                },
            )
            (cls,) = {
                q for q in fn_graph.qns(cs.NodeLabel.CLASS) if q.startswith("m.setup.")
            }
            assert not fn_graph.exported(cls), case_id
            assert not fn_graph.exported(f"{cls}.m"), case_id

        # Export inside a function keeps a classic script a script; non-module
        # mentions of `exports` keep classic script globals rooted.
        for idx, target in enumerate(("exports.Rule", "exports['Rule']")):
            script_graph = _index(
                tmp_path / f"script_{idx}",
                {
                    "m.js": (
                        "function setup() {\n"
                        f"  {target} = class {{ m() {{}} }};\n"
                        "}\n"
                        "class Page { draw() {} }\n"
                    )
                },
            )
            assert script_graph.exported("m.Page")
            assert script_graph.exported("m.Page.draw")
            (cls,) = {
                q
                for q in script_graph.qns(cs.NodeLabel.CLASS)
                if q.startswith("m.setup.")
            }
            assert not script_graph.exported(cls)

        classic_graph = _index(
            tmp_path / "classic",
            {
                "m.js": (
                    "var label = 'exports';\n"
                    "window.exports = { label: label };\n"
                    "if (window.ready) {\n  window.exports.page = label;\n}\n"
                    "class Page { draw() { return label; } }\n"
                    "function helper() { return 1; }\n"
                )
            },
        )
        classic_dead = _dead(classic_graph)
        for qn in ("m.Page", "m.Page.draw", "m.helper"):
            assert classic_graph.exported(qn), qn
            assert qn not in classic_dead, qn
