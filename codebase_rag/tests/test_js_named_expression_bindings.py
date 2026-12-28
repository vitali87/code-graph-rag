"""Use the callable's binding, keeping the expression name lexical (#3202)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_nodes,
    get_relationships,
)

_FORMS = """const bound = function boundImpl(n) {
  function nested() { return 1; }
  return n ? boundImpl(n - 1) : nested();
};
module.exports.run = function runImpl() { return bound(3); };
exports.other = function otherImpl() { return bound(1); };
class Widget {
  handler = function handlerImpl() { return bound(2); };
}
module.exports.Widget = Widget;
function inaccessible() { return boundImpl(0); }
"""

_RULE = """module.exports = {
  create(context) {
    return {
      Program: function checkProgram(node) {
        context.report({ node, fix(fixer) { return fixer.remove(node); } });
      },
      Identifier(node) {
        context.report({ node, fix(fixer) { return fixer.remove(node); } });
      },
    };
  },
};
"""


def _index(root: Path, files: dict[str, str]) -> MagicMock:
    root.mkdir()
    for name, source in files.items():
        (root / name).write_text(source, encoding="utf-8")
    sink = MagicMock()
    create_and_run_updater(root, sink)
    return sink


def _targets(
    sink: MagicMock, owner: str, rel: cs.RelationshipType = cs.RelationshipType.CALLS
) -> set[str]:
    return {
        call.args[2][2].removeprefix("proj.")
        for call in get_relationships(sink, rel)
        if call.args[0][2] == f"proj.{owner}"
    }


def _functions(sink: MagicMock) -> set[str]:
    return {
        call.args[1][cs.KEY_QUALIFIED_NAME].removeprefix("proj.")
        for label in (cs.NodeLabel.FUNCTION, cs.NodeLabel.METHOD)
        for call in get_nodes(sink, label)
    }


@pytest.mark.parametrize("ext", ["js", "ts"])
def test_named_functions_are_registered_once_at_their_binding(
    tmp_path: Path, ext: str
) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            f"forms.{ext}": _FORMS,
            f"use.{ext}": """const forms = require("./forms");
function useAll() {
  const w = new forms.Widget();
  w.handler();
  forms.run();
}
module.exports = { useAll };
""",
        },
    )
    assert _functions(sink) == {
        "forms.bound",
        "forms.bound.nested",
        "forms.run",
        "forms.other",
        "forms.Widget.handler",
        "forms.inaccessible",
        "use.useAll",
    }
    assert _targets(sink, "forms.bound") == {"forms.bound", "forms.bound.nested"}
    for fn in ("run", "other", "Widget.handler"):
        assert _targets(sink, f"forms.{fn}") == {"forms.bound"}
    assert _targets(sink, "use.useAll") == {"forms.Widget.handler", "forms.run"}
    assert not _targets(sink, "forms.inaccessible")


def test_object_value_owns_its_fixers_and_references(tmp_path: Path) -> None:
    sink = _index(tmp_path / "proj", {"rule.js": _RULE})
    assert _functions(sink) == {
        "rule.create",
        "rule.create.Program",
        "rule.create.Program.fix",
        "rule.create.Identifier",
        "rule.create.Identifier.fix",
    }
    for key in ("Program", "Identifier"):
        name = f"rule.create.{key}"
        assert _targets(sink, name, cs.RelationshipType.REFERENCES) == {f"{name}.fix"}


def test_the_whole_commonjs_export_keeps_only_its_function(tmp_path: Path) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            "direct.js": "module.exports = function isPair(x) { return x; };",
            "use.js": "const pair = require('./direct'); function use() { return pair(1); }",
        },
    )
    assert _functions(sink) == {"direct.isPair", "use.use"}
    assert _targets(sink, "use.use") == {"direct.isPair"}


def test_recursive_alias_stays_inside_the_expression(tmp_path: Path) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            "a.js": """
function recur() {}
const first = function recur() { return recur(); };
const second = function recur() {
  function child() { return recur(); }
  return child();
};
const shadow = function local(local) { return local(); };
function outside() { return recur(); }
"""
        },
    )
    assert _targets(sink, "a.first") == {"a.first"}
    assert _targets(sink, "a.second.child") == {"a.second"}
    assert not _targets(sink, "a.shadow")
    assert _targets(sink, "a.outside") == {"a.recur"}


def test_wrapped_and_generator_expressions_preserve_their_scope(tmp_path: Path) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            "scope.ts": """
const outer = () => {
    const bound = (function work() { function nested() {return 1;} return nested(); }) as () => number;
    return bound();
};
const items = function* values() { function make() { return 2; } yield make(); };
"""
        },
    )
    assert _functions(sink) == {
        "scope.outer",
        "scope.outer.bound",
        "scope.outer.bound.nested",
        "scope.items",
        "scope.items.make",
    }
    assert _targets(sink, "scope.outer") == {"scope.outer.bound"}
    assert _targets(sink, "scope.outer.bound") == {"scope.outer.bound.nested"}
    assert _targets(sink, "scope.items") == {"scope.items.make"}


def test_a_private_name_handed_on_is_the_expressions_own(tmp_path: Path) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            "a.js": """function impl() {}
const run = function impl() { setTimeout(impl, 0); return { impl }; };
const other = function impl(x) { return later(() => { const impl = x; use(impl); }); };
""",
        },
    )
    reached = _targets(sink, "a.run") | _targets(
        sink, "a.run", cs.RelationshipType.REFERENCES
    )
    assert "a.run" in reached
    assert "a.impl" not in reached


@pytest.mark.parametrize("ext", ["js", "ts"])
def test_static_and_instance_field_methods_own_their_calls(
    tmp_path: Path, ext: str
) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            f"counter.{ext}": """function add(a, b) { return a + b; }
export class Counter {
  count = 0;
  bump = () => { this.count = add(this.count, 1); return this.count; };
  static make = () => new Counter();
  reset() { this.count = 0; }
}
export function use() {
  const c = Counter.make();
  c.bump();
  c.reset();
}
"""
        },
    )
    methods = {
        call.args[1][cs.KEY_QUALIFIED_NAME].removeprefix("proj.")
        for call in get_nodes(sink, cs.NodeLabel.METHOD)
    }
    assert methods == {
        "counter.Counter.bump",
        "counter.Counter.make",
        "counter.Counter.reset",
    }
    assert _targets(sink, "counter.use") == methods
    assert _targets(sink, "counter.Counter.bump") == {"counter.add"}
    assert not _targets(sink, "counter")
    assert _targets(sink, "counter", cs.RelationshipType.REFERENCES) == {
        "counter.Counter.bump",
        "counter.Counter.make",
    }


def test_jsx_field_handler_is_referenced_by_render(tmp_path: Path) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            "button.jsx": """function logClick() {}
export class Button {
  handleClick = () => logClick();
  render() { return <button onClick={this.handleClick} />; }
}
"""
        },
    )
    assert _targets(sink, "button.Button.render", cs.RelationshipType.REFERENCES) == {
        "button.Button.handleClick"
    }
    assert not _targets(sink, "button.Button.render")
    assert _targets(sink, "button.Button.handleClick") == {"button.logClick"}
    assert not _targets(sink, "button")


def test_only_simple_field_keys_name_their_inline_function(tmp_path: Path) -> None:
    sink = _index(
        tmp_path / "proj",
        {
            "widget.js": """function work() {}
const key = "other";
export class Widget {
  handler = (function () { work(); });
  static launch = function () { work(); };
  [key] = () => {};
  alias = work;
}
export function run() {
  const widget = new Widget();
  widget.handler();
  Widget.launch();
}
"""
        },
    )
    methods = {"widget.Widget.handler", "widget.Widget.launch"}
    assert _functions(sink) == methods | {"widget.work", "widget.run"}
    assert _targets(sink, "widget.run") == methods
    assert _targets(sink, "widget", cs.RelationshipType.REFERENCES) == methods | {
        "widget.work"
    }
    for method in methods:
        assert _targets(sink, method) == {"widget.work"}
    assert not _targets(sink, "widget")
