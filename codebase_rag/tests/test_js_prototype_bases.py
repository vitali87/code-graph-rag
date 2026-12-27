"""Constructor functions can inherit a prototype and install object literals (#3095)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.test_rename_op import _index, _write


def test_prototype_ownership_and_inherited_dispatch(tmp_path: Path) -> None:
    root = tmp_path / "proto"
    _write(
        root,
        "base.js",
        """function Base() {}
Base.prototype.describe = function () { return 'parent' };
function Other() {}
Other.prototype.describe = function () { return 'other' };
function Local() {}
Local.prototype = Object.create(Base.prototype);
Local.prototype.who = function () { return this.describe(); };
module.exports = { Base, Other, Local };
""",
    )
    _write(
        root,
        "kinds.js",
        """const u = require('util');
const B = require('./base').Base;
function Created() {}
Created.prototype = Object.create(B.prototype);
function Child() {}
u.inherits(Child, B);
function Literal() {}
Literal.prototype = { hello: function () { return 'hi'; } };
function Assigned() {}
Object.assign(Assigned.prototype, { bye() { return 'bye'; } });
module.exports = { Created, Child, Literal, Assigned };
""",
    )
    _write(
        root,
        "main.js",
        """const { Local } = require('./base');
const { Created, Child, Literal, Assigned } = require('./kinds');
function local() { const o = new Local(); return o.describe(); }
function who() { const o = new Local(); return o.who(); }
function create() { const o = new Created(); return o.describe(); }
function inherits() { const o = new Child(); return o.describe(); }
function literal() { const o = new Literal(); return o.hello(); }
function assign() { const o = new Assigned(); return o.bye(); }
""",
    )
    graph = _index(root, MagicMock())
    assert {(src, dst) for src, rel, dst, _ in graph.edges if rel == "INHERITS"} == {
        (f"proto.{child}", "proto.base.Base")
        for child in ("base.Local", "kinds.Created", "kinds.Child")
    }
    assert {
        (src, dst, props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and dst.endswith((".describe", ".who", ".hello", ".bye"))
    } == {
        (f"proto.{src}", f"proto.{dst}", "exact")
        for src, dst in (
            ("base.Local.who", "base.Base.describe"),
            ("main.local", "base.Base.describe"),
            ("main.who", "base.Local.who"),
            ("main.create", "base.Base.describe"),
            ("main.inherits", "base.Base.describe"),
            ("main.literal", "kinds.Literal.hello"),
            ("main.assign", "kinds.Assigned.bye"),
        )
    }
    assert {
        (src, dst)
        for src, rel, dst, _ in graph.edges
        if rel == "DEFINES" and dst.endswith((".hello", ".bye"))
    } == {
        ("proto.kinds.Literal", "proto.kinds.Literal.hello"),
        ("proto.kinds.Assigned", "proto.kinds.Assigned.bye"),
    }


def test_prototype_patterns_resolve_whole_modules_and_namespace_members(
    tmp_path: Path,
) -> None:
    root = tmp_path / "proto"
    _write(
        root,
        "base.js",
        "function Base() {}\nBase.prototype.describe = function () {};\nmodule.exports = Base;",
    )
    _write(root, "ns.js", "function Parent() {}\nmodule.exports = { Parent };")
    _write(
        root,
        "more.js",
        """const Parent = require('./base');
const ns = require('./ns');
function A() {}
A.prototype = new Parent();
function B() {}
Object.setPrototypeOf(B.prototype, Parent.prototype);
function C() {}
C.prototype.__proto__ = Parent.prototype;
function D() {}
require('node:util').inherits(D, Parent);
function E() {}
E.prototype = Object.create(ns.Parent.prototype);
function Diff() {}
Diff.prototype = { diff() { return this.tokenize(); }, tokenize: function () { return 'ok'; } };
module.exports = { A, B, C, D, E, Diff };
""",
    )
    _write(
        root,
        "use.js",
        """const { A, B, C, D, Diff } = require('./more');
function one() { return new A().describe(); }
function two() { return new B().describe(); }
function three() { return new C().describe(); }
function four() { return new D().describe(); }
function five() { return new Diff().diff(); }
""",
    )
    graph = _index(root, MagicMock())
    assert {(src, dst) for src, rel, dst, _ in graph.edges if rel == "INHERITS"} == {
        *((f"proto.more.{name}", "proto.base.Base") for name in "ABCD"),
        ("proto.more.E", "proto.ns.Parent"),
    }
    assert {
        (src, dst, props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and dst.endswith((".describe", ".diff", ".tokenize"))
    } == {
        *(
            (f"proto.use.{name}", "proto.base.Base.describe", "exact")
            for name in ("one", "two", "three", "four")
        ),
        ("proto.use.five", "proto.more.Diff.diff", "exact"),
        ("proto.more.Diff.diff", "proto.more.Diff.tokenize", "exact"),
    }


def test_module_instance_uses_the_default_exported_prototype(tmp_path: Path) -> None:
    root = tmp_path / "proto"
    _write(
        root,
        "base.js",
        """export default function Diff() {}
Diff.prototype = {
    diff(a,b) { return this.eq(a,b); },
    eq: (a,b) => a===b,
};
""",
    )
    _write(
        root,
        "line.js",
        """import Diff from "./base";
function Other() {}
Other.prototype.diff = function () { return true; };
const helper = { inherits() {} };
helper.inherits(Other, Diff);
export const lineDiff = new Diff();
export function diffLines(a,b) { return lineDiff.diff(a,b); }
""",
    )
    graph = _index(root, MagicMock())
    assert not any(rel == "INHERITS" for _, rel, _, _ in graph.edges)
    assert {
        (src, dst, props.get("resolution"))
        for src, rel, dst, props in graph.edges
        if rel == "CALLS" and dst.endswith((".diff", ".eq"))
    } == {
        ("proto.line.diffLines", "proto.base.Diff.diff", "exact"),
        ("proto.base.Diff.diff", "proto.base.Diff.eq", "exact"),
    }
