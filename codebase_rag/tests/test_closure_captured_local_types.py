"""A nested function types the variables it captures (issue #3200).

`r = Range(); def inner(): return r.reset()` resolved `r.reset()` only while
`reset` was a project-unique name: the nested function's map held its own
bindings alone, so once `Other` also defined `reset` the call got no edge.
Inside a method, whose nested calls are not attributed to it, the call was
then linked nowhere. Python, JavaScript and TypeScript alike.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater

_PY_CLASSES = (
    "class Range:\n    def reset(self):\n        return 1\n\n\n"
    "class Other:\n    def reset(self):\n        return 2\n\n\n"
)
_JS_CLASSES = (
    "class Range { reset() { return 1; } }\nclass Other { reset() { return 2; } }\n"
)
_TS_CLASSES = (
    "class Range { reset(): number { return 1; } }\n"
    "class Other { reset(): number { return 2; } }\n"
)
_TS_INTERFACE_CLASSES = (
    "interface IRange { reset(): number; }\n"
    "class Range implements IRange { reset(): number { return 1; } }\n"
    "class Other { reset(): number { return 2; } }\n"
)


def _reset_calls(repo: Path, files: dict[str, str], mock: MagicMock) -> dict[str, set]:
    # caller -> {(callee, resolution)} for every CALLS edge into a `reset`.
    for rel, text in files.items():
        (repo / rel).write_text(text, encoding="utf-8")
    create_and_run_updater(repo, mock)
    prefix = f"{repo.name}."
    out: dict[str, set] = {}
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] != cs.RelationshipType.CALLS.value:
            continue
        callee = str(c.args[2][2]).removeprefix(prefix)
        if not callee.endswith(".reset"):
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        out.setdefault(str(c.args[0][2]).removeprefix(prefix), set()).add(
            (callee, props.get(cs.KEY_RESOLUTION))
        )
    return out


_EXACT = cs.EdgeResolution.EXACT

_CAPTURED = {
    "py-nested-def": (
        "a.py",
        _PY_CLASSES
        + "def outer():\n    r = Range()\n\n    def inner():\n        return r.reset()\n\n"
        "    return inner\n",
        "a.outer.inner",
        "a.Range.reset",
    ),
    "py-def-in-method": (
        "a.py",
        _PY_CLASSES + "class Owner:\n    def method(self):\n        r = Range()\n\n"
        "        def cb():\n            return r.reset()\n\n        return cb\n",
        "a.Owner.method.cb",
        "a.Range.reset",
    ),
    "py-two-levels-up": (
        "a.py",
        _PY_CLASSES
        + "def outer():\n    r = Range()\n\n    def mid():\n        def inner():\n"
        "            return r.reset()\n\n        return inner\n\n    return mid\n",
        "a.outer.mid.inner",
        "a.Range.reset",
    ),
    "py-annotated-parameter": (
        "a.py",
        _PY_CLASSES
        + "def outer(r: Range):\n    def inner():\n        return r.reset()\n\n"
        "    return inner\n",
        "a.outer.inner",
        "a.Range.reset",
    ),
    "ts-nested-function": (
        "b.ts",
        _TS_CLASSES
        + "export function outer(): () => number {\n  const r = new Range();\n"
        "  function inner(): number {\n    return r.reset();\n  }\n  return inner;\n}\n",
        "b.outer.inner",
        "b.Range.reset",
    ),
    "ts-named-arrow": (
        "b.ts",
        _TS_CLASSES
        + "export function outer(): () => number {\n  const r = new Range();\n"
        "  const viaArrow = (): number => r.reset();\n  return viaArrow;\n}\n",
        "b.outer.viaArrow",
        "b.Range.reset",
    ),
    "ts-arrow-in-method": (
        "b.ts",
        _TS_CLASSES + "export class Owner {\n  method(): () => number {\n"
        "    const r = new Range();\n    const cb = (): number => r.reset();\n"
        "    return cb;\n  }\n}\n",
        "b.Owner.method.cb",
        "b.Range.reset",
    ),
    "js-nested-function": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  function inner() { return r.reset(); }\n  return inner;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        "c.Range.reset",
    ),
    "js-sibling-declares-the-name-too": (
        # The enclosing function's OWN `r` is what `b` captures: a sibling's
        # same-named local is another variable, whatever order they come in.
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  function b() { return r.reset(); }\n"
        "  function a() { const r = new Other(); return r; }\n  return [a, b];\n}\n"
        "module.exports = { outer };\n",
        "c.outer.b",
        "c.Range.reset",
    ),
    "js-sibling-block-declares-the-name-too": (
        # A `const` holds in its block: the one in the sibling block is
        # another variable, whichever comes last.
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  function inner() { return r.reset(); }\n  { const r = new Other(); }\n"
        "  return inner;\n}\nmodule.exports = { outer };\n",
        "c.outer.inner",
        "c.Range.reset",
    ),
    "ts-sibling-block-declares-the-name-too": (
        "b.ts",
        _TS_CLASSES
        + "export function outer(): () => number {\n  const r = new Range();\n"
        "  if (r) {\n    const r = new Other();\n  }\n"
        "  function inner(): number {\n    return r.reset();\n  }\n  return inner;\n}\n",
        "b.outer.inner",
        "b.Range.reset",
    ),
    "js-block-around-the-nested-function": (
        # The block around `cb` declares the `r` it reads, though the
        # function's own `r` comes later.
        "c.js",
        _JS_CLASSES + "function outer(o) {\n  if (o) {\n    const r = new Other();\n"
        "    const cb = () => r.reset();\n    return cb;\n  }\n"
        "  const r = new Range();\n  return r;\n}\nmodule.exports = { outer };\n",
        "c.outer.cb",
        "c.Other.reset",
    ),
    "js-var-in-a-block": (
        # A `var` holds in the whole function, block or not.
        "c.js",
        _JS_CLASSES + "function outer(o) {\n  if (o) {\n    var r = new Range();\n  }\n"
        "  function inner() { return r.reset(); }\n  return inner;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        "c.Range.reset",
    ),
    "js-rewritten-with-the-same-class": (
        # A write that agrees keeps the type.
        "c.js",
        _JS_CLASSES + "function outer() {\n  let r = new Range();\n  r = new Range();\n"
        "  function inner() { return r.reset(); }\n  return inner;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        "c.Range.reset",
    ),
    "py-class-in-the-method": (
        # `Inner.run` reads the method's `r`, which `self.make()` types
        # through the method's own `self`, an `Outer`, not an `Inner`.
        "a.py",
        _PY_CLASSES + "class Outer:\n    def make(self):\n        return Range()\n\n"
        "    def method(self):\n        r = self.make()\n\n"
        "        class Inner:\n            def make(self):\n"
        "                return Other()\n\n"
        "            def run(self):\n                return r.reset()\n\n"
        "        return Inner\n",
        "a.Outer.method.Inner.run",
        "a.Range.reset",
    ),
    "js-var-in-a-class-static-block": (
        # A class static block's `var r` is its own (Greptile on #3331).
        "c.js",
        _JS_CLASSES + "function outer() {\n  var r = new Range();\n"
        "  class C { static { var r = new Other(); } }\n"
        "  function inner() { return r.reset(); }\n  return [C, inner];\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        "c.Range.reset",
    ),
    "js-class-static-block-reads-the-outer-variable": (
        # A static block hides only what it declares itself: its callback
        # still reads `outer`'s `r` (Greptile on #3331).
        "a.js",
        _JS_CLASSES
        + "function outer() {\n  const r = new Range();\n  class C {\n    static {\n"
        "      const cb = () => r.reset();\n      this.cb = cb;\n    }\n  }\n"
        "  return C;\n}\n",
        "a.outer.C.cb",
        "a.Range.reset",
    ),
    "js-let-in-a-sibling-block-of-the-middle-function": (
        # `mid`'s block `r` is another variable, which `inner` never reads
        # (Greptile on #3331).
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  function mid(o) {\n    if (o) {\n      let r = o;\n    }\n"
        "    function inner() { return r.reset(); }\n    return inner;\n  }\n"
        "  return mid;\n}\nmodule.exports = { outer };\n",
        "c.outer.mid.inner",
        "c.Range.reset",
    ),
}


def test_nested_functions_type_captured_variables(tmp_path: Path) -> None:
    for case, (rel, text, caller, target) in _CAPTURED.items():
        repo = tmp_path / case
        repo.mkdir()
        calls = _reset_calls(repo, {rel: text}, MagicMock())
        assert calls.get(caller) == {(target, _EXACT)}, (case, calls)


_HIDDEN = {
    "js-class-static-block": (
        "a.js",
        _JS_CLASSES
        + "function outer() {\n  const r = new Range();\n  class C {\n    static {\n"
        "      var r = new Other();\n      const cb = () => r.reset();\n"
        "      this.cb = cb;\n    }\n  }\n  return C;\n}\n",
        "a.outer.C.cb",
        None,
    ),
    "py-own-rebinding": (
        "a.py",
        _PY_CLASSES
        + "def outer():\n    r = Range()\n\n    def inner():\n        r = Other()\n"
        "        return r.reset()\n\n    return inner\n",
        "a.outer.inner",
        {("a.Other.reset", _EXACT)},
    ),
    "py-own-parameter": (
        "a.py",
        _PY_CLASSES
        + "def outer():\n    r = Range()\n\n    def inner(r):\n        return r.reset()\n\n"
        "    return inner\n",
        "a.outer.inner",
        None,
    ),
    "py-global-declaration": (
        "a.py",
        _PY_CLASSES
        + "r = None\n\n\ndef outer():\n    r = Range()\n\n    def inner():\n"
        "        global r\n        return r.reset()\n\n    return inner\n",
        "a.outer.inner",
        None,
    ),
    "py-rebound-in-between": (
        "a.py",
        _PY_CLASSES + "def make():\n    return None\n\n\n"
        "def outer():\n    r = Range()\n\n    def mid():\n        r = make()\n\n"
        "        def inner():\n            return r.reset()\n\n        return inner\n\n"
        "    return mid\n",
        "a.outer.mid.inner",
        None,
    ),
    "py-sibling-local": (
        "a.py",
        _PY_CLASSES
        + "def outer():\n    def a():\n        r = Range()\n        return r\n\n"
        "    def b():\n        return r.reset()\n\n    return a, b\n",
        "a.outer.b",
        None,
    ),
    "js-own-declaration": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  function inner() { const r = new Other(); return r.reset(); }\n"
        "  return inner;\n}\nmodule.exports = { outer };\n",
        "c.outer.inner",
        {("c.Other.reset", _EXACT)},
    ),
    "js-arrow-parameter": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  const cb = (r) => r.reset();\n  return cb;\n}\nmodule.exports = { outer };\n",
        "c.outer.cb",
        None,
    ),
    "js-destructured-parameter": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  const cb = ({ r }) => r.reset();\n  return cb;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.cb",
        None,
    ),
    "js-reassigned-in-the-nested-function": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  let r = new Range();\n"
        "  function inner(o) { r = o; return r.reset(); }\n  return inner;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        None,
    ),
    "js-named-function-expression": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  const cb = function r() { return r.reset(); };\n  return cb;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.r",
        None,
    ),
    "js-untyped-let-in-the-block-around": (
        "c.js",
        _JS_CLASSES + "function outer(o) {\n  const r = new Range();\n"
        "  if (o) {\n    let r = o;\n    const cb = () => r.reset();\n    return cb;\n  }\n"
        "  return r;\n}\nmodule.exports = { outer };\n",
        "c.outer.cb",
        None,
    ),
    "js-rewritten-in-the-enclosing-function": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  let r = new Range();\n  r = new Other();\n"
        "  function inner() { return r.reset(); }\n  return inner;\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        None,
    ),
    "js-rewritten-in-a-sibling-function": (
        "c.js",
        _JS_CLASSES + "function outer(o) {\n  let r = new Range();\n"
        "  function swap() { r = o; }\n  function inner() { return r.reset(); }\n"
        "  return [swap, inner];\n}\nmodule.exports = { outer };\n",
        "c.outer.inner",
        None,
    ),
    "js-named-class-expression": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  const r = new Range();\n"
        "  return class r {\n    static reset() { return 3; }\n"
        "    static cb() { return r.reset(); }\n  };\n}\n"
        "module.exports = { outer };\n",
        "c.outer.r.cb",
        None,
    ),
    "js-loop-variable-around": (
        "c.js",
        _JS_CLASSES + "function outer(items) {\n  const r = new Range();\n"
        "  for (const r of items) {\n    const cb = () => r.reset();\n    cb();\n  }\n"
        "  return r;\n}\nmodule.exports = { outer };\n",
        "c.outer.cb",
        None,
    ),
    "js-rewritten-past-an-inner-block-let-of-a-static-block": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  let r = new Range();\n"
        "  class C { static { { let r; } r = new Other(); } }\n"
        "  function inner() { return r.reset(); }\n  return [C, inner];\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        None,
    ),
    "js-rewritten-past-an-inner-block-let-of-a-sibling": (
        "c.js",
        _JS_CLASSES + "function outer() {\n  let r = new Range();\n"
        "  function swap() { { let r; } r = new Other(); }\n"
        "  function inner() { return r.reset(); }\n  return [swap, inner];\n}\n"
        "module.exports = { outer };\n",
        "c.outer.inner",
        None,
    ),
}


def test_hidden_or_rebound_names_are_not_captured(tmp_path: Path) -> None:
    for case, (rel, text, caller, expected) in _HIDDEN.items():
        repo = tmp_path / case
        repo.mkdir()
        calls = _reset_calls(repo, {rel: text}, MagicMock())
        targets = {callee for callee, _resolution in calls.get(caller, set())}
        module = rel.split(".", 1)[0]
        assert f"{module}.Range.reset" not in targets, (case, calls)
        if expected is not None:
            assert calls.get(caller) == expected, (case, calls)


def test_rebound_twice_and_sibling_local_and_enclosing_call(tmp_path: Path) -> None:
    r1 = tmp_path / "twice"
    r1.mkdir()
    calls1 = _reset_calls(
        r1,
        {
            "a.py": _PY_CLASSES
            + "def outer(flag):\n    r = Range()\n    if flag:\n        r = Other()\n\n"
            "    def inner():\n        return r.reset()\n\n    return inner\n"
        },
        MagicMock(),
    )
    assert not {c for c, res in calls1.get("a.outer.inner", set()) if res == _EXACT}

    r2 = tmp_path / "ctrl"
    r2.mkdir()
    calls2 = _reset_calls(
        r2,
        {"a.py": _PY_CLASSES + "def outer():\n    r = Range()\n    return r.reset()\n"},
        MagicMock(),
    )
    assert calls2 == {"a.outer": {("a.Range.reset", _EXACT)}}

    r3 = tmp_path / "sib"
    r3.mkdir()
    calls3 = _reset_calls(
        r3,
        {
            "c.js": _JS_CLASSES + "function outer(o) {\n  let r = new Range();\n"
            "  function swap() { let r; r = o; return r; }\n"
            "  function inner() { return r.reset(); }\n  return [swap, inner];\n}\n"
            "module.exports = { outer };\n"
        },
        MagicMock(),
    )
    assert calls3.get("c.outer.inner") == {("c.Range.reset", _EXACT)}


def test_captured_ts_interface_and_rewritten_annotated_variable(
    tmp_path: Path,
) -> None:
    r1 = tmp_path / "iface"
    r1.mkdir()
    calls1 = _reset_calls(
        r1,
        {
            "b.ts": _TS_INTERFACE_CLASSES
            + "export function outer(r: IRange): () => number {\n"
            "  const cb = (): number => r.reset();\n  r.reset();\n  return cb;\n}\n"
        },
        MagicMock(),
    )
    assert calls1.get("b.outer.cb") == calls1.get("b.outer")
    assert ("b.IRange.reset", _EXACT) in calls1.get("b.outer.cb", set())

    r2 = tmp_path / "annot"
    r2.mkdir()
    calls2 = _reset_calls(
        r2,
        {
            "b.ts": _TS_INTERFACE_CLASSES
            + "class Spare implements IRange { reset(): number { return 3; } }\n"
            "export function outer(): () => number {\n"
            "  let r: IRange = new Range();\n  r = new Spare();\n"
            "  const cb = (): number => r.reset();\n  return cb;\n}\n"
        },
        MagicMock(),
    )
    targets = calls2.get("b.outer.cb", set())
    assert ("b.IRange.reset", _EXACT) in targets
    assert ("b.Range.reset", _EXACT) not in targets
