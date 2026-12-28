"""An instance call never binds a static member of the receiver's class (#3672)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.test_js_member_pick_resolution import _calls, _index

_CLASSES = (
    "class Base { run() { return 1; } }\n"
    "class Child extends Base { static run() { return 2; } }\n"
    "class Mid extends Base { static run() { return 3; } }\n"
    "class Leaf extends Mid {}\n"
    "class Own extends Base { static run() { return 4; } run() { return 5; } }\n"
    "class Field extends Base { run = 0; }\n"
    "class Below extends Field { static run() { return 6; } }\n"
)
_CALLS = (
    "function made() { const c = new Child(); return c.run(); }\n"
    "function deep() { const l = new Leaf(); return l.run(); }\n"
    "function onclass() { return Child.run(); }\n"
    "function own() { const o = new Own(); return o.run(); }\n"
    "function shadowed() { const b = new Below(); return b.run(); }\n"
)


@pytest.mark.parametrize("filename", ["m.js", "m.ts"])
def test_instance_call_skips_static_and_respects_fields_and_class_calls(
    filename: str, temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(temp_repo, mock_ingestor, {filename: _CLASSES + _CALLS})

    assert _calls(mock_ingestor, ".made") == {"m.Base.run": {"exact"}}
    assert _calls(mock_ingestor, ".deep") == {"m.Base.run": {"exact"}}
    assert _calls(mock_ingestor, ".onclass") == {"m.Child.run": {"exact"}}
    assert "m.Base.run" not in _calls(mock_ingestor, ".own")
    assert not {"m.Below.run", "m.Base.run"} & set(_calls(mock_ingestor, ".shadowed"))


@pytest.mark.parametrize("filename", ["twins.js", "twins.ts"])
def test_calls_only_reach_the_method_on_their_side(
    filename: str, temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Own { static run() {} run() {} }
class Reverse { run() {} static run() {} }
class Child extends Own { static run() {} }
function instance() { const o = new Own(); return o.run(); }
function onClass() { return Own.run(); }
function other() { const r = new Reverse(); return r.run(); }
function otherClass() { return Reverse.run(); }
function child() { const c = new Child(); return c.run(); }
function constructed() { return new Own().run(); }
"""
    _index(temp_repo, mock_ingestor, {filename: source})

    assert _calls(mock_ingestor, ".instance") == {"twins.Own.run@1": {"exact"}}
    assert _calls(mock_ingestor, ".onClass") == {"twins.Own.run": {"exact"}}
    assert _calls(mock_ingestor, ".other") == {"twins.Reverse.run": {"exact"}}
    assert _calls(mock_ingestor, ".otherClass") == {"twins.Reverse.run@2": {"exact"}}
    assert _calls(mock_ingestor, ".child") == {"twins.Own.run@1": {"exact"}}
    assert _calls(mock_ingestor, ".constructed") == {"twins.Own.run@1": {"exact"}}


def test_import_alias_and_cast_choose_opposite_method_variants(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _index(
        temp_repo,
        mock_ingestor,
        {
            "lib.ts": "export class Box {\n  work() {}\n  static work() {}\n}\n",
            "use.ts": (
                "import { Box as B } from './lib';\n"
                "import * as ns from './lib';\n"
                "function qualified() { return ns.Box.work(); }\n"
                "function cast(x: unknown) { return (x as B).work(); }\n"
                "function staticCall() { return B.work(); }\n"
            ),
        },
    )
    assert _calls(mock_ingestor, ".cast") == {"lib.Box.work": {"exact"}}
    assert _calls(mock_ingestor, ".staticCall") == {"lib.Box.work@3": {"exact"}}
    assert _calls(mock_ingestor, ".qualified") == {"lib.Box.work@3": {"exact"}}


def test_chained_receiver_preserves_class_or_instance(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Box { static run() {} run() {}
  static make() { return new Box(); }
  static self() { return this; }
}
class ReverseBox { run() {} static run() {}
  static make() { return new ReverseBox(); }
  static self() { return this; }
}
function fromClass() { return Box.self().run(); }
function fromInstance() { return Box.make().run(); }
function reverseFromClass() { return ReverseBox.self().run(); }
function reverseFromInstance() { return ReverseBox.make().run(); }
"""
    _index(temp_repo, mock_ingestor, {"box.ts": source})

    assert _calls(mock_ingestor, ".fromClass") == {
        "box.Box.self": {"exact"},
        "box.Box.run": {"exact"},
    }
    assert _calls(mock_ingestor, ".fromInstance") == {
        "box.Box.make": {"exact"},
        "box.Box.run@1": {"exact"},
    }
    assert _calls(mock_ingestor, ".reverseFromClass") == {
        "box.ReverseBox.self": {"exact"},
        "box.ReverseBox.run@5": {"exact"},
    }
    assert _calls(mock_ingestor, ".reverseFromInstance") == {
        "box.ReverseBox.make": {"exact"},
        "box.ReverseBox.run": {"exact"},
    }


def test_shadowed_class_parameter_or_local_preserves_instance_variant(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Box {
  static run() {}
  run() {}
}
function invoke(Box) { return Box.run(); }
function localShadow() { let Box; return Box.run(); }
function directStatic() { return Box.run(); }
"""
    _index(temp_repo, mock_ingestor, {"shadow.js": source})

    assert set(_calls(mock_ingestor, ".invoke")) == {
        "shadow.Box.run",
        "shadow.Box.run@3",
    }
    assert set(_calls(mock_ingestor, ".localShadow")) == {
        "shadow.Box.run",
        "shadow.Box.run@3",
    }
    assert _calls(mock_ingestor, ".directStatic") == {"shadow.Box.run": {"exact"}}


def test_callback_param_shadowing_outer_instance_keeps_both_variants(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Box {
  static run() {}
  run() {}
}
class Other {
  go() {}
}
function withCallback(cond, values) {
  if (cond) {
    const x = new Box();
    x.run();
  } else {
    const x = new Other();
    x.go();
  }
  values.forEach(x => x.run());
}
"""
    _index(temp_repo, mock_ingestor, {"cb.js": source})

    calls = _calls(mock_ingestor, ".withCallback")
    assert calls["cb.Box.run"] == {"overload"}
    assert calls["cb.Box.run@3"] == {"exact", "overload"}


@pytest.mark.parametrize("filename", ["loose.js", "loose.ts"])
def test_this_in_plain_function_keeps_static_and_instance_variants(
    filename: str, temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Box {
  static run() {}
  run() {}
}
function loose() { return this.run(); }
"""
    _index(temp_repo, mock_ingestor, {filename: source})

    calls = _calls(mock_ingestor, ".loose")
    assert set(calls) == {"loose.Box.run", "loose.Box.run@3"}, calls


@pytest.mark.parametrize("filename", ["mixed.js", "mixed.ts"])
def test_this_property_read_in_plain_function_keeps_instance_reference(
    filename: str, temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Box {
  static get run() { return 1; }
  run() {}
}
function loose() { return this.run; }
"""
    _index(temp_repo, mock_ingestor, {filename: source})

    refs = {
        str(call.args[2][2]).split(".", 1)[-1]
        for call in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(call.args[1]) == "REFERENCES" and str(call.args[0][2]).endswith(".loose")
    }
    assert refs == {"mixed.Box.run@3"}, refs


@pytest.fixture(scope="module")
def inherited(tmp_path_factory: pytest.TempPathFactory) -> MagicMock:
    store = MagicMock()
    _index(
        tmp_path_factory.mktemp("inherited"),
        store,
        {
            "lib.ts": """\
export class Base { run() { return 1; } }
export class Child extends Base { static run() { return 2; } }
export class Sub extends Child {
  instance() { return this.run(); }
  static onClass() { return this.run(); }
  viaArrow() { const arrow = () => this.run(); return arrow(); }
}
class Field extends Base { declare run: () => number; }
class Nested extends Field { static run() { return 3; } }
function declared() { const x = new Nested(); return x.run(); }
function chained() { return new Child().run(); }
class Solo { static run() {} bad() { this.run(); } }
function missing() { return new Solo().run(); }
class RealField extends Base { static run() {} run = 1; }
function hidden() { const f = new RealField(); return f.run(); }
""",
            "use.ts": """\
import * as ns from './lib';
export function nsCast(s: unknown) { return (s as ns.Child).run(); }
export function qualified() { return ns.Child.run(); }
""",
        },
    )
    return store


@pytest.mark.parametrize(
    "caller", ["instance", "arrow", "declared", "chained", "nsCast"]
)
def test_inherited_method_skips_static_in_each_instance_lookup(
    inherited: MagicMock, caller: str
) -> None:
    assert _calls(inherited, f".{caller}") == {"lib.Base.run": {"exact"}}


def test_class_calls_still_hit_static_and_instances_need_an_implementation(
    inherited: MagicMock,
) -> None:
    for caller in ("onClass", "qualified"):
        assert _calls(inherited, f".{caller}") == {"lib.Child.run": {"exact"}}
    for caller in ("bad", "missing", "hidden"):
        assert _calls(inherited, f".{caller}") == {}


def test_factory_result_selects_the_inherited_instance_twin(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Parent { static run() {} run() {} }
class Child extends Parent { static run() {} }
function make() { return new Child(); }
function use() { return make().run(); }
"""
    _index(temp_repo, mock_ingestor, {"chain.ts": source})
    assert _calls(mock_ingestor, ".use") == {
        "chain.make": {"exact"},
        "chain.Parent.run@1": {"exact"},
    }


def test_this_calls_reach_an_arrow_field_of_the_matching_side(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Box {
  static run = () => {};
  static open() { this.run(); }
}
class Sub extends Box { static reopen() { this.run(); } }
abstract class Base {
  static onClass() { this.hook(); }
  onInstance() { this.hook(); }
}
class Left extends Base {
  static hook = () => {};
  hook() {}
}
class Right extends Base {
  static hook() {}
  hook = () => {};
}
"""
    _index(temp_repo, mock_ingestor, {"arrows.ts": source})

    for caller in (".open", ".reopen"):
        assert _calls(mock_ingestor, caller) == {"arrows.Box.run": {"exact"}}
    assert set(_calls(mock_ingestor, ".onClass")) == {
        "arrows.Left.hook",
        "arrows.Right.hook",
    }
    assert set(_calls(mock_ingestor, ".onInstance")) == {
        "arrows.Left.hook@12",
        "arrows.Right.hook@16",
    }


def test_a_this_call_reaches_the_inherited_method_and_its_overrides(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Root { static hook() {} go() {} }
class Base extends Root {
  static open() { this.hook(); }
  run() { this.go(); }
}
class Child extends Base { static hook() {} go() {} }
Child.open();
"""
    _index(temp_repo, mock_ingestor, {"over.ts": source})

    assert _calls(mock_ingestor, ".open") == {
        "over.Root.hook": {"exact"},
        "over.Child.hook": {"exact"},
    }
    assert _calls(mock_ingestor, ".run") == {
        "over.Root.go": {"exact"},
        "over.Child.go": {"exact"},
    }


def test_a_static_the_constructor_stores_on_the_instance_is_called(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    source = """\
class Renderer {
  static renderElement() {}
  static other() {}
  constructor() { this.renderElement = this.constructor.renderElement; }
}
class FrameRenderer extends Renderer {
  static renderElement() {}
  render() { this.renderElement(); }
  skip() { this.other(); }
}
"""
    _index(temp_repo, mock_ingestor, {"turbo.js": source})

    assert _calls(mock_ingestor, ".render") == {
        "turbo.FrameRenderer.renderElement": {"exact"}
    }
    assert _calls(mock_ingestor, ".skip") == {}
