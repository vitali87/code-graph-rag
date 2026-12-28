# A JS/TS member call made directly on a construction, `new Box().bump()` or
# `(new Box()).bump()`, recorded INSTANTIATES Box but no CALLS to Box.bump
# (issue #2465), while `const b = new Box(); b.bump()` and Python's
# `Box().bump()` got both. The call name `new Box().bump` reaches the chained
# path, whose base `new Box()` is a construction rather than a typed variable
# or a factory call, so nothing typed it and the edge was dropped. The
# receiver is the constructed instance and must type exactly as the variable
# the same `new` initialises does.
#
# The negative tests pin what stays: a constructed class that lacks the method
# never rebinds it by name to another class, an unknown or external
# construction binds nothing, a receiver that merely contains a `new` is not
# typed as the constructed class, and the INSTANTIATES edges are unchanged.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.js_ts import utils as js_ts_utils
from codebase_rag.parsers.js_ts.type_inference import JsTypeInferenceEngine
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_Edges = dict[tuple[str, str], str | None]

_BOX_TS = (
    "export class Base { base(): number { return 0; } }\n"
    "export class Box extends Base {\n"
    "  bump(): number { return 1; }\n"
    "  self(): Box { return this; }\n"
    "}\n"
)
_BOX_JS = (
    "export class Base { base() { return 0; } }\n"
    "export class Box extends Base {\n"
    "  bump() { return 1; }\n"
    "  self() { return this; }\n"
    "}\n"
)


def _index(root: Path, files: dict[str, str], mock_ingestor: MagicMock) -> str:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing="typescript")
    return root.name


def _edges(mock_ingestor: MagicMock, rel: cs.RelationshipType) -> _Edges:
    edges: _Edges = {}
    for c in get_relationships(mock_ingestor, rel):
        props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
        edges[(c.args[0][2], c.args[2][2])] = (props or {}).get(cs.KEY_RESOLUTION)
    return edges


def _callees(mock_ingestor: MagicMock, caller: str) -> dict[str, str | None]:
    return {
        callee: resolution
        for (source, callee), resolution in _edges(
            mock_ingestor, cs.RelationshipType.CALLS
        ).items()
        if source == caller
    }


# ---------------------------------------------------------------------------
# The issue's reproduction: a member call on a construction binds exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ext", "box", "receiver"),
    [
        (".ts", _BOX_TS, "new Box()"),
        (".ts", _BOX_TS, "(new Box())"),
        (".js", _BOX_JS, "(new Box)"),
    ],
    ids=["ts-chained", "ts-parenthesized", "js-no-args"],
)
def test_member_call_on_construction_binds_the_constructed_class(
    temp_repo: Path, mock_ingestor: MagicMock, ext: str, box: str, receiver: str
) -> None:
    project = _index(
        temp_repo / "newchain",
        {
            f"m{ext}": box
            + "export function viaVar() { const b = new Box(); return b.bump(); }\n"
            + f"export function chained() {{ return {receiver}.bump(); }}\n",
        },
        mock_ingestor,
    )
    module = f"{project}.m"
    assert _callees(mock_ingestor, f"{module}.viaVar") == {
        f"{module}.Box.bump": cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{module}.chained") == {
        f"{module}.Box.bump": cs.EdgeResolution.EXACT
    }


def test_generic_inherited_chained_and_instantiates_constructions(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = _index(
        temp_repo / "constructions",
        {
            "m.ts": _BOX_TS + "export class Gen<T> { bump(): number { return 1; } }\n"
            "export function generic() { return new Gen<number>().bump(); }\n"
            "export function inherited() { return new Box().base(); }\n"
            "export function viaVar() { const b = new Box(); return b.self().bump(); }\n"
            "export function chained() { return new Box().self().bump(); }\n"
            "export function multiline(a: number) {\n"
            "  return new Box(\n    a.valueOf(),\n    { k: a },\n  ).bump();\n}\n",
        },
        mock_ingestor,
    )
    module = f"{project}.m"
    assert _callees(mock_ingestor, f"{module}.generic") == {
        f"{module}.Gen.bump": cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{module}.inherited") == {
        f"{module}.Base.base": cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{module}.multiline") == {
        f"{module}.Box.bump": cs.EdgeResolution.EXACT
    }
    chained = _callees(mock_ingestor, f"{module}.chained")
    assert chained.get(f"{module}.Box.self") == cs.EdgeResolution.EXACT
    assert chained == _callees(mock_ingestor, f"{module}.viaVar")

    instantiates = _edges(mock_ingestor, cs.RelationshipType.INSTANTIATES)
    assert (
        instantiates[(f"{module}.viaVar", f"{module}.Box")] == cs.EdgeResolution.EXACT
    )
    assert (
        instantiates[(f"{module}.chained", f"{module}.Box")] == cs.EdgeResolution.EXACT
    )


@pytest.mark.parametrize(
    ("files", "caller", "callee"),
    [
        (
            {
                "box.ts": _BOX_TS,
                "index.ts": "export { Box } from './box';\n",
                "use.ts": "import { Box } from './index';\n"
                "export function chained() { return (new Box()).bump(); }\n",
            },
            "use.chained",
            "box.Box.bump",
        ),
        (
            {
                "lib/c.js": "class Zeta { run() { return 1; } }\n"
                "module.exports = Zeta;\n",
                "cjs.js": "const Zeta = require('./lib/c');\n"
                "function chained() { return new Zeta().run(); }\n"
                "module.exports = { chained };\n",
            },
            "cjs.chained",
            "lib.c.Zeta.run",
        ),
    ],
    ids=["esm-reexport", "commonjs-require"],
)
def test_imported_class_construction_binds_across_files(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    files: dict[str, str],
    caller: str,
    callee: str,
) -> None:
    project = _index(temp_repo / "imported", files, mock_ingestor)
    assert _callees(mock_ingestor, f"{project}.{caller}") == {
        f"{project}.{callee}": cs.EdgeResolution.EXACT
    }


def test_negative_constructions_and_property_reads_bind_nothing(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = _index(
        temp_repo / "neg",
        {
            "m.ts": _BOX_TS + "export class Other { missing(): number { return 2; } }\n"
            "export class Decoy { bump(): number { return 3; } }\n"
            "declare const fallback: Decoy;\n"
            "declare const ns: { Box: new () => Box };\n"
            "export function lacksMethod() { return new Box().missing(); }\n"
            "export function unknownCtor() { return new Unknown().bump(); }\n"
            "export function namespacedCtor() { return new ns.Box().bump(); }\n"
            "export function logicalReceiver() { return (new Box() || fallback).bump(); }\n"
            "export function propertyRead() { return new Box().bump; }\n",
        },
        mock_ingestor,
    )
    module = f"{project}.m"
    assert _callees(mock_ingestor, f"{module}.lacksMethod") == {}
    for fn in ("unknownCtor", "namespacedCtor", "logicalReceiver", "propertyRead"):
        assert f"{module}.Box.bump" not in _callees(mock_ingestor, f"{module}.{fn}"), fn


def _construction_in(
    language: cs.SupportedLanguage, source: str, receiver: str
) -> str | None:
    parsers, _ = load_parsers()
    root = parsers[language].parse(source.encode()).root_node
    start = len(source[: source.index(receiver)].encode())
    node = js_ts_utils.construction_at(root, start, receiver)
    return js_ts_utils.extract_constructor_name(node) if node is not None else None


def test_construction_at_accepts_and_rejects_expressions() -> None:
    for language, source, receiver in (
        (cs.SupportedLanguage.TS, "new Box().bump();", "new Box()"),
        (
            cs.SupportedLanguage.TS,
            "new Box<Map<string, number>>().bump();",
            "new Box<Map<string, number>>()",
        ),
        (cs.SupportedLanguage.TSX, "(new Box).bump();", "(new Box)"),
        (cs.SupportedLanguage.TS, "const s = 'é'; new Box().bump();", "new Box()"),
    ):
        assert _construction_in(language, source, receiver) == "Box", source

    for source, receiver in (
        ("(new Box() || other).bump();", "(new Box() || other)"),
        ("newBox().bump();", "newBox()"),
        ("new Box()().bump();", "new Box()()"),
        ("new Box().bump();", "new Box"),
    ):
        assert _construction_in(cs.SupportedLanguage.TS, source, receiver) is None, (
            source
        )


_DECOY = "export class Decoy { bump() { return 3; } }\n"

_FORMS = {
    "chained": "return new Box().bump();",
    "variable": "const b = new Box(); return b.bump();",
}

_SHADOW_CASES = [
    (".ts", "chained", "export function f(Box) { {use} }\n"),
    (".js", "variable", "export function f(pick) { const Box = pick(); {use} }\n"),
    (
        ".ts",
        "chained",
        "export function f() { class Box { bump() { return 2; } } {use} }\n",
    ),
    (
        ".js",
        "chained",
        "export function f(pick, x) { if (x) { var Box = pick(); } {use} }\n",
    ),
]


@pytest.mark.parametrize(
    ("ext", "form", "template"),
    _SHADOW_CASES,
    ids=["ts-param", "js-const-var", "ts-nested-class", "js-hoisted-var"],
)
def test_locally_bound_constructor_is_not_the_module_class(
    temp_repo: Path, mock_ingestor: MagicMock, ext: str, form: str, template: str
) -> None:
    box = _BOX_TS if ext == ".ts" else _BOX_JS
    source = template.replace("{use}", _FORMS[form])
    project = _index(
        temp_repo / "shadow", {f"m{ext}": box + _DECOY + source}, mock_ingestor
    )
    target = f"{project}.m.Box.bump"
    callers = {
        source_qn
        for (source_qn, callee) in _edges(mock_ingestor, cs.RelationshipType.CALLS)
        if callee == target
    }
    assert callers == set(), source


def test_imported_and_parameter_shadowing_preserves_unshadowed_callers(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = _index(
        temp_repo / "imported_shadow",
        {
            "box.ts": _BOX_TS,
            "use.ts": "import { Box } from './box';\n"
            + _DECOY
            + "export function ok() { return new Box().bump(); }\n"
            + "export function f(Box: any) { return new Box().bump(); }\n"
            + "export function afterBlock(x: boolean) { if (x) { const Box = 1; } return new Box().bump(); }\n",
        },
        mock_ingestor,
    )
    target = f"{project}.box.Box.bump"
    assert _callees(mock_ingestor, f"{project}.use.ok") == {
        target: cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{project}.use.afterBlock") == {
        target: cs.EdgeResolution.EXACT
    }
    assert target not in _callees(mock_ingestor, f"{project}.use.f")


@pytest.mark.parametrize(
    ("filename", "source", "should_bind"),
    [
        (
            "m.ts",
            _BOX_TS
            + _DECOY
            + "export function f() { { function Box() {} } return new Box().bump(); }\n",
            True,
        ),
        (
            "m.js",
            "'use strict';\n"
            "class Box { bump() { return 1; } }\n"
            "class Decoy { bump() { return 3; } }\n"
            "function f() { { function Box() {} } return new Box().bump(); }\n"
            "module.exports = { f, Box, Decoy };\n",
            True,
        ),
        (
            "m.ts",
            _BOX_TS
            + _DECOY
            + "export function f() { { function Box() {} return new Box().bump(); } }\n",
            False,
        ),
        (
            "m.js",
            "class Box { bump() { return 1; } }\n"
            "class Decoy { bump() { return 3; } }\n"
            "function f() { { function Box() {} } return new Box().bump(); }\n"
            "module.exports = { f, Box, Decoy };\n",
            False,
        ),
    ],
    ids=[
        "esm-block-fn-after-block",
        "strict-script-after-block",
        "inside-block-fn-scope",
        "sloppy-script-hoists-block-fn",
    ],
)
def test_block_function_scoping_in_strict_and_sloppy_code(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    filename: str,
    source: str,
    should_bind: bool,
) -> None:
    project = _index(temp_repo / "block_fn", {filename: source}, mock_ingestor)
    callees = _callees(mock_ingestor, f"{project}.m.f")
    if should_bind:
        assert callees.get(f"{project}.m.Box.bump") == cs.EdgeResolution.EXACT
    else:
        assert f"{project}.m.Box.bump" not in callees


def test_binding_scan_is_not_repeated_per_construction(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    n = 200
    body = "".join(
        f"  const b{i} = new Box(); b{i}.bump();\n  new Box().bump();\n"
        for i in range(n)
    )
    original = JsTypeInferenceEngine._js_declarator_span
    with patch.object(
        JsTypeInferenceEngine,
        "_js_declarator_span",
        autospec=True,
        side_effect=original,
    ) as scanned:
        project = _index(
            temp_repo / "many",
            {"m.ts": _BOX_TS + "export function f() {\n" + body + "}\n"},
            mock_ingestor,
        )
    assert _callees(mock_ingestor, f"{project}.m.f") == {
        f"{project}.m.Box.bump": cs.EdgeResolution.EXACT
    }
    assert scanned.call_count <= 10 * n, scanned.call_count


@pytest.mark.parametrize(
    ("ext", "declaration", "binding", "type_args"),
    [
        (
            "ts",
            "export class Circle<T> { area() { return 3 } }",
            'import * as shapes from "./shapes";',
            "<number>",
        ),
        (
            "js",
            "class Circle { area() { return 3 } }\nmodule.exports = { Circle };",
            'const shapes = require("./shapes");',
            "",
        ),
    ],
    ids=["typescript", "commonjs"],
)
def test_namespace_constructions_type_locals_and_chains(
    temp_repo: Path,
    mock_ingestor: MagicMock,
    ext: str,
    declaration: str,
    binding: str,
    type_args: str,
) -> None:
    project = _index(
        temp_repo / "namespace",
        {
            f"shapes.{ext}": declaration,
            f"app.{ext}": f"""{binding}
class Circle {{ area() {{ return 1 }} }}
function local() {{ const c = new shapes.Circle{type_args}(); return c.area(); }}
function chain() {{ return new shapes.Circle{type_args}().area(); }}
function parens() {{ return (new shapes.Circle{type_args}()).area(); }}
function shadow(shapes) {{ return new shapes.Circle().area(); }}
function deep() {{ return new shapes.sub.Circle().area(); }}
""",
        },
        mock_ingestor,
    )
    for name in ("local", "chain", "parens"):
        assert _callees(mock_ingestor, f"{project}.app.{name}") == {
            f"{project}.shapes.Circle.area": cs.EdgeResolution.EXACT
        }, name
    for name in ("shadow", "deep"):
        assert not _callees(mock_ingestor, f"{project}.app.{name}"), name


def test_namespace_class_reexport_and_missing_member(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = _index(
        temp_repo / "barrel",
        {
            "shape.ts": "export class Circle { area() { return 3 } }",
            "index.ts": 'export { Circle as Round } from "./shape";',
            "app.ts": """import * as ns from "./index";
class Round { area() { return 0 } }
export function use() { const value = new ns.Round(); return value.area(); }
export function unknown() { return new ns.Missing().area(); }
""",
        },
        mock_ingestor,
    )
    assert _callees(mock_ingestor, f"{project}.app.use") == {
        f"{project}.shape.Circle.area": cs.EdgeResolution.EXACT
    }
    assert not _callees(mock_ingestor, f"{project}.app.unknown")


def test_namespace_construction_respects_module_block_and_scope_shadows(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Greptile P1, PR #4154: block/loop/catch/static-block bindings at module
    # level shadow the namespace import both directly and inside nested fns.
    project = _index(
        temp_repo / "block_shadow",
        {
            "shapes.ts": "export class Circle { area() { return 3 } }",
            "app.ts": """import * as shapes from "./shapes";
class Other { area() { return 9 } }
{
  const shapes = { Circle: Other };
  new shapes.Circle().area();
  function nestedInBlock() { return new shapes.Circle().area(); }
}
try {
  throw new Error("x");
} catch (shapes) {
  new shapes.Circle().area();
}
for (const shapes of [{ Circle: Other }]) {
  new shapes.Circle().area();
}
class Holder {
  static {
    const shapes = { Circle: Other };
    new shapes.Circle().area();
  }
}
export function unshadowed() { return new shapes.Circle().area(); }
""",
        },
        mock_ingestor,
    )
    assert not _callees(mock_ingestor, f"{project}.app")
    assert not _callees(mock_ingestor, f"{project}.app.nestedInBlock")
    assert not _callees(mock_ingestor, f"{project}.app.Holder")
    assert _callees(mock_ingestor, f"{project}.app.unshadowed") == {
        f"{project}.shapes.Circle.area": cs.EdgeResolution.EXACT
    }


def test_namespace_construction_skips_private_and_unexported_decoy_classes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Greptile P1, PR #4154: a barrel's private (or only-aliased) class must
    # neither hide an `export *` class nor resolve as a namespace member.
    project = _index(
        temp_repo / "private_decoy",
        {
            "shape.ts": "export class Circle { area() { return 3 } }",
            "star_private.ts": """class Circle { area() { return 0 } }
export * from "./shape";
""",
            "star_aliased.ts": """class Circle { area() { return 0 } }
export { Circle as LocalAlias };
export * from "./shape";
""",
            "private_only.ts": """class Circle { area() { return 0 } }
export const ok = 1;
""",
            "aliased_only.ts": """class Circle { area() { return 0 } }
export { Circle as LocalAlias };
""",
            "app.ts": """import * as sp from "./star_private";
import * as sa from "./star_aliased";
import * as po from "./private_only";
import * as ao from "./aliased_only";
export function fromStarPrivate() { return new sp.Circle().area(); }
export function fromStarAliased() { return new sa.Circle().area(); }
export function fromStarAliasName() { return new sa.LocalAlias().area(); }
export function fromPrivateOnly() { return new po.Circle().area(); }
export function fromAliasedOnlyWrongName() { return new ao.Circle().area(); }
export function fromAliasedOnlyRightName() { return new ao.LocalAlias().area(); }
""",
        },
        mock_ingestor,
    )
    assert _callees(mock_ingestor, f"{project}.app.fromStarPrivate") == {
        f"{project}.shape.Circle.area": cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{project}.app.fromStarAliased") == {
        f"{project}.shape.Circle.area": cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{project}.app.fromStarAliasName") == {
        f"{project}.star_aliased.Circle.area": cs.EdgeResolution.EXACT
    }
    assert not _callees(mock_ingestor, f"{project}.app.fromPrivateOnly")
    assert not _callees(mock_ingestor, f"{project}.app.fromAliasedOnlyWrongName")
    assert _callees(mock_ingestor, f"{project}.app.fromAliasedOnlyRightName") == {
        f"{project}.aliased_only.Circle.area": cs.EdgeResolution.EXACT
    }


def test_block_and_function_require_imports_are_not_treated_as_shadows(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Greptile P1, PR #4154: a block- or function-scoped `require()` supplying
    # the recorded import must not count as a shadow of itself, while an inner
    # non-import redeclaration still shadows it.
    project = _index(
        temp_repo / "block_require",
        {
            "shapes.js": "class Circle { area() { return 3 } }\nmodule.exports = { Circle };",
            "block_app.js": """class Fake { area() { return 0 } }
{
  const shapes = require("./shapes");
  new shapes.Circle().area();
}
""",
            "block_shadow_app.js": """class Fake { area() { return 0 } }
{
  const shapes = require("./shapes");
  {
    const shapes = { Circle: Fake };
    new shapes.Circle().area();
  }
}
""",
            "fn_app.js": """function run() {
  const shapes = require("./shapes");
  return new shapes.Circle().area();
}
""",
        },
        mock_ingestor,
    )
    assert _callees(mock_ingestor, f"{project}.block_app") == {
        f"{project}.shapes.Circle.area": cs.EdgeResolution.EXACT
    }
    assert not _callees(mock_ingestor, f"{project}.block_shadow_app")
    assert _callees(mock_ingestor, f"{project}.fn_app.run") == {
        f"{project}.shapes.Circle.area": cs.EdgeResolution.EXACT
    }


def test_wildcard_barrel_excludes_alias_only_declarations(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Codex P2, PR #4154: `export * from "./aliased"` must not expose `Circle`
    # when `./aliased` exports it only as `Alias`, nor cause ambiguity when the
    # barrel also stars `./real` which actually exports `Circle`.
    project = _index(
        temp_repo / "wildcard_alias",
        {
            "aliased.ts": "class Circle { area() { return 0 } }\nexport { Circle as Alias };\n",
            "real.ts": "export class Circle { area() { return 7 } }\n",
            "barrel_only.ts": 'export * from "./aliased";\n',
            "barrel_both.ts": 'export * from "./aliased";\nexport * from "./real";\n',
            "barrel_named.ts": 'export { Circle } from "./aliased";\n',
            "app.ts": """import * as only from "./barrel_only";
import * as both from "./barrel_both";
import * as named from "./barrel_named";
export function missingThroughStar() { return new only.Circle().area(); }
export function aliasThroughStar() { return new only.Alias().area(); }
export function realThroughDualStar() { return new both.Circle().area(); }
export function invalidNamedReexport() { return new named.Circle().area(); }
""",
        },
        mock_ingestor,
    )
    assert not _callees(mock_ingestor, f"{project}.app.missingThroughStar")
    assert _callees(mock_ingestor, f"{project}.app.aliasThroughStar") == {
        f"{project}.aliased.Circle.area": cs.EdgeResolution.EXACT
    }
    assert _callees(mock_ingestor, f"{project}.app.realThroughDualStar") == {
        f"{project}.real.Circle.area": cs.EdgeResolution.EXACT
    }
    assert not _callees(mock_ingestor, f"{project}.app.invalidNamedReexport")


def test_script_globals_and_shadowed_require_do_not_expose_constructors(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = _index(
        temp_repo / "script_and_shadowed_require",
        {
            "script.js": "class Secret { run() { return 1; } }\n",
            "real.js": "class Circle { area() { return 7; } }\nmodule.exports = { Circle };\n",
            "barrel.ts": 'export * from "./script";\n',
            "app.js": """const script = require("./script");
function fromScript() { return new script.Secret().run(); }
function withParamRequire(require) {
  const real = require("./real");
  return new real.Circle().area();
}
function withLocalRequire() {
  function require(id) { return { Circle: class { area() { return 0; } } }; }
  const real = require("./real");
  return new real.Circle().area();
}
""",
            "ts_app.ts": """import * as barrel from "./barrel";
export function fromBarrel() { return new barrel.Secret().run(); }
""",
        },
        mock_ingestor,
    )
    assert not _callees(mock_ingestor, f"{project}.app.fromScript")
    assert not _callees(mock_ingestor, f"{project}.ts_app.fromBarrel")
    assert f"{project}.real.Circle.area" not in _callees(
        mock_ingestor, f"{project}.app.withParamRequire"
    )
    assert f"{project}.real.Circle.area" not in _callees(
        mock_ingestor, f"{project}.app.withLocalRequire"
    )
