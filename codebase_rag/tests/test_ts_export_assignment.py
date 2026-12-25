"""TypeScript's CommonJS import and export assignments (#3306)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = {
    "tsconfig.json": '{"compilerOptions":{"module":"commonjs","strict":true,"esModuleInterop":true}}',
    "src/box.ts": """class Box {
  size(): number { return 1; }
  static make(): Box { return new Box(); }
}
export = Box;
""",
    "src/fns.ts": """function pad(s: string): string { return s; }
export = pad;
""",
    "src/aaa.ts": """export class Box {
  size(): number { return 2; }
  static make(): Box { return new Box(); }
}
export function pad(n: number): number { return n; }
export function trim() { return 0; }
""",
    "src/obj.ts": """function trim() { return 3; }
function adjust() { return 4; }
export = { trim, pad: adjust };
""",
    "src/main.ts": """import Box = require("./box");
import pad = require("./fns");
import ops = require("./obj");
export function run(): string {
  const b = new Box();
  return pad("x") + b.size() + Box.make().size();
}
export function object() { return ops.trim() + ops.pad(); }
""",
    "src/default.ts": """import Size from "./box";
import format from "./fns";
import ops from "./obj";
import asConst from "./wrapped_const";
import withDef from "./with_default";
import API from "./barrel";
export function interop() { return format("ok") + new Size().size(); }
export function interopObject() {
  return ops.trim() + ops.pad() + asConst.pad();
}
export function interopDefaultProp() {
  return withDef.pad() + withDef.default();
}
export function interopCallWholeObject() {
  return withDef();
}
export function interopForwarded() {
  return new API().size() + API.make().size();
}
""",
    "src/alias.ts": """import Size = require("./box");
import format = require("./fns");
export function renamed() { return format("ok") + new Size().size(); }
""",
    "src/barrel.ts": """import Impl = require("./box");
export = Impl;
""",
    "src/wrapped_paren.ts": """function adjust() { return 5; }
export = ({ pad: adjust });
""",
    "src/wrapped_const.ts": """function adjust() { return 6; }
export = ({ pad: adjust } as const);
""",
    "src/wrapped_angle.ts": """function adjust() { return 7; }
export = (<const>{ pad: adjust });
""",
    "src/with_default.ts": """function fallback() { return 8; }
function adjust() { return 9; }
export = { default: fallback, pad: adjust };
""",
    "src/barrel_default.ts": """import raw = require("./with_default");
export = raw;
""",
    "src/with_default_class.ts": """import Box = require("./box");
export = { default: Box };
""",
    "src/cjs_barrel_default.ts": """const { default: runDefault } = require("./with_default");
module.exports = { runDefault };
""",
    "src/cjs_destructured.ts": """const { default: runDefault, pad: runPad } = require("./with_default");
const raw = require("./with_default");
const { default: runRawDefault } = raw;
const cjsBarrel = require("./cjs_barrel_default");
const { default: DefBox } = require("./with_default_class");
export function directDestructure() {
  return runDefault() + runPad();
}
export function namespaceDestructure() {
  return runRawDefault();
}
export function forwardedDestructure() {
  return cjsBarrel.runDefault();
}
export function destructuredClass() {
  return new DefBox().size() + DefBox.make().size();
}
""",
    "src/other_result.ts": """export class Result {
  go(): number { return 99; }
}
""",
    "src/factory.ts": """class Result {
  go(): number { return 42; }
}
class Factory {
  static make(): Result { return new Result(); }
}
export = Factory;
""",
    "src/factory_caller.ts": """import Factory = require("./factory");
import { Result } from "./other_result";
export function run(): number {
  const x = Factory.make();
  const y = new Result();
  return x.go() + y.go();
}
export function onlyFactory(): number {
  const x = Factory.make();
  return x.go();
}
""",
    "src/consumer.ts": """import API = require("./barrel");
import paren = require("./wrapped_paren");
import asConst = require("./wrapped_const");
import angle = require("./wrapped_angle");
import withDef = require("./with_default");
import viaBarrel = require("./barrel_default");
export function forwarded() {
  return new API().size() + API.make().size();
}
export function wrapped() {
  return paren.pad() + asConst.pad() + angle.pad();
}
export function defaultProp() {
  return withDef.pad() + withDef.default();
}
export function callWholeObject() {
  return withDef();
}
export function forwardedDefaultProp() {
  return viaBarrel.pad() + viaBarrel.default();
}
""",
}


@pytest.fixture(scope="module")
def graph(tmp_path_factory: pytest.TempPathFactory) -> MagicMock:
    root = tmp_path_factory.mktemp("require") / "tseq"
    (root / "src").mkdir(parents=True)
    for name, source in _FILES.items():
        (root / name).write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="typescript")
    return mock


def _targets(graph: MagicMock, kind: cs.RelationshipType, caller: str) -> set[str]:
    return {
        str(call.args[2][2]).removeprefix("tseq.src.")
        for call in get_relationships(graph, kind)
        if call.args[0][2] == f"tseq.src.{caller}"
    }


@pytest.mark.parametrize(
    "module, expected", [("main", {"box", "fns", "obj"}), ("alias", {"box", "fns"})]
)
def test_import_assignment_edges(
    graph: MagicMock, module: str, expected: set[str]
) -> None:
    assert _targets(graph, cs.RelationshipType.IMPORTS, module) == expected


@pytest.mark.parametrize("caller", ["main.run", "alias.renamed", "default.interop"])
def test_import_assignment_uses_exported_value(graph: MagicMock, caller: str) -> None:
    assert _targets(graph, cs.RelationshipType.INSTANTIATES, caller) == {"box.Box"}
    expected = {"box.Box.size", "fns.pad"}
    if caller == "main.run":
        expected.add("box.Box.make")
    assert _targets(graph, cs.RelationshipType.CALLS, caller) == expected


def test_import_assignment_object(graph: MagicMock) -> None:
    assert _targets(graph, cs.RelationshipType.CALLS, "main.object") == {
        "obj.trim",
        "obj.adjust",
    }


def test_import_assignment_chained_static_factory(graph: MagicMock) -> None:
    calls = [
        (call.args[2][2], (call.kwargs.get("properties") or {}).get(cs.KEY_RESOLUTION))
        for call in get_relationships(graph, cs.RelationshipType.CALLS)
        if call.args[0][2] == "tseq.src.main.run"
    ]
    assert calls.count(("tseq.src.box.Box.size", cs.EdgeResolution.EXACT)) == 2
    assert ("tseq.src.box.Box.make", cs.EdgeResolution.EXACT) in calls


def test_import_assignment_forwarded_through_barrel(graph: MagicMock) -> None:
    assert _targets(graph, cs.RelationshipType.INSTANTIATES, "consumer.forwarded") == {
        "box.Box"
    }
    assert _targets(graph, cs.RelationshipType.CALLS, "consumer.forwarded") == {
        "box.Box.make",
        "box.Box.size",
    }


def test_import_assignment_wrapped_object(graph: MagicMock) -> None:
    assert _targets(graph, cs.RelationshipType.CALLS, "consumer.wrapped") == {
        "wrapped_paren.adjust",
        "wrapped_const.adjust",
        "wrapped_angle.adjust",
    }


def test_import_assignment_object_with_default_property(graph: MagicMock) -> None:
    assert _targets(graph, cs.RelationshipType.CALLS, "consumer.defaultProp") == {
        "with_default.adjust",
        "with_default.fallback",
    }
    assert (
        _targets(graph, cs.RelationshipType.CALLS, "consumer.callWholeObject") == set()
    )
    assert _targets(
        graph, cs.RelationshipType.CALLS, "consumer.forwardedDefaultProp"
    ) == {
        "with_default.adjust",
        "with_default.fallback",
    }


def test_default_import_interop_object_and_default_property(graph: MagicMock) -> None:
    assert _targets(graph, cs.RelationshipType.CALLS, "default.interopObject") == {
        "obj.trim",
        "obj.adjust",
        "wrapped_const.adjust",
    }
    assert _targets(graph, cs.RelationshipType.CALLS, "default.interopDefaultProp") == {
        "with_default.adjust",
        "with_default.fallback",
    }
    assert (
        _targets(graph, cs.RelationshipType.CALLS, "default.interopCallWholeObject")
        == set()
    )
    assert _targets(
        graph, cs.RelationshipType.INSTANTIATES, "default.interopForwarded"
    ) == {"box.Box"}
    assert _targets(graph, cs.RelationshipType.CALLS, "default.interopForwarded") == {
        "box.Box.make",
        "box.Box.size",
    }


def test_commonjs_destructured_default_property(graph: MagicMock) -> None:
    assert _targets(
        graph, cs.RelationshipType.CALLS, "cjs_destructured.directDestructure"
    ) == {
        "with_default.fallback",
        "with_default.adjust",
    }
    assert _targets(
        graph, cs.RelationshipType.CALLS, "cjs_destructured.namespaceDestructure"
    ) == {"with_default.fallback"}
    assert _targets(
        graph, cs.RelationshipType.CALLS, "cjs_destructured.forwardedDestructure"
    ) == {"with_default.fallback"}
    assert _targets(
        graph, cs.RelationshipType.INSTANTIATES, "cjs_destructured.destructuredClass"
    ) == {"box.Box"}
    assert _targets(
        graph, cs.RelationshipType.CALLS, "cjs_destructured.destructuredClass"
    ) == {
        "box.Box.make",
        "box.Box.size",
    }


def test_export_assignment_factory_return_resolves_in_declaring_module(
    graph: MagicMock,
) -> None:
    assert _targets(graph, cs.RelationshipType.CALLS, "factory_caller.onlyFactory") == {
        "factory.Factory.make",
        "factory.Result.go",
    }
    assert _targets(graph, cs.RelationshipType.CALLS, "factory_caller.run") == {
        "factory.Factory.make",
        "factory.Result.go",
        "other_result.Result.go",
    }


def test_commented_export_object_member_inherit_and_shadowed_static_receiver(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tseq"
    (root / "src").mkdir(parents=True)
    files = {
        "src/box.ts": (
            "class Box {\n"
            "  static make() { return new Box(); }\n"
            "  size() { return 1; }\n"
            "}\n"
            "export = Box;\n"
        ),
        "src/commented_obj.ts": (
            "function helper() { return 1; }\n"
            "export = {\n"
            "  /* published helper */\n"
            "  helper,\n"
            "};\n"
        ),
        "src/base_obj.ts": (
            "class DefaultBase { ping() { return 1; } }\n"
            "export = { default: DefaultBase };\n"
        ),
        "src/member_sub.ts": (
            'const { default: Base } = require("./base_obj");\n'
            "export class MemberSub extends Base {}\n"
        ),
        "src/default_sub.ts": (
            'import Base from "./base_obj";\nexport class DefaultSub extends Base {}\n'
        ),
        "src/shadow.ts": (
            'import Box = require("./box");\n'
            'import commented = require("./commented_obj");\n'
            "export function ok() { return Box.make(); }\n"
            "export function fromCommented() { return commented.helper(); }\n"
            "export function shadowedParam(Box: unknown) { return (Box as any).make(); }\n"
            "export function shadowedUntypedParam(Box) { return Box.make(); }\n"
            "export function shadowedLocal() { let Box; return Box.make(); }\n"
        ),
    }
    for rel, content in files.items():
        (root / rel).write_text(content, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="typescript")

    assert _targets(mock, cs.RelationshipType.CALLS, "shadow.ok") == {"box.Box.make"}
    assert _targets(mock, cs.RelationshipType.CALLS, "shadow.fromCommented") == {
        "commented_obj.helper"
    }
    assert (
        _targets(mock, cs.RelationshipType.CALLS, "shadow.shadowedUntypedParam")
        == set()
    )
    assert _targets(mock, cs.RelationshipType.CALLS, "shadow.shadowedLocal") == set()
    assert _targets(mock, cs.RelationshipType.INHERITS, "member_sub.MemberSub") == {
        "base_obj.DefaultBase"
    }
    assert (
        _targets(mock, cs.RelationshipType.INHERITS, "default_sub.DefaultSub") == set()
    )


def test_ts_extends_ignores_global_csharp_class_in_mixed_repo(tmp_path: Path) -> None:
    root = tmp_path / "tseq"
    (root / "src").mkdir(parents=True)
    (root / "cs").mkdir(parents=True)
    (root / "cs" / "Base.cs").write_text("public class Base {}\n", encoding="utf-8")
    (root / "src" / "base.ts").write_text("export class Base {}\n", encoding="utf-8")
    (root / "src" / "child.ts").write_text(
        'import { Base } from "./base";\nexport class Child extends Base {}\n',
        encoding="utf-8",
    )
    mock = MagicMock()
    updater = create_and_run_updater(root, mock, skip_if_missing="typescript")
    if cs.SupportedLanguage.CSHARP not in updater.parsers:
        pytest.skip("csharp parser not available")

    assert _targets(mock, cs.RelationshipType.INHERITS, "child.Child") == {"base.Base"}


def test_esm_nested_block_function_does_not_shadow_outer_import_receiver(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tseq"
    (root / "src").mkdir(parents=True)
    (root / "src" / "lib.js").write_text(
        "export default class Box {\n  static make() { return 1; }\n}\n",
        encoding="utf-8",
    )
    (root / "src" / "use.js").write_text(
        'import Box from "./lib.js";\n'
        "export function afterBlock(flag) {\n"
        "  if (flag) { function Box() {} }\n"
        "  return Box.make();\n"
        "}\n"
        "export function insideBlock(flag) {\n"
        "  if (flag) { function Box() {} return Box.make(); }\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="javascript")

    assert _targets(mock, cs.RelationshipType.CALLS, "use.afterBlock") == {
        "lib.Box.make"
    }
    assert _targets(mock, cs.RelationshipType.CALLS, "use.insideBlock") == set()
