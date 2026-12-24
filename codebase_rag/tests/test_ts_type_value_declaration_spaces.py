# TypeScript keeps types and values in separate declaration spaces (issue #2520):
# a type-only declaration and a value each keep the natural qualified name under
# their own label, without `@line` duplication or overload fan-out.
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import utils as parser_utils
from codebase_rag.parsers.class_ingest import mixin as class_mixin
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.types_defs import NodeType
from codec import schema_pb2 as pb
from evals.cgr_graph import _StatefulIngestor

TYPE_AND_FUNCTION_TS = """export type input<T> = { value: T };

export function input<T>(value: T): input<T> {
  return { value };
}
"""

DECLARED_TYPE_AND_FUNCTION_TS = """export declare type input<T> = { value: T };

export function input<T>(value: T): input<T> {
  return { value };
}
"""

INTERFACE_AND_ARROW_TS = """export interface Opts { a: number }

export const Opts = (a: number): Opts => ({ a });
"""

INTERFACE_AND_FUNCTION_TS = """export interface Opts { a: number }

export function Opts(a: number): Opts {
  return { a };
}
"""

USE_INPUT_TS = """import { input } from "./shape";

export function run() {
  return input(1).value;
}
export function viaCallback() {
  return [1, 2].map(input);
}
"""

USE_OPTS_TS = """import { Opts } from "./shape";

export function run() {
  return Opts(1);
}
"""

INTERFACE_THEN_CLASS_TS = """export interface Box { extra: number }

export class Box {
  get(): number {
    return 1;
  }
}
"""

USE_BOX_TS = """import { Box } from "./shape";

export function run() {
  const box = new Box();
  return box.get();
}
"""

IMPLEMENTS_TWIN_TS = """export interface Base { b: number }

export interface Opts extends Base { a: number }

export const Opts = (a: number): Opts => ({ a, b: 0 });

export class Impl implements Opts {
  a = 1;
  b = 2;
}
"""

USE_INPUT_AND_ITS_TYPE_TS = """import { input } from "./shape";

export function run(): input<number> {
  return input(1);
}
"""

USE_OPTS_AND_IMPLEMENT_IT_TS = """import { Opts } from "./shape";

export class Impl implements Opts {
  a = 1;
}

export function run() {
  return Opts(1);
}
"""

BASE_AND_BOX_TWINS_TS = """export class Base {
  base(): number {
    return 0;
  }
}

export interface Box extends Base { extra: number }

export class Box extends Base {
  get(): number {
    return 1;
  }
}
"""


def _write(repo: Path, files: dict[str, str]) -> None:
    src = repo / "src"
    src.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (src / name).write_text(text)


def _nodes(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (str(c.args[0]), c.args[1][cs.KEY_QUALIFIED_NAME])
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if cs.KEY_QUALIFIED_NAME in c.args[1]
    }


def _edges(
    mock_ingestor: MagicMock, rel_type: cs.RelationshipType
) -> list[tuple[str, str, str, str, str | None]]:
    edges = []
    for c in get_relationships(mock_ingestor, rel_type.value):
        props = c.args[3] if len(c.args) > 3 else c.kwargs.get("properties")
        resolution = props.get(cs.KEY_RESOLUTION) if props else None
        edges.append(
            (
                str(c.args[0][0]),
                c.args[0][2],
                str(c.args[2][0]),
                c.args[2][2],
                resolution,
            )
        )
    return edges


def _calls_from(mock_ingestor: MagicMock, caller_qn: str) -> set[tuple[str, str]]:
    return {
        (to_label, to_qn)
        for _fl, from_qn, to_label, to_qn, _res in _edges(
            mock_ingestor, cs.RelationshipType.CALLS
        )
        if from_qn == caller_qn
    }


def _resolutions_from(mock_ingestor: MagicMock, caller_qn: str) -> set[str | None]:
    return {
        res
        for _fl, from_qn, _tl, _tq, res in _edges(
            mock_ingestor, cs.RelationshipType.CALLS
        )
        if from_qn == caller_qn
    }


def test_type_alias_and_function_share_qn_with_exact_calls_and_returns(
    temp_repo: Path,
) -> None:
    for case_id, shape in (
        ("type", TYPE_AND_FUNCTION_TS),
        ("declare-type", DECLARED_TYPE_AND_FUNCTION_TS),
    ):
        repo = temp_repo / case_id
        _write(repo, {"shape.ts": shape, "use.ts": USE_INPUT_TS})
        ingestor = MagicMock()
        run_updater(repo, ingestor)

        project = repo.name
        qn = f"{project}.src.shape.input"
        nodes = _nodes(ingestor)
        assert (cs.NodeLabel.FUNCTION.value, qn) in nodes, case_id
        assert (cs.NodeLabel.TYPE.value, qn) in nodes, case_id
        assert not any(q.startswith(f"{qn}{cs.DUP_QN_MARKER}") for _l, q in nodes)

        target = (cs.NodeLabel.FUNCTION.value, qn)
        direct, callback = f"{project}.src.use.run", f"{project}.src.use.viaCallback"
        assert _calls_from(ingestor, direct) == {target}, case_id
        assert _resolutions_from(ingestor, direct) == {cs.EdgeResolution.EXACT.value}
        assert not _calls_from(ingestor, callback)
        assert {
            (label, name, resolution)
            for _, caller, label, name, resolution in _edges(
                ingestor, cs.RelationshipType.REFERENCES
            )
            if caller == callback
        } == {(*target, cs.EdgeResolution.EXACT.value)}

        returns = {
            (fl, fq, tl, tq)
            for fl, fq, tl, tq, _r in _edges(ingestor, cs.RelationshipType.RETURNS)
        }
        assert (
            cs.NodeLabel.FUNCTION.value,
            qn,
            cs.NodeLabel.TYPE.value,
            qn,
        ) in returns


def test_interface_twins_with_values_classes_and_heritage(temp_repo: Path) -> None:
    for case_id, shape in (
        ("const-arrow", INTERFACE_AND_ARROW_TS),
        ("function", INTERFACE_AND_FUNCTION_TS),
    ):
        repo = temp_repo / case_id
        _write(repo, {"shape.ts": shape, "use.ts": USE_OPTS_TS})
        ingestor = MagicMock()
        run_updater(repo, ingestor)
        project = repo.name
        qn = f"{project}.src.shape.Opts"
        nodes = _nodes(ingestor)
        assert (cs.NodeLabel.FUNCTION.value, qn) in nodes
        assert (cs.NodeLabel.INTERFACE.value, qn) in nodes
        assert not any(q.startswith(f"{qn}{cs.DUP_QN_MARKER}") for _l, q in nodes)
        run_qn = f"{project}.src.use.run"
        assert _calls_from(ingestor, run_qn) == {(cs.NodeLabel.FUNCTION.value, qn)}
        assert _resolutions_from(ingestor, run_qn) == {cs.EdgeResolution.EXACT.value}

    # Interface declared before class leaves the class constructible.
    cls_repo = temp_repo / "cls"
    _write(cls_repo, {"shape.ts": INTERFACE_THEN_CLASS_TS, "use.ts": USE_BOX_TS})
    cls_ingestor = MagicMock()
    run_updater(cls_repo, cls_ingestor)
    box = f"{cls_repo.name}.src.shape.Box"
    cls_nodes = _nodes(cls_ingestor)
    assert (cs.NodeLabel.CLASS.value, box) in cls_nodes
    assert (cs.NodeLabel.INTERFACE.value, box) in cls_nodes
    assert (cs.NodeLabel.METHOD.value, f"{box}.get") in cls_nodes
    run_qn = f"{cls_repo.name}.src.use.run"
    assert {
        (tl, tq)
        for _fl, fq, tl, tq, _r in _edges(
            cls_ingestor, cs.RelationshipType.INSTANTIATES
        )
        if fq == run_qn
    } == {(cs.NodeLabel.CLASS.value, box)}
    assert (cs.NodeLabel.METHOD.value, f"{box}.get") in _calls_from(
        cls_ingestor, run_qn
    )

    # Heritage clauses on a twin bind to the interface side.
    her_repo = temp_repo / "heritage"
    _write(her_repo, {"shape.ts": IMPLEMENTS_TWIN_TS})
    her_ingestor = MagicMock()
    run_updater(her_repo, her_ingestor)
    shape = f"{her_repo.name}.src.shape"
    assert {
        (fl, fq, tl, tq)
        for fl, fq, tl, tq, _r in _edges(her_ingestor, cs.RelationshipType.IMPLEMENTS)
    } == {
        (
            cs.NodeLabel.CLASS.value,
            f"{shape}.Impl",
            cs.NodeLabel.INTERFACE.value,
            f"{shape}.Opts",
        )
    }
    assert {
        (fl, fq, tl, tq)
        for fl, fq, tl, tq, _r in _edges(her_ingestor, cs.RelationshipType.INHERITS)
    } == {
        (
            cs.NodeLabel.INTERFACE.value,
            f"{shape}.Opts",
            cs.NodeLabel.INTERFACE.value,
            f"{shape}.Base",
        )
    }


def test_rename_value_twin_leaves_type_and_refuses_shared_twin_import(
    temp_repo: Path,
) -> None:
    parsers, queries = load_parsers()

    def _run_index(repo: Path, files: dict[str, str]) -> tuple[_StatefulIngestor, str]:
        _write(repo, files)
        store = _StatefulIngestor()
        updater = GraphUpdater(
            ingestor=store, repo_path=repo, parsers=parsers, queries=queries
        )
        updater.run()
        return store, updater.project_name

    # Safe rename: caller imports `input` only as a value.
    safe_repo = temp_repo / "safe"
    store, project = _run_index(
        safe_repo, {"shape.ts": TYPE_AND_FUNCTION_TS, "use.ts": USE_INPUT_TS}
    )
    report = rename(
        safe_repo,
        store.fetch_all,
        project,
        f"{project}.src.shape.input",
        "makeInput",
        dry_run=True,
    )
    assert "+export function makeInput<T>(value: T): input<T> {" in report.diff
    assert "-export type" not in report.diff
    assert '+import { makeInput } from "./shape";' in report.diff

    # Refused renames: caller's single import binds both value and type/interface.
    for case_id, files, sym, new_name in (
        (
            "type_and_fn",
            {"shape.ts": TYPE_AND_FUNCTION_TS, "use.ts": USE_INPUT_AND_ITS_TYPE_TS},
            "input",
            "makeInput",
        ),
        (
            "iface_and_fn",
            {
                "shape.ts": INTERFACE_AND_FUNCTION_TS,
                "use.ts": USE_OPTS_AND_IMPLEMENT_IT_TS,
            },
            "Opts",
            "makeOpts",
        ),
    ):
        repo = temp_repo / case_id
        st, proj = _run_index(repo, files)
        with pytest.raises(RenameRefused) as refused:
            rename(
                repo,
                st.fetch_all,
                proj,
                f"{proj}.src.shape.{sym}",
                new_name,
                dry_run=True,
            )
        assert [site.path for site in refused.value.ambiguous] == ["src/use.ts"]


def test_protobuf_export_and_incremental_sync_preserve_both_twins(
    temp_repo: Path,
) -> None:
    parsers, queries = load_parsers()

    pb_repo = temp_repo / "pb_repo"
    _write(pb_repo, {"shape.ts": BASE_AND_BOX_TWINS_TS})
    out = temp_repo / "pb_out"
    out.mkdir()
    exporter = ProtobufFileIngestor(str(out), repo_path=str(pb_repo))
    GraphUpdater(
        ingestor=exporter, repo_path=pb_repo, parsers=parsers, queries=queries
    ).run()
    exporter.flush_all()

    index = pb.GraphCodeIndex()
    index.ParseFromString((out / "index.bin").read_bytes())
    shape = f"{pb_repo.name}.src.shape"
    inherits = sorted(
        (rel.source_label, rel.source_id, rel.target_label, rel.target_id)
        for rel in index.relationships
        if rel.type == pb.Relationship.INHERITS
    )
    assert inherits == [
        (
            cs.NodeLabel.CLASS.value,
            f"{shape}.Box",
            cs.NodeLabel.CLASS.value,
            f"{shape}.Base",
        ),
        (
            cs.NodeLabel.INTERFACE.value,
            f"{shape}.Box",
            cs.NodeLabel.CLASS.value,
            f"{shape}.Base",
        ),
    ]

    # Incremental run reloads both twins from store so `new Box()` still binds Class.
    inc_repo = temp_repo / "inc_repo"
    _write(inc_repo, {"shape.ts": INTERFACE_THEN_CLASS_TS, "use.ts": USE_BOX_TS})
    store = _StatefulIngestor()

    def _updater() -> GraphUpdater:
        return GraphUpdater(
            ingestor=store, repo_path=inc_repo, parsers=parsers, queries=queries
        )

    _updater().run(force=True)
    (inc_repo / "src" / "use.ts").write_text(f"{USE_BOX_TS}// touched\n")
    u = _updater()
    u.run()
    box = f"{u.project_name}.src.shape.Box"
    instantiated = {
        (str(target_label), str(target))
        for _sl, source, rel, target_label, target in store.edges
        if str(source).endswith(".src.use.run")
        and rel == cs.RelationshipType.INSTANTIATES.value
    }
    assert instantiated == {(cs.NodeLabel.CLASS.value, box)}


def test_same_space_redeclaration_overloads_and_cross_module_boundaries(
    temp_repo: Path,
) -> None:
    use_f = 'import { f } from "./shape";\nexport function run() { return f(); }\n'

    redecl_repo = temp_repo / "redecl"
    _write(
        redecl_repo,
        {
            "shape.ts": (
                "export function f() {\n  return 1;\n}\n\n"
                "export function f() {\n  return 2;\n}\n"
            ),
            "use.ts": use_f,
        },
    )
    ing = MagicMock()
    run_updater(redecl_repo, ing)
    f_qn = f"{redecl_repo.name}.src.shape.f"
    variant = f"{f_qn}{cs.DUP_QN_MARKER}5"
    assert (cs.NodeLabel.FUNCTION.value, f_qn) in _nodes(ing)
    assert (cs.NodeLabel.FUNCTION.value, variant) in _nodes(ing)
    run_qn = f"{redecl_repo.name}.src.use.run"
    assert _calls_from(ing, run_qn) == {
        (cs.NodeLabel.FUNCTION.value, f_qn),
        (cs.NodeLabel.FUNCTION.value, variant),
    }
    assert _resolutions_from(ing, run_qn) == {cs.EdgeResolution.OVERLOAD.value}

    ov_repo = temp_repo / "overloaded"
    _write(
        ov_repo,
        {
            "shape.ts": (
                "export function f(a: number): number;\n"
                "export function f(a: string): string;\n"
                "export function f(a: number | string) { return a; }\n"
            ),
            "use.ts": use_f,
        },
    )
    ing2 = MagicMock()
    run_updater(ov_repo, ing2)
    run2 = f"{ov_repo.name}.src.use.run"
    assert _calls_from(ing2, run2) == {
        (cs.NodeLabel.FUNCTION.value, f"{ov_repo.name}.src.shape.f")
    }
    assert _resolutions_from(ing2, run2) == {cs.EdgeResolution.EXACT.value}

    sep_repo = temp_repo / "sep"
    _write(
        sep_repo,
        {
            "shape.ts": "export type input<T> = { value: T };\n",
            "other.ts": "export function input<T>(value: T) { return { value }; }\n",
            "use.ts": (
                'import { input } from "./other";\n'
                "export function run() { return input(1); }\n"
            ),
        },
    )
    ing3 = MagicMock()
    run_updater(sep_repo, ing3)
    assert (cs.NodeLabel.TYPE.value, f"{sep_repo.name}.src.shape.input") in _nodes(ing3)
    assert (
        cs.NodeLabel.FUNCTION.value,
        f"{sep_repo.name}.src.other.input",
    ) in _nodes(ing3)
    assert _calls_from(ing3, f"{sep_repo.name}.src.use.run") == {
        (cs.NodeLabel.FUNCTION.value, f"{sep_repo.name}.src.other.input")
    }


def test_registry_declaration_space_rules() -> None:
    # Type joins value without variant, third declaration takes variant, deletion clears both.
    registry = FunctionRegistryTrie()
    registry["m.input"] = NodeType.FUNCTION
    qn = registry.register_unique_qn("m.input", 1, kind=NodeType.TYPE)
    registry[qn] = NodeType.TYPE
    assert qn == "m.input"
    assert registry.get("m.input") == NodeType.FUNCTION
    assert registry.type_kind("m.input") == NodeType.TYPE
    assert registry.variants("m.input") == ["m.input"]
    assert registry.register_unique_qn("m.input", 9, kind=NodeType.INTERFACE) == (
        f"m.input{cs.DUP_QN_MARKER}9"
    )
    del registry["m.input"]
    assert registry.get("m.input") is None
    assert registry.type_kind("m.input") is None

    # Value takes over entry from an earlier type.
    reg_box = FunctionRegistryTrie()
    reg_box["m.Box"] = NodeType.INTERFACE
    box_qn = reg_box.register_unique_qn("m.Box", 3, kind=NodeType.CLASS)
    reg_box[box_qn] = NodeType.CLASS
    assert box_qn == "m.Box"
    assert reg_box.get("m.Box") == NodeType.CLASS
    assert reg_box.type_kind("m.Box") == NodeType.INTERFACE

    # Same space or omitted kind keeps `@line` variant.
    reg_same = FunctionRegistryTrie()
    reg_same["m.f"] = NodeType.FUNCTION
    v1 = reg_same.register_unique_qn("m.f", 5, kind=NodeType.FUNCTION)
    assert v1 == f"m.f{cs.DUP_QN_MARKER}5"
    assert reg_same.variants("m.f") == ["m.f", v1]
    assert reg_same.register_unique_qn("m.f", 7) == f"m.f{cs.DUP_QN_MARKER}7"


def _first_of_type(node: Node, node_type: str) -> Node | None:
    if node.type == node_type:
        return node
    for child in node.children:
        if (found := _first_of_type(child, node_type)) is not None:
            return found
    return None


def test_method_container_label_on_twin_and_class_pass(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsers, _queries = load_parsers()
    tree = parsers[cs.SupportedLanguage.TS].parse(
        b"export interface Opts { open(): void }\n"
    )
    member = _first_of_type(tree.root_node, cs.TS_METHOD_SIGNATURE)
    assert member is not None

    def _parents(
        registry: FunctionRegistryTrie, container_qn: str, label: cs.NodeLabel
    ) -> list[tuple[Any, ...]]:
        ingestor = MagicMock()
        parser_utils.ingest_method(
            member,
            container_qn,
            label,
            ingestor,
            registry,
            defaultdict(set),
            lambda _node, _lang: None,
            cs.SupportedLanguage.TS,
        )
        return [
            c.args[0]
            for c in ingestor.ensure_relationship_batch.call_args_list
            if c.args[1] == cs.RelationshipType.DEFINES_METHOD
        ]

    for value_kind in (NodeType.FUNCTION, NodeType.CLASS):
        reg = FunctionRegistryTrie()
        reg["m.Opts"] = value_kind
        reg[reg.register_unique_qn("m.Opts", 1, kind=NodeType.INTERFACE)] = (
            NodeType.INTERFACE
        )
        assert _parents(reg, "m.Opts", cs.NodeLabel.INTERFACE) == [
            (cs.NodeLabel.INTERFACE, cs.KEY_QUALIFIED_NAME, "m.Opts")
        ]
        if value_kind is NodeType.CLASS:
            assert _parents(reg, "m.Opts", cs.NodeLabel.CLASS) == [
                (cs.NodeLabel.CLASS, cs.KEY_QUALIFIED_NAME, "m.Opts")
            ]

    solo = FunctionRegistryTrie()
    solo["m.Opts"] = NodeType.INTERFACE
    assert _parents(solo, "m.Opts", cs.NodeLabel.CLASS) == [
        (cs.NodeLabel.INTERFACE, cs.KEY_QUALIFIED_NAME, "m.Opts")
    ]

    # Class pass hands members their owner's declared label.
    seen: dict[str, cs.NodeLabel] = {}
    real_ingest_method = class_mixin.ingest_method

    def recording_ingest_method(
        method_node: Node,
        container_qn: str,
        container_type: cs.NodeLabel,
        *args: Any,
        **kwargs: Any,
    ) -> str | None:
        seen[container_qn] = container_type
        return real_ingest_method(
            method_node, container_qn, container_type, *args, **kwargs
        )

    monkeypatch.setattr(class_mixin, "ingest_method", recording_ingest_method)
    (temp_repo / "Greeter.java").write_text(
        'package demo;\npublic interface Greeter { default String hi() { return "hi"; } }\n'
    )
    run_updater(temp_repo, mock_ingestor)
    greeter = [qn for qn in seen if qn.endswith(".Greeter")]
    assert len(greeter) == 1
    assert seen[greeter[0]] == cs.NodeLabel.INTERFACE
