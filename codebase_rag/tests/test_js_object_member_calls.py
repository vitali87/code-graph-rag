# A JS/TS object literal's function value is not a name in scope (issue #2435):
# bare calls never bind to object-literal keys, while member calls, imports of
# exported object members, passed callback references, and real bindings stay intact.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_nodes,
    get_relationships,
)
from evals.cgr_graph import _StatefulIngestor

_ISSUE_REPRO = (
    "import {setTimeout as delay} from 'node:timers/promises';\n"
    "const opts1 = {retry: {delay: () => 0}};\n"
    "const opts2 = {retry: {delay: () => 10}};\n"
    "export async function run() { await delay(5); }\n"
)

_KY_SHAPE = (
    "import {setTimeout as delay} from 'node:timers/promises';\n"
    "test('retries', async t => {\n"
    "  await ky('u', {retry: {delay: () => 0}});\n"
    "  await delay(5);\n"
    "});\n"
)

_Edges = dict[tuple[str, str, str], str | None]


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _index(root: Path, files: dict[str, str]) -> tuple[str, MagicMock]:
    _write(root, files)
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor, skip_if_missing="javascript")
    return root.name, ingestor


def _edges(mock_ingestor: MagicMock) -> _Edges:
    edges: _Edges = {}
    for rel in (cs.RelationshipType.CALLS, cs.RelationshipType.REFERENCES):
        for c in get_relationships(mock_ingestor, rel):
            props = c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {})
            key = (str(rel), c.args[0][2], c.args[2][2])
            edges[key] = (props or {}).get(cs.KEY_RESOLUTION)
    return edges


def _callees(edges: _Edges, caller: str) -> dict[str, str | None]:
    return {
        callee: resolution
        for (rel, source, callee), resolution in edges.items()
        if rel == cs.RelationshipType.CALLS and source == caller
    }


def _function_props(mock_ingestor: MagicMock) -> dict[str, dict]:
    return {
        c.args[1][cs.KEY_QUALIFIED_NAME]: c.args[1]
        for c in get_nodes(mock_ingestor, cs.NodeLabel.FUNCTION)
    }


def test_bare_calls_never_reach_object_literal_members(temp_repo: Path) -> None:
    for idx, (path, source) in enumerate(
        (
            ("a.test.ts", _ISSUE_REPRO),
            ("a.test.js", _ISSUE_REPRO),
            (
                "a.test.ts",
                _ISSUE_REPRO.replace(
                    "delay: () => 0", "delay: function () { return 0 }"
                ),
            ),
            (
                "a.test.ts",
                _ISSUE_REPRO.replace("delay: () => 0", "delay() { return 0 }"),
            ),
        )
    ):
        proj, ing = _index(temp_repo / f"repro_{idx}", {path: source})
        module = f"{proj}.{path.rsplit('.', 1)[0]}"
        assert _callees(_edges(ing), f"{module}.run") == {}, path

    proj, ing = _index(
        temp_repo / "scopes",
        {
            "test/retry.ts": _KY_SHAPE,
            "src/run.ts": "export async function run() { await delay(5); }\n",
            "src/opts.ts": "export const opts = {retry: {delay: () => 0}};\n",
            "lib/enclosing.js": (
                "function outer () {\n"
                "  const inner = {delay: () => 0}\n"
                "  function sibling () { return delay() }\n"
                "  return [inner, sibling]\n"
                "}\n"
                "module.exports = outer\n"
            ),
            "lib/wrapper.js": (
                "function parse (s) { return s }\n"
                "module.exports = {parse: (s) => parse(s)}\n"
            ),
        },
    )
    edges = _edges(ing)
    retry_member = f"{proj}.test.retry.delay"
    assert not {
        src
        for (rel, src, dst) in edges
        if rel == cs.RelationshipType.CALLS and dst == retry_member
    }
    assert (
        str(cs.RelationshipType.REFERENCES),
        f"{proj}.test.retry",
        retry_member,
    ) in edges
    assert _callees(edges, f"{proj}.src.run.run") == {}
    assert f"{proj}.lib.enclosing.outer.delay" not in _callees(
        edges, f"{proj}.lib.enclosing.outer.sibling"
    )
    assert _callees(edges, f"{proj}.lib.wrapper.parse@2") == {
        f"{proj}.lib.wrapper.parse": cs.EdgeResolution.EXACT
    }

    for idx, member in enumerate(("{delay: () => 0}", "{delay () { return 0 }}")):
        p, m_ing = _index(
            temp_repo / f"mixed_{idx}",
            {
                "lib/a.js": (
                    "function delay () { return 1 }\n"
                    f"const o = {member}\n"
                    "function run () { return delay() }\n"
                    "module.exports = { o, run }\n"
                )
            },
        )
        assert _callees(_edges(m_ing), f"{p}.lib.a.run") == {
            f"{p}.lib.a.delay": cs.EdgeResolution.EXACT
        }


def test_object_member_marks_and_protobuf_export(
    temp_repo: Path, tmp_path: Path
) -> None:
    proj, ing = _index(
        temp_repo / "marks",
        {
            "lib/a.js": (
                "const o = {\n"
                "  arrow: () => 0,\n"
                "  fn: function () { return 1 },\n"
                "  shorthand () { return 2 },\n"
                "}\n"
                "function decl () { return 3 }\n"
                "const bound = () => 4\n"
                "exports.exported = function () { return 5 }\n"
                "module.exports.o = o\n"
            )
        },
    )
    module = f"{proj}.lib.a"
    marked = {
        qn
        for qn, props in _function_props(ing).items()
        if props.get(cs.KEY_IS_OBJECT_MEMBER)
    }
    assert marked == {f"{module}.arrow", f"{module}.fn", f"{module}.shorthand"}

    pb_repo = temp_repo / "pb_src"
    _write(pb_repo, {"a.ts": _ISSUE_REPRO})
    out = tmp_path / "export"
    out.mkdir()
    ingestor = ProtobufFileIngestor(str(out), split_index=False)
    parsers, queries = load_parsers()
    GraphUpdater(ingestor, pb_repo, parsers, queries).run()
    index = pb.GraphCodeIndex()
    index.ParseFromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    exported = {
        node.function.qualified_name: node.function.is_object_member
        for node in index.nodes
        if node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) == "function"
    }
    delays = {qn for qn in exported if qn.endswith(".delay")}
    runs = {qn for qn in exported if qn.endswith(".run")}
    assert delays
    assert all(exported[qn] for qn in delays)
    assert runs
    assert not any(exported[qn] for qn in runs)


def test_incremental_sync_of_the_caller_adds_no_edge(temp_repo: Path) -> None:
    parsers, queries = load_parsers()
    if "typescript" not in parsers:
        pytest.skip("typescript parser not available")
    run_source = "export async function run() { await delay(5); }\n"
    _write(
        temp_repo,
        {
            "src/run.ts": run_source,
            "src/opts.ts": "export const opts = {retry: {delay: () => 0}};\n",
        },
    )
    store = _StatefulIngestor()

    def _run(force: bool) -> set[str]:
        GraphUpdater(
            ingestor=store, repo_path=temp_repo, parsers=parsers, queries=queries
        ).run(force=force)
        return {
            str(target)
            for _, source, rel, _, target in store.edges
            if rel == cs.RelationshipType.CALLS.value
            and str(source).endswith(".src.run.run")
        }

    assert not _run(force=True)
    (temp_repo / "src" / "run.ts").write_text(
        run_source + "// touched\n", encoding="utf-8"
    )
    assert not _run(force=False)


def test_legitimate_member_import_and_binding_calls_preserved(temp_repo: Path) -> None:
    proj, ing = _index(
        temp_repo / "preserved",
        {
            "lib/thiscall.js": (
                "const o = {\n"
                "  delay () { return 1 },\n"
                "  run () { return this.delay() },\n"
                "}\nmodule.exports = o\n"
            ),
            "lib/opts.js": (
                "module.exports = {\n"
                "  delay: () => 0,\n"
                "  wait: function () { return 1 },\n"
                "}\n"
            ),
            "lib/cjs_use.js": (
                "const { delay, wait } = require('./opts')\n"
                "function caller () { return delay() + wait() }\n"
            ),
            "lib/esm_use.mjs": (
                "import { delay, wait } from './opts.js'\n"
                "function caller () { return delay() + wait() }\n"
            ),
            "lib/bindings_a.js": (
                "function decl () { return 1 }\n"
                "const bound = () => 2\n"
                "exports.later = function () { return 3 }\n"
                "function run () { return decl() + bound() }\n"
            ),
            "lib/bindings_b.js": "function other () { return bound() + later() }\n",
            "lib/inside.js": (
                "function helper () { return 1 }\n"
                "const o = {tick: () => helper()}\nmodule.exports = o\n"
            ),
            "lib/recur.js": (
                "const o = {walk: function walk (n) { return walk(n - 1) }}\n"
                "module.exports = o\n"
            ),
            "lib/x.js": (
                "function parse (s) { return s }\n"
                "module.exports = {parse: (s) => parse(s)}\n"
            ),
            "lib/use_x.js": (
                "const { parse } = require('./x')\n"
                "function caller () { return parse('1') }\n"
            ),
        },
    )
    edges = _edges(ing)
    assert f"{proj}.lib.thiscall.delay" in _callees(edges, f"{proj}.lib.thiscall.run")
    for mod in ("lib.cjs_use", "lib.esm_use"):
        assert _callees(edges, f"{proj}.{mod}.caller") == {
            f"{proj}.lib.opts.delay": cs.EdgeResolution.EXACT,
            f"{proj}.lib.opts.wait": cs.EdgeResolution.EXACT,
        }
    ba = f"{proj}.lib.bindings_a"
    assert _callees(edges, f"{ba}.run") == {
        f"{ba}.decl": cs.EdgeResolution.EXACT,
        f"{ba}.bound": cs.EdgeResolution.EXACT,
    }
    # Neither the private arrow nor the CommonJS export is in scope
    # here. The explicitly imported members above are still exact.
    assert not _callees(edges, f"{proj}.lib.bindings_b.other")
    assert _callees(edges, f"{proj}.lib.inside.tick") == {
        f"{proj}.lib.inside.helper": cs.EdgeResolution.EXACT
    }
    walk = f"{proj}.lib.recur.walk"
    assert _callees(edges, walk) == {walk: cs.EdgeResolution.EXACT}
    assert set(_callees(edges, f"{proj}.lib.use_x.caller")) == {
        f"{proj}.lib.x.parse",
        f"{proj}.lib.x.parse@2",
    }
