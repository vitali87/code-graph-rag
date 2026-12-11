# Unparenthesised, parenthesised, named, sequence, branch-valued, and TS-cast
# direct IIFEs must receive CALLS/inbound edges matching their minted nodes
# (issues #994, #1002).
from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "p"


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue]] = []
        self.nodes: list[str] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if qn := properties.get(cs.KEY_QUALIFIED_NAME):
            self.nodes.append(str(qn))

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


def _run(tmp_path: Path, name: str, src: str, filename: str = "a.js") -> _Capture:
    repo = tmp_path / name
    repo.mkdir(parents=True, exist_ok=True)
    (repo / filename).write_text(src)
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


def _assert_called(cap: _Capture, nodes: list[str]) -> None:
    calls = str(cs.RelationshipType.CALLS)
    for node in nodes:
        assert any(rel == calls and str(to) == node for _f, rel, to in cap.rels), node


def test_direct_and_named_iifes_get_call_edges(tmp_path: Path) -> None:
    for case_id, expr in (
        ("direct_fn", "function () { return helper(2) }()"),
        ("direct_gen", "function* () { yield helper(1) }()"),
    ):
        src = f"'use strict'\nfunction helper (x) {{ return x }}\nconst v = {expr}\nmodule.exports = {{ v }}\n"
        cap = _run(tmp_path, case_id, src)
        iife = [n for n in cap.nodes if cs.PREFIX_IIFE_DIRECT in n]
        assert len(iife) == 1, case_id
        _assert_called(cap, iife)

    for case_id, expr, leaf in (
        ("named_direct_gen", "function* gnamed () { yield helper(2) }()", "gnamed"),
        ("named_paren_gen", "(function* pnamed () { yield helper(2) })()", "pnamed"),
        ("named_direct_fn", "function named () { return helper(2) }()", "named"),
        ("named_paren_fn", "(function pnamed () { return helper(2) })()", "pnamed"),
        ("double_paren_gen", "((function* gg () { yield helper(1) }))()", "gg"),
    ):
        src = f"'use strict'\nfunction helper (x) {{ return x }}\nconst b = {expr}\nmodule.exports = {{ b }}\n"
        cap = _run(tmp_path, case_id, src)
        named = [n for n in cap.nodes if n.endswith(f".{leaf}")]
        assert len(named) == 1, case_id
        _assert_called(cap, named)


def test_sequence_double_paren_and_ts_cast_anonymous_iifes_get_call_edges(
    tmp_path: Path,
) -> None:
    for case_id, body, count, filename in (
        (
            "seq_gen",
            "const a = (0, function* () { yield helper(1) })()\nmodule.exports = { a }\n",
            1,
            "a.js",
        ),
        (
            "seq_fn",
            "const b = (0, function () { return helper(2) })()\nmodule.exports = { b }\n",
            1,
            "a.js",
        ),
        (
            "double_paren",
            "const a = ((function* () { yield helper(1) }))()\n"
            "const b = ((function () { return helper(2) }))()\nmodule.exports = { a, b }\n",
            2,
            "a.js",
        ),
        (
            "nested_seq_paren",
            "const a = (0, (function* () { yield helper(1) }))()\n"
            "const b = ((0, function* () { yield helper(2) }))()\nmodule.exports = { a, b }\n",
            2,
            "a.js",
        ),
        (
            "ts_cast",
            "const b = (function* () { yield helper(1) } as any)()\nexport { b }\n",
            1,
            "a.ts",
        ),
    ):
        header = (
            "function helper (x: number) { return x }\n"
            if filename.endswith(".ts")
            else "'use strict'\nfunction helper (x) { return x }\n"
        )
        cap = _run(tmp_path, case_id, header + body, filename=filename)
        anon = [n for n in cap.nodes if cs.PREFIX_ANONYMOUS in n]
        assert len(anon) == count, (case_id, anon)
        _assert_called(cap, anon)


def test_branch_valued_callee_function_operands_are_referenced(tmp_path: Path) -> None:
    def _has_inbound(cap: _Capture, node_qn: str) -> bool:
        return any(
            str(to) == node_qn and rel != str(cs.RelationshipType.DEFINES)
            for _frm, rel, to in cap.rels
        )

    tern_cap = _run(
        tmp_path,
        "ternary",
        "'use strict'\nfunction onlyHere (x) { return x }\nconst k = 1\n"
        "const a = (k ? function* gt () { yield onlyHere(1) } : null)()\nmodule.exports = { a }\n",
    )
    named = [n for n in tern_cap.nodes if n.endswith(".gt")]
    assert len(named) == 1
    assert _has_inbound(tern_cap, named[0])

    log_cap = _run(
        tmp_path,
        "logical",
        "'use strict'\nfunction onlyHere (x) { return x }\n"
        "const b = (null || function () { return onlyHere(2) })()\nmodule.exports = { b }\n",
    )
    anon = [n for n in log_cap.nodes if cs.PREFIX_ANONYMOUS in n]
    assert len(anon) == 1
    assert _has_inbound(log_cap, anon[0])
