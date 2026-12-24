"""`tests_reaching` reads what reaches the symbol, not the whole project.

Every call fetched all definitions and all edges of the project to walk the
callers of one symbol, so on a graph of 85,000 nodes each lookup took five to
eight seconds whatever it returned. The walk now reads one hop at a time. The
queries run on the embedded engine here, the default backend.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from codebase_rag import graph_query
from codebase_rag.embedded_graph.connection import EmbeddedConnection
from codebase_rag.structural_delta import _tests_reaching as delta_tests_reaching
from codebase_rag.types_defs import PropertyParams, ResultRow

P = "shop"
CORE = f"{P}.app.core"

_GRAPH = """
CREATE (:Project {name: 'shop'}), (:Project {name: 'shop.extra'}),
       (core:Function {qualified_name: 'shop.app.core', name: 'core', path: 'app.py',
                       start_line: 1, end_line: 2}),
       (run:Function {qualified_name: 'shop.app.run', name: 'run', path: 'app.py',
                      start_line: 4, end_line: 5}),
       (main:Function {qualified_name: 'shop.app.main', name: 'main', path: 'app.py',
                       start_line: 7, end_line: 8}),
       (near:Function {qualified_name: 'shop.tests.test_app.test_near',
                       name: 'test_near', path: 'tests/test_app.py',
                       start_line: 1, end_line: 2}),
       (far:Function {qualified_name: 'shop.tests.test_app.test_far',
                      name: 'test_far', path: 'tests/test_app.py',
                      start_line: 4, end_line: 5}),
       (foreign:Function {qualified_name: 'shop.extra.app.run', name: 'run',
                          path: 'app.py', start_line: 1, end_line: 2}),
       (foreign_test:Function {qualified_name: 'shop.extra.tests.test_x.test_x',
                               name: 'test_x', path: 'tests/test_x.py',
                               start_line: 1, end_line: 2}),
       (via:Function {qualified_name: 'shop.tests.test_app.test_via_foreign',
                      name: 'test_via_foreign', path: 'tests/test_app.py',
                      start_line: 7, end_line: 8}),
       (run)-[:CALLS]->(core), (main)-[:REFERENCES]->(run),
       (near)-[:CALLS]->(core), (far)-[:CALLS]->(main),
       (core)-[:CALLS]->(run),
       (foreign)-[:CALLS]->(core), (foreign_test)-[:CALLS]->(core),
       (via)-[:CALLS]->(foreign)
"""

# `checks` is a test module by its `#[cfg(test)]` alone: neither its name nor
# its helper says so. An inline module has no file, so its path is synthesised.
_RUST = """
CREATE (:Project {name: 'shop'}),
       (:Module {qualified_name: 'shop.src.lib', name: 'lib', path: 'src/lib.rs'}),
       (:Module {qualified_name: 'shop.src.lib.checks', name: 'checks',
                 path: 'inline_module_checks', decorators: ['#[cfg(test)]']}),
       (:Module {qualified_name: 'shop.src.lib.inner', name: 'inner',
                 path: 'inline_module_inner', decorators: []}),
       (core:Function {qualified_name: 'shop.app.core', name: 'core',
                       path: 'src/lib.rs', start_line: 1, end_line: 2}),
       (helper:Function {qualified_name: 'shop.src.lib.checks.helper',
                         name: 'helper', path: 'src/lib.rs',
                         start_line: 5, end_line: 6}),
       (prod:Function {qualified_name: 'shop.src.lib.inner.prod', name: 'prod',
                       path: 'src/lib.rs', start_line: 9, end_line: 10}),
       (outer:Function {qualified_name: 'shop.src.lib.outer', name: 'outer',
                        path: 'src/lib.rs', start_line: 12, end_line: 20,
                        decorators: ['#[test]']}),
       (nested:Function {qualified_name: 'shop.src.lib.nested', name: 'nested',
                         path: 'src/lib.rs', start_line: 14, end_line: 16}),
       (helper)-[:CALLS]->(core), (prod)-[:CALLS]->(core),
       (nested)-[:CALLS]->(core)
"""


class _Reader:
    """`fetch_all` over an embedded graph, counting the rows it hands back."""

    def __init__(self, conn: EmbeddedConnection) -> None:
        self._conn = conn
        self.rows = 0

    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        result = self._conn.run(query, dict(params) if params else {})
        self.rows += len(result.rows)
        return [dict(zip(result.columns, row, strict=True)) for row in result.rows]


@pytest.fixture
def conn() -> Iterator[EmbeddedConnection]:
    with EmbeddedConnection(":memory:") as c:
        yield c


def _unrelated(conn: EmbeddedConnection, count: int) -> None:
    # Definitions and calls of the same project that never lead to `core`.
    conn.run(
        "UNWIND range(1, $count) AS i "
        "CREATE (:Function {qualified_name: 'shop.other.a' + toString(i), "
        "path: 'other.py'})-[:CALLS]->"
        "(:Function {qualified_name: 'shop.other.b' + toString(i), path: 'other.py'})",
        {"count": count},
    )


def _reaching(
    reader: _Reader, target: str = CORE, max_depth: int | None = None
) -> list[tuple[int, str, str]]:
    return [
        (r["depth"], r["qualified_name"], r["through"])
        for r in graph_query.tests_reaching(reader.fetch_all, P, target, max_depth)
    ]


def test_the_rows_read_do_not_grow_with_the_project(conn: EmbeddedConnection) -> None:
    conn.run(_GRAPH)
    small = _Reader(conn)
    expected = _reaching(small)

    _unrelated(conn, 300)
    large = _Reader(conn)

    assert _reaching(large) == expected
    assert large.rows == small.rows


def test_max_depth_stops_reading_as_well_as_reporting(
    conn: EmbeddedConnection,
) -> None:
    conn.run(_GRAPH)
    whole, one_hop = _Reader(conn), _Reader(conn)
    _reaching(whole)

    assert _reaching(one_hop, max_depth=1) == [
        (1, f"{P}.tests.test_app.test_near", CORE)
    ]
    assert one_hop.rows < whole.rows


def test_every_test_is_listed_at_its_distance_and_a_cycle_ends(
    conn: EmbeddedConnection,
) -> None:
    conn.run(_GRAPH)
    assert _reaching(_Reader(conn)) == [
        (1, f"{P}.tests.test_app.test_near", CORE),
        (3, f"{P}.tests.test_app.test_far", f"{P}.app.main"),
    ]


def test_another_projects_symbols_are_neither_reported_nor_walked_through(
    conn: EmbeddedConnection,
) -> None:
    # `shop.extra` is a project of its own that `shop.` prefixes.
    conn.run(_GRAPH)
    names = {qn for _, qn, _ in _reaching(_Reader(conn))}
    assert f"{P}.extra.tests.test_x.test_x" not in names
    assert f"{P}.tests.test_app.test_via_foreign" not in names
    # Its symbols are no target of `shop` either.
    assert _reaching(_Reader(conn), f"{P}.extra.app.run") == []


def test_an_unknown_symbol_has_no_tests(conn: EmbeddedConnection) -> None:
    conn.run(_GRAPH)
    assert _reaching(_Reader(conn), f"{P}.app.absent") == []


def test_rust_test_code_is_recognised_from_the_modules_around_it(
    conn: EmbeddedConnection,
) -> None:
    conn.run(_RUST)
    # `prod` sits in an ordinary inline module and is not a test.
    assert _reaching(_Reader(conn)) == [
        (1, f"{P}.src.lib.checks.helper", CORE),
        (1, f"{P}.src.lib.nested", CORE),
    ]


def test_the_structural_delta_recognises_inline_rust_test_modules(
    conn: EmbeddedConnection,
) -> None:
    conn.run(_RUST)
    found = delta_tests_reaching(_Reader(conn).fetch_all, P, [CORE])
    assert [r["qualified_name"] for r in found] == [
        f"{P}.src.lib.checks.helper",
        f"{P}.src.lib.nested",
    ]
