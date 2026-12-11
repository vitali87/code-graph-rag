"""Calls between SQL routines become CALLS edges (issue #2449).

tree-sitter-sql names an `invocation`'s callee through an unnamed
`object_reference` child, and names a `create_function`'s body through an
unnamed `function_body` child. The call pass looked for `function`/`name`/
`body` fields only, so every SQL call site was dropped and no routine ever
called another, although the language matrix advertises "invocations between
routines".
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from tree_sitter import Language, Node, Parser

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.tests.test_incremental_added_dependents import _add_after_cache
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _index as _index_into,
)
from codebase_rag.tests.test_incremental_deleted_dependents import _materialise
from evals.cgr_graph import _StatefulIngestor

tree_sitter_sql = pytest.importorskip("tree_sitter_sql")


_PROJECT = "sqlcalls"


_ISSUE_FNS = """\
CREATE FUNCTION tax(amount NUMERIC) RETURNS NUMERIC AS $$
  SELECT amount * 0.2;
$$ LANGUAGE sql;

CREATE FUNCTION gross(amount NUMERIC) RETURNS NUMERIC AS $$
  SELECT amount + tax(amount);
$$ LANGUAGE sql;

CREATE FUNCTION billing.net(amount NUMERIC) RETURNS NUMERIC AS $$
  SELECT gross(amount) - billing.fee(amount);
$$ LANGUAGE sql;

CREATE FUNCTION billing.fee(amount NUMERIC) RETURNS NUMERIC AS $$
  SELECT 1;
$$ LANGUAGE sql;

CREATE FUNCTION in_where() RETURNS SETOF int AS $$
  SELECT id FROM t WHERE tax(id) > 1;
$$ LANGUAGE sql;
"""


def _qn(rest: str) -> str:
    return f"{_PROJECT}.{rest}"


def _index(tmp_path: Path, mock_ingestor: MagicMock, files: dict[str, str]) -> None:
    project = tmp_path / _PROJECT
    for rel_path, source in files.items():
        target = project / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    create_and_run_updater(project, mock_ingestor, skip_if_missing="sql")


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (str(c.args[0][2]), str(c.args[2][2]))
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.CALLS
    }


def _resolutions(mock_ingestor: MagicMock) -> dict[tuple[str, str], str]:
    return {
        (str(c.args[0][2]), str(c.args[2][2])): str(
            c.kwargs.get("properties", {}).get(cs.KEY_RESOLUTION)
        )
        for c in mock_ingestor.ensure_relationship_batch.call_args_list
        if c.args[1] == cs.RelationshipType.CALLS
    }


def _callees_of(mock_ingestor: MagicMock, caller: str) -> set[str]:
    return {callee for src, callee in _calls(mock_ingestor) if src == caller}


def _invocation_nodes(source: str) -> list[Node]:
    tree = Parser(Language(tree_sitter_sql.language())).parse(source.encode())
    found: list[Node] = []

    def walk(node: Node) -> None:
        if node.type == cs.TS_SQL_INVOCATION:
            found.append(node)
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return found


class TestInvocationName:
    def test_names_the_callee_with_its_schema(self) -> None:
        from codebase_rag.language_spec import sql_object_reference_name

        names = [
            sql_object_reference_name(node)
            for node in _invocation_nodes(
                'SELECT tax(1), billing.fee(2), "App"."F"(3);'
            )
        ]
        assert names == ["tax", "billing.fee", "App.F"]


class TestIssueReproduction:
    def test_bare_call_links_the_routines(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(tmp_path, mock_ingestor, {"db/fns.sql": _ISSUE_FNS})
        assert (_qn("db.fns.gross"), _qn("db.fns.tax")) in _calls(mock_ingestor)

    def test_schema_qualified_call_links_the_schema_routine(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(tmp_path, mock_ingestor, {"db/fns.sql": _ISSUE_FNS})
        assert _callees_of(mock_ingestor, _qn("db.fns.billing.net")) == {
            _qn("db.fns.gross"),
            _qn("db.fns.billing.fee"),
        }

    def test_all_expected_edges_and_nothing_else(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        # The body's calls belong to the routine: the module running the
        # CREATE statements calls nothing, and a module-attributed copy of
        # each edge would make every routine look called at load time.
        _index(tmp_path, mock_ingestor, {"db/fns.sql": _ISSUE_FNS})
        assert _calls(mock_ingestor) == {
            (_qn("db.fns.gross"), _qn("db.fns.tax")),
            (_qn("db.fns.billing.net"), _qn("db.fns.gross")),
            (_qn("db.fns.billing.net"), _qn("db.fns.billing.fee")),
            (_qn("db.fns.in_where"), _qn("db.fns.tax")),
        }


class TestRoutineResolution:
    def test_call_reaches_a_routine_in_another_file(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        # SQL has no imports: every routine of the database is in scope.
        _index(
            tmp_path,
            mock_ingestor,
            {
                "db/a.sql": "CREATE FUNCTION tax(x INT) RETURNS INT "
                "AS $$ SELECT x; $$ LANGUAGE sql;\n",
                "db/b.sql": "CREATE FUNCTION gross(x INT) RETURNS INT "
                "AS $$ SELECT tax(x); $$ LANGUAGE sql;\n",
            },
        )
        assert _calls(mock_ingestor) == {(_qn("db.b.gross"), _qn("db.a.tax"))}

    def test_quoted_callee_matches_a_quoted_definition(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            tmp_path,
            mock_ingestor,
            {
                "db/fns.sql": 'CREATE FUNCTION "App"."MyFn"(x INT) RETURNS INT '
                "AS $$ SELECT x; $$ LANGUAGE sql;\n"
                "CREATE FUNCTION caller() RETURNS INT "
                'AS $$ SELECT "App"."MyFn"(1); $$ LANGUAGE sql;\n',
            },
        )
        assert _calls(mock_ingestor) == {(_qn("db.fns.caller"), _qn("db.fns.App.MyFn"))}

    def test_call_reaches_every_overload(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        # Overloads differ by argument types the call site does not spell,
        # so each one stays reachable.
        _index(
            tmp_path,
            mock_ingestor,
            {
                "db/fns.sql": "CREATE FUNCTION tax(x NUMERIC) RETURNS NUMERIC "
                "AS $$ SELECT x; $$ LANGUAGE sql;\n"
                "CREATE FUNCTION tax(x INT) RETURNS INT "
                "AS $$ SELECT x; $$ LANGUAGE sql;\n"
                "CREATE FUNCTION gross(x INT) RETURNS INT "
                "AS $$ SELECT tax(x); $$ LANGUAGE sql;\n",
            },
        )
        callees = _callees_of(mock_ingestor, _qn("db.fns.gross"))
        assert len(callees) == 2
        assert _qn("db.fns.tax") in callees
        assert {
            _resolutions(mock_ingestor)[(_qn("db.fns.gross"), callee)]
            for callee in callees
        } == {cs.EdgeResolution.OVERLOAD}


class TestNoFalseEdges:
    def test_qualified_call_does_not_cross_schemas(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        # billing.fee names one routine; audit.fee merely shares its name.
        _index(
            tmp_path,
            mock_ingestor,
            {
                "db/fns.sql": "CREATE FUNCTION billing.fee(x INT) RETURNS INT "
                "AS $$ SELECT 1; $$ LANGUAGE sql;\n"
                "CREATE FUNCTION audit.fee(x INT) RETURNS INT "
                "AS $$ SELECT 2; $$ LANGUAGE sql;\n"
                "CREATE FUNCTION caller() RETURNS INT "
                "AS $$ SELECT billing.fee(1); $$ LANGUAGE sql;\n",
            },
        )
        assert _calls(mock_ingestor) == {
            (_qn("db.fns.caller"), _qn("db.fns.billing.fee"))
        }

    def test_builtin_calls_link_nothing(
        self, tmp_path: Path, mock_ingestor: MagicMock
    ) -> None:
        _index(
            tmp_path,
            mock_ingestor,
            {
                "db/fns.sql": "CREATE FUNCTION caller() RETURNS INT AS $$ "
                "SELECT count(*) + coalesce(1, 2) + extract(day FROM now())::int "
                "FROM t; $$ LANGUAGE sql;\n",
            },
        )
        assert _calls(mock_ingestor) == set()


_CALLER_QN = "proj.db.caller.caller"


def _routine(name: str) -> str:
    return (
        f"CREATE FUNCTION {name}(x INT) RETURNS INT AS $$ SELECT x; $$ LANGUAGE sql;\n"
    )


def _caller(call: str) -> str:
    return (
        f"CREATE FUNCTION caller() RETURNS INT AS $$ SELECT {call}(1); "
        "$$ LANGUAGE sql;\n"
    )


def _caller_edges(store: _StatefulIngestor) -> dict[str, str]:
    # callee qn -> resolution label of the caller's CALLS edges
    return {
        str(edge[4]): str(store.props_for(edge).get(cs.KEY_RESOLUTION))
        for edge in store.edges
        if edge[1] == _CALLER_QN and edge[2] == cs.RelationshipType.CALLS
    }


def _clean_edges(tmp_path: Path, files: dict[str, str]) -> dict[str, str]:
    root = tmp_path / "clean" / "proj"
    root.parent.mkdir()
    _materialise(root, files)
    store = _StatefulIngestor()
    _index_into(store, root, cs.SupportedLanguage.SQL, force=True)
    return _caller_edges(store)


class TestIncrementalMatchesCleanIndex:
    """An unchanged caller has no edge into a file that ADDS a routine it can
    reach, so only the waiter list (issue #1568) can send it back for a
    re-parse; the incremental graph must equal a clean index of the tree."""

    def _sync(
        self,
        tmp_path: Path,
        before: dict[str, str],
        changes: dict[str, str | None],
    ) -> tuple[dict[str, str], dict[str, str]]:
        root = tmp_path / "proj"
        _materialise(root, before)
        store = _StatefulIngestor()
        _index_into(store, root, cs.SupportedLanguage.SQL, force=True)
        for rel, text in changes.items():
            if text is None:
                (root / rel).unlink()
            else:
                _add_after_cache(root, rel, text)
        _index_into(store, root, cs.SupportedLanguage.SQL, force=False)
        after = {
            rel: text for rel, text in {**before, **changes}.items() if text is not None
        }
        return _caller_edges(store), _clean_edges(tmp_path, after)

    def test_added_schema_routine_fans_out_an_unqualified_call(
        self, tmp_path: Path
    ) -> None:
        incremental, clean = self._sync(
            tmp_path,
            {"db/b.sql": _routine("billing.fee"), "db/caller.sql": _caller("fee")},
            {"db/a.sql": _routine("audit.fee")},
        )
        assert clean == {
            "proj.db.b.billing.fee": cs.EdgeResolution.HEURISTIC,
            "proj.db.a.audit.fee": cs.EdgeResolution.HEURISTIC,
        }
        assert incremental == clean

    def test_removed_schema_routine_returns_to_one_exact_edge(
        self, tmp_path: Path
    ) -> None:
        # The caller HAS an edge into the deleted file, so the inbound-edge
        # dependents re-parse it.
        incremental, clean = self._sync(
            tmp_path,
            {
                "db/a.sql": _routine("audit.fee"),
                "db/b.sql": _routine("billing.fee"),
                "db/caller.sql": _caller("fee"),
            },
            {"db/a.sql": None},
        )
        assert clean == {"proj.db.b.billing.fee": cs.EdgeResolution.EXACT}
        assert incremental == clean
