from __future__ import annotations

import pytest

from codebase_rag.constants import SupportedLanguage
from codebase_rag.database_schema.facts import DYNAMIC, Op, Site
from codebase_rag.database_schema.sql import SQLReader
from codebase_rag.parser_loader import load_parsers


@pytest.fixture
def sql() -> SQLReader:
    pytest.importorskip("tree_sitter_sql")
    return SQLReader(load_parsers()[0][SupportedLanguage.SQL])


@pytest.mark.parametrize(
    ("path", "opening", "closing"),
    [
        ("schema.postgres.sql", '"', '"'),
        ("schema.mysql.sql", "`", "`"),
        ("schema.mssql.sql", "[", "]"),
        ("schema.sqlite.sql", '"', '"'),
    ],
)
def test_dialect_quoting_keys_and_non_statements(
    sql: SQLReader, path: str, opening: str, closing: str
) -> None:
    statements = f"""
-- CREATE TABLE commented (nope int);
CREATE TABLE sales.{opening}Person{closing} (
  id INTEGER,
  email TEXT NOT NULL,
  org_id INT REFERENCES orgs(id),
  PRIMARY KEY (id)
);
ALTER TABLE sales.{opening}Person{closing} DROP COLUMN org_id;
SELECT 'DROP TABLE sales.Person';
"""
    create, drop = sql.changes(statements, path)
    assert create.table == drop.table == "sales.Person"
    assert [c.name for c in create.columns] == ["id", "email", "org_id"]
    assert create.columns[0].primary
    assert create.columns[1].nullable is False
    assert (drop.op, drop.name) == (Op.DROP_COLUMN, "org_id")


@pytest.mark.parametrize("bind", ["%s", "?", "$1", ":name", "@p", "%(id)s"])
def test_placeholders_and_join_scope(sql: SQLReader, bind: str) -> None:
    source = (
        "SELECT a.name, b.id, ambiguous FROM users a "
        "JOIN sessions b ON b.user_id = a.id WHERE a.email = " + bind
    )
    assert {
        (a.table, a.column)
        for a in sql.accesses(source, Site("pkg/db.go", 10))
        if a.column
    } == {
        ("public.users", "name"),
        ("public.users", "id"),
        ("public.users", "email"),
        ("public.sessions", "id"),
        ("public.sessions", "user_id"),
    }


def test_select_insert_update_delete_and_dynamic_queries(sql: SQLReader) -> None:
    def access(source: str) -> set[tuple[str, str, bool]]:
        return {
            (a.table, a.column, a.write)
            for a in sql.accesses(source, Site("pkg/db.go", 1))
        }

    assert access("INSERT INTO users(id,email) VALUES(?,?)") == {
        ("public.users", "", True),
        ("public.users", "id", True),
        ("public.users", "email", True),
    }
    assert access("UPDATE users SET email=? WHERE id = $1") == {
        ("public.users", "", True),
        ("public.users", "email", True),
        ("public.users", "id", False),
    }
    assert access("DELETE FROM users WHERE id = :id") == {
        ("public.users", "", True),
        ("public.users", "id", False),
    }
    assert access("SELECT count(*) FROM users") == {("public.users", "", False)}
    assert access(f"SELECT {DYNAMIC} FROM users WHERE id = 1") == {
        ("public.users", "", False)
    }
    assert access(f"SELECT secret FROM users_{DYNAMIC}") == {(DYNAMIC, "", False)}
