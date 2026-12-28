"""Embedded SQL is parsed only at database calls. Computed queries stop at tables."""

from pathlib import Path

import pytest

from codebase_rag.tests.test_database_schema import _build, _db

pytest.importorskip("tree_sitter_sql")

_QUERIES = (
    '"SELECT email FROM users WHERE id = ?"',
    '"INSERT INTO users (id,email) VALUES (?, ?)"',
    '"UPDATE users SET email = ? WHERE id = ?"',
    '"SELECT u.email FROM users u JOIN roles r ON r.user_id = u.id"',
    '"SELECT email FROM users WHERE id = " + x',
    '"SELECT email FROM " + x',
)


@pytest.mark.parametrize(
    ("extension", "grammar", "start", "call", "end"),
    [
        ("py", "python", "def run(cursor,x):", "cursor.execute", ""),
        ("go", "go", "package main\nfunc run(db *sql.DB, x string) {", "db.Query", "}"),
        ("js", "javascript", "function run(pool,x) {", "pool.query", "}"),
        (
            "java",
            "java",
            "class Store { void run(JdbcTemplate jdbcTemplate, String x) {",
            "jdbcTemplate.query",
            "}}",
        ),
        ("cs", "c_sharp", "class Store { void Run(string x) {", "new SqlCommand", "}}"),
    ],
)
def test_sinks(
    tmp_path: Path, extension: str, grammar: str, start: str, call: str, end: str
) -> None:
    pytest.importorskip(f"tree_sitter_{grammar}")
    statements = [f"    {call}({query});" for query in _QUERIES]
    if extension == "py":
        statements.extend(
            [
                '    cursor.execute(f"SELECT {x} FROM users")',
                '    cursor.execute(f"SELECT id FROM {x}")',
            ]
        )
    statements.append('    log("UPDATE users SET email = 1");')
    files = {
        "ddl.sql": "CREATE TABLE users (id INT, email TEXT); CREATE TABLE roles (user_id INT);",
        f"Store.{extension}": "\n".join([start, *statements, end]),
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        first = len(start.splitlines()) + 1
        rows = db.fetch_all(
            "MATCH (f)-[r:READS_COLUMN|WRITES_COLUMN]->(c:Column) "
            "RETURN c.name AS name,r.line AS line,type(r) AS action"
        )
        assert {(r["line"] - first, r["action"], r["name"]) for r in rows} == {
            (0, "READS_COLUMN", "email"),
            (0, "READS_COLUMN", "id"),
            (1, "WRITES_COLUMN", "id"),
            (1, "WRITES_COLUMN", "email"),
            (2, "WRITES_COLUMN", "email"),
            (2, "READS_COLUMN", "id"),
            (3, "READS_COLUMN", "email"),
            (3, "READS_COLUMN", "id"),
            (3, "READS_COLUMN", "user_id"),
        }
        rows = db.fetch_all(
            "MATCH (f)-[r:READS_TABLE]->(t:Table) RETURN t.name AS name,r.line AS line"
        )
        dynamic = {
            (r["line"] - first, r["name"]) for r in rows if r["line"] >= first + 4
        }
        assert dynamic == (
            {(4, "users"), (5, "<dynamic>"), (6, "users"), (7, "<dynamic>")}
            if extension == "py"
            else {(4, "users"), (5, "<dynamic>")}
        )
