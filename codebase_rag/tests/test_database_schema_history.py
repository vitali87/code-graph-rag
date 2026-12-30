"""What code still says about tables and columns that migrations changed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codebase_rag.constants import SupportedLanguage
from codebase_rag.database_schema.facts import Op, Site
from codebase_rag.database_schema.queries import Schema, SchemaError
from codebase_rag.database_schema.sql import SQLReader
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_database_schema_reports import _run
from codebase_rag.tests.time_bounds import cpu_time

pytest.importorskip("tree_sitter_sql")

_COLUMNS = (
    "MATCH (t:Table)-[:HAS_COLUMN]->(c:Column) "
    "RETURN t.name AS tbl, c.name AS col ORDER BY tbl, col"
)


def _columns(db: MemgraphIngestor) -> list[tuple[object, object]]:
    return [(row["tbl"], row["col"]) for row in db.fetch_all(_COLUMNS)]


def _callers(db: MemgraphIngestor, migration: str) -> list[tuple[str, list[str]]]:
    return [
        (change["column"], [use["caller"] for use in change["uses"]])
        for change in Schema(db.fetch_all, "api").migration(migration)
    ]


_DJANGO = {
    "shop/migrations/0001_first.py": """class Migration(migrations.Migration):
    operations = [
        migrations.CreateModel(name='Order', fields=[
            ('id', models.AutoField(primary_key=True)),
            ('owner', models.ForeignKey('auth.User', models.CASCADE)),
            ('buyer', models.ForeignKey('auth.User', models.CASCADE)),
            ('note', models.CharField(db_column='remark')),
            ('state', models.CharField(db_column='state')),
        ]),
    ]
""",
    "shop/migrations/0002_change.py": """class Migration(migrations.Migration):
    dependencies = [('shop', '0001_first')]
    operations = [
        migrations.RenameField(model_name='order', old_name='buyer', new_name='client'),
        migrations.RenameField(model_name='order', old_name='state', new_name='status'),
        migrations.AddField(
            model_name='order', name='label', field=models.CharField()),
        migrations.AlterField(
            model_name='order', name='label', field=models.CharField(db_column='tag')),
    ]
""",
    "shop/migrations/0003_drop.py": """class Migration(migrations.Migration):
    dependencies = [('shop', '0002_change')]
    operations = [
        migrations.RemoveField(model_name='order', name='owner'),
        migrations.RemoveField(model_name='order', name='note'),
    ]
""",
    "jobs.py": """def report(cursor):
    cursor.execute("SELECT owner_id, remark FROM shop_order")
""",
}


def test_django_operations_change_the_columns_of_their_fields(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=_DJANGO)
        assert _columns(db) == [
            ("shop_order", "client_id"),
            ("shop_order", "id"),
            ("shop_order", "state"),
            ("shop_order", "tag"),
        ]
        assert _callers(db, "0003_drop.py") == [
            ("owner_id", ["api.jobs.report"]),
            ("remark", ["api.jobs.report"]),
        ]


_RENAMED = {
    "V1__create.sql": "CREATE TABLE users (id INT, email TEXT, nickname TEXT);",
    "V2__drop.sql": "ALTER TABLE users DROP COLUMN nickname;",
    "V3__rename.sql": "ALTER TABLE users RENAME TO customers;",
    "V4__rename.sql": "ALTER TABLE customers RENAME TO clients;",
    "jobs.py": """def stale(cursor):
    cursor.execute("SELECT nickname, email FROM users")

def everything(cursor):
    cursor.execute("SELECT * FROM clients")
""",
}


def test_code_that_says_a_tables_old_name_still_reads_it(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=_RENAMED)
        assert _columns(db) == [("clients", "email"), ("clients", "id")]
        assert _callers(db, "V2__drop.sql") == [
            ("nickname", ["api.jobs.everything", "api.jobs.stale"])
        ]


def test_a_table_created_under_the_old_name_is_another(tmp_path: Path) -> None:
    files = {
        "V1__create.sql": "CREATE TABLE users (id INT);",
        "V2__rename.sql": "ALTER TABLE users RENAME TO customers;",
        "V3__create.sql": "CREATE TABLE users (login TEXT);",
        "V4__drop.sql": "DROP TABLE customers;",
        "jobs.py": """def read(cursor):
    cursor.execute("SELECT login FROM users")

def gone(cursor):
    cursor.execute("SELECT id FROM customers")
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert _columns(db) == [("users", "login")]
        assert [
            use["caller"] for use in Schema(db.fetch_all, "api").impact("users.login")
        ] == ["api.jobs.read"]


def test_a_wildcard_reader_is_checked_against_dropped_columns(tmp_path: Path) -> None:
    files = {
        "V1__create.sql": "CREATE TABLE users (id INT, nickname TEXT);",
        "V2__drop.sql": "ALTER TABLE users DROP COLUMN nickname;",
        "jobs.py": """def unpack(cursor):
    cursor.execute("SELECT * FROM users")

def count(cursor):
    cursor.execute("SELECT count(*) FROM users")
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert _callers(db, "V2__drop.sql") == [("nickname", ["api.jobs.unpack"])]
        schema = Schema(db.fetch_all, "api")
        for column in ("id", "nickname"):
            uses = schema.impact(f"users.{column}")
            assert [use["caller"] for use in uses] == ["api.jobs.unpack"]
        with pytest.raises(SchemaError, match="Unknown column"):
            schema.impact("users.missing")


@pytest.fixture
def sql() -> SQLReader:
    return SQLReader(load_parsers()[0][SupportedLanguage.SQL])


def test_a_renamed_table_stays_in_its_schema(sql: SQLReader) -> None:
    rename = "ALTER TABLE sales.users RENAME TO {};"
    for new, expected in (("customers", "sales.customers"), ("ops.staff", "ops.staff")):
        (change,) = sql.changes(rename.format(new), "V2__rename.sql")
        assert change.op == Op.RENAME
        assert (change.table, change.new_name) == ("sales.users", expected)


def test_a_knex_rename_stays_in_its_schema(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_javascript")
    files = {
        "migrations/1_add.js": """exports.up = async knex => {
  await knex.schema.createTable("sales.users", t => { t.integer("id"); });
  await knex.schema.renameTable("sales.users", "customers");
};
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        rows = db.fetch_all("MATCH (t:Table) RETURN t.qualified_name AS qn")
        assert rows == [{"qn": "table::api::sales.customers"}]


@pytest.mark.parametrize(
    "opening", ["/*a", "[", "'\\'", '"a', "`a", "'\\", "%(a", "--"]
)
def test_text_that_never_closes_is_read_in_linear_time(
    sql: SQLReader, opening: str
) -> None:
    text = opening * 60_000
    from codebase_rag.database_schema import sql as module

    with cpu_time() as spent:
        module._lexeme(text).sub(lambda match: match[0], text)
        # Quadratic scans of these texts took from ten seconds to minutes.
        assert spent() < 2


def test_a_backslash_ends_a_standard_string(sql: SQLReader) -> None:
    def columns(source: str) -> set[str]:
        return {use.column for use in sql.accesses(source, Site("db.go", 1))}

    assert columns(r"SELECT id FROM files WHERE root = 'C:\' AND name = %s") == {
        "",
        "id",
        "name",
        "root",
    }
    assert columns(r"SELECT id FROM files WHERE root = 'it\'s %s' AND name = ?") == {
        "",
        "id",
        "name",
        "root",
    }


def test_models_are_shared_by_ts_and_tsx_files(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_typescript")
    entity = """@Entity("users")
export class User {
  @PrimaryColumn() id: number;
  @Column({ name: "mail" }) email: string;
}
"""
    files = {
        "user.ts": entity,
        "view.tsx": "export function show(user: User) { return user.email; }\n",
    }
    query = "MATCH (f)-[:READS_COLUMN]->(c:Column) RETURN f.name AS f, c.name AS col"
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert db.fetch_all(query) == [{"f": "show", "col": "mail"}]
        # Two models of one name leave the reader's unresolved.
        _build(tmp_path / "api", db, files={**files, "other.tsx": entity})
        assert db.fetch_all(query) == []


def test_a_prisma_find_without_arguments_reads_every_column(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_typescript")
    files = {
        "schema.prisma": """model User {
  id Int @id
  email String @map("mail")
}
""",
        "all.ts": """export async function all() { return prisma.user.findMany(); }
export async function total() { return prisma.user.count(); }
export async function one() { return prisma.user.findFirstOrThrow(); }
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        rows = db.fetch_all(
            "MATCH (f)-[:READS_COLUMN]->(c:Column) "
            "RETURN f.name AS f, c.name AS col ORDER BY f, col"
        )
        assert [(row["f"], row["col"]) for row in rows] == [
            ("all", "id"),
            ("all", "mail"),
            ("one", "id"),
            ("one", "mail"),
        ]


def test_a_declared_peer_must_have_its_schema_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.config import settings
    from codebase_rag.workspaces.models import (
        SharedDatabase,
        WorkspaceConfig,
        WorkspaceRepo,
    )
    from codebase_rag.workspaces.storage import save_workspace

    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    api = {
        "V1__create.sql": "CREATE TABLE users (id INT, nickname TEXT);",
        "V2__drop.sql": "ALTER TABLE users DROP COLUMN nickname;",
    }
    jobs = {
        "work.py": """def work(cursor):
    cursor.execute("SELECT nickname FROM users")

def unpack(cursor):
    cursor.execute("SELECT * FROM users")
"""
    }
    save_workspace(
        WorkspaceConfig(
            name="shop",
            repos=[
                WorkspaceRepo(path=str(tmp_path / name), project_name=name)
                for name in ("api", "jobs")
            ],
            shared_databases=[SharedDatabase(name="main", projects=["api", "jobs"])],
        )
    )
    check = ("migration-check", "V2__drop.sql", "--strict")
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=api)
    assert "'jobs'" in _run(tmp_path, *check, code=2)
    with _db(tmp_path) as db:
        _build(tmp_path / "jobs", db, "jobs", "", jobs)
    assert "'jobs' has no schema capture" in _run(tmp_path, *check, code=2)
    with _db(tmp_path) as db:
        _build(tmp_path / "jobs", db, "jobs", "+schema", jobs)
    (change,) = json.loads(_run(tmp_path, *check, code=1))
    assert [use["caller"] for use in change["uses"]] == [
        "jobs.work.unpack",
        "jobs.work.work",
    ]
