---
description: "Trace database columns to SQL, ORM models and HTTP handlers, and check migrations against indexed services."
---

# Database schema

To check whether a column can be dropped, start with its readers and writers.
Code-Graph-RAG reads the checked-out source. It never runs a migration,
imports a model or opens the application's database.

## Find who writes a column

Index each service into the same graph. Give each a distinct project name.
The `schema` group records tables and column uses. Add `io` to find exposed
handlers above those uses and to trace supported value flows. Install the
`treesitter-full` extra for the SQL grammar and the languages in this example.

```bash
cgr start --repo-path ./api --project-name api --update-graph --capture +schema,+io
cgr start --repo-path ./jobs --project-name jobs --update-graph --capture +schema,+io
cgr schema impact users.email --project api
```

With a Python API and a Go worker [sharing a database](#sharing-a-database),
the output can look like this.

```text
api (python)
  write api.users.save  users.py:12  orm ← api.server.create (POST /users)
jobs (go)
  read  jobs.main.names  main.go:5  sql
```

The line number points to the access in the application. The caller on
the right exposes the route. An empty handler list means no route was found
through the indexed call graph. Use `--json` for structured reader and writer
lists, including the one-based line and zero-based UTF-8 byte column.
Use `public.users.email` to disambiguate tables in different SQL schemas.

## Review a migration

Index the proposed migration alongside the application code, then run the
check from CI or a working copy.

```bash
cgr schema migration-check V4__drop.sql -p api --strict
cgr schema migration-check V3__rename.sql..V10__type.sql -p api --strict --json
```

Use a repository-relative path or an unambiguous filename. Ranges are inclusive
and follow migration replay order. Revisions follow their parents and
`V10` follows `V4`. The report lists column drops,
renames and type changes. A dropped column disappears from the current
schema. Its old name remains on the migration and on table accesses that
still mention it, so a stale `SELECT nickname FROM users` is still reported.

With `--strict` a known use of an affected column gives status 1. A completed
check with no known uses returns 0. A missing project, unknown migration,
interrupted sync or missing schema capture is an error. Treat failures as
errors in CI even if there is no JSON on stdout.

**Coverage matters.** The check can only see indexed services and recognized
statements. A computed statement may identify just the table. Missing
grammars, dynamic queries, unsupported SQL and unknown receiver types can
hide additional uses. Review that code before removing data.

## Compare the current schema and models

```bash
cgr schema columns -p api --unused
cgr schema columns -p api --written-only --json
cgr schema drift -p api --json
cgr dead-code -p api --classes --no-public-roots
```

- `columns` counts access sites. `--unused` includes every column without a
  recorded read. `--written-only` narrows that list to columns with writes.
- `drift` compares each mapped model with DDL and migrations. It reports a
  missing field, a missing column or a type mismatch when both types are
  known. A partial model may omit fields intentionally.
- `dead-code --classes` keeps a model live if any indexed service uses the
  mapped table. Ordinary entry points, references and public API rules still
  apply. See [dead code detection](dead-code.md).

## Sharing a database

Two projects can refer to the same table when each declares one identical
static connection string. The schema pass stores a digest of that string.
Relative SQLite filenames, in-memory databases and projects with multiple
distinct connection strings do not establish an automatic link. The
separate `io` group can record literal resource names. Keep credentials out
of source code and exported graphs.

When connection details are supplied at runtime, add this group to the
existing [workspace file](multi-project.md) under `~/.cgr/workspaces/` and
sync the projects again. The names must match workspace repositories.

```toml
[[workspace.shared_databases]]
name = "main"
projects = ["api", "jobs"]
```

The graph links matching schema and table names with `SAME_TABLE`. Each
project retains its own table, columns and history. CLI reports follow
these links. Matching table names alone are insufficient.

## What the index recognizes

- SQL `CREATE TABLE`, `ALTER TABLE` and `DROP TABLE`, including common quoted
  PostgreSQL, MySQL, SQLite and SQL Server identifiers. Unqualified names
  use `public`. Forward Alembic and Django operations follow their revision
  dependencies. Flyway files use numeric order.
- SQLAlchemy declarative and `Table` definitions, Django models and
  unambiguous query sets, JPA, GORM, EF Core and TypeORM. Other sources
  include Prisma models and selected client operations, Drizzle table
  declarations, Knex migrations and Rails `schema.rb`. A model supplies
  columns when no migration or DDL declares the table.
- Literal queries in Python, Go, Java, JavaScript, TypeScript and C#.
  The parser treats placeholders as values. Concatenated or interpolated
  SQL produces table-level evidence when possible, with `<dynamic>` for an
  unknown table. Unqualified fields in ambiguous joins are left unresolved.

The [support matrix](../architecture/language-support.md#database-columns)
gives measured recall and limitations. The [graph schema](../architecture/graph-schema.md#tables-and-columns)
lists stable identifiers and relationships.

## Agent tools

The read-only [MCP tools](mcp-server.md) accept a `project`. Use `tables`,
`columns(table)`, `table_for_model(qualified_name)`, `column_readers(column)`,
`column_writers(column)` and `migration_impact(path)`. Each reads only the
selected project, including when another project shares the database.

Use a column's full qualified name as the sink for `flow_verdict`. A direct
writer reaches the column. With `io` and `schema` enabled, a resource's value
can reach a column through a matching single-parameter write. The call site
must match and the SQL must bind that value to exactly one column. A found
path includes `terminating_column`. A flow to a column that cannot be proven
remains `UNKNOWN`.
