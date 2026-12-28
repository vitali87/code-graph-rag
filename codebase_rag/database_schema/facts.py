"""Source facts are independent of graph IDs and never contain a connection string."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath
from typing import NamedTuple

from ..constants import TABLE_QN_PREFIX
from ..sql_names import normalize_sql_reference

PUBLIC = "public"
DYNAMIC = "<dynamic>"
WILDCARD = "*"


class SourceKind(StrEnum):
    DDL = "ddl"
    MIGRATION = "migration"
    ORM = "orm"
    INFERRED = "inferred"


class Op(StrEnum):
    CREATE = "create_table"
    DROP = "drop_table"
    RENAME = "rename_table"
    ADD_COLUMN = "add_column"
    DROP_COLUMN = "drop_column"
    RENAME_COLUMN = "rename_column"
    ALTER_TYPE = "alter_type"


class Via(StrEnum):
    ORM = "orm"
    SQL = "sql"


class Site(NamedTuple):
    path: str
    line: int
    col: int = 0


class Column(NamedTuple):
    name: str
    site: Site
    data_type: str = ""
    nullable: bool | None = None
    primary: bool | None = None


class FieldColumn(NamedTuple):
    """A Django field and its column. `fixed` if the field declares the
    column's name (`db_column`), so that a rename of the field leaves it."""

    field: str
    column: str
    fixed: bool = False

    def renamed(self, field: str) -> FieldColumn:
        if self.fixed:
            return self._replace(field=field)
        suffix = self.column.removeprefix(self.field)
        return FieldColumn(field, field + suffix)


class Change(NamedTuple):
    table: str
    op: Op
    site: Site
    columns: tuple[Column, ...] = ()
    name: str = ""
    new_name: str = ""
    end_line: int = 0
    kind: SourceKind = SourceKind.MIGRATION
    step: int = 0
    # What a Django migration names: the fields it declares, or the one it
    # removes or renames. The replay knows which columns those are.
    fields: tuple[FieldColumn, ...] = ()
    field: str = ""


class Attribute(NamedTuple):
    name: str
    column: Column
    implicit_name: str = ""


class Model(NamedTuple):
    name: str
    table: str
    site: Site
    fields: tuple[Attribute, ...]
    kind: SourceKind = SourceKind.ORM
    end_line: int = 0


class Access(NamedTuple):
    table: str
    site: Site
    column: str = ""
    write: bool = False
    via: Via = Via.SQL
    single_bind: bool = False


@dataclass(slots=True)
class Facts:
    path: str
    language: str
    changes: list[Change] = field(default_factory=list)
    candidates: list[Model] = field(default_factory=list)
    default_models: set[str] = field(default_factory=set)
    bindings: dict[str, str] = field(default_factory=dict)
    models: list[Model] = field(default_factory=list)
    accesses: set[Access] = field(default_factory=set)
    members: set[MemberUse] = field(default_factory=set)
    database_ids: set[str] = field(default_factory=set)
    revision: str = ""
    parents: list[str] = field(default_factory=list)


def table_name(reference: str, schema: str = "") -> str:
    name = normalize_sql_reference(reference)
    if not name or "." in name:
        return name
    return f"{normalize_sql_reference(schema) or PUBLIC}.{name}"


def table_qn(project: str, table: str) -> str:
    return f"{TABLE_QN_PREFIX}{project}::{table}"


def static_database_id(value: str) -> str:
    """Only compare static, shareable DSNs. Local relative files are private."""
    if (
        not value
        or any(mark in value for mark in ("{", ":memory:", "mode=memory"))
        or not re.search(
            r"://|(?:^|[ ;])(?:host|server|dbname|database)=|^/", value, re.I
        )
        or value.startswith("sqlite:///")
        and not value.startswith("sqlite:////")
    ):
        return ""
    return hashlib.sha256(value.encode()).hexdigest()


def migration_file(path: str) -> bool:
    file = PurePosixPath(path.lower())
    return bool(
        {"migration", "migrations", "versions", "migrate"}.intersection(file.parts)
        or re.match(r"v?\d+([._-]\d+)*[_-]", file.name)
        or file.name == "schema.rb"
    )


class MemberUse(NamedTuple):
    model: str
    member: str
    site: Site
    write: bool = False


def data_type(value: str) -> str:
    """Compare SQL types to ORM families only where the spelling is clear."""
    base = (
        value.lower().split("(", 1)[0].strip().removesuffix("field").removesuffix("?")
    )
    return {
        "int": "integer",
        "int32": "integer",
        "auto": "integer",
        "long": "bigint",
        "bigauto": "bigint",
        "biginteger": "bigint",
        "int64": "bigint",
        "float64": "double",
        "double precision": "double",
        "character varying": "text",
        "varchar": "text",
        "nvarchar": "text",
        "string": "text",
        "char": "text",
        "email": "text",
        "url": "text",
        "str": "text",
        "bool": "boolean",
        "decimal": "numeric",
        "datetime": "timestamp",
        "localdatetime": "timestamp",
    }.get(base, base)
