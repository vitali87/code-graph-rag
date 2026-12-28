"""Construct the current schema first, then resolve model fields and accesses."""

from __future__ import annotations

import heapq
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import NamedTuple

from ..constants import SupportedLanguage
from .facts import (
    WILDCARD,
    Access,
    Change,
    Column,
    Facts,
    FieldColumn,
    Model,
    Op,
    Site,
    SourceKind,
    Via,
)
from .py_common import app_label

_SCRIPT = frozenset({SupportedLanguage.JS, SupportedLanguage.TS, SupportedLanguage.TSX})


@dataclass(slots=True)
class Table:
    name: str
    site: Site
    end_line: int
    kind: SourceKind
    columns: dict[str, Column] = field(default_factory=dict)
    history: list[Change] = field(default_factory=list)
    models: list[Model] = field(default_factory=list)
    accesses: set[Access] = field(default_factory=set)
    fields: dict[str, FieldColumn] = field(default_factory=dict)


class Replay(NamedTuple):
    """The tables the migrations leave, and what became of the others."""

    tables: dict[str, Table]
    removed: set[str]
    renamed: dict[str, str]

    def current(self, name: str) -> str:
        """The table `name` is now, or nothing if it was dropped. Code that
        still says the old name reads the table that was renamed."""
        while name not in self.tables and name in self.renamed:
            name = self.renamed[name]
        return "" if name in self.removed else name


def natural_key(path: str) -> str:
    return re.sub(r"\d+", lambda m: m[0].zfill(24), path)


def _rank(facts: Facts) -> tuple[int, str, str]:
    # Natural sequence order, including V2 before V10 and numeric directories.
    rank = min(
        (
            {SourceKind.DDL: 0, SourceKind.MIGRATION: 1, SourceKind.ORM: 2}.get(
                c.kind, 3
            )
            for c in facts.changes
        ),
        default=3,
    )
    key = natural_key(facts.path)
    return rank, key, facts.path


def ordered_changes(files: Sequence[Facts]) -> Iterator[Change]:
    by_path = {f.path: f for f in files if f.changes or f.revision or f.parents}
    revisions = {
        f.revision or f"{app_label(f.path)}.{PurePosixPath(f.path).stem}": f.path
        for f in by_path.values()
    }
    waiting: dict[str, set[str]] = {}
    children: dict[str, list[str]] = defaultdict(list)
    for path, facts in by_path.items():
        parents = {revisions[p] for p in facts.parents if p in revisions}
        waiting[path] = parents
        for parent in parents:
            children[parent].append(path)
    ready = [_rank(by_path[path]) for path, parents in waiting.items() if not parents]
    heapq.heapify(ready)
    while ready:
        _, _, path = heapq.heappop(ready)
        yield from by_path[path].changes
        for child in children[path]:
            waiting[child].discard(path)
            if not waiting[child]:
                heapq.heappush(ready, _rank(by_path[child]))


def _by_column(table: Table, change: Change) -> Iterator[Change]:
    """`change` with the columns of the Django fields it names."""
    fields = table.fields
    if change.field:
        held = fields.pop(change.field, None) or FieldColumn(change.field, change.name)
        if change.op == Op.DROP_COLUMN:
            yield change._replace(name=held.column)
            return
        moved = fields[change.new_name] = held.renamed(change.new_name)
        if moved.column != held.column:
            yield change._replace(name=held.column, new_name=moved.column)
        return
    for item in change.fields:
        held = fields.get(item.field, item)
        if held.column != item.column:
            yield change._replace(
                op=Op.RENAME_COLUMN,
                columns=(),
                name=held.column,
                new_name=item.column,
                fields=(),
            )
        fields[item.field] = item
    yield change


def _apply(table: Table, change: Change) -> None:
    table.history.append(change)
    if change.kind == SourceKind.MIGRATION:
        table.kind = change.kind
    columns = table.columns
    if change.op in (Op.ADD_COLUMN, Op.CREATE):
        columns.update((c.name, c) for c in change.columns)
    elif change.op == Op.DROP_COLUMN:
        columns.pop(change.name, None)
    elif change.op == Op.RENAME_COLUMN:
        if previous := columns.pop(change.name, None):
            columns[change.new_name] = previous._replace(
                name=change.new_name, site=change.site
            )
    elif change.op == Op.ALTER_TYPE and change.columns:
        updated = change.columns[0]
        if old := columns.get(change.name):
            updated = old._replace(data_type=updated.data_type, site=updated.site)
        columns[change.name] = updated


def _create(state: Replay, name: str, change: Change) -> bool:
    """Add the table a change creates. A model does not bring back a table that
    the migrations made or dropped."""
    tables, removed, renamed = state
    if change.kind == SourceKind.ORM and (name in tables or name in removed):
        return False
    removed.discard(name)
    renamed.pop(name, None)
    end_line = change.end_line or change.site.line
    tables[name] = Table(name, change.site, end_line, change.kind)
    return True


def _rename(state: Replay, name: str, new_name: str) -> None:
    tables, removed, renamed = state
    table = tables[new_name] = tables.pop(name)
    table.name = new_name
    removed.add(name)
    removed.discard(new_name)
    renamed.pop(new_name, None)
    renamed[name] = new_name


def _changed(state: Replay, name: str, change: Change) -> Table | None:
    """The table a change is applied to, or None where it ends one or comes
    after its end."""
    tables, removed, _ = state
    if change.op == Op.DROP:
        tables.pop(name, None)
        removed.add(name)
        return None
    if change.op == Op.CREATE and not _create(state, name, change):
        return None
    if name in removed:
        return None
    return tables.setdefault(
        name, Table(name, change.site, change.site.line, change.kind)
    )


def _replay(files: Sequence[Facts]) -> Replay:
    state = Replay({}, set(), {})
    # The names a migration gives its models, by the table each has now.
    aliases: dict[str, str] = {}
    for step, change in enumerate(ordered_changes(files), 1):
        change = change._replace(step=step)
        name = aliases.get(change.table, change.table)
        table = _changed(state, name, change)
        if table is None:
            continue
        if change.op == Op.CREATE and change.name:
            aliases[change.name] = name
        if change.op == Op.RENAME and (new_name := change.new_name):
            _rename(state, name, new_name)
            aliases = {k: new_name if v == name else v for k, v in aliases.items()}
        for item in _by_column(table, change):
            _apply(table, item)
    return state


def _family(language: str) -> str:
    """JavaScript and TypeScript files share their models, TSX ones included."""
    return SupportedLanguage.TS if language in _SCRIPT else language


def _orm_accesses(
    files: Sequence[Facts], models: dict[tuple[str, str], list[Model]]
) -> Iterator[Access]:
    for facts in files:
        for use in facts.members:
            found = models.get((_family(facts.language), use.model), []) or models.get(
                ("prisma", use.model), []
            )
            local = [m for m in found if m.site.path == facts.path]
            choices = local or found
            if len(choices) != 1:
                continue
            model = choices[0]
            for attr in model.fields:
                if use.member in (WILDCARD, attr.name):
                    yield Access(
                        model.table, use.site, attr.column.name, use.write, Via.ORM
                    )


def _physical_names(model: Model, table: Table) -> Model:
    # A physical naming strategy (Spring Boot) may spell firstName
    # first_name. Use it only with corroborating DDL and no explicit
    # mapping or exact field in the current schema.
    if table.kind not in (SourceKind.DDL, SourceKind.MIGRATION):
        return model
    return model._replace(
        fields=tuple(
            attr._replace(column=attr.column._replace(name=attr.implicit_name))
            if attr.implicit_name in table.columns
            and attr.column.name not in table.columns
            else attr
            for attr in model.fields
        )
    )


def _add_model(state: Replay, model: Model) -> Model | None:
    name = state.current(model.table)
    if not name:
        return None
    table = state.tables.setdefault(
        name, Table(name, model.site, model.end_line or model.site.line, model.kind)
    )
    model = _physical_names(model._replace(table=name), table)
    table.models.append(model)
    if table.kind in (SourceKind.ORM, SourceKind.INFERRED):
        for attr in model.fields:
            table.columns.setdefault(attr.column.name, attr.column)
    return model


def _add_access(state: Replay, access: Access) -> None:
    name = state.current(access.table)
    if not name:
        return
    access = access._replace(table=name)
    table = state.tables.setdefault(
        name, Table(name, access.site, access.site.line, SourceKind.INFERRED)
    )
    # Keep unknown and dropped names as table accesses. In particular
    # an old SELECT must never resurrect a migration's dropped column. A
    # wildcard also stays one: it may have read the columns dropped since.
    table.accesses.add(access)
    if access.column == WILDCARD:
        table.accesses.update(access._replace(column=key) for key in table.columns)


def build_catalog(files: Sequence[Facts]) -> dict[str, Table]:
    state = _replay(files)
    models: dict[tuple[str, str], list[Model]] = defaultdict(list)
    for facts in files:
        for declared in facts.models:
            if model := _add_model(state, declared):
                models[_family(facts.language), model.name].append(model)
    accesses = set(_orm_accesses(files, models))
    for facts in files:
        accesses.update(facts.accesses)
    for access in sorted(accesses):
        _add_access(state, access)
    return state.tables
