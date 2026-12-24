"""Construct the current schema first, then resolve model fields and accesses."""

from __future__ import annotations

import heapq
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .facts import (
    WILDCARD,
    Access,
    Change,
    Column,
    Facts,
    Model,
    Op,
    Site,
    SourceKind,
    Via,
)
from .py_common import app_label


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


def _replay(files: Sequence[Facts]) -> tuple[dict[str, Table], set[str]]:
    tables: dict[str, Table] = {}
    removed: set[str] = set()
    aliases: dict[str, str] = {}
    for step, change in enumerate(ordered_changes(files), 1):
        change = change._replace(step=step)
        name = aliases.get(change.table, change.table)
        if change.op == Op.DROP:
            tables.pop(name, None)
            removed.add(name)
            continue
        if change.op == Op.CREATE:
            if change.kind == SourceKind.ORM and (name in tables or name in removed):
                continue
            removed.discard(name)
            if change.name:
                aliases[change.name] = name
            tables[name] = Table(
                name, change.site, change.end_line or change.site.line, change.kind
            )
        if name in removed:
            continue
        table = tables.setdefault(
            name, Table(name, change.site, change.site.line, change.kind)
        )
        if change.op == Op.RENAME and change.new_name:
            table.name = change.new_name
            tables[table.name] = tables.pop(name)
            aliases = {k: table.name if v == name else v for k, v in aliases.items()}
            removed.add(name)
            removed.discard(table.name)
        _apply(table, change)
    return tables, removed


def _orm_accesses(
    files: Sequence[Facts], models: dict[tuple[str, str], list[Model]]
) -> Iterator[Access]:
    for facts in files:
        for use in facts.members:
            found = models.get((facts.language, use.model), []) or models.get(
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


def build_catalog(files: Sequence[Facts]) -> dict[str, Table]:
    tables, removed = _replay(files)
    models: dict[tuple[str, str], list[Model]] = defaultdict(list)
    for facts in files:
        for model in facts.models:
            if model.table in removed:
                continue
            table = tables.setdefault(
                model.table,
                Table(
                    model.table,
                    model.site,
                    model.end_line or model.site.line,
                    model.kind,
                ),
            )
            # A physical naming strategy (Spring Boot) may spell firstName
            # first_name. Use it only with corroborating DDL and no explicit
            # mapping or exact field in the current schema.
            if table.kind in (SourceKind.DDL, SourceKind.MIGRATION):
                model = model._replace(
                    fields=tuple(
                        attr._replace(
                            column=attr.column._replace(name=attr.implicit_name)
                        )
                        if attr.implicit_name in table.columns
                        and attr.column.name not in table.columns
                        else attr
                        for attr in model.fields
                    )
                )
            models[facts.language, model.name].append(model)
            table.models.append(model)
            if table.kind in (SourceKind.ORM, SourceKind.INFERRED):
                for attr in model.fields:
                    table.columns.setdefault(attr.column.name, attr.column)
    accesses = set(_orm_accesses(files, models))
    for facts in files:
        accesses.update(facts.accesses)
    for access in sorted(accesses):
        if access.table in removed:
            continue
        table = tables.setdefault(
            access.table,
            Table(access.table, access.site, access.site.line, SourceKind.INFERRED),
        )
        if access.column == WILDCARD:
            table.accesses.update(access._replace(column=key) for key in table.columns)
        else:
            # Keep unknown and dropped names as table accesses. In particular
            # an old SELECT must never resurrect a migration's dropped column.
            table.accesses.add(access)
    return tables
