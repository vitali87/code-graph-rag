"""Project resolved Dart units onto source locations and frontend facts."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel, NonNegativeInt, PositiveInt

from ... import constants as cs
from ..scip.schema import Declaration, GeneratedItem, Point

if TYPE_CHECKING:
    from ..frontends.protocol import ResolvedCallSite, SemanticFacts


type Site = tuple[PositiveInt, NonNegativeInt]
_GENERATORS = {
    ".freezed.dart": frozenset({"freezed", "Freezed", "unfreezed"}),
    ".g.dart": frozenset({"JsonSerializable"}),
}
_BASE_KINDS = {
    "extends": "class",
    "implements": "interface",
    "with": "mixin",
    "on": "constraint",
}


class _Annotation(BaseModel):
    name: str
    site: Site


class Definition(BaseModel):
    id: str
    name: str
    kind: cs.NodeLabel
    site: Site
    end: int
    owner: str | None = None
    annotations: tuple[_Annotation, ...] = ()
    related: tuple[str, ...] = ()


class _Type(BaseModel):
    site: Site
    target: str


class _Call(_Type):
    name: str


class _Base(_Call):
    owner: str
    kind: str


class Unit(BaseModel):
    file: str
    library: str | None = None
    declarations: list[Definition]
    bases: list[_Base]
    calls: list[_Call]
    types: list[_Type]


def definitions(units: Sequence[Unit]) -> dict[str, Declaration]:
    result: dict[str, Declaration] = {}
    conflicts: set[str] = set()
    for unit in units:
        for item in unit.declarations:
            decl = Declaration(item.name, Point(unit.file, *item.site), item.kind)
            if item.id in result and result[item.id] != decl:
                conflicts.add(item.id)
            result[item.id] = decl
    for key in conflicts:
        del result[key]
    return result


def _generated(
    unit: Unit, library: Unit, targets: dict[str, Declaration]
) -> Iterator[GeneratedItem]:
    # A generated part is already indexed as Dart. Link its real definitions
    # to one source annotation, without adding a second set of declarations.
    annotated = {
        d.id: d
        for d in library.declarations
        if d.annotations and d.kind in (cs.NodeLabel.CLASS, cs.NodeLabel.ENUM)
    }
    if not annotated:
        return
    generators = next(
        names for suffix, names in _GENERATORS.items() if unit.file.endswith(suffix)
    )
    owners: dict[str, Definition] = {}
    for item in unit.declarations:
        if not (decl := targets.get(item.id)):
            continue
        source = owners.get(item.owner or "") or _generated_from(item, annotated)
        if source is None:
            continue
        owners[item.id] = source
        if annotation := _generating_annotation(source, generators):
            yield GeneratedItem(
                decl,
                owner=Point(library.file, *annotation.site),
                generator=annotation.name,
            )


def _generated_from(
    item: Definition, annotated: dict[str, Definition]
) -> Definition | None:
    """The one annotated type a generated declaration was written for."""
    candidates = [annotated[key] for key in item.related if key in annotated]
    if not candidates:
        # Freezed also creates implementation and copyWith classes
        # whose own signatures need not mention the original type.
        candidates = [
            d
            for d in annotated.values()
            if item.name.lstrip("_$") in (d.name, f"{d.name}CopyWith")
        ]
    return candidates[0] if len(candidates) == 1 else None


def _generating_annotation(
    source: Definition, generators: Collection[str]
) -> _Annotation | None:
    annotations = source.annotations
    if len(annotations) > 1:
        annotations = tuple(
            a for a in annotations if a.name.rsplit(".", 1)[-1] in generators
        )
    return annotations[0] if len(annotations) == 1 else None


def _called(target: Declaration) -> ResolvedCallSite:
    from ..frontends.protocol import ResolvedCallSite

    return ResolvedCallSite(target.name, *target.start)


def to_facts(units: Sequence[Unit]) -> SemanticFacts:
    from ..frontends.protocol import SemanticFacts

    files = {u.file: u for u in units}
    facts = SemanticFacts(checked_files=frozenset(files))
    targets = definitions(units)
    for unit in units:
        _add_calls(facts, unit, targets)
        _add_bases(facts, unit, targets)
        for row in unit.types:
            if target := targets.get(row.target):
                facts.expression_types[unit.file, *row.site] = _called(target)
        if (
            unit.file.endswith(tuple(_GENERATORS))
            and unit.library != unit.file
            and (lib := files.get(unit.library or ""))
        ):
            facts.invisible_constructs.extend(_generated(unit, lib, targets))
    return facts


def _add_calls(
    facts: SemanticFacts, unit: Unit, targets: dict[str, Declaration]
) -> None:
    for call in unit.calls:
        key = (unit.file, *call.site, call.name)
        if not call.target:
            facts.external_sites.add(key)
        elif target := targets.get(call.target):
            facts.resolved_call_sites[key] = _called(target)


def _add_bases(
    facts: SemanticFacts, unit: Unit, targets: dict[str, Declaration]
) -> None:
    for base in unit.bases:
        owner = targets.get(base.owner)
        if not owner or not (kind := _BASE_KINDS.get(base.kind)):
            continue
        kinds = facts.base_kinds.setdefault((unit.file, owner.start.line), {})
        kinds[base.name] = kind
        site = (unit.file, *base.site)
        if not base.target:
            facts.base_targets[site] = ()
        elif target := targets.get(base.target):
            facts.base_targets[site] = (_called(target),)
