"""Link the static subset of legacy calls after every provider has been read."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...utils.source_encoding import grammar_bytes
from ..ast_grep_imports import Import, Source
from ..ast_grep_scope import PlacedDefinition, place_declarations
from . import cobol, fortran, pli, rpg
from .model import COBOL, FORTRAN, PLI, RPG, Kind, Reference, Token, Unit

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from ...services import IngestorProtocol

_READERS = {COBOL: cobol.read, RPG: rpg.read}
_MODULE = "module:"


def read_file(language: str, path: Path) -> Unit | None:
    data = grammar_bytes(path.read_bytes(), None, path)
    if b"\x00" in data:
        return None
    if language == FORTRAN:
        return fortran.read(data, path.suffix)
    text = data.decode(cs.ENCODING_UTF8_SIG)
    if language == PLI:
        # Include files also belong to C, Pascal and other languages.
        return pli.read(text, require_declaration=path.suffix.casefold() == ".inc")
    return _READERS[language](text)


class _Target(NamedTuple):
    label: cs.NodeLabel
    qn: str


class _Scope(NamedTuple):
    target: _Target
    parent: _Scope | None

    def owners(self) -> Iterator[_Target]:
        scope: _Scope | None = self
        while scope is not None:
            yield scope.target
            scope = scope.parent


class _Call(NamedTuple):
    language: str
    scope: _Scope
    ref: Reference


def _site(site: Token) -> tuple[int, int, int, int]:
    return site.line, site.col, site.line, site.col + site.end - site.start


def _import(ref: Reference) -> Import:
    included = ref.kind == Kind.INCLUDE
    name = ref.site.name.casefold()
    return Import(
        ref.site.name,
        site=_site(ref.site),
        load_path=name if included else _MODULE + name,
        relative=included,
    )


def _use_name(ref: Reference, name: str) -> str | None:
    for local, remote in ref.members:
        if local == name:
            return remote
    if ref.only or any(remote == name for _, remote in ref.members):
        return None
    return name


@dataclass(slots=True)
class Project:
    children: dict[tuple[str, str], list[_Target]] = field(
        default_factory=lambda: defaultdict(list)
    )
    external: dict[tuple[str, str], list[_Target]] = field(
        default_factory=lambda: defaultdict(list)
    )
    modules: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    uses: dict[str, list[Reference]] = field(default_factory=lambda: defaultdict(list))
    calls: list[_Call] = field(default_factory=list)
    programs: set[str] = field(default_factory=set)
    paragraphs: dict[tuple[str, str], list[_Target]] = field(
        default_factory=lambda: defaultdict(list)
    )
    parameters: dict[str, set[str]] = field(default_factory=dict)

    def register(
        self, language: str, path: str, module: str, unit: Unit
    ) -> tuple[list[PlacedDefinition], Source]:
        file = PurePosixPath(path)
        declarations = unit.declarations
        declarations.sort(key=lambda d: (d.start, -d.end))
        placed = place_declarations(declarations, module)
        exports = {
            file.name.casefold(),
            file.stem.casefold(),
            path.casefold(),
            file.with_suffix("").as_posix().casefold(),
        }
        sections: dict[str, str] = {}
        for decl, definition in zip(declarations, placed, strict=True):
            target = _Target(definition.label, definition.qualified_name)
            name = decl.name.casefold()
            if decl.start in unit.programs:
                self.programs.add(target.qn)
            elif decl.start in unit.sections:
                sections[target.qn] = definition.parent_qn
            elif definition.parent_qn in sections:
                self.paragraphs[(sections[definition.parent_qn], name)].append(target)
            if params := unit.parameters.get(decl.start):
                self.parameters[target.qn] = params
            if decl.start in unit.modules:
                self.modules[name].append(target.qn)
                exports.add(_MODULE + name)
            elif target.label in (cs.NodeLabel.METHOD, cs.NodeLabel.FUNCTION):
                self.children[(definition.parent_qn, name)].append(target)
                if definition.parent_qn == module:
                    self.external[(language, name)].append(target)
        refs = self._bind(language, module, unit, placed)
        return placed, Source(language, tuple(refs), tuple(sorted(exports)))

    def provide(self, language: str, path: str, module: str, unit: Unit) -> Source:
        """Register a file others can call into, without linking its own calls."""
        linked = len(self.calls)
        _, source = self.register(language, path, module, unit)
        del self.calls[linked:]
        return source

    def _bind(
        self,
        language: str,
        module: str,
        unit: Unit,
        placed: list[PlacedDefinition],
    ) -> list[Import]:
        # Walk the source spans once. Sibling routines never see one another's USEs.
        # Share the scope chain across references instead of copying every
        # enclosing declaration into every call.
        scopes = [_Scope(_Target(cs.NodeLabel.MODULE, module), None)]
        ends: list[int] = []
        imports: list[Import] = []
        i = 0
        declarations = unit.declarations
        for ref in sorted(unit.refs, key=lambda r: r.site.start):
            token = ref.site
            while ends and ends[-1] <= token.start:
                scopes.pop()
                ends.pop()
            while i < len(placed) and declarations[i].start <= token.start:
                if declarations[i].end > token.start:
                    scopes.append(
                        _Scope(
                            _Target(placed[i].label, placed[i].qualified_name),
                            scopes[-1],
                        )
                    )
                    ends.append(declarations[i].end)
                i += 1
            if ref.kind == Kind.USE:
                self.uses[scopes[-1].target.qn].append(ref)
            if ref.kind in (Kind.INCLUDE, Kind.USE):
                imports.append(_import(ref))
            else:
                self.calls.append(_Call(language, scopes[-1], ref))
        return imports

    def _resolve(self, call: _Call) -> tuple[_Target, cs.EdgeResolution] | None:
        name = call.ref.site.name.casefold()
        if call.ref.kind != Kind.EXTERNAL:
            for owner in call.scope.owners():
                found = self._bound(owner.qn, name, call.ref.kind)
                if found is not None:
                    unique = len(found) == 1
                    return (found[0], cs.EdgeResolution.EXACT) if unique else None
        if call.ref.kind != Kind.LOCAL:
            candidates = self.external.get((call.language, name), ())
            if len(candidates) == 1:
                return candidates[0], cs.EdgeResolution.HEURISTIC
        return None

    def _bound(self, owner: str, name: str, kind: Kind) -> Sequence[_Target] | None:
        """What a name can mean in one scope, which is nothing when an unknown
        target is bound to it. None when the scope does not bind the name."""
        if name in self.parameters.get(owner, ()):
            # A Fortran dummy procedure is supplied by the caller.
            return ()
        if targets := self.children.get((owner, name)):
            return targets
        if kind == Kind.LOCAL and owner in self.programs:
            # PERFORM can cross sections, but never a program boundary.
            return self.paragraphs.get((owner, name), ())
        return self._used(owner, name)

    def _used(self, owner: str, name: str) -> Sequence[_Target] | None:
        matches: set[_Target] = set()
        for use in self.uses.get(owner, ()):
            if not (symbol := _use_name(use, name)):
                continue
            modules = self.modules.get(use.site.key, ())
            providers = (
                self.children.get((modules[0], symbol), ()) if len(modules) == 1 else ()
            )
            if not providers and (use.only or name != symbol):
                # An explicit binding shadows an unrelated external,
                # even when its provider is missing.
                return ()
            matches.update(providers)
        return tuple(matches) or None

    def emit(self, sink: IngestorProtocol) -> None:
        for call in self.calls:
            if result := self._resolve(call):
                target, resolution = result
                owner = call.scope.target
                line, col, end_line, end_col = _site(call.ref.site)
                sink.ensure_relationship_batch(
                    (owner.label, cs.KEY_QUALIFIED_NAME, owner.qn),
                    cs.RelationshipType.CALLS,
                    (target.label, cs.KEY_QUALIFIED_NAME, target.qn),
                    properties={
                        cs.KEY_RESOLUTION: resolution,
                        cs.KEY_LINE: line,
                        cs.KEY_COL: col,
                        cs.KEY_END_LINE: end_line,
                        cs.KEY_END_COL: end_col,
                    },
                )
