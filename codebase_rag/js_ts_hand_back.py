"""What a run's own tables hold of its JavaScript, TypeScript and TSX files
while the Rust engine reads them (docs/reports/PHASE4_JSTS.md, steps 4d and
8c).

Python's pass 2 parses no JS/TS file then. The engine reads the family's files
ahead of it (`js_ts_engine.js_ts_read_ahead`), and each one the run re-parses
registers, at its place in the walk, what pass 2 would have registered
(`register_slot`), so that a file of another language walked after it takes
the names it takes beside pass 2's. Right after the fold, `hand_back` fills
what pass 2 and the import walk record besides: the import maps and what goes
with them, the export tables, each class's bases, the interfaces' classes,
the registry's marks, where each function starts, the folded overloads and
the route handlers. The passes that are still Python's read these: the
deferred bases, the type edges, the overrides, the routes, and the call pass
where the I/O group is on.

A table a fresh index fills for every module is filled for every one here too,
so a sync parses no unchanged JS/TS file to read its imports back. What pass 2
queues or writes once per parse (the deferred bases, the handlers) is queued
for the re-parsed files alone.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger

from . import constants as cs
from . import exceptions as ex
from . import logs as ls
from .engine_frame import RawJsTsTables
from .js_ts_engine import hand_back_exports, is_js_ts_path
from .parsers.endpoints import queue_endpoints
from .parsers.utils import route_decorators
from .types_defs import (
    DeferredInherit,
    EngineDefinition,
    FunctionLocation,
    FunctionLocations,
    HeldName,
    JsTsClassParents,
    JsTsFoldedFile,
    JsTsIndexParts,
    JsTsPrototypeParent,
    JsTsSlotDefinition,
    JsTsSlotFile,
    NodeType,
    SimpleNameLookup,
)
from .utils.path_utils import cached_relative_path

if TYPE_CHECKING:
    from .function_registry import FunctionRegistryTrie
    from .parsers.definition_processor import DefinitionProcessor
    from .parsers.import_processor import ImportProcessor
    from .parsers.ts_frontend.bindings import TsBindings

_CALLABLE_LABELS = frozenset({NodeType.FUNCTION, NodeType.METHOD})


class JsTsSlotTables(NamedTuple):
    """What a JS/TS file's place in pass 2 records of its definitions: the
    run's registry and its simple names, each function's and method's
    location, the module each class was declared in, and the TypeScript
    compiler's answers, which find a class by its place."""

    registry: FunctionRegistryTrie
    simple_names: SimpleNameLookup
    locations: FunctionLocations
    class_owners: MutableMapping[str, str]
    bindings: TsBindings


def register_slot(module_qn: str, file: JsTsSlotFile, into: JsTsSlotTables) -> None:
    """Register a JS/TS file's definitions as pass 2 does at its place in the
    walk, without parsing it: each by `register_unique_qn`'s rules, in pass
    2's order, found by its name, with where each function and method starts
    and the module each class was declared in. The engine named them among
    the file's own alone, under the module its claims gave: a name another
    language took already moves here as it does in pass 2, and with it the
    names under it."""
    into.locations.drop_module(module_qn)
    into.bindings.drop_module(module_qn)
    moved: dict[str, str] = {}
    if module_qn != file.module_qn:
        moved[file.module_qn] = module_qn
    for definition in file.definitions:
        # Under what its container is named now. Its own name it asks for
        # again: a second definition of one is numbered from the name, not
        # from the first one's number.
        container = definition.natural.removesuffix(
            f"{cs.SEPARATOR_DOT}{definition.name}"
        )
        qn = into.registry.register_unique_qn(
            f"{_moved(container, moved)}{cs.SEPARATOR_DOT}{definition.name}",
            definition.line,
            definition.column,
            kind=definition.label if definition.typed else None,
        )
        if qn != definition.qualified_name:
            moved[definition.qualified_name] = qn
        into.registry[qn] = definition.label
        into.simple_names[definition.name].add(qn)
        if definition.label not in _CALLABLE_LABELS:
            _own_type(module_qn, definition, qn, into.class_owners, into.bindings)
    for line, column, label, qn, container, is_named in file.locations:
        into.locations[(module_qn, line, column)] = FunctionLocation(
            label,
            _moved(qn, moved),
            None if container is None else _moved(container, moved),
            is_named,
        )


def _own_type(
    module_qn: str,
    definition: JsTsSlotDefinition | EngineDefinition,
    qualified_name: str,
    class_owners: MutableMapping[str, str],
    bindings: TsBindings,
) -> None:
    """Record the module a type was declared in, and where, by which the
    TypeScript compiler's answers find it."""
    class_owners[qualified_name] = module_qn
    bindings.register_type(
        module_qn,
        definition.line,
        definition.column,
        definition.label.value,
        qualified_name,
    )


def _moved(qualified_name: str, moved: Mapping[str, str]) -> str:
    """`qualified_name` under what the longest part of it that moved is named
    now."""
    if not moved:
        return qualified_name
    end = len(qualified_name)
    while end > 0:
        if (name := moved.get(qualified_name[:end])) is not None:
            return name + qualified_name[end:]
        end = qualified_name.rfind(cs.SEPARATOR_DOT, 0, end)
    return qualified_name


class JsTsTables(NamedTuple):
    """The run's own tables the hand-back fills: the registry and the
    definition processor's and the import processor's, with the names other
    languages' definitions hold in the registry, which the fold named JS/TS's
    around (`js_ts_engine.held_names`)."""

    repo_path: Path
    registry: FunctionRegistryTrie
    definitions: DefinitionProcessor
    imports: ImportProcessor
    held: Collection[HeldName]


def hand_back(
    parts: JsTsIndexParts,
    reparsed: Collection[str],
    into: JsTsTables,
) -> None:
    """Write what the engine's fold holds of JS/TS into the run's tables:
    every module's import maps, export tables, folded overloads and
    locations, the registry's marks, and, for each file of `reparsed` (by its
    path from the root), its classes' bases with the INHERITS and IMPLEMENTS
    edges pass 2 defers, and its route handlers. The definitions the files
    registered at their places stay, unless the fold named any otherwise.
    Raises `ValueError` for a fold not asked for the run's calls."""
    linked = parts.linked
    if linked is None:
        raise ValueError(ex.JS_TS_HAND_BACK_NEEDS_CALLS)
    tables = linked.js_ts_tables()
    unread = _unread_modules(parts, into)
    _hand_back_modules(parts, into, unread)
    _hand_back_definitions(parts, into, unread)
    _hand_back_locations(tables, into)
    _mark(tables, into.registry)
    _hand_back_imports(parts, into)
    hand_back_exports(parts, into.imports)
    definitions = into.definitions
    for file in parts.files:
        if file.overloads is not None:
            definitions.folded_overloads[file.module_qn] = file.overloads
        if file.file.path in reparsed:
            _hand_back_bases(file, definitions)
    _queue_handlers(parts, definitions)
    logger.debug(ls.JS_TS_ENGINE_HANDED_BACK.format(modules=len(parts.files)))


def _path_of(path: Path, into: JsTsTables) -> str:
    return cached_relative_path(path, into.repo_path).as_posix()


def _unread_modules(parts: JsTsIndexParts, into: JsTsTables) -> set[str]:
    """The modules of the files the engine could not read, of which the run
    keeps what it holds: read back from the graph, which keeps them until
    they can be read."""
    if not parts.unreadable:
        return set()
    unread = frozenset(parts.unreadable)
    return {
        qn
        for qn, path in into.definitions.module_qn_to_file_path.items()
        if is_js_ts_path(path) and _path_of(path, into) in unread
    }


def _hand_back_modules(
    parts: JsTsIndexParts, into: JsTsTables, unread: Collection[str]
) -> None:
    modules = into.definitions.module_qn_to_file_path
    own = {file.module_qn: file.file.path for file in parts.files}
    for qn in [
        qn
        for qn, path in modules.items()
        if qn not in own and qn not in unread and is_js_ts_path(path)
    ]:
        del modules[qn]
    for qn, path in own.items():
        held = modules.get(qn)
        if held is None or _path_of(held, into) != path:
            modules[qn] = into.repo_path / path


def _hand_back_definitions(
    parts: JsTsIndexParts, into: JsTsTables, unread: Collection[str]
) -> None:
    """Hold the engine's definitions, with the module and the place of each
    type, in place of what the files' places and the read-back registered,
    where any of them is named otherwise."""
    registry = into.registry
    # A class named `__Base` is one of them too (`names_under`).
    under_unread = {
        qn for module_qn in unread for qn in registry.names_under(module_qn)
    }
    owned = {
        qn: label
        for qn, label in registry.items()
        if registry.language_of(qn) in cs.JS_TS_LANGUAGES and qn not in under_unread
    }
    # A name another language's definition holds is not JS/TS's entry, whose
    # own is then its twin.
    named = {qn: parts.labels.get(qn) for qn, *_ in parts.definitions}
    if owned == {qn: label for qn, label in named.items() if label is not None}:
        return
    logger.debug(
        ls.JS_TS_ENGINE_DEFINITIONS_REPLACED.format(
            gone=len(owned.keys() - named.keys()), new=len(named.keys() - owned.keys())
        )
    )
    # Each definition's file: the index holds them file by file.
    files = [file for file in parts.files for _ in range(file.registered)]
    registry.replace_definitions(
        owned.keys(),
        parts.definitions,
        into.held,
        languages=[file.language for file in files],
    )
    class_owners = into.definitions.class_owner_module
    bindings = into.imports.ts_bindings
    for qn in owned.keys() - named.keys():
        class_owners.pop(qn, None)
    for file in parts.files:
        bindings.drop_module(file.module_qn)
    for file, definition in zip(files, parts.definitions, strict=True):
        if definition.label not in _CALLABLE_LABELS:
            _own_type(
                file.module_qn,
                definition,
                definition.qualified_name,
                class_owners,
                bindings,
            )


def _hand_back_locations(tables: RawJsTsTables, into: JsTsTables) -> None:
    held = into.definitions.function_locations
    for module_qn, placed in tables[0]:
        held.drop_module(module_qn)
        for line, column, label, qn, container, is_named in placed:
            held[(module_qn, line, column)] = FunctionLocation(
                label, qn, container, is_named
            )


def _mark(tables: RawJsTsTables, registry: FunctionRegistryTrie) -> None:
    """Mark the definitions in the registry as pass 2 marks them when it
    registers them."""
    _locations, marks, bindings, private, twins, params = tables
    marking = {
        cs.JsTsMark.GETTER: registry.mark_property,
        cs.JsTsMark.SETTER: registry.mark_setter,
        cs.JsTsMark.STATIC: registry.mark_static,
        cs.JsTsMark.ABSTRACT: registry.mark_abstract,
        cs.JsTsMark.OBJECT_MEMBER: registry.mark_object_member,
        cs.JsTsMark.BODY_SCOPED: registry.mark_body_scoped_name,
    }
    for name, marked in marks:
        mark = marking[cs.JsTsMark(name)]
        for qn in marked:
            mark(qn)
    for member, binding, key in bindings:
        registry.mark_object_binding(member, binding, key)
    for qn in private:
        registry.mark_module_private(qn)
    for first, second in twins:
        registry.mark_same_definition(first, second)
    for qn, invoked in params:
        registry.mark_callable_params(qn, dict(invoked))


def _hand_back_imports(parts: JsTsIndexParts, into: JsTsTables) -> None:
    imports = into.imports
    for file in parts.files:
        if (found := file.file.imports) is not None:
            imports.adopt_js_ts_imports(file.module_qn, found)
    if parts.linked is not None:
        imports.adopt_js_missing_file_modules(parts.linked.missing_modules())
    # Stage 6 points every map at its own language's modules first, before
    # these were written.
    modules = into.definitions.module_qn_to_file_path
    siblings = imports.stem_sibling_modules(modules)
    for file in parts.files:
        imports.point_module_imports_at_own_language_siblings(
            file.module_qn, modules, siblings
        )


def _hand_back_bases(file: JsTsFoldedFile, definitions: DefinitionProcessor) -> None:
    """A re-parsed file's classes' bases as its class pass names them, each
    with the edge pass 2 defers until every class is registered
    (`create_class_relationships`), then its prototype links'."""
    deferred = definitions.deferred_inherits
    for parents, bases in zip(file.file.classes, file.bases, strict=True):
        deferred.extend(_class_edges(file, parents, bases, definitions))
    for link in file.prototypes:
        if (edge := _prototype_edge(file, link, definitions)) is not None:
            deferred.append(edge)


def _class_edges(
    file: JsTsFoldedFile,
    parents: JsTsClassParents,
    bases: tuple[Sequence[str], Sequence[str]],
    definitions: DefinitionProcessor,
) -> Iterable[DeferredInherit]:
    extends, implements = bases
    child = parents.qualified_name
    # A TypeScript class and interface of one name describe one type, so the
    # second one's bases add to the first's (issue #2520).
    held = definitions.class_inheritance.get(child, []) if parents.append else []
    definitions.class_inheritance[child] = [*held, *extends]
    for interface in implements:
        definitions.interface_implementers.setdefault(interface, set()).add(child)
    edges = [
        (cs.RelationshipType.INHERITS, len(held) + position, base, written)
        for position, (base, written) in enumerate(
            zip(extends, parents.extends, strict=True)
        )
    ]
    edges.extend(
        (cs.RelationshipType.IMPLEMENTS, 0, base, written)
        for base, written in zip(implements, parents.implements, strict=True)
    )
    for rel_type, base_index, base, written in edges:
        yield DeferredInherit(
            rel_type=rel_type,
            child_qn=child,
            parent_qn=base,
            module_qn=file.module_qn,
            base_index=base_index,
            language=file.language,
            child_label=parents.label,
            written_ref=written.written,
            site=written.site,
        )


def _prototype_edge(
    file: JsTsFoldedFile,
    link: JsTsPrototypeParent,
    definitions: DefinitionProcessor,
) -> DeferredInherit | None:
    bases = definitions.class_inheritance.setdefault(link.child, [])
    # The class sweep prunes the entry by it on a file's deletion (#1772).
    definitions.class_owner_module[link.child] = file.module_qn
    if link.base_index is None:
        return None
    bases.append(link.parent)
    return DeferredInherit(
        cs.RelationshipType.INHERITS,
        link.child,
        link.parent,
        file.module_qn,
        link.base_index,
        file.language,
        child_label=cs.NodeLabel.FUNCTION,
        site=link.site,
    )


def _queue_handlers(parts: JsTsIndexParts, definitions: DefinitionProcessor) -> None:
    """Queue the route handlers the re-parsed files' definitions are, by the
    decorators on their rows, as the function and class passes do."""
    modules = {file.file.path: file for file in parts.files}
    for found in parts.rows:
        file = modules[found.path]
        for row in found.nodes:
            decorators = row.properties.get(cs.KEY_DECORATORS)
            if not decorators:
                continue
            if row.label == cs.NodeLabel.METHOD:
                decorators = route_decorators(decorators, file.language)
            elif row.label != cs.NodeLabel.FUNCTION:
                continue
            queue_endpoints(
                definitions.pending_endpoints,
                row.label,
                row.qualified_name,
                decorators,
                file.module_qn,
            )
