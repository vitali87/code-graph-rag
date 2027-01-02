"""What a run's own tables hold of its Python files when the Rust engine reads
them (docs/reports/PHASE4_PYTHON.md, step 4d), as js_ts_hand_back.py fills
JavaScript's and TypeScript's.

Pass 2 fills these tables while it parses, and every pass after it that is
still Python's reads them: the deferred bases, the overrides, the type edges,
the routes, the call pass and the index files. `hand_back` fills them from the
engine's fold instead: the run's modules, the registry's definitions with their
marks, where each function starts, the modules the classes were declared in,
the import tables, the folded overloads, the classes' bases and the route
handlers.

A table a fresh index fills for every module is filled for every one here too,
so a sync parses no unchanged Python file to read its imports back. What pass 2
queues once per parse (the bases, the handlers) is queued for the re-parsed
files alone.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, MutableMapping
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger

from . import constants as cs
from . import logs as ls
from .parsers.endpoints import queue_endpoints
from .parsers.utils import is_stored_abstract_member
from .types_defs import (
    DeferredInherit,
    EngineDefinition,
    FunctionLocation,
    FunctionLocations,
    GoDefinitionRow,
    HeldName,
    NodeType,
    PropertyValue,
    PythonBase,
    PythonDefinitionFile,
    PythonIndexParts,
    PythonSlotFile,
    SimpleNameLookup,
)

if TYPE_CHECKING:
    from .function_registry import FunctionRegistryTrie
    from .parsers.definition_processor import DefinitionProcessor
    from .parsers.import_processor import ImportProcessor


# What a file the engine reads as Python ends in, but a script.
_PYTHON_SUFFIXES = frozenset((*cs.PY_EXTENSIONS, cs.EXT_IPYNB))


class PythonSlotTables(NamedTuple):
    """What a Python file's place in pass 2 records of its definitions: the
    run's registry and its simple names, where each function and method
    starts, and the module each class was declared in."""

    registry: FunctionRegistryTrie
    simple_names: SimpleNameLookup
    locations: FunctionLocations
    class_owners: MutableMapping[str, str]


def register_slot(module_qn: str, file: PythonSlotFile, into: PythonSlotTables) -> None:
    """Register a Python file's definitions as pass 2 does at its place in the
    walk, without parsing it: each by `register_unique_qn`'s rules, in pass
    2's order, under the name its class took there for a method, found by its
    name, with where each function and method starts and the module each class
    was declared in. So a file of another language walked after it takes the
    names it takes beside pass 2's."""
    into.locations.drop_module(module_qn)
    into.registry.reserve_qns(
        {
            f"{module_qn}{cs.SEPARATOR_DOT}{below}": start
            for below, start in file.reserved.items()
        }
    )
    names: list[str] = []
    for definition in file.definitions:
        owner = module_qn if definition.owner is None else names[definition.owner]
        natural = f"{owner}{cs.SEPARATOR_DOT}{definition.below}"
        line, column = definition.line, definition.column
        qn = into.registry.register_unique_qn(natural, line, column)
        names.append(qn)
        into.registry[qn] = definition.label
        into.simple_names[definition.name].add(qn)
        if definition.label == NodeType.CLASS:
            into.class_owners[qn] = module_qn
            continue
        into.locations[(module_qn, line, column)] = _location(
            definition.label, qn, natural, definition.name, line, column
        )


def _location(
    label: NodeType, qn: str, natural: str, name: str, line: int, column: int
) -> FunctionLocation:
    """Where pass 2 holds that a function or a method, which asked for the name
    `natural`, starts: a method's container is the class it asks below."""
    container = (
        natural.removesuffix(f"{cs.SEPARATOR_DOT}{name}")
        if label == NodeType.METHOD
        else None
    )
    generated = f"{cs.PREFIX_ANONYMOUS}{line - 1}_{column}"
    return FunctionLocation(label.value, qn, container, is_named=name != generated)


class PythonTables(NamedTuple):
    """The run's own tables the hand-back fills: the registry and the
    definition processor's and the import processor's, with the names other
    languages' definitions hold in the registry, which the fold named Python's
    around (`python_engine.held_names`)."""

    repo_path: Path
    registry: FunctionRegistryTrie
    definitions: DefinitionProcessor
    imports: ImportProcessor
    held: Collection[HeldName]


class _Definition(NamedTuple):
    """A definition as the fold registered it, and its node row."""

    placed: EngineDefinition
    row: GoDefinitionRow


def forget_modules_of_no_file(
    modules: MutableMapping[str, Path], read: Collection[Path]
) -> None:
    """Drop from the run's `modules` each that stands for a Python file the
    run's walk no longer holds, as every one in `read` is held. Pass 2 leaves
    that to the prune before stage 6, which learns from the graph what is
    gone; the graph holds no Python module by then on a run that re-parsed
    them all, as their rows are written at stage 6."""
    for qn in [
        qn
        for qn, path in modules.items()
        if path.suffix in _PYTHON_SUFFIXES and path not in read
    ]:
        del modules[qn]


def hand_back(
    parts: PythonIndexParts, reparsed: Collection[str], into: PythonTables
) -> None:
    """Write what the engine's fold holds of Python into the run's tables, and,
    for each file of `reparsed` (by its path from the root), its classes' bases
    with the INHERITS edges pass 2 defers, and its route handlers."""
    _hand_back_modules(parts, into)
    _hand_back_definitions(parts, into)
    definitions = into.definitions
    bases = {
        child: list(found)
        for child, found in groupby(parts.bases, key=attrgetter("child"))
    }
    # A re-parsed file's definitions have left the registry, with their marks.
    # The rest may still hold an earlier fold's.
    into.registry.forget_marks({found.qualified_name for found in parts.definitions})
    for file, defined in _by_file(parts):
        module_qn = file.module_qn
        _hand_back_locations(module_qn, defined, definitions)
        for found in defined:
            _mark(found.row, into.registry)
        for place, called in file.invoked.items():
            qualified_name = file.rows[place].qualified_name
            into.registry.mark_callable_params(qualified_name, called)
        into.imports.adopt_python_imports(module_qn, file)
        definitions.folded_overloads[module_qn] = file.overloads
        if file.path in reparsed:
            _hand_back_bases(module_qn, defined, bases, definitions)
            _queue_handlers(module_qn, defined, definitions)
            into.imports.await_python_runtime_exports(module_qn)
    logger.debug(ls.PYTHON_ENGINE_HANDED_BACK.format(modules=len(parts.files)))


def _by_file(
    parts: PythonIndexParts,
) -> Iterator[tuple[PythonDefinitionFile, list[_Definition]]]:
    """Each file with its definitions, which the fold registered file by file
    in the order of their rows, the Module's first."""
    placed = iter(parts.definitions)
    for file in parts.files:
        rows = file.rows[1:]
        # The rows first: `zip` takes one of the next file's otherwise.
        yield file, [_Definition(found, row) for row, found in zip(rows, placed)]


def _hand_back_modules(parts: PythonIndexParts, into: PythonTables) -> None:
    """Name each file's module as the fold does. One the engine could not read
    keeps what the run holds of it, which it read back from the graph."""
    modules = into.definitions.module_qn_to_file_path
    own = {file.module_qn: into.repo_path / file.path for file in parts.files}
    paths = frozenset(own.values())
    for qn in [qn for qn, path in modules.items() if path in paths and qn not in own]:
        del modules[qn]
    for qn, path in own.items():
        if modules.get(qn) != path:
            modules[qn] = path


def _hand_back_definitions(parts: PythonIndexParts, into: PythonTables) -> None:
    """Hold the engine's definitions, with the module of each class, in place
    of what the files' places and the read-back registered, where any of them
    is named otherwise."""
    registry = into.registry
    unread = frozenset(parts.unreadable)
    # A class named `__Base` is one of them too (`names_under`).
    under_unread = {
        qn
        for module_qn, path in into.definitions.module_qn_to_file_path.items()
        if unread and _path_of(path, into) in unread
        for qn in registry.names_under(module_qn)
    }
    owned = {
        qn: label
        for qn, label in registry.items()
        if registry.language_of(qn) == cs.SupportedLanguage.PYTHON
        and qn not in under_unread
    }
    named = {found.qualified_name: found.label for found in parts.definitions}
    class_owners = into.definitions.class_owner_module
    if owned != named:
        logger.debug(
            ls.PYTHON_ENGINE_DEFINITIONS_REPLACED.format(
                gone=len(owned.keys() - named.keys()),
                new=len(named.keys() - owned.keys()),
            )
        )
        registry.replace_definitions(
            owned.keys(),
            parts.definitions,
            into.held,
            languages=[cs.SupportedLanguage.PYTHON] * len(parts.definitions),
        )
        for qn in owned.keys() - named.keys():
            class_owners.pop(qn, None)
    for file, defined in _by_file(parts):
        for found in defined:
            if found.placed.label == NodeType.CLASS:
                class_owners[found.placed.qualified_name] = file.module_qn


def _path_of(path: Path, into: PythonTables) -> str:
    if not path.is_relative_to(into.repo_path):
        return path.as_posix()
    return path.relative_to(into.repo_path).as_posix()


def _hand_back_locations(
    module_qn: str, defined: list[_Definition], definitions: DefinitionProcessor
) -> None:
    held = definitions.function_locations
    held.drop_module(module_qn)
    for placed, _ in defined:
        if placed.label != NodeType.CLASS:
            held[(module_qn, placed.line, placed.column)] = _location(
                placed.label,
                placed.qualified_name,
                placed.natural,
                placed.name,
                placed.line,
                placed.column,
            )


def _strings(value: PropertyValue) -> list[str]:
    return [*map(str, value)] if isinstance(value, list) else []


def _mark(row: GoDefinitionRow, registry: FunctionRegistryTrie) -> None:
    """Mark a class or a method in the registry as pass 2 marks it when it
    registers it, and a method that stage 6 finds read as an attribute."""
    qualified_name, properties = row.qualified_name, row.properties
    if row.label == cs.NodeLabel.CLASS:
        registry.set_non_method_members(
            qualified_name, _strings(properties.get(cs.KEY_NON_METHOD_MEMBERS))
        )
        return
    if row.label != cs.NodeLabel.METHOD:
        return
    if properties.get(cs.KEY_IS_PROPERTY):
        registry.mark_property(qualified_name)
    if decorators := _strings(properties.get(cs.KEY_DECORATORS)):
        registry.mark_python_accessor(qualified_name, decorators)
        if is_stored_abstract_member(decorators, [], cs.SupportedLanguage.PYTHON):
            registry.mark_abstract(qualified_name)
    owner = qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[0]
    for alias in _strings(properties.get(cs.KEY_MEMBER_ALIASES)):
        registry.add_member_alias(f"{owner}{cs.SEPARATOR_DOT}{alias}", qualified_name)


def _hand_back_bases(
    module_qn: str,
    defined: list[_Definition],
    bases: Mapping[str, list[PythonBase]],
    definitions: DefinitionProcessor,
) -> None:
    """A re-parsed file's classes' bases as its class pass names them, each
    with the edge pass 2 defers until every class is registered
    (`create_class_relationships`)."""
    for placed, _ in defined:
        if placed.label != NodeType.CLASS:
            continue
        child = placed.qualified_name
        found = bases.get(child, [])
        definitions.class_inheritance[child] = [base.deferred for base in found]
        definitions.deferred_inherits.extend(
            DeferredInherit(
                rel_type=cs.RelationshipType.INHERITS,
                child_qn=child,
                parent_qn=base.deferred,
                module_qn=module_qn,
                base_index=base.base_index,
                language=cs.SupportedLanguage.PYTHON,
                child_label=cs.NodeLabel.CLASS.value,
                site=base.site,
            )
            for base in found
        )


def _queue_handlers(
    module_qn: str, defined: list[_Definition], definitions: DefinitionProcessor
) -> None:
    """Queue the route handlers a re-parsed file's definitions are, by the
    decorators on their rows, as the function and class passes do."""
    for _, row in defined:
        if row.label != cs.NodeLabel.CLASS:
            queue_endpoints(
                definitions.pending_endpoints,
                row.label,
                row.qualified_name,
                row.properties.get(cs.KEY_DECORATORS),
                module_qn,
            )
