"""The Rust engine's Go, while its port is under way (docs/reports/
PHASE3_GO.md, sections 3 and 10).

Step 4 of phase 3 moves Go's definitions: the engine reads every Go file of
a run on its pool (`rust/cgr_graph_rs/src/engine/go`), registers what pass
2 registers from each, in walk order and by the definition processor's
rules, and places the receiver methods as stage 6 does. A run whose
selection puts Go on Rust, which only a preview can
(`index_engine.PREVIEW`), takes the engine's index in place of what
Python's passes registered for Go (`hand_back`): the modules, the
definitions and the names they are found by, the imports, each type's
parents, and Go's own tables (package clauses, method signatures, free
functions' first results, build constraints). Everything after reads it:
the interface link, the call pass and the project index hand-off, whose Go
lines are then the engine's.

Python's passes still run for Go and still write its rows, until the
engine writes them (step 7). Only a full build hands back: an incremental
run's registries hold what Python read back from the graph, which the
engine's re-read replaces with its own change detection (step 8). With no
preview nothing here runs.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from . import logs as ls
from .engine_frame import GoModulePath, ModuleClaim, RawGoConstraint
from .function_registry import FunctionRegistryTrie
from .language_spec import get_language_for_extension
from .parsers.go.builds import Expr, GoBuilds
from .parsers.go.interfaces import GoMethodSpec, GoSignature
from .parsers.import_processor import ImportProcessor
from .types_defs import (
    EngineDefinition,
    FunctionLocations,
    GoIndexParts,
    HeldName,
    NodeType,
)


class GoRegistries(NamedTuple):
    """The registries a run fills for Go, which the hand-back writes into:
    the module map, the definition registry (with its simple names), the
    import processor's maps, each class's parents, and Go's own tables; and
    the records of which module declared each type (`class_owners`) and
    where each function and method registered (`locations`), which say what
    Go's files registered."""

    modules: MutableMapping[str, Path]
    registry: FunctionRegistryTrie
    import_processor: ImportProcessor
    parents: MutableMapping[str, list[str]]
    packages: MutableMapping[str, str]
    methods: MutableMapping[str, GoMethodSpec]
    return_types: MutableMapping[str, str]
    builds: GoBuilds
    class_owners: Mapping[str, str]
    locations: FunctionLocations


def _expr(raw: RawGoConstraint) -> Expr:
    op, name, parts, size, depth = raw
    return Expr(op, name, tuple(_expr(part) for part in parts), size, depth)


def go_index(
    repo_path: Path,
    project_name: str,
    files: Mapping[str, Path],
    claims: list[ModuleClaim],
    module_paths: list[GoModulePath],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    held: Sequence[HeldName] = (),
) -> GoIndexParts:
    """The engine's index of a run's files for Go: `claims` are every file
    the run parses, in walk order, and `files` the walk's path of each, by
    its path from the root; `held` the names other languages' definitions
    hold, which Go's are named around (`held_names`). Raises `RuntimeError`
    when the extension holds no Go engine, and `ValueError` where Python
    raises on a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_GO_INDEX):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    modules, definitions, parents, imports, packages, methods, results, builds = (
        made.go_index(
            repo_path,
            project_name,
            naming,
            claims,
            engine_frame.DOT_SUFFIX,
            module_paths,
            exclude,
            unignore,
            [
                (name.qualified_name, name.natural, name.line, name.column, name.origin)
                for name in held
            ],
        )
    )
    taken = [
        EngineDefinition(
            qn,
            natural,
            NodeType(label),
            name,
            line,
            column,
            # Python's origin is the file's path as the walk spells it.
            None if origin is None else str(files.get(origin, repo_path / origin)),
        )
        for qn, natural, label, name, line, column, origin in definitions
    ]
    registered = {definition.qualified_name for definition in taken}
    return GoIndexParts(
        modules={qn: files.get(rel, repo_path / rel) for qn, rel in modules},
        definitions=taken,
        parents=dict(parents),
        imports={qn: dict(pairs) for qn, pairs in imports},
        packages=dict(packages),
        methods={
            qn: GoMethodSpec(GoSignature(tuple(params), tuple(results)), package, file)
            for qn, params, results, package, file in methods
            if qn in registered
        },
        return_types={qn: kind for qn, kind in results if qn in registered},
        builds={rel: _expr(raw) for rel, raw in builds},
        held=tuple(held),
    )


def _declared_in(into: GoRegistries, go_modules: Collection[str]) -> set[str]:
    """What Go's files registered, by the module each definition was declared
    in as the passes record it: a type's owner, and the module each function
    and method registered its location under (a receiver or interface method
    its name's). Not by the qualified name: a C# class `proj.Core.Util.Helper`
    of `namespace Util` in `Core.cs` extends Go's module `proj.Core.Util`
    (`Core/Util.go`), and is C#'s all the same."""
    declared = {qn for qn, module in into.class_owners.items() if module in go_modules}
    declared.update(
        location.qualified_name
        for (module, _line, _column), location in into.locations.items()
        if module in go_modules
    )
    return declared


def _go_modules(into: GoRegistries) -> set[str]:
    return {
        qn
        for qn, path in into.modules.items()
        if get_language_for_extension(path.suffix) == cs.SupportedLanguage.GO
    }


def held_names(into: GoRegistries) -> list[HeldName]:
    """The names other languages' definitions hold under a Go module's
    name, which the engine must name Go's around as pass 2 does: Python
    registers every language in one registry, so a C# class
    `proj.Core.Util.Helper` of `namespace Util` in `Core.cs` leaves Go's
    `func Helper` of `Core/Util.go` its `@line` (#3944 review). Only a name
    under a Go module's can be one a Go definition asks for."""
    go_modules = _go_modules(into)
    declared = _declared_in(into, go_modules)
    under = {
        qn
        for module_qn in go_modules
        for qn, _label in into.registry.find_with_prefix(module_qn)
        if qn not in declared
    }
    return [into.registry.held_name(qn) for qn in sorted(under)]


def _replace_in_place[V](
    held: MutableMapping[str, V], stale: Iterable[str], fresh: Mapping[str, V]
) -> None:
    # A key both hold keeps its place: later passes read some of these maps
    # in order, and an index the engine agrees with must change nothing.
    for key in [key for key in stale if key not in fresh]:
        held.pop(key, None)
    held.update(fresh)


def hand_back(parts: GoIndexParts, into: GoRegistries) -> None:
    """Write the engine's index for Go into a run's registries, in place of
    what Python's passes registered for Go's files."""
    go_modules = _go_modules(into)
    declared = _declared_in(into, go_modules)
    owned = {qn for qn, _label in into.registry.items() if qn in declared}
    owned_parents = [qn for qn in into.parents if qn in declared]
    _replace_in_place(into.modules, go_modules, parts.modules)
    into.registry.replace_definitions(owned, parts.definitions, parts.held)
    imports = into.import_processor
    for module_qn in go_modules - parts.modules.keys():
        imports.import_mapping.pop(module_qn, None)
    for module_qn, mapping in parts.imports.items():
        held = imports.import_mapping.setdefault(module_qn, {})
        held.clear()
        held.update(mapping)
    # Stage 6 points every map at its own language's modules first; the
    # engine's maps are as pass 2 wrote them, so they are pointed now.
    siblings = imports.stem_sibling_modules(into.modules)
    for importer in parts.imports:
        imports.point_module_imports_at_own_language_siblings(
            importer, into.modules, siblings
        )
    _replace_in_place(
        into.parents,
        owned_parents,
        {qn: list(found) for qn, found in parts.parents.items()},
    )
    _replace_in_place(into.packages, list(into.packages), parts.packages)
    _replace_in_place(into.methods, list(into.methods), parts.methods)
    _replace_in_place(into.return_types, list(into.return_types), parts.return_types)
    for rel_path, constraint in parts.builds.items():
        into.builds.adopt(rel_path, constraint)
    logger.debug(
        ls.GO_ENGINE_HANDED_BACK.format(
            modules=len(parts.modules), definitions=len(parts.definitions)
        )
    )
