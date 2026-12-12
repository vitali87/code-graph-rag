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

Step 6 moves Go's interfaces: the engine keeps the index it read
(`GoEngineIndex.held`) until stage 6, where it joins the pairs the type
checker proved by their declaring positions and runs the interface link
(`go_link`): each interface's embeds, the method sets, the implementations
matched by name, the overrides, the links between the declarations one
interface's method set joins, the builds each pair holds in and
`implementers_unknown`. The run writes the link's rows in place of the ones
Python's join and link wrote, and takes its tables in place of theirs
(`hand_back_link`), which the call pass and the project index hand-off then
read.

Step 7 moves Go's calls: the engine keeps the linked index until stage 7,
where it parses each Go file again on its pool and walks its calls as
`process_calls_in_file` walks a Go file (`go_calls`): the caller's local
types, each call's name resolved as `CallResolver` resolves it, the type
checker's exact and external sites (`GoCallFacts`), and the CALLS,
INSTANTIATES and REFERENCES rows in the order Python writes them, with the
callable flow's finalize after every file. The run writes those rows, and
records the names they left unresolved, in place of Python's call pass,
which walks no Go file then (`hand_back_calls`).

Step 8 moves Go's incremental runs and the watcher: an incremental run and
a re-ingest take the engine's index, link and calls as a full build does.
The engine reads every walked Go file on every run, so nothing of Go is
read back from the graph (`GraphUpdater._go_read_back`): its index on a
sync is a fresh index's, and its rows are written for the re-parsed files
alone. The files a sync re-parses beside each Go file it re-parses or
deletes are the engine's (`go_package_siblings`), and the run's file plan
names them as dependents: a changed file's whole folder, and an unchanged
one's method owners, from the pairs Python reads in the graph (#3781).

Step 9 gives the I/O group its view of Go: with the `io` capture group on,
the engine's call pass also lists each Go caller where Python's call pass
would reach it, with its local types, its parameter slots and the callee of
each call under it (`GoCaller`), and Python's I/O access, RPC exposure and
flow walks run on those callers (parsers/engine_io_view.py). Python's call
pass then walks no Go file and reads nothing of Go back, whatever the
groups; under the preview, Python parses Go with the grammar the extension
compiles, as the engine does (crate_grammars.py).

Python's pass 2 still writes Go's definition rows and its IMPORTS rows from
the engine's index, and the shared type-edge pass and the I/O group's walks
still read Go's trees in Python. The engine can already read those rows'
properties: asked with `definition_props`, `go_index` reads each Go file for
what pass 2 writes on its Module node and on each definition's, keyed by the
names the fold gave them (`go_definition_props`), which nothing writes yet.
Only with a `[[string_calls]]` dispatcher declared does Python's call pass
walk Go too, and read Go's tables back on a sync. With no preview nothing
here runs.
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from . import logs as ls
from .engine_frame import (
    GoIndexHandle,
    GoModulePath,
    ModuleClaim,
    RawGoCaller,
    RawGoConstraint,
)
from .function_registry import FunctionRegistryTrie
from .language_spec import get_language_for_extension
from .parsers.frontends.protocol import ImplementsPair, ResolvedCallSite
from .parsers.go.builds import Expr, GoBuilds
from .parsers.go.interfaces import GoInterfaceDecl, GoMethodSpec, GoSignature
from .parsers.import_processor import ImportProcessor
from .parsers.native_trees import rules as tree_rules
from .services import IngestorProtocol
from .types_defs import (
    EngineDefinition,
    FunctionLocations,
    GoCaller,
    GoCallParts,
    GoCallRow,
    GoDefinitionFile,
    GoDefinitionRow,
    GoFileCalls,
    GoIndexParts,
    GoLinkParts,
    HeldName,
    NodeType,
    PropertyDict,
)


class GoRegistries(NamedTuple):
    """The registries a run fills for Go, which the hand-back writes into:
    the module map, the definition registry (with its simple names), the
    import processor's maps, each class's parents, and Go's own tables; and
    the records of which module declared each type (`class_owners`), where
    each function and method registered (`locations`) and which file each
    definition an incremental run read back from the graph was declared in
    (`read_back`), which say what Go's files registered."""

    modules: MutableMapping[str, Path]
    registry: FunctionRegistryTrie
    import_processor: ImportProcessor
    parents: MutableMapping[str, list[str]]
    packages: MutableMapping[str, str]
    methods: MutableMapping[str, GoMethodSpec]
    return_types: MutableMapping[str, str]
    builds: GoBuilds
    interfaces: MutableMapping[str, GoInterfaceDecl]
    class_owners: Mapping[str, str]
    locations: FunctionLocations
    read_back: Mapping[str, str]


class GoEngineIndex(NamedTuple):
    """What the engine reads for Go at stage 6: its index as Python's
    registries take it, and the index itself, held for the link."""

    parts: GoIndexParts
    held: GoIndexHandle


class GoFacts(NamedTuple):
    """The type checker's facts the join and the link read, as the
    definition processor holds them: each proven pair by its two declaring
    positions, the module roots it analysed, the files it type-checked and
    the declarations it compared."""

    implements: Iterable[ImplementsPair]
    analysed_roots: Iterable[str]
    checked_files: Iterable[str]
    compared_types: Iterable[tuple[str, int, int]]


# Swaps one source's Go (interface, implementer) pairs in the implementers
# map for this pass's, keeping the other source's
# (`GoInterfaceMixin.replace_go_implementers`).
type ReplaceImplementers = Callable[
    [set[tuple[str, str]], list[tuple[str, str]], set[tuple[str, str]]], None
]


class GoLinkRegistries(NamedTuple):
    """The registries the join and the link fill, which the call resolver
    holds by reference and so are refilled in place: the implementers of
    each interface and its swap, the proven and guessed pairs, each
    interface's parents, the builds of each pair, the predeclared names
    each package declares, the build variants' methods, the interfaces
    declared per build, and the interfaces pass 2 parsed, which the link
    consumes."""

    replace_implementers: ReplaceImplementers
    proven: set[tuple[str, str]]
    guessed: set[tuple[str, str]]
    parents: MutableMapping[str, list[str]]
    pair_builds: MutableMapping[tuple[str, str], Expr]
    shadows: MutableMapping[str, frozenset[str]]
    variant_methods: MutableMapping[str, dict[str, list[str]]]
    declaration_variants: MutableMapping[str, tuple[str, ...]]
    parsed: MutableMapping[str, str]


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
    definition_props: bool = False,
) -> GoEngineIndex:
    """The engine's index of a run's files for Go: `claims` are every file
    the run parses, in walk order, and `files` the walk's path of each, by
    its path from the root; `held` the names other languages' definitions
    hold, which Go's are named around (`held_names`). The Go files it could
    not read are named in `GoIndexParts.unreadable`. With
    `definition_props`, each Go file is also read for its node rows, which
    `go_definition_props` hands back from the index. Raises `RuntimeError`
    when the extension holds no Go engine, and `ValueError` where Python
    raises on a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if (
        made is None
        or naming is None
        or not hasattr(made, cs.EG_RUST_GO_INDEX)
        or not hasattr(made, cs.EG_RUST_GO_LINK)
    ):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    (
        modules,
        definitions,
        parents,
        imports,
        packages,
        methods,
        results,
        builds,
        interfaces,
        unreadable,
        handle,
    ) = made.go_index(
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
        rules=tree_rules() if definition_props else None,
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
    parts = GoIndexParts(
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
        interfaces={
            qn: GoInterfaceDecl(tuple(embeds), package, file)
            for qn, embeds, package, file in interfaces
        },
        held=tuple(held),
        unreadable=tuple(unreadable),
    )
    return GoEngineIndex(parts, handle)


def go_definition_props(
    held: GoIndexHandle, paths: Sequence[str]
) -> list[GoDefinitionFile]:
    """Each Go file of `paths` (from the root) with the node rows the engine
    read for it (`go_index` with `definition_props`): its Module's, its
    definitions' in registration order and its receiver methods', each with
    the properties pass 2 writes on that node but the file's path; none for
    a file the index did not read. Raises `RuntimeError` when the extension
    reads no such rows, or the index was read without asking for them."""
    if not hasattr(held, cs.EG_RUST_GO_DEFINITION_PROPS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return [
        GoDefinitionFile(
            path,
            [
                GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))
                for label, qualified_name, properties in rows
            ],
        )
        for path, rows in held.go_definition_props(list(paths))
    ]


def go_package_siblings(
    changed: Iterable[str],
    walked: Iterable[str],
    reparsed: Iterable[str] = (),
    owners: Iterable[tuple[str, str]] = (),
) -> list[str]:
    """Go's same-folder rule on the engine: the walked files a sync re-parses
    as dependents beside its Go files, sorted, each by its path from the
    root, as `walked`, the run's files, are. A Go file of `changed`, whose
    source changed, which is new or which is gone, brings every Go file of
    its folder. A Go file of `reparsed`, the files the sync re-parses, brings
    the owner of each of its `(member, owner)` pairs in `owners`: the files
    declaring the types its methods hang off, as the graph holds them
    (issue #3781). Raises `RuntimeError` when the extension holds no Go
    engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_GO_SIBLINGS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return made.go_package_siblings(
        sorted(set(changed)), sorted(set(reparsed)), sorted(set(owners)), list(walked)
    )


def go_link(
    held: GoIndexHandle,
    imports: Mapping[str, Mapping[str, str]],
    others: Sequence[tuple[str, str]],
    facts: GoFacts,
) -> GoLinkParts:
    """The engine's join and interface link over the index it read for a
    run (`held`), at stage 6: `imports` are the Go modules' import maps as
    the run holds them then, `others` what other languages hold under the
    Go modules' names (`other_definitions`), and `facts` the type
    checker's. Raises `RuntimeError` when the extension holds no Go
    engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_GO_LINK):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    (
        relationships,
        nodes,
        proven,
        guessed,
        parents,
        pair_builds,
        shadows,
        variant_methods,
        declaration_variants,
    ) = made.go_link(
        held,
        [(module_qn, list(mapping.items())) for module_qn, mapping in imports.items()],
        others,
        [
            (
                (pair.impl_file, pair.impl_line, pair.impl_col),
                (pair.iface_file, pair.iface_line, pair.iface_col),
            )
            for pair in facts.implements
        ],
        sorted(facts.analysed_roots),
        sorted(facts.checked_files),
        sorted(facts.compared_types),
    )
    return GoLinkParts(
        relationships=relationships,
        nodes=nodes,
        proven=proven,
        guessed=guessed,
        parents=dict(parents),
        pair_builds={pair: _expr(raw) for pair, raw in pair_builds},
        shadows={scope: frozenset(names) for scope, names in shadows},
        variant_methods={
            type_qn: {name: list(qns) for name, qns in methods}
            for type_qn, methods in variant_methods
        },
        declaration_variants={qn: tuple(group) for qn, group in declaration_variants},
    )


class GoCallFacts(NamedTuple):
    """The type checker's facts the call pass reads, as the definition
    processor holds them: each exact call site and its declared target,
    each site it proved leaves the module, and the files it checked."""

    call_sites: Mapping[tuple[str, int, int, str], ResolvedCallSite]
    external_sites: Collection[tuple[str, int, int, str]]
    checked_files: Collection[str]


def _caller(path: str, raw: RawGoCaller) -> GoCaller:
    kind, start, end, qn, label, class_context, local_types, slots, callees = raw
    names, variadic = slots
    return GoCaller(
        kind=kind,
        start_byte=start,
        end_byte=end,
        qualified_name=qn,
        label=label,
        class_context=class_context,
        local_types=dict(local_types),
        parameter_slots=(list(names), variadic),
        callees={
            (path, line, col, name): (
                None if callee is None else (NodeType(callee[0]), callee[1]),
                cs.EdgeResolution(verdict),
            )
            for (line, col, name), callee, verdict in callees
        },
    )


def go_calls(
    held: GoIndexHandle, paths: Sequence[str], facts: GoCallFacts, io: bool = False
) -> GoCallParts:
    """The engine's call pass over the index it read and linked for a run
    (`held`), at stage 7: `paths` are the run's Go files from the root, in
    walk order, and `facts` the type checker's. The engine reads each file
    again; those it no longer can come back in `unreadable`. With `io`, each
    file's callers as the I/O group's walks read them
    (docs/reports/PHASE3_GO.md, section 5). Raises `RuntimeError` when the
    extension holds no Go call pass."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_GO_CALLS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    files, flow_rows, unreadable = made.go_calls(
        held,
        list(paths),
        [
            (*key, site.target_file, site.target_line, site.target_col)
            for key, site in facts.call_sites.items()
        ],
        sorted(facts.external_sites),
        sorted(facts.checked_files),
        io,
    )
    return GoCallParts(
        files=[
            GoFileCalls(
                path,
                module_qn,
                rows,
                unresolved,
                [_caller(path, raw) for raw in callers],
            )
            for path, module_qn, rows, unresolved, callers in files
        ],
        flow_rows=flow_rows,
        unreadable=unreadable,
    )


def _write_call_rows(rows: Iterable[GoCallRow], sink: IngestorProtocol) -> int:
    written = 0
    for start_label, start, rel_type, end_label, end, properties in rows:
        held: PropertyDict = dict(properties)
        # The verdict as the call processor holds it.
        verdict = held.get(cs.KEY_RESOLUTION)
        if isinstance(verdict, str):
            held[cs.KEY_RESOLUTION] = cs.EdgeResolution(verdict)
        sink.ensure_relationship_batch(
            (cs.NodeLabel(start_label), cs.KEY_QUALIFIED_NAME, start),
            cs.RelationshipType(rel_type),
            (cs.NodeLabel(end_label), cs.KEY_QUALIFIED_NAME, end),
            # By keyword, as the call processor writes them.
            properties=held,
        )
        written += 1
    return written


def hand_back_calls(
    found: GoCallParts,
    unresolved: MutableMapping[str, set[str]],
    sink: IngestorProtocol,
) -> None:
    """Write the engine's call pass into a run: each file's rows through
    `sink`, file by file in walk order and each file's in the order Python's
    call pass wrote them, then the callable flow's, and the names each
    file's calls left unresolved beside those the run recorded for its
    module."""
    relationships = 0
    for file in found.files:
        relationships += _write_call_rows(file.rows, sink)
        if file.unresolved:
            unresolved.setdefault(file.module_qn, set()).update(file.unresolved)
    relationships += _write_call_rows(found.flow_rows, sink)
    logger.debug(
        ls.GO_ENGINE_CALLED.format(files=len(found.files), relationships=relationships)
    )


def _refill[K, V](held: MutableMapping[K, V], fresh: Mapping[K, V]) -> None:
    # In place: the call resolver holds the map.
    held.clear()
    held.update(fresh)


def hand_back_link(
    link: GoLinkParts, into: GoLinkRegistries, sink: IngestorProtocol
) -> None:
    """Write the engine's join and link into a run: their rows through
    `sink`, in the order Python's join and link wrote them, and their tables
    in place of what those would have filled."""
    for start_label, start, rel_type, end_label, end, properties in link.relationships:
        source = (cs.NodeLabel(start_label), cs.KEY_QUALIFIED_NAME, start)
        target = (cs.NodeLabel(end_label), cs.KEY_QUALIFIED_NAME, end)
        relationship = cs.RelationshipType(rel_type)
        if properties is None:
            sink.ensure_relationship_batch(source, relationship, target)
        else:
            written: PropertyDict = dict(properties)
            sink.ensure_relationship_batch(source, relationship, target, written)
    for label, properties in link.nodes:
        sink.ensure_node_batch(cs.NodeLabel(label), dict(properties))
    # As Python's join swaps the proven pairs, then its link the guessed.
    into.replace_implementers(into.proven, list(link.proven), into.guessed)
    into.replace_implementers(into.guessed, list(link.guessed), into.proven)
    into.parents.update(link.parents)
    _refill(into.pair_builds, link.pair_builds)
    _refill(into.shadows, link.shadows)
    _refill(into.variant_methods, link.variant_methods)
    _refill(into.declaration_variants, link.declaration_variants)
    into.parsed.clear()
    if link.proven:
        logger.info(ls.GO_FRONTEND_IMPLEMENTS_JOINED.format(count=len(link.proven)))
    if link.guessed:
        logger.info(ls.GO_IMPLICIT_IMPLEMENTS_LINKED.format(count=len(link.guessed)))
    logger.debug(
        ls.GO_ENGINE_LINKED.format(
            relationships=len(link.relationships), interfaces=len(link.nodes)
        )
    )


def _declared_in(into: GoRegistries, go_modules: Collection[str]) -> set[str]:
    """What Go's files registered, by the module each definition was declared
    in as the passes record it: a type's owner, and the module each function
    and method registered its location under (a receiver or interface method
    its name's), and on an incremental run every definition read back for a
    Go file: a sync re-parses some of Go's files, and the rest of Go's
    definitions are in the registry as the graph held them, Go's all the
    same. Not by the qualified name: a C# class `proj.Core.Util.Helper` of
    `namespace Util` in `Core.cs` extends Go's module `proj.Core.Util`
    (`Core/Util.go`), and is C#'s all the same."""
    declared = {qn for qn, module in into.class_owners.items() if module in go_modules}
    declared.update(
        location.qualified_name
        for (module, _line, _column), location in into.locations.items()
        if module in go_modules
    )
    declared.update(
        qn for qn, path in into.read_back.items() if path.endswith(cs.EXT_GO)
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


def other_definitions(into: GoRegistries) -> list[tuple[str, str]]:
    """What other languages hold under a Go module's name, each `(qualified
    name, label)`, as the run's registry holds it at stage 6. Python's link
    and call pass find a definition by name and read its label in that one
    registry, so a C# class `proj.Core.Util.Reader` of `namespace Util` in
    `Core.cs` is a declaration of Go's package of `Core/Util.go` to them: an
    embed `Reader` there means it as well as Go's own, and a call `Reader()`
    in `Core/Util.go` names it. The engine takes them in (`link::Others`)
    and drops any it registered itself."""
    go_modules = _go_modules(into)
    declared = _declared_in(into, go_modules)
    return [
        (qn, label)
        for module_qn in sorted(go_modules)
        for qn, label in into.registry.find_with_prefix(module_qn)
        if qn not in declared
    ]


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
    # Go's own, as Python's pass would have recorded them (issue #3954).
    with into.registry.in_language(cs.SupportedLanguage.GO):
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
    _replace_in_place(into.interfaces, list(into.interfaces), parts.interfaces)
    for rel_path, constraint in parts.builds.items():
        into.builds.adopt(rel_path, constraint)
    logger.debug(
        ls.GO_ENGINE_HANDED_BACK.format(
            modules=len(parts.modules), definitions=len(parts.definitions)
        )
    )
