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

Then the engine writes Go's definition rows: asked with `definition_props`,
`go_index` reads each Go file the run re-parses for what pass 2 writes on its
Module node and on each definition's, keyed by the names the fold gave them,
and for what contains each of them (`go_definition_rows`): the Module's
CONTAINS_MODULE, the DEFINES and DEFINES_METHOD pass 2 writes at once, and
those stage 6 resolves for receiver methods and for what a function or method
declares inside it. The run writes those rows at stage 6, once the index is
handed back, with the properties that are the file's rather than its source's
(`write_definition_rows`), in place of Python's. Python's pass 2 still runs
for Go, for the registries and tables it records, so the run's sink holds back
what it writes for a Go file and its receiver methods (`GoRowsGate`) and lets
through, once the engine's rows are written, all but what those replace; a run
that stops before then writes Python's own. The I/O group's walks still read
Go's trees in Python.

Then the engine supplies the rest of what pass 2 and stage 6 hand on for a Go
file (`go_definition_facts`): each function's and method's type facts with
their annotations' spans, each import's IMPORTS entry with its site and alias,
and, with the `parameters` and `fields` capture groups on, each callable's
Parameter rows and each struct's Field rows with the types they declare. The
rows go out with the definitions' (`write_definition_rows`), and the gate drops
Python's (`GoRowsGate.release` with `members`). The rest are what the shared
passes after stage 6 read (`emit_type_edges`, `emit_of_type_edges`,
`flush_deferred_import_edges`), which stay Python's: while pass 2 still runs
for Go, `GoFactsGate` takes out of the run's lists what it queues for a Go file
and its receiver methods, and puts the engine's in its place, so each list
holds the same entries in the same order as with Go on Python.

Then pass 2 stops reading Go wherever the engine's facts are the run's: the
engine reads the run's Go files on its pool before pass 2 (`go_read`), and
each Go file's place in pass 2 registers its module and its definitions from
that read as pass 2 would (`register_slot`), so a file of another language
walked after it names its own as it does with Go on Python (#3944). Stage 6
places no receiver method, and the engine's fold takes the same read with the
names other languages hold (`go_index` with `read`), so the run reads each Go
file once; the hand-back also writes what pass 2 and stage 6 recorded of Go's
definitions besides the registry (`hand_back_records`). The gates keep each
file's place in the run's lists and stream, which hold nothing of Python's
for Go then. With one read, its rows agree with its index, link and calls,
and are written whatever the bytes the run's own read hashed: a file read
apart from those is read again by the next run.

A single file's run reads its target and the Go files the graph holds, as what
its calls and types name is in those (`GraphUpdater._go_engine_walk`), and
writes the target's rows. A `[[string_calls]]` dispatcher's strings are the
engine's to read too (`string_call_names`), so no run of Go on Rust leaves any
of its passes to Python.
"""

from __future__ import annotations

import sys
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, NamedTuple, overload

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from . import logs as ls
from .capture import CaptureSelection
from .engine_frame import (
    GoIndexHandle,
    GoModulePath,
    GoPosition,
    GoReadHandle,
    ModuleClaim,
    RawGoCaller,
    RawGoConstraint,
    RawGoDefinitionLink,
    RawGoDefinitionRow,
    RawGoImport,
    RawGoMemberType,
    RawGoSlotDefinition,
    RawGoSpan,
    RawGoTypeFact,
    RawNodeId,
)
from .function_registry import FunctionRegistryTrie
from .language_spec import get_language_for_extension
from .parsers.field_nodes import PendingFieldType
from .parsers.frontends.protocol import ImplementsPair, ResolvedCallSite
from .parsers.go.builds import Expr, GoBuilds
from .parsers.go.interfaces import GoInterfaceDecl, GoMethodSpec, GoSignature
from .parsers.import_processor import ImportProcessor
from .parsers.native_trees import rules as tree_rules
from .parsers.parameter_nodes import PendingParameterType
from .parsers.string_call import StringCallSpec
from .services import FilteringIngestor, IngestorProtocol
from .types_defs import (
    AnnotationSpan,
    DeferredImportEdge,
    EngineDefinition,
    FunctionLocation,
    FunctionLocations,
    GoCaller,
    GoCallParts,
    GoCallRow,
    GoDefinitionFile,
    GoDefinitionLink,
    GoDefinitionRow,
    GoDefinitionRows,
    GoFileCalls,
    GoFileProps,
    GoFlowScan,
    GoIndexParts,
    GoLinkParts,
    HeldName,
    NodeIdentifier,
    NodeType,
    PendingTypeFact,
    PropertyDict,
    PropertyValue,
    SimpleNameLookup,
)
from .utils import qn_markers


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
    positions, the module roots it analysed, the files it type-checked, the
    declarations it compared and the pairs across two modules it refused."""

    implements: Iterable[ImplementsPair]
    analysed_roots: Iterable[str]
    checked_files: Iterable[str]
    compared_types: Iterable[tuple[str, int, int]]
    refuted: Iterable[ImplementsPair] = ()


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
    rows_paths: Collection[str] | None = None,
    parameters: bool = False,
    fields: bool = False,
    read: GoReadHandle | None = None,
) -> GoEngineIndex:
    """The engine's index of a run's files for Go: `claims` are every file
    the run parses, in walk order, and `files` the walk's path of each, by
    its path from the root; `held` the names other languages' definitions
    hold, which Go's are named around (`held_names`). The Go files it could
    not read are named in `GoIndexParts.unreadable`. With
    `definition_props`, each Go file is also read for its node rows, which
    `go_definition_props` and `go_definition_rows` hand back from the index:
    only those of `rows_paths` (from the root), when given; and for what its
    pass 2 queues for after stage 6, which `go_definition_facts` hands back.
    `parameters` and `fields`, the capture groups on, add each callable's
    parameters and each struct's fields to those rows and facts. With
    `read`, the files `go_read` read before pass 2 are folded, read with the
    same `definition_props`, `rows_paths`, `parameters` and `fields`, and
    only a Go file it does not hold is read now. Raises `RuntimeError` when
    the extension holds no Go engine, and `ValueError` where Python raises on
    a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if (
        made is None
        or naming is None
        or not hasattr(made, "go_index")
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
        rows_paths=None if rows_paths is None else sorted(rows_paths),
        members=(parameters, fields),
        read=read,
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


def go_read(
    repo_path: Path,
    paths: Sequence[str],
    definition_props: bool = False,
    rows_paths: Collection[str] | None = None,
    parameters: bool = False,
    fields: bool = False,
    constants: bool = False,
) -> GoReadHandle:
    """The run's Go files of `paths` (from the root, in walk order) read and
    extracted on the engine's pool before pass 2, for `go_index` to fold at
    stage 6 (`read`): with `definition_props`, those of `rows_paths` (every
    one when it is None) read for their rows too, and with `parameters` and
    `fields` for their members'. Meanwhile it says what pass 2 registers of
    each (`go_slot_definitions`). Raises `RuntimeError` when the extension
    reads no Go files ahead of its index."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_GO_READ):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return made.go_read(
        repo_path,
        list(paths),
        rules=tree_rules() if definition_props else None,
        rows_paths=None if rows_paths is None else sorted(rows_paths),
        members=(parameters, fields),
        constant_limit=cs.CONSTANT_VALUE_MAX_CHARS if constants else None,
    )


class GoSlotDefinition(NamedTuple):
    """A definition pass 2 registers of a Go file, as the engine read it:
    its name, the scope parts between what contains it and it, its label,
    where it starts (line from 1, byte column from 0), the place of the
    earlier definition of the file that contains it (None for the module),
    and whether another file may declare its natural name again
    (`register_unique_qn`'s `origin`)."""

    name: str
    scope: tuple[str, ...]
    label: NodeType
    line: int
    column: int
    container: int | None
    per_file: bool


def _slot_definition(raw: RawGoSlotDefinition) -> GoSlotDefinition:
    name, scope, label, line, column, container, per_file = raw
    return GoSlotDefinition(
        name, tuple(scope), NodeType(label), line, column, container, per_file
    )


def go_read_ahead_digests(
    read: GoReadHandle, paths: Sequence[str]
) -> dict[str, str | None]:
    """The md5 of the bytes `read` read of each Go file of `paths` (from the
    root), as the hash cache records one; None for a file it could not read,
    or does not hold."""
    return dict(zip(paths, read.go_digests(list(paths)), strict=True))


def go_slot_definitions(
    read: GoReadHandle, paths: Sequence[str]
) -> dict[str, list[GoSlotDefinition] | None]:
    """What pass 2 registers of each Go file of `paths` (from the root), in
    its order, as `read` holds it; None for a file it could not read or
    parse."""
    return {
        path: None if found is None else [_slot_definition(raw) for raw in found]
        for path, found in zip(paths, read.go_definitions(list(paths)), strict=True)
    }


class GoSlotRegistries(NamedTuple):
    """What a Go file's place in pass 2 registers into: the definition
    registry and its simple names, each function's and method's location,
    and the module each type was declared in."""

    registry: FunctionRegistryTrie
    simple_names: SimpleNameLookup
    locations: FunctionLocations
    class_owners: MutableMapping[str, str]


_CALLABLE_LABELS = frozenset({NodeType.FUNCTION, NodeType.METHOD})


def register_slot(
    module_qn: str,
    path: str,
    definitions: Sequence[GoSlotDefinition],
    into: GoSlotRegistries,
) -> list[str]:
    """Register a Go file's definitions as pass 2 does at its place in the
    walk, without parsing it again: each under its container's name, by
    `register_unique_qn`'s rules, in pass 2's order, found by its name, with
    where each function and method starts and the module each type was
    declared in. A file of another language walked after it meets these as
    it meets pass 2's, so it takes the same names (#3944). The engine's index
    takes their place at stage 6 (`hand_back`). Returns the names taken, in
    order."""
    registry = into.registry
    into.locations.drop_module(module_qn)
    names: list[str] = []
    for definition in definitions:
        container = (
            module_qn if definition.container is None else names[definition.container]
        )
        natural = cs.SEPARATOR_DOT.join((container, *definition.scope, definition.name))
        qn = registry.register_unique_qn(
            natural,
            definition.line,
            definition.column,
            origin=path if definition.per_file else None,
        )
        registry[qn] = definition.label
        into.simple_names[definition.name].add(qn)
        names.append(qn)
        if definition.label in _CALLABLE_LABELS:
            into.locations[(module_qn, definition.line, definition.column)] = (
                FunctionLocation(
                    label=definition.label.value,
                    qualified_name=qn,
                    container_qn=(None if definition.container is None else container),
                )
            )
        else:
            into.class_owners[qn] = module_qn
    return names


class GoRecords(NamedTuple):
    """What pass 2 and stage 6 record of Go's definitions besides the
    registry, which the hand-back writes into once pass 2 no longer reads
    Go: each function's and method's location, each single result's type
    name, each struct's fields and their types, and the registry, which
    marks each callable's invoked parameters."""

    locations: FunctionLocations
    return_types: MutableMapping[str, str]
    field_types: MutableMapping[str, dict[str, str]]
    struct_embeds: MutableMapping[str, tuple[str, ...]]
    registry: FunctionRegistryTrie


def hand_back_records(
    held: GoIndexHandle, go_modules: Collection[str], into: GoRecords
) -> None:
    """Write what the engine's index records of Go's definitions into a
    run's tables, in place of what pass 2 and stage 6 would have recorded:
    every Go module's locations are the engine's, and its results, fields
    and invoked parameters join the run's. Raises `RuntimeError` when the
    handle records none of them."""
    if not hasattr(held, cs.EG_RUST_GO_RECORDS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    locations, returns, fields, params, struct_embeds = held.go_records()
    for module_qn in go_modules:
        into.locations.drop_module(module_qn)
    for key, (label, qn, container) in locations:
        into.locations[key] = FunctionLocation(label, qn, container)
    into.return_types.update(returns)
    for qn, found in fields:
        into.field_types[qn] = dict(found)
    for qn, types in struct_embeds:
        into.struct_embeds[qn] = tuple(types)
    for qn, found in params:
        into.registry.mark_callable_params(qn, dict(found))


def go_definition_props(
    held: GoIndexHandle, paths: Sequence[str]
) -> list[GoDefinitionFile]:
    """Each Go file of `paths` (from the root) with the node rows the engine
    read for it (`go_index` with `definition_props`): its Module's, its
    definitions' in registration order and its receiver methods', each with
    the properties pass 2 writes on that node but the file's path; none for
    a file the index did not read. Raises `RuntimeError` when the extension
    reads no such rows, or the index was read without asking for them."""
    if not hasattr(held, "go_definition_props"):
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


def _identifier(raw: RawNodeId) -> NodeIdentifier:
    label, key, value = raw
    return (cs.NodeLabel(label), key, value)


@dataclass(frozen=True, slots=True)
class _AsRead[Held, Row](Sequence[Row]):
    """The engine's rows, each made a `Row` when it is read and not before:
    the engine holds a whole repository's in a fraction of what they take as
    Python objects."""

    raw: Sequence[Held]
    made: Callable[[Held], Row]

    def __len__(self) -> int:
        return len(self.raw)

    @overload
    def __getitem__(self, index: int) -> Row: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Row]: ...
    def __getitem__(self, index: int | slice) -> Row | Sequence[Row]:
        if isinstance(index, slice):
            return [self[at] for at in range(*index.indices(len(self)))]
        return self.made(self.raw[index])


def _definition_row(raw: RawGoDefinitionRow) -> GoDefinitionRow:
    label, qualified_name, properties = raw
    return GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))


def _definition_link(raw: RawGoDefinitionLink) -> GoDefinitionLink:
    start, rel_type, end, properties = raw
    return GoDefinitionLink(
        _identifier(start),
        cs.RelationshipType(rel_type),
        _identifier(end),
        None if properties is None else dict(properties),
    )


def go_definition_rows(
    held: GoIndexHandle,
    paths: Sequence[str],
    elements: Iterable[tuple[str, str | None]],
    others: Iterable[tuple[str, str]],
) -> list[GoDefinitionRows]:
    """Each Go file of `paths` (from the root) with the rows the engine built
    for it (`go_index` with `definition_props`): its node rows as
    `go_definition_props` hands them, and what contains its Module and each
    of its definitions, as pass 2 and stage 6 write it. `elements` is the
    run's structure map, `(folder from the root, package qn or None)`, and
    `others` what other languages hold in the run's registry under a Go
    module's name (`other_definitions`). Each comes with the md5 of the
    bytes the engine read its rows from. Raises `RuntimeError` when the
    extension builds no such rows, or the index was read without asking for
    them."""
    if not hasattr(held, "go_definition_rows") or not hasattr(held, "go_read_digests"):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    found = held.go_definition_rows(
        list(paths), list(elements), list(others), engine_frame.path_case_table()
    )
    digests = held.go_read_digests([path for path, _nodes, _links in found])
    return [
        GoDefinitionRows(
            path,
            _AsRead(nodes, _definition_row),
            _AsRead(links, _definition_link),
            digest,
        )
        for (path, nodes, links), digest in zip(found, digests, strict=True)
    ]


def go_read_digests(held: GoIndexHandle, paths: Sequence[str]) -> dict[str, str | None]:
    """The md5 of the bytes the engine's index read each Go file of `paths`
    (from the root) from, as lowercase hex; None for one it did not read.
    Raises `RuntimeError` when the handle reads no digests."""
    if not paths:
        return {}
    if not hasattr(held, cs.EG_RUST_GO_READ_DIGESTS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return dict(zip(paths, held.go_read_digests(list(paths)), strict=True))


def unmatched_reads(
    found: Sequence[GoDefinitionRows], parsed: Mapping[str, str | None]
) -> list[str]:
    """The files of `found` whose rows the engine did not read from the bytes
    pass 2 parsed, by their path from the root: one it could not read, or
    read other bytes of, edited in between, as `parsed`, the md5 of the
    bytes pass 2 parsed of each, tells. A digest missing on either side
    matches nothing."""
    return [
        rows.path
        for rows in found
        if rows.digest is None or rows.digest != parsed.get(rows.path)
    ]


class GoPendingFacts(NamedTuple):
    """What pass 2 or stage 6 holds of Go files for the shared passes after
    stage 6, each list in the order Python queues it: the type facts
    `emit_type_edges` turns into RETURNS and ACCEPTS edges, the parameters'
    and fields' types `emit_of_type_edges` turns into OF_TYPE edges, and the
    IMPORTS entries `flush_deferred_import_edges` writes. The run's own lists
    have this shape too (`GoFactsGate`)."""

    type_facts: list[PendingTypeFact]
    parameter_types: list[PendingParameterType]
    field_types: list[PendingFieldType]
    imports: list[DeferredImportEdge]

    def marks(self) -> tuple[int, int, int, int]:
        """Where each list ends now."""
        return (
            len(self.type_facts),
            len(self.parameter_types),
            len(self.field_types),
            len(self.imports),
        )

    def cut(self, marks: tuple[int, int, int, int]) -> GoPendingFacts:
        """Take out of each list what was queued past its mark."""
        facts, parameters, fields, imports = marks
        return GoPendingFacts(
            _cut(self.type_facts, facts),
            _cut(self.parameter_types, parameters),
            _cut(self.field_types, fields),
            _cut(self.imports, imports),
        )

    def put_all(
        self, placed: Sequence[tuple[tuple[int, int, int, int], GoPendingFacts]]
    ) -> None:
        """Put each of `placed`'s entries into each list at its mark, each
        list rebuilt in one pass: entries placed at one mark follow each other
        in `placed`'s order, before what stood there."""
        _merge(self.type_facts, [(m[0], e.type_facts) for m, e in placed])
        _merge(self.parameter_types, [(m[1], e.parameter_types) for m, e in placed])
        _merge(self.field_types, [(m[2], e.field_types) for m, e in placed])
        _merge(self.imports, [(m[3], e.imports) for m, e in placed])


def _cut[T](queued: list[T], mark: int) -> list[T]:
    taken = queued[mark:]
    del queued[mark:]
    return taken


def _merge[T](queued: list[T], placed: Sequence[tuple[int, Sequence[T]]]) -> None:
    # One pass, in place: the import processor holds its list. Inserting each
    # file's entries at its mark moved every entry after it, once per file,
    # and on a fresh index of Go alone every mark is the same. Clamped: a
    # list a stopped run emptied takes them at its end, in order.
    merged: list[T] = []
    taken = 0
    for mark, entries in sorted(placed, key=_mark_of):
        at = min(mark, len(queued))
        merged.extend(queued[taken:at])
        taken = at
        merged.extend(entries)
    merged.extend(queued[taken:])
    queued[:] = merged


def _mark_of[T](placed: tuple[int, Sequence[T]]) -> int:
    return placed[0]


def _empty_facts() -> GoPendingFacts:
    return GoPendingFacts([], [], [], [])


class GoDefinitionFacts(NamedTuple):
    """A Go file's pending facts as the Rust engine reads them: its path
    from the root, what its pass 2 queues, and what its receiver methods
    queue at stage 6 (their imports empty)."""

    path: str
    pending: GoPendingFacts
    receivers: GoPendingFacts


def _span(raw: RawGoSpan | None) -> AnnotationSpan | None:
    return None if raw is None else (raw[0], raw[1], raw[2])


def _type_fact(raw: RawGoTypeFact) -> PendingTypeFact:
    label, qn, module_qn, path, returns, params, return_span, param_spans = raw
    return PendingTypeFact(
        cs.NodeLabel(label),
        qn,
        module_qn,
        returns,
        None if params is None else list(params),
        path,
        return_span=_span(return_span),
        param_spans=(
            None if param_spans is None else tuple(_span(raw) for raw in param_spans)
        ),
    )


def _parameter_type(raw: RawGoMemberType) -> PendingParameterType:
    return PendingParameterType(*raw)


def _field_type(raw: RawGoMemberType) -> PendingFieldType:
    return PendingFieldType(*raw)


def pending_facts(
    facts: Sequence[RawGoTypeFact],
    parameters: Sequence[RawGoMemberType],
    fields: Sequence[RawGoMemberType],
    imports: list[DeferredImportEdge],
) -> GoPendingFacts:
    """What a Rust engine read of one file for the passes after stage 6,
    in the shape of the run's own lists: its type facts and its parameters'
    and fields' types as the engine hands them back, and its IMPORTS
    entries. JS/TS's engine hands back these lists too (js_ts_engine.py)."""
    return GoPendingFacts(
        [_type_fact(raw) for raw in facts],
        [_parameter_type(raw) for raw in parameters],
        [_field_type(raw) for raw in fields],
        imports,
    )


def _import(raw: RawGoImport) -> DeferredImportEdge:
    module_qn, full_name, (line, col, end_line, end_col), alias = raw
    site: PropertyDict = {
        cs.KEY_LINE: line,
        cs.KEY_COL: col,
        cs.KEY_END_LINE: end_line,
        cs.KEY_END_COL: end_col,
    }
    if alias is not None:
        site[cs.KEY_ALIAS] = alias
    return DeferredImportEdge(module_qn, full_name, cs.SupportedLanguage.GO, site)


def go_definition_facts(
    held: GoIndexHandle, paths: Sequence[str]
) -> list[GoDefinitionFacts]:
    """Each Go file of `paths` (from the root) with what the engine read of
    it for the shared passes after stage 6 (`go_index` with
    `definition_props`), as pass 2 and stage 6 queue it: each function's and
    method's type facts, each parameter's and field's type when their
    groups were asked for, and each import's IMPORTS entry; empty for a file
    the index did not read. Raises `RuntimeError` when the extension reads no
    such facts, or the index was read without asking for its rows."""
    if not hasattr(held, "go_definition_facts"):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return [
        GoDefinitionFacts(
            path,
            pending_facts(facts, parameters, fields, [_import(raw) for raw in imports]),
            GoPendingFacts(
                [_type_fact(raw) for raw in placed_facts],
                [_parameter_type(raw) for raw in placed_parameters],
                [],
                [],
            ),
        )
        for path, (facts, parameters, fields, imports), (
            placed_facts,
            placed_parameters,
        ) in held.go_definition_facts(list(paths))
    ]


@dataclass
class HeldGoFacts:
    """What one scope of `GoFactsGate.holding` took out of the run's lists:
    the Go file it was queued for (by its path from the root), None for the
    receiver methods stage 6 placed, which span files; where it stood in
    each list; and what was queued."""

    path: str | None
    marks: tuple[int, int, int, int]
    queued: GoPendingFacts = field(default_factory=_empty_facts)


def _by_file[T: (PendingTypeFact, PendingParameterType)](
    queued: list[T], engine: Mapping[str, list[T]]
) -> list[T]:
    """`queued`, each file's run of entries the engine read the file of
    replaced by the engine's, where the run stood; the engine's of a file
    Python queued none for after the rest."""
    found: list[T] = []
    placed: set[str] = set()
    for entry in queued:
        if entry.path is None or entry.path not in engine:
            found.append(entry)
        elif entry.path not in placed:
            placed.add(entry.path)
            found.extend(engine[entry.path])
    for path, entries in engine.items():
        if path not in placed:
            found.extend(entries)
    return found


class GoFactsGate:
    """The run's lists of what the shared passes after stage 6 read, while
    Go's part of them is the Rust engine's (`GoPendingFacts`).

    Pass 2 handles each Go file, and stage 6 the receiver methods, inside
    `holding`: what they queue is taken out of the lists, and the place it
    stood in each is kept. Where pass 2 reads no Go file, they queue nothing
    there, and the place is what is kept. Once the engine's are read, `release` puts the
    engine's for each file it wrote the rows of, and for those files'
    receiver methods, in those places, in the order they were held, so every
    list holds what it holds with Go on Python, other languages' and
    read-back entries around them included. A file whose rows the engine did
    not write (pass 2 failed on it, or it changed between the two reads)
    keeps Python's own, as its rows do, and so does a run stopped before
    then. The lists are asked for each time (`lists`): the import processor
    replaces its own once it flushes. JS/TS's files go through the same gate
    while their rows are the engine's (js_ts_engine.py), and one release
    puts both families' back: two gates' releases would each put a file's
    entries at its place without the other's, and where a JS/TS file and a
    later Go file held one place the later file's would land first."""

    def __init__(self) -> None:
        self._held: list[HeldGoFacts] = []

    @contextmanager
    def holding(
        self,
        lists: Callable[[], GoPendingFacts],
        path: str | None,
        active: bool = True,
    ) -> Generator[HeldGoFacts]:
        """Take out what is queued inside for the Go file at `path`, or with
        no `path` for the receiver methods, when `active`."""
        batch = HeldGoFacts(path, lists().marks())
        if not active:
            yield batch
            return
        try:
            yield batch
        finally:
            batch.queued = lists().cut(batch.marks)
            self._held.append(batch)

    def release(
        self,
        lists: GoPendingFacts,
        engine: Mapping[str, GoDefinitionFacts] | None = None,
    ) -> None:
        """Put back what was held, each where it stood: for each Go file of
        `engine` (by its path from the root, the files whose rows the engine
        wrote), the engine's in place of Python's, its receiver methods'
        included; for any other, and for all with no `engine`, Python's
        own."""
        engine = engine or {}
        batches, self._held = self._held, []
        placed: list[tuple[tuple[int, int, int, int], GoPendingFacts]] = []
        for batch in batches:
            if batch.path is None:
                queued = batch.queued
                entries = GoPendingFacts(
                    _by_file(
                        queued.type_facts,
                        {
                            path: read.receivers.type_facts
                            for path, read in engine.items()
                        },
                    ),
                    _by_file(
                        queued.parameter_types,
                        {
                            path: read.receivers.parameter_types
                            for path, read in engine.items()
                        },
                    ),
                    queued.field_types,
                    queued.imports,
                )
            elif batch.path in engine:
                entries = engine[batch.path].pending
            else:
                entries = batch.queued
            placed.append((batch.marks, entries))
        lists.put_all(placed)

    def queued_by_file(self, paths: Collection[str]) -> dict[str, GoPendingFacts]:
        """What pass 2 queued for each file of `paths` (by its path from the
        root) and was held, not yet put back."""
        return {
            batch.path: batch.queued
            for batch in self._held
            if batch.path is not None and batch.path in paths
        }

    def discard(self) -> None:
        """Forget what an earlier run or re-ingest held and never released."""
        self._held = []


def _written_nodes(
    found: Sequence[GoDefinitionRows], labels: Collection[str]
) -> frozenset[tuple[str, str]]:
    return frozenset(
        (row.label, row.qualified_name)
        for rows in found
        for row in rows.nodes
        if row.label in labels
    )


def defined_simple_names(found: Iterable[GoDefinitionRows]) -> set[str]:
    """The name each definition the engine's rows of `found` write is found
    by, as a caller records one it could not resolve: its qualified name's
    last part, without a duplicate's marker."""
    return {
        qn_markers.strip_dup_marker(row.qualified_name.rsplit(cs.SEPARATOR_DOT, 1)[-1])
        for rows in found
        for row in rows.nodes
        if row.label in cs.GO_ENGINE_DEFINITION_LABELS
        and row.label != cs.NodeLabel.MODULE
    }


def write_definition_rows(
    found: Sequence[GoDefinitionRows],
    file_props: Mapping[str, GoFileProps],
    sink: IngestorProtocol,
    then: Callable[[frozenset[tuple[str, str]], frozenset[str]], None] | None = None,
) -> frozenset[tuple[str, str]]:
    """Write the engine's rows for Go's files through `sink`: every file's
    node rows first, each with what `file_props` holds for its file (by its
    path from the root), then `then`, with each definition written and each
    file one of whose node rows raised, for what else must reach `sink`
    before them, then every relationship row, so that no batch flush writes
    an edge before a node it joins. Returns each definition written, `(label,
    qualified name)`: the deferred links Python resolves into them are the
    engine's too (`GoRowsGate.replacing`).

    A write that raises stops none of the rest, as pass 2 went on to its
    next file when one of its writes raised, and the old subtrees of the
    files after it are gone already: the first error is raised once every
    row was tried, and the run that raises it commits no hash, so the next
    one writes them all again. Such a file is handed to `then` so that what
    Python held back for it, the row of the node that is not there among
    it, is written in its place: the edges the run restores on its way out
    find their targets (CodeRabbit on PR #3986)."""
    attempts = _Attempts()
    written: set[tuple[str, str]] = set()
    refused = False
    for file in found:
        props = file_props.get(file.path, GoFileProps({}, {}))
        for row in file.nodes:
            properties: PropertyDict = dict(row.properties)
            module = row.label == cs.NodeLabel.MODULE
            properties.update(props.module if module else props.definition)
            if not attempts.run(sink.ensure_node_batch, row.label, properties):
                refused = True
            elif not module:
                written.add((row.label, row.qualified_name))
    if then is not None:
        # A buffered sink can fail while flushing an earlier file's label group
        # during a later file's ensure_node_batch call; when any node write
        # raises, keep every file's Python fallback rows rather than discarding
        # rows whose flush could not be confirmed (CodeRabbit on PR #3986).
        if refused:
            attempts.run(then, frozenset(), frozenset(file.path for file in found))
        else:
            attempts.run(then, frozenset(written), frozenset())
    relationships = sum(
        attempts.run(_write_link, sink, link)
        for file in found
        for link in file.relationships
    )
    logger.debug(
        f"The Rust engine's Go definition rows replaced Python's: {len(found)} files, {len(written)} definitions, {relationships} relationships"
    )
    attempts.raise_first()
    return frozenset(written)


def _write_link(sink: IngestorProtocol, link: GoDefinitionLink) -> None:
    if link.properties is None:
        sink.ensure_relationship_batch(link.start, link.rel_type, link.end)
    else:
        # By keyword, as `emit_declared_parameters` passes them.
        sink.ensure_relationship_batch(
            link.start, link.rel_type, link.end, properties=link.properties
        )


class _Attempts:
    """Writes that each run whatever the ones before them raised, keeping
    the first error to raise once all were tried."""

    def __init__(self) -> None:
        self._first: Exception | None = None

    def run[**P](
        self, write: Callable[P, object], *args: P.args, **kwargs: P.kwargs
    ) -> bool:
        """Whether `write` returned."""
        try:
            write(*args, **kwargs)
        except Exception as exc:
            self._first = self._first or exc
            return False
        return True

    def raise_first(self) -> None:
        if self._first is not None:
            raise self._first


class _HeldNode(NamedTuple):
    label: str
    properties: PropertyDict


class _HeldRelationship(NamedTuple):
    start: tuple[str, str, PropertyValue]
    rel_type: str
    end: tuple[str, str, PropertyValue]
    # As the writer passed them, which the call that writes them repeats.
    args: tuple[PropertyDict | None, ...]
    kwargs: dict[str, PropertyDict | None]


@dataclass
class HeldGoRows:
    """What one scope of `GoRowsGate.holding` held back, in order, and the
    Go file (by its path from the root) whose pass 2 wrote it; None for the
    receiver methods stage 6 places, which span files."""

    path: str | None
    rows: list[_HeldNode | _HeldRelationship] = field(default_factory=list)

    def replaces(
        self,
        row: _HeldNode | _HeldRelationship,
        files: Collection[str],
        written: Collection[tuple[str, str]],
        replaced: tuple[Collection[str], Collection[str]],
    ) -> bool:
        """Whether the engine's rows stand in for `row`, one of the labels
        or relationship types `replaced` names: a row of a file the engine
        wrote the rows of (`files`), or, held for no file, one of a
        definition the engine wrote, `(label, qualified name)` in `written`,
        or what contains one. A file whose rows the engine did not write, as
        pass 2 failed on it or it changed between the two reads, keeps
        Python's."""
        labels, relationships = replaced
        if isinstance(row, _HeldNode):
            if row.label not in labels:
                return False
            if self.path is not None:
                return self.path in files
            return (row.label, row.properties.get(cs.KEY_QUALIFIED_NAME)) in written
        if row.rel_type not in relationships:
            return False
        if self.path is not None:
            return self.path in files
        label, _key, child = row.end
        return (label, child) in written


class GoRowsGate(FilteringIngestor):
    """The run's sink, which holds back what Python writes for Go's files
    while Go's definition rows are the Rust engine's (docs/reports/
    PHASE3_GO.md, section 3, "The rows").

    Pass 2 handles each Go file, and stage 6 the receiver methods, inside
    `holding`: every row they write waits, in order (none, where pass 2 reads
    no Go file). The engine's rows are
    known only at stage 6, and a batch flush in between would write an edge
    Python hangs off one of its Go nodes (a parameter's, a field's) before
    the engine writes that node, and drop it. Once the engine's rows are
    written, `release` writes the rest, but not the Module, definition,
    CONTAINS_MODULE, DEFINES and DEFINES_METHOD rows the engine's stand in
    for, nor, with `members`, the Parameter, Field, HAS_PARAMETER and
    HAS_FIELD rows (`HeldGoRows.replaces`). A run stopped before then calls
    `release()`, which writes Python's own, so the edges it restores on its
    way out find their targets as they do with Go on Python. Inside
    `replacing`, the deferred containment edges into the engine's
    definitions are dropped: the engine wrote them already. Every other row
    passes straight through, under the capture selection.

    What the engine's rows stand in for is the class's: JS/TS's gate
    (js_ts_engine.py) names its own."""

    # The Module and definition rows, and what contains or links them, that
    # the engine's rows stand in for; the members' with `members`; and the
    # containment edges stage 6 defers.
    DEFINITION_LABELS: ClassVar[frozenset[str]] = cs.GO_ENGINE_DEFINITION_LABELS
    DEFINITION_RELATIONSHIPS: ClassVar[frozenset[str]] = (
        cs.GO_ENGINE_DEFINITION_RELATIONSHIPS
    )
    MEMBER_LABELS: ClassVar[frozenset[str]] = cs.GO_ENGINE_MEMBER_LABELS
    MEMBER_RELATIONSHIPS: ClassVar[frozenset[str]] = cs.GO_ENGINE_MEMBER_RELATIONSHIPS
    DEFERRED_RELATIONSHIPS: ClassVar[frozenset[str]] = (
        cs.GO_ENGINE_DEFINITION_RELATIONSHIPS
    )

    def __init__(self, inner: IngestorProtocol, selection: CaptureSelection) -> None:
        super().__init__(inner, selection)
        self._batches: list[HeldGoRows] = []
        self._holding: HeldGoRows | None = None
        self._replaced: frozenset[tuple[str, str]] = frozenset()

    @contextmanager
    def holding(self, active: bool = True, path: str | None = None) -> Generator[None]:
        """Hold back every row written inside, when `active`: pass 2's of the
        Go file at `path` (from the root), or with no `path` the receiver
        methods'."""
        if not active:
            yield
            return
        batch = HeldGoRows(path)
        self._batches.append(batch)
        outer, self._holding = self._holding, batch
        try:
            yield
        finally:
            self._holding = outer

    @contextmanager
    def replacing(self, children: frozenset[tuple[str, str]]) -> Generator[None]:
        """Drop each containment edge written inside into one of `children`,
        `(label, qualified name)`, which the engine's rows contain."""
        outer, self._replaced = self._replaced, children
        try:
            yield
        finally:
            self._replaced = outer

    def release(
        self,
        files: Collection[str] = frozenset(),
        written: Collection[tuple[str, str]] = frozenset(),
        members: bool = False,
        *,
        retain_replaced_relationships: bool = False,
    ) -> None:
        """Write what was held back, in the order it was written, but what
        the engine's rows stand in for: those of the Go files of `files`, by
        their path from the root, and of the definitions of `written`,
        `(label, qualified name)`, their parameters' and fields' among them
        when it wrote those (`members`, `HeldGoRows.replaces`). With neither
        files nor definitions, all of it. When `retain_replaced_relationships`
        is True, replaced relationship rows stay held so cleanup can replay
        them if the engine's relationship writes stop early; call
        `discard_files` as each file's relationships finish submitting. A
        write that raises stops none of the rest, as pass 2 went on to its
        next file when one of its writes raised: the first error is raised
        once every row was tried."""
        batches, self._batches = self._batches, []
        spec = (
            files,
            written,
            self._replaced_spec(members),
            retain_replaced_relationships,
        )
        retained: list[HeldGoRows] = []
        first: Exception | None = None
        for index, batch in enumerate(batches):
            kept_rels: list[_HeldNode | _HeldRelationship] = []
            row_index = 0
            try:
                for row_index, row in enumerate(batch.rows):
                    exc = self._replay_row(batch, row, spec, kept_rels)
                    if first is None:
                        first = exc
            except BaseException:
                self._restore_unreplayed(
                    retained,
                    batch.path,
                    [*kept_rels, *batch.rows[row_index:]],
                    batches[index + 1 :],
                )
                raise
            if kept_rels:
                kept_batch = HeldGoRows(batch.path)
                kept_batch.rows.extend(kept_rels)
                retained.append(kept_batch)
        if retained:
            self._batches = retained + self._batches
        if first is not None:
            raise first

    def _replaced_spec(self, members: bool) -> tuple[frozenset[str], frozenset[str]]:
        if not members:
            return self.DEFINITION_LABELS, self.DEFINITION_RELATIONSHIPS
        return (
            self.DEFINITION_LABELS | self.MEMBER_LABELS,
            self.DEFINITION_RELATIONSHIPS | self.MEMBER_RELATIONSHIPS,
        )

    def _replay_row(
        self,
        batch: HeldGoRows,
        row: _HeldNode | _HeldRelationship,
        spec: tuple[
            Collection[str],
            Collection[tuple[str, str]],
            tuple[frozenset[str], frozenset[str]],
            bool,
        ],
        kept_rels: list[_HeldNode | _HeldRelationship],
    ) -> Exception | None:
        files, written, replaced, retain_rels = spec
        if batch.replaces(row, files, written, replaced):
            if retain_rels and isinstance(row, _HeldRelationship):
                kept_rels.append(row)
            return None
        return self._emit_held_row(row)

    def _restore_unreplayed(
        self,
        retained: list[HeldGoRows],
        path: str | None,
        rows: list[_HeldNode | _HeldRelationship],
        following: list[HeldGoRows],
    ) -> None:
        pending = list(retained)
        if rows:
            current = HeldGoRows(path)
            current.rows.extend(rows)
            pending.append(current)
        pending.extend(following)
        self._batches = pending + self._batches

    def _emit_held_row(self, row: _HeldNode | _HeldRelationship) -> Exception | None:
        try:
            if isinstance(row, _HeldNode):
                super().ensure_node_batch(row.label, row.properties)
            else:
                super().ensure_relationship_batch(
                    row.start, row.rel_type, row.end, *row.args, **row.kwargs
                )
        except Exception as exc:
            return exc
        return None

    def discard_files(self, files: Collection[str]) -> None:
        """Drop held batches belonging to `files` once their replacements have
        been submitted."""
        if not files:
            return
        self._batches = [batch for batch in self._batches if batch.path not in files]

    def held_by_file(
        self, files: Collection[str], labels: Collection[str] | None = None
    ) -> dict[str, frozenset[tuple[str, str]]]:
        """Each Module and definition the rows held for each file of `files`
        write, or each node of the other `labels` (their members), by its
        path from the root, `(label, qualified name)`: their own pass 2's
        alone, read in one pass over what is held."""
        if labels is None:
            labels = self.DEFINITION_LABELS
        found: dict[str, set[tuple[str, str]]] = {path: set() for path in files}
        for batch in self._batches:
            if batch.path is None or (own := found.get(batch.path)) is None:
                continue
            for row in batch.rows:
                if isinstance(row, _HeldNode) and row.label in labels:
                    own.add((row.label, str(row.properties.get(cs.KEY_QUALIFIED_NAME))))
        return {path: frozenset(own) for path, own in found.items()}

    def discard(self) -> None:
        """Forget what an earlier run or re-ingest held and never released."""
        self._batches = []
        self._holding = None
        self._replaced = frozenset()

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if self._holding is not None:
            self._holding.rows.append(_HeldNode(label, properties))
            return
        super().ensure_node_batch(label, properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        *args: PropertyDict | None,
        **kwargs: PropertyDict | None,
    ) -> None:
        if self._holding is not None:
            self._holding.rows.append(
                _HeldRelationship(from_spec, rel_type, to_spec, args, kwargs)
            )
            return
        child_label, _key, child = to_spec
        if (
            self._replaced
            and rel_type in self.DEFERRED_RELATIONSHIPS
            and isinstance(child, str)
            and (child_label, child) in self._replaced
        ):
            return
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, *args, **kwargs)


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


def go_flow_scans(sources: Sequence[bytes]) -> list[GoFlowScan | None]:
    """What the callable-flow closure of a sync reads of each Go file of
    `sources`, its bytes, parsed and read on the engine's pool, in order;
    None for a parse that did not finish. `FileFlowFunctions` reads the same
    from py-tree-sitter's tree (`go_file_flow` takes it). Raises
    `RuntimeError` when the extension does not read them."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_GO_FLOW_SCANS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    return made.go_flow_scans(list(sources))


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
        _pair_positions(facts.implements),
        sorted(facts.analysed_roots),
        sorted(facts.checked_files),
        sorted(facts.compared_types),
        _pair_positions(facts.refuted),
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


def _pair_positions(
    pairs: Iterable[ImplementsPair],
) -> list[tuple[GoPosition, GoPosition]]:
    return [
        (
            (pair.impl_file, pair.impl_line, pair.impl_col),
            (pair.iface_file, pair.iface_line, pair.iface_col),
        )
        for pair in pairs
    ]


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


class StringCallNames(NamedTuple):
    """The dispatchers a repository's `.cgr.toml` declares, and what each
    simple name of the run's registry finds, by the name: its functions and
    methods, each with whether it is a method."""

    specs: Sequence[tuple[str, int]]
    named: Sequence[tuple[str, Sequence[tuple[str, bool]]]]


def string_call_names(
    specs: Iterable[StringCallSpec],
    registry: FunctionRegistryTrie,
    simple_names: Mapping[str, Collection[str]],
) -> StringCallNames | None:
    """What the engine's call pass reads to find the routine a declared
    dispatcher's string names, of any language; None with none declared, as
    no string names one then. A name that finds no function or method is
    there with none: it answers for itself, whatever longer names end in it
    (`FunctionRegistryTrie.find_ending_with`)."""
    # No call has the argument a number past the engine's range names.
    declared = [(spec.callee, min(spec.arg_index, sys.maxsize)) for spec in specs]
    if not declared:
        return None
    callables = (NodeType.FUNCTION, NodeType.METHOD)
    return StringCallNames(
        declared,
        [
            (
                name,
                [
                    (qn, label == NodeType.METHOD)
                    for qn in found
                    if (label := registry.get(qn)) in callables
                ],
            )
            for name, found in simple_names.items()
        ],
    )


def go_calls(
    held: GoIndexHandle,
    paths: Sequence[str],
    facts: GoCallFacts,
    io: bool = False,
    strings: StringCallNames | None = None,
) -> GoCallParts:
    """The engine's call pass over the index it read and linked for a run
    (`held`), at stage 7: `paths` are the run's Go files from the root, in
    walk order, and `facts` the type checker's. The engine reads each file
    again; those it no longer can come back in `unreadable`. With `io`, each
    file's callers as the I/O group's walks read them
    (docs/reports/PHASE3_GO.md, section 5). `strings` are the dispatchers
    whose strings name what they call (`string_call_names`). Raises
    `RuntimeError` when the extension holds no Go call pass."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_GO_CALLS):
        raise RuntimeError(ex.GO_ENGINE_MISSING)
    files, flow_rows, unreadable, apart = made.go_calls(
        held,
        list(paths),
        [
            (*key, site.target_file, site.target_line, site.target_col)
            for key, site in facts.call_sites.items()
        ],
        sorted(facts.external_sites),
        sorted(facts.checked_files),
        io,
        strings=strings,
    )
    return GoCallParts(
        files=[
            GoFileCalls(
                path,
                module_qn,
                rows,
                unresolved,
                [_caller(path, raw) for raw in callers],
                digest,
            )
            for path, module_qn, rows, unresolved, callers, digest in files
        ],
        flow_rows=flow_rows,
        unreadable=unreadable,
        apart=apart,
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
        f"The Rust engine's Go call pass replaced Python's: {len(found.files)} files, {relationships} relationships"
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
        f"The Rust engine's Go interface link replaced Python's: {len(link.relationships)} relationships, {len(link.nodes)} interfaces"
    )


def _declared_in(into: GoRegistries, modules: Collection[str]) -> set[str]:
    """What Go's files registered, by the module each definition was declared
    in as the passes record it: a type's owner, and the module each function
    and method registered its location under (a receiver or interface method
    its name's), and on an incremental run every definition read back for a
    Go file: a sync re-parses some of Go's files, and the rest of Go's
    definitions are in the registry as the graph held them, Go's all the
    same. Not by the qualified name: a C# class `proj.Core.Util.Helper` of
    `namespace Util` in `Core.cs` extends Go's module `proj.Core.Util`
    (`Core/Util.go`), and is C#'s all the same."""
    declared = {qn for qn, module in into.class_owners.items() if module in modules}
    declared.update(
        location.qualified_name
        for (module, _line, _column), location in into.locations.items()
        if module in modules
    )
    declared.update(
        qn for qn, path in into.read_back.items() if path.endswith(cs.EXT_GO)
    )
    return declared


def go_modules(into: GoRegistries) -> set[str]:
    """The run's Go modules, as its module map holds them."""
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
    own = go_modules(into)
    declared = _declared_in(into, own)
    under = {
        qn
        for module_qn in own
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
    own = go_modules(into)
    declared = _declared_in(into, own)
    return [
        (qn, label)
        for module_qn in sorted(own)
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
    own = go_modules(into)
    declared = _declared_in(into, own)
    owned = {qn for qn, _label in into.registry.items() if qn in declared}
    owned_parents = [qn for qn in into.parents if qn in declared]
    _replace_in_place(into.modules, own, parts.modules)
    # Go's own, as Python's pass would have recorded them (issue #3954).
    with into.registry.in_language(cs.SupportedLanguage.GO):
        into.registry.replace_definitions(owned, parts.definitions, parts.held)
    imports = into.import_processor
    for module_qn in own - parts.modules.keys():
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
        f"The Rust engine's Go index replaced Python's: {len(parts.modules)} modules, {len(parts.definitions)} definitions"
    )
