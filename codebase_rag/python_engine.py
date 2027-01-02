"""The Rust engine's Python, while its port is under way
(docs/reports/PHASE4_PYTHON.md, sections 3 and 11).

Step 4a of phase 4 moves the read and the extraction: the engine reads every
Python file of a run once on its pool, a notebook as the module its code cells
make (`parsers/notebook.py`), with the md5 of the bytes it read, and summarises
each as pass 2 registers it (`rust/cgr_graph_rs/src/engine/py`): the Module,
the functions, and the classes with their methods, each with the properties
pass 2 writes on its node; the names its `__all__` lists; its imports as
written; what those bind, as the import processor keeps it; and what the
module's names hold once it has run (`parsers/python_runtime_exports.py`). The
fold then names the modules from the run's walk and registers every file's
definitions in one registry, as pass 2's does, around the names other languages
hold (`held_names`), points each import at a module Python can load, as stage 6
does first, and answers where a name leads through the modules that re-export
it (`PythonIndexParts.linked`, `follow_reexports`). It names each class's bases
as pass 2 and stage 6 do (`PythonIndexParts.bases`), and by those and the
standard library's table (`parsers/py_stdlib.py`) marks the methods that are
properties or override one of the library's. Step 4b adds the relationship rows
that contain each Module and definition (`PythonDefinitionFile.relationships`),
and step 4c what pass 2 queues of each file for the passes after stage 6 (type
facts, members' types, IMPORTS edges) with the parameters, fields, enum members
and constants it writes (`PythonDefinitionFile.pending` and `members`).

From step 4d a run whose selection puts Python on Rust, which only a preview
can (`index_engine.PREVIEW`), parses no Python file in pass 2. The engine reads
the run's files ahead of it (`python_read_ahead`), pass 2 registers each at its
place in the walk from that read (`PythonSlotFile`), and stage 6 folds them
(`GraphUpdater.python_engine_index`), fills the run's own tables from the fold
(python_hand_back.py) and writes its rows (`definition_rows`). The passes still
on Python parse the files they walk themselves, the call pass first. A re-ingest
is Python's. Where the project keeps its packages comes from the run
(`PythonProject`).

Step 7 moves the calls. The engine types the variables of a caller
(`python_local_types`), says what a name means where a call stands
(`python_imports`), what the name of each call leads to (`python_callees`),
which definitions each call can reach (`python_reached`), and what a caller
writes (`python_edges`), each as Python's passes do, which the tests ask it one
by one. On those rests the walk of whole files (`python_file_edges`), which a
run on the preview takes in place of Python's call pass, with the functions
that one file hands to another
(`GraphUpdater._run_python_calls_on_the_engine`). With the `io` capture group
on, a file lists its callers with what the calls under each lead to
(`SpanCaller`), which Python's I/O access and flow walks run on
(`parsers/engine_io_view.py`).
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Container,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from functools import partial
from pathlib import Path, PurePath
from typing import NamedTuple

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from .engine_frame import (
    ModuleClaim,
    PythonFlowsHandle,
    PythonLinkedHandle,
    PythonReadHandle,
    RawPythonCaller,
    RawPythonHeldName,
    RawPythonRunEdges,
)
from .function_registry import FunctionRegistryTrie
from .go_engine import StringCallNames, pending_facts, write_call_rows
from .parsers import py_stdlib
from .parsers.class_ingest.base_targets import base_target_kinds
from .parsers.engine_io_view import span_caller
from .parsers.native_trees import rules as tree_rules
from .parsers.notebook import is_notebook_path
from .parsers.python_layout import PythonLayout
from .parsers.python_runtime_exports import (
    DeferredRuntimeBinding,
    PythonRuntimeExports,
    RuntimeBindingValue,
)
from .services import IngestorProtocol
from .types_defs import (
    DeferredImportEdge,
    EngineDefinition,
    GoCallRow,
    JsTsMemberGroups,
    NodeType,
    PropertyDict,
    PythonBase,
    PythonClaim,
    PythonDefinitionFile,
    PythonFileCalls,
    PythonFileRows,
    PythonFlowScan,
    PythonImport,
    PythonImportEdge,
    PythonImportTables,
    PythonIndexParts,
    PythonSlotDefinition,
    PythonSlotFile,
)
from .utils.path_utils import is_utf8_name
from .utils.source_encoding import encoded_source


class PythonProject(NamedTuple):
    """The project a run reads, as its imports are resolved: its name and
    where it keeps its packages."""

    name: str
    layout: PythonLayout


def _raw_layout(layout: PythonLayout) -> engine_frame.RawPythonLayout:
    """`layout` as the engine takes it. No import names a folder whose name is
    not UTF-8, which the engine's strings cannot hold."""
    roots = {
        top: [root for root in found if all(map(is_utf8_name, root))]
        for top, found in layout.roots.items()
        if is_utf8_name(top)
    }
    return layout.package, layout.named, roots


def _site(raw: engine_frame.RawSite) -> PropertyDict:
    line, col, end_line, end_col = raw
    return {
        cs.KEY_LINE: line,
        cs.KEY_COL: col,
        cs.KEY_END_LINE: end_line,
        cs.KEY_END_COL: end_col,
    }


def _edge_site(raw: engine_frame.RawPythonEdgeSite) -> PropertyDict:
    """An import's site as `_import_site_props` writes it."""
    place, alias, imported_name, scope = raw
    site = _site(place)
    named = {
        cs.KEY_ALIAS: alias,
        cs.KEY_IMPORTED_NAME: imported_name,
        cs.KEY_IMPORT_SCOPE: scope,
    }
    site.update({key: value for key, value in named.items() if value is not None})
    return site


def _import_tables(raw: engine_frame.RawPythonBindings) -> PythonImportTables:
    mapping, order, sites, rebinds, conditional, edges = raw
    return PythonImportTables(
        mapping=dict(mapping),
        binding_order=None if order is None else tuple(order),
        sites={
            name: _edge_site(site)
            for (name, _), site in zip(mapping, sites, strict=True)
        },
        rebinds=dict(rebinds),
        conditional=conditional,
        edges=[PythonImportEdge(name, _edge_site(site)) for name, site in edges],
    )


def _runtime_exports(raw: engine_frame.RawPythonRuntime) -> PythonRuntimeExports:
    paths, late_reads = raw
    late: list[DeferredRuntimeBinding] = []

    def value(held: engine_frame.RawPythonValue) -> RuntimeBindingValue:
        target, number = held
        if number is not None:
            return late[number]
        return target or ""

    # Each late read comes after those it names.
    for among, name, attribute in late_reads:
        snapshot = tuple((bound, value(held)) for bound, held in among)
        late.append(DeferredRuntimeBinding(snapshot, name, attribute))
    return PythonRuntimeExports(
        tuple({name: value(held) for name, held in path} for path in paths)
    )


def _base(raw: engine_frame.RawPythonBase) -> PythonBase:
    child, base_index, deferred, named, site = raw
    parent, external = named or (None, False)
    return PythonBase(child, base_index, deferred, parent, external, site)


def _definition_file(raw: engine_frame.RawPythonFile) -> PythonDefinitionFile:
    (
        path,
        module_qn,
        digest,
        rows,
        exported,
        imports,
        bindings,
        runtime,
        links,
        members,
        (facts, parameters, fields),
        (overloads, invoked),
    ) = raw
    tables = _import_tables(bindings)
    return PythonDefinitionFile(
        path=path,
        module_qn=module_qn,
        digest=digest,
        rows=[engine_frame.definition_row(row) for row in rows],
        exported=None if exported is None else frozenset(exported),
        imports=[
            PythonImport(
                site,
                None if scope is None else cs.ImportScope(scope),
                conditional,
                module,
                names,
                star,
            )
            for site, scope, conditional, module, names, star in imports
        ],
        bindings=tables,
        runtime=None if runtime is None else _runtime_exports(runtime),
        relationships=[engine_frame.definition_link(link) for link in links],
        members=[engine_frame.definition_row(row) for row in members],
        pending=pending_facts(
            facts,
            parameters,
            fields,
            [
                DeferredImportEdge(
                    module_qn,
                    edge.full_name,
                    cs.SupportedLanguage.PYTHON,
                    edge.site,
                )
                for edge in tables.edges
            ],
        ),
        overloads=frozenset(overloads),
        # After the Module's row.
        invoked={place + 1: dict(called) for place, called in invoked},
    )


def _raw_groups(groups: JsTsMemberGroups | None) -> engine_frame.RawPythonGroups:
    asked = groups or JsTsMemberGroups()
    limit = cs.CONSTANT_VALUE_MAX_CHARS if asked.constants else None
    return asked.parameters, asked.fields, asked.variants, limit


def python_read(
    repo_path: Path,
    claims: Sequence[PythonClaim],
    project: PythonProject,
    groups: JsTsMemberGroups | None = None,
) -> list[PythonDefinitionFile | None]:
    """Each file of `claims` read under `repo_path` by the engine and
    summarised, in order: its rows as pass 2 writes them, its Module's
    first, with every property but the file's paths, the run's marks and
    what other files decide, the names its `__all__` lists, its imports as
    they are written, what they bind in `project` and what its names hold once
    it has run; the members that the capture groups `groups` ask for, none
    without any, and what pass 2 queues of the file for after stage 6; None for
    a file the engine could not read or parse, as pass 2 registers nothing of
    it. Raises `RuntimeError` when the extension holds no Python engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_READ):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    read = made.python_read(
        repo_path,
        [
            (claim.path, claim.module_qn, is_notebook_path(PurePath(claim.path)))
            for claim in claims
        ],
        tree_rules(),
        partial(_decoded, repo_path),
        (project.name, _raw_layout(project.layout)),
        _raw_groups(groups),
    )
    return [None if file is None else _definition_file(file) for file in read]


def python_flow_scans(
    repo_path: Path, sources: Sequence[tuple[str, bytes]]
) -> list[PythonFlowScan | None]:
    """What the callable-flow closure of a sync reads of each Python file of
    `sources`, its path under `repo_path` and its bytes, as
    `js_ts_engine.js_ts_flow_scans` reads JS/TS's: in order, None for a parse
    that did not finish. Raises `RuntimeError` when the extension does not read
    them."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_FLOW_SCANS):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    return made.python_flow_scans(sources, tree_rules(), partial(_decoded, repo_path))


def python_interfaces(
    repo_path: Path, sources: Sequence[tuple[str, bytes]]
) -> list[str | None]:
    """The interface fingerprint of each Python file of `sources`, given and
    answered as for `python_flow_scans`: what
    `interface_fingerprint.interface_fingerprint` says of its tree."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_INTERFACES):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    return made.python_interfaces(sources, tree_rules(), partial(_decoded, repo_path))


def _decoded(repo_path: Path, path: str, source: bytes) -> bytes:
    return encoded_source(source, cs.SupportedLanguage.PYTHON, repo_path / path)


def held_names(
    read: Container[Path],
    registry: FunctionRegistryTrie,
    modules: Mapping[str, Path],
) -> list[RawPythonHeldName]:
    """The names other languages' definitions hold under a module's of the
    Python files `read`, each with its label and whether it is a type, which
    the fold must name theirs around as pass 2 does: a run registers every
    language in one registry. `modules` are the run's, each with its file."""
    under = {
        qn
        for module_qn, path in modules.items()
        if path in read
        for qn in registry.names_under(module_qn)
        if registry.language_of(qn) != cs.SupportedLanguage.PYTHON
    }
    kinds = base_target_kinds(cs.SupportedLanguage.PYTHON)
    labels = {qn: registry[qn] for qn in sorted(under)}
    return [
        (*registry.held_name(qn), label.value, label in kinds)
        for qn, label in labels.items()
    ]


def fold_available() -> bool:
    """Whether the extension reads a run's Python files ahead of pass 2
    (`python_read_ahead`), folds them (`python_index`), walks their calls
    (`python_file_edges`) and reads what a sync judges by
    (`python_flow_scans`, `python_interfaces`), and holds the frame's naming it
    names their modules by."""
    made = engine_frame.engine()
    return (
        made is not None
        and engine_frame.naming_rules() is not None
        and hasattr(made, cs.EG_RUST_PYTHON_READ_AHEAD)
        and hasattr(made, cs.EG_RUST_PYTHON_INDEX)
        and hasattr(made, cs.EG_RUST_PYTHON_FILE_EDGES)
        and hasattr(made, cs.EG_RUST_PYTHON_FLOW_SCANS)
        and hasattr(made, cs.EG_RUST_PYTHON_INTERFACES)
    )


def python_read_ahead(
    repo_path: Path,
    project: PythonProject,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    sources: Mapping[str, bytes],
    local_methods: bool = True,
    groups: JsTsMemberGroups | None = None,
) -> tuple[PythonReadHandle, dict[str, PythonSlotFile]]:
    """The Python files of a run's walk (`claims`, as `python_index` takes
    them) read before pass 2: those the run re-parses from the bytes it read
    itself (`sources`, by their path from the root), so the engine reads what
    the run hashed, however soon a file is edited again, and the others from
    the disk. What the disk says of the files' imports is asked now too: a
    file made while the run goes on is the next run's to see. Returns the
    handle `python_index` folds them from, and what pass 2 registers of each
    Python file of `sources` at its place in the walk, by its path; one the
    engine could not read, as a notebook of another language, is left out.
    Raises as `python_index` does."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not fold_available():
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    held, found = made.python_read_ahead(
        repo_path,
        project.name,
        naming,
        claims,
        engine_frame.DOT_SUFFIX,
        exclude,
        unignore,
        tree_rules(),
        partial(_decoded, repo_path),
        _raw_layout(project.layout),
        {
            claim.rel_path: sources[claim.rel_path]
            for claim in claims
            if claim.language == cs.SupportedLanguage.PYTHON
            and claim.rel_path in sources
        },
        no_local_methods=not local_methods,
        groups=_raw_groups(groups),
    )
    return held, {slots[0]: _slot_file(slots) for slots in found}


def _slot_file(slots: engine_frame.RawPythonSlots) -> PythonSlotFile:
    _path, digest, module_qn, definitions, reserved, cut_names = slots
    return PythonSlotFile(
        digest,
        module_qn,
        [
            PythonSlotDefinition(below, name, NodeType(label), line, column, owner)
            for below, name, label, line, column, owner in definitions
        ],
        dict(reserved),
        cut_names,
    )


def python_index(
    repo_path: Path,
    project: PythonProject,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    held: Sequence[RawPythonHeldName],
    elements: Iterable[tuple[str, str | None]] = (),
    local_methods: bool = True,
    groups: JsTsMemberGroups | None = None,
    read: PythonReadHandle | None = None,
) -> PythonIndexParts:
    """The engine's fold of a run's Python files: each file of `claims`, every
    file the run parses in walk order, that is Python's read as `python_read`
    reads it, under the module name the claims give it, and the definitions of
    them all registered as pass 2 registers them, around the names `held`
    (`held_names`), with the rows that contain them: a Module's container is
    found in `elements`, the run's structure map `(folder from the root,
    package qn or None)`. Without `local_methods` the methods of a class a
    function declares are left out, as pass 2 leaves them out with
    `CAPTURE_FUNCTION_LOCAL_DEFINITIONS` off; `groups` are as `python_read`
    takes them. What the files import is pointed at the modules Python loads,
    and `PythonIndexParts.linked` says where a name leads from there. With
    `read`, what `python_read_ahead` read of the same files before pass 2, they
    are folded as it read them, but for one the claims now give another module
    name. Raises
    `RuntimeError` when the extension holds no fold of Python, and `ValueError`
    where Python raises on a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_PYTHON_INDEX):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    modules, files, definitions, bases, unreadable, linked = made.python_index(
        repo_path,
        project.name,
        naming,
        claims,
        engine_frame.DOT_SUFFIX,
        exclude,
        unignore,
        held,
        tree_rules(),
        partial(_decoded, repo_path),
        _raw_layout(project.layout),
        py_stdlib.TABLE.read_text(encoding=cs.ENCODING_UTF8),
        list(elements),
        case_table=engine_frame.path_case_table(),
        no_local_methods=not local_methods,
        groups=_raw_groups(groups),
        read=read,
    )
    return PythonIndexParts(
        modules=dict(modules),
        files=[_definition_file(file) for file in files],
        definitions=[
            EngineDefinition(qn, natural, NodeType(label), name, line, column, None)
            for qn, natural, label, name, line, column in definitions
        ],
        bases=[_base(base) for base in bases],
        unreadable=tuple(unreadable),
        linked=linked,
    )


def python_local_types(
    linked: PythonLinkedHandle, callers: Mapping[str, Sequence[RawPythonCaller]]
) -> dict[str, list[dict[str, str] | None]]:
    """The types of the variables of each Python caller of `callers`, by
    module, as `PythonTypeInferenceEngine.build_local_variable_type_map`
    answers them: None for a node its file does not hold. Raises
    `RuntimeError` when the extension holds none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_LOCAL_TYPES):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    found = made.python_local_types(linked, list(callers.items()))
    return dict(zip(callers, found, strict=True))


class PythonNameAsked(NamedTuple):
    """A name of a Python module where it stands: the definition it is in, if
    one, its byte in the source, and whether that definition binds it, or what
    it begins with, itself (`CallResolver.python_local_names`)."""

    module_qn: str
    name: str
    caller_qn: str | None
    call_point: int | None
    is_local: bool = False


class PythonNameMeaning(NamedTuple):
    """What a name means where it stands: the kind of import that binds it and
    what to, as `CallResolver._py_scope_visible_import` says it; the
    definitions it may be where that is not one import for sure; what an import
    binds it to there and the class it names there; and whether a call of it
    means different things in different places."""

    kind: str
    target: str | None
    possible: list[str] | None
    imported: str | None
    class_qn: str | None
    depends_on_place: bool


def python_imports(
    linked: PythonLinkedHandle,
    asked: Sequence[PythonNameAsked],
    imported: Sequence[str],
) -> tuple[list[PythonNameMeaning], list[str | None]]:
    """What each name of `asked` means where it stands, and the definition each
    name of `imported`, which an import has, leads to, as Python's call pass
    reads them. Raises `RuntimeError` when the extension holds none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_IMPORTS):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    meanings, targets = made.python_imports(linked, list(asked), list(imported))
    return [PythonNameMeaning(*meaning) for meaning in meanings], targets


class PythonCall(NamedTuple):
    """A call as the call pass asks about it
    (`CallResolver.resolve_function_call`): its name as it is written, its byte
    in the source, whether it makes an instance, what it is made on, and
    whether only what its receiver is bound to counts."""

    name: str
    call_point: int | None
    constructing: bool = False
    receiver: cs.CallReceiver = cs.CallReceiver.OTHER
    require_bound_receiver: bool = False


class PythonCalls(NamedTuple):
    """The calls of one caller in the order the call pass asks about them: the
    caller, the class it is in, the start byte, end byte and kind of its node,
    and the types of its variables. Without a node the caller is not read
    again: what was read of the one of its name before holds."""

    caller_qn: str | None
    class_context: str | None
    node: tuple[int, int, str] | None
    local_types: dict[str, str]
    calls: list[PythonCall]


class PythonCallee(NamedTuple):
    """What a call's name leads to: the definition's label and qualified name,
    how sure that is (`EdgeResolution.EXACT`, a `HeuristicKind`, or
    `EdgeResolution.HEURISTIC` for the nearest definition of the name), and
    then which that was and of how many."""

    callee: tuple[str, str] | None
    resolution: str
    nearest: tuple[str, int] | None


def python_callees(
    linked: PythonLinkedHandle,
    foreign_bases: Mapping[str, list[str]],
    asked: Mapping[str, Sequence[PythonCalls]],
) -> dict[str, list[list[PythonCallee] | None]]:
    """What the calls of each caller of each module in `asked` lead to, as
    `CallResolver.resolve_function_call` answers them one after the other: None
    for a caller its file does not hold. `foreign_bases`: what each class of
    another language extends. Raises `RuntimeError` when the extension holds
    none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_CALLEES):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    found = made.python_callees(linked, dict(foreign_bases), list(asked.items()))
    return {
        module_qn: [
            None if calls is None else [PythonCallee(*callee) for callee in calls]
            for calls in callers
        ]
        for module_qn, callers in zip(asked, found, strict=True)
    }


class PythonPlacedCall(NamedTuple):
    """A call where it stands, and what a type checker says of it: the
    definition's qualified name, an empty one for a call that leaves the
    project, None where it says nothing (`resolve_python_call_site`)."""

    start: int
    end: int
    told: str | None = None


class PythonPlacedCalls(NamedTuple):
    """`PythonCalls`, each call by where it stands."""

    caller_qn: str | None
    class_context: str | None
    node: tuple[int, int, str]
    local_types: dict[str, str]
    calls: list[PythonPlacedCall]


class PythonReach(NamedTuple):
    """What a call can reach: the name it is read as, the definitions, the
    class of its receiver by each view of the variables that has no definition
    of the member, with whether there may be more, and the function whose
    result is called, with whether that is sure."""

    name: str
    callees: list[PythonCallee]
    missed: tuple[list[str | None], bool] | None = None
    factory: tuple[str, bool] | None = None


def python_reached(
    linked: PythonLinkedHandle,
    foreign_bases: Mapping[str, list[str]],
    asked: Mapping[str, Sequence[PythonPlacedCalls]],
) -> dict[str, list[list[PythonReach | None] | None]]:
    """Which definitions the calls of each caller of each module in `asked` can
    reach, as the call pass decides before it writes an edge
    (`CallProcessor._ingest_named_call`): None for a caller its file does not
    hold, and for a call of no name. `foreign_bases` as for `python_callees`.
    Raises `RuntimeError` when the extension decides none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_REACHED):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)

    def reach(raw: engine_frame.RawPythonReach | None) -> PythonReach | None:
        if raw is None:
            return None
        name, callees, missed, factory = raw
        callees = [PythonCallee(*callee) for callee in callees]
        return PythonReach(name, callees, missed, factory)

    found = made.python_reached(linked, dict(foreign_bases), list(asked.items()))
    return {
        module_qn: [
            None if calls is None else [reach(call) for call in calls]
            for calls in callers
        ]
        for module_qn, callers in zip(asked, found, strict=True)
    }


# The row and the column of the name that a call calls, from 0, and that name.
type PythonCalledName = tuple[int, int, str]


class PythonEdge(NamedTuple):
    """A relationship a caller writes: its type, the label and the qualified
    name of what it leads to, and its properties."""

    rel_type: str
    label: str
    target: str
    properties: PropertyDict


def python_edges(
    linked: PythonLinkedHandle,
    foreign_bases: Mapping[str, list[str]],
    asked: Mapping[str, Sequence[PythonPlacedCalls]],
) -> dict[str, list[list[PythonEdge] | None]]:
    """The edges that each caller of each module in `asked` writes, as the call
    pass does (`CallProcessor._ingest_function_calls`): those of its properties
    and operators, of the functions it hands on, of its calls and of its `with`
    statements. None for a caller its file does not hold. `foreign_bases` as
    for `python_callees`. Raises `RuntimeError` when the extension writes
    none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_EDGES):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    found = made.python_edges(linked, dict(foreign_bases), list(asked.items()))
    return {
        module_qn: [
            None if edges is None else [PythonEdge(*edge) for edge in edges]
            for edges in callers
        ]
        for module_qn, callers in zip(asked, found, strict=True)
    }


def python_file_edges(
    linked: PythonLinkedHandle,
    foreign_bases: Mapping[str, list[str]],
    asked: Mapping[str, Mapping[PythonCalledName, str]],
    written: Callable[[str, PythonFileCalls | None], None],
    strings: StringCallNames | None = None,
    before: PythonFlowsHandle | None = None,
    io: bool = False,
) -> RawPythonRunEdges:
    """What the call pass writes for the file of each module in `asked`
    (`CallProcessor.process_calls_in_file`): `written` is given the module and
    what its calls leave, the rows of its functions first in the order they
    stand, then those of what the module runs or refers to when it is loaded,
    of its classes' methods, and of the module's own calls; None for a module
    that cannot be read any more, or not as the index was made of it. Returned
    are the rows that take every file, from a function that calls its
    parameter to what any file's calls hand it
    (`CallProcessor.finalize_callable_param_flow`), and what the next call
    takes for `before`, of the files that its `asked` leaves out.

    `asked`: what a type checker says of a module's calls, as
    `PythonPlacedCall.told`; `foreign_bases` as for `python_callees`;
    `strings` are the dispatchers `.cgr.toml` declares
    (`go_engine.string_call_names`). With `io`, each file lists its callers as
    the I/O group's walks read them (`SpanCaller`). Raises `RuntimeError` when
    the extension writes none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_FILE_EDGES):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    calls = [
        (module_qn, [(*place, name) for place, name in told.items()])
        for module_qn, told in asked.items()
    ]
    return made.python_file_edges(
        linked,
        dict(foreign_bases),
        calls,
        lambda module_qn, raw: written(
            module_qn, None if raw is None else _file_calls(raw)
        ),
        strings,
        before,
        io,
    )


def _file_calls(raw: engine_frame.RawPythonFileCalls) -> PythonFileCalls:
    rows, awaited, missed, constructors, made_with, callers = raw
    return PythonFileCalls(
        rows=rows,
        awaited=awaited,
        missed=missed,
        constructors={
            class_qn: (tuple(parameters), tuple(attributes))
            for class_qn, parameters, attributes in constructors
        },
        made_with=made_with,
        callers=[span_caller(one) for one in callers],
    )


class CallWriter:
    """Writes the engine's walk of Python's calls into a run, as JS/TS's is
    (`js_ts_engine.CallWriter`): each file's rows through `sink` as the engine
    hands them over, then those that take every file, and the names that a
    file added later may define beside those the run recorded for the module in
    `unresolved`. `unread` names the modules the engine could not read, or not
    as the index was made of them."""

    def __init__(
        self, unresolved: MutableMapping[str, set[str]], sink: IngestorProtocol
    ) -> None:
        self.unresolved = unresolved
        self.unread: list[str] = []
        self._sink = sink
        self.files = 0
        self._relationships = 0

    def write(self, module_qn: str, calls: PythonFileCalls | None) -> None:
        if calls is None:
            self.unread.append(module_qn)
            return
        # Before its rows: a file is begun even where the graph refuses them.
        self.files += 1
        self._relationships += write_call_rows(calls.rows, self._sink)
        if calls.awaited:
            self.unresolved.setdefault(module_qn, set()).update(calls.awaited)

    def finish(self, rows: Iterable[GoCallRow]) -> None:
        self._relationships += write_call_rows(rows, self._sink)
        logger.debug(
            f"The Rust engine wrote Python's calls: {self.files} files, {self._relationships} relationships"
        )


def definition_rows(files: Iterable[PythonDefinitionFile]) -> list[PythonFileRows]:
    """The rows of `files` as `js_ts_engine.write_definition_rows` takes a
    file's: its definitions' nodes with its members', and what contains or
    declares each."""
    return [
        PythonFileRows(
            path=file.path,
            nodes=[*file.rows, *file.members],
            updates=(),
            relationships=file.relationships,
            digest=file.digest,
            pending=file.pending,
        )
        for file in files
    ]
