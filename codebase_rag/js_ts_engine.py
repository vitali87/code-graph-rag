"""The Rust engine's JavaScript, TypeScript and TSX
(docs/reports/PHASE4_JSTS.md, sections 3 and 11). The family runs on it where
`CGR_INDEX_ENGINE` asks for Rust, and on Python by default until that moves
(step 12); on Python, nothing here runs.

On the engine, a run reads its JS/TS files once, on the engine's pool and before
Python's pass 2, which parses none of them (steps 4d and 8c).
`js_ts_read_ahead` reads those the run re-parses from the bytes the run
hashed and every other from the disk, asks the disk what each file's
specifiers name, and summarises each file as pass 2 registers it
(`rust/cgr_graph_rs/src/engine/js_ts`): the Module, the functions the
function pass names, the classes, interfaces, enums, type aliases and
namespaces with their members and their parents as written, and what the
module extras register after them, each with the properties pass 2 writes on
its node, under the names the file's registrations give them (step 4a). Each
re-parsed file registers its definitions from that read at its place in the
walk (js_ts_hand_back.py), so the files of other languages after it name
theirs around them.

The fold (`js_ts_index`), at stage 6, names every file of the run as the
frame names modules, registers each JS/TS file's definitions in the project's
registry in walk order, around the names other languages hold under a JS/TS
module's name (`held_names`), and resolves each class's bases as the class
pass did, the definitions outside JS/TS it takes included (`other_bases`).
It resolves each specifier by the project's workspace packages and tsconfigs
(step 5, `rust/cgr_graph_rs/src/engine/js_ts/resolve`): each manifest and
tsconfig read comes back with the md5 of its bytes
(`JsTsIndexParts.resolution_reads`), and one edited since the run's walk
hashed it marks the run's JS/TS files to be read again
(`GraphUpdater._check_js_ts_resolution_reads`). `js_ts_resolve` asks the
resolution alone, as the differential test does. It fills JS/TS's own tables
too: the import maps, the export tables, the default and CommonJS exports
(step 6), the Symbol constants, the workspace package imports and the folded
overloads, and writes the project index hand-off's JS/TS sections.

Right after the fold the run fills its own tables from it, for the passes
that are still Python's (js_ts_hand_back.py), and writes the rows of the
files it re-parsed (`write_definition_rows`, steps 4b to 4d): each file's
Module, its definitions and what contains each, CONTAINS_MODULE, DEFINES and
DEFINES_METHOD, the deferred DEFINES resolved as stage 6 resolves them, the
module extras' load-time CALLS, the nodes pass 2 writes twice written twice,
and, when the run's capture groups ask for them, the Parameter, Field,
EnumVariant and Constant nodes with what declares each. Each file's rows
carry what its pass 2 queues for the passes after stage 6
(`JsTsFileRows.pending`): each function's and method's type facts with
the masked spans of its annotations, each parameter's and field's declared
type, and its IMPORTS entries with their sites, each list in Python's order,
which the run puts where its lists stood at the file's place
(`go_engine.GoFactsGate`, the gate Go's files go through). JS/TS writes no
EXPORTS or EXPORTS_MODULE row on either engine: those are C++'s module
exports alone.

The fold also leaves what the call pass reads (`JsTsIndexParts.linked`), and
the engine is asked with it (steps 7 and 8): `js_ts_local_types` answers what
types a caller's variables hold, as the call pass types a receiver,
`js_ts_accessor_uses` which getters and setters its member accesses run,
`js_ts_resolved_names` what a call's name resolves to, `js_ts_callees` what
the call then calls, `js_ts_call_edges` the edges it writes, and
`js_ts_file_edges` all that whole files write of their calls, of the
functions they pass on as values and of what their JSX renders, with the
edges to the functions one file hands to another's parameter. A run asks for
the last for the files it re-parsed, and writes what it answers
(`CallWriter`) in place of Python's call pass
(`GraphUpdater._run_js_ts_calls_on_the_engine`), which still walks them where
the engine's own pass fails. With the `io` capture group on, it also lists
each JS/TS caller with the callee of each call under it (`JsTsCaller`), which
Python's I/O access and flow walks run on (parsers/engine_io_view.py), over
trees Python parses with the grammars the extension compiles
(crate_grammars.py).
"""

from __future__ import annotations

from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from . import logs as ls
from .engine_frame import (
    JsTsFlowsHandle,
    JsTsLinkedHandle,
    JsTsReadHandle,
    JsTsRowsHandle,
    ModuleClaim,
    RawGoDefinitionLink,
    RawGoDefinitionRow,
    RawJsTsCallEdges,
    RawJsTsCaller,
    RawJsTsFileEdges,
    RawJsTsFolded,
    RawJsTsHeldName,
    RawJsTsImport,
    RawJsTsIoCaller,
    RawJsTsOther,
    RawJsTsPending,
    RawJsTsSlots,
    RawNodeId,
)
from .go_engine import (
    Attempts,
    GoPendingFacts,
    StringCallNames,
    pending_facts,
    write_call_rows,
    write_link,
)
from .language_spec import get_indexed_language, parser_extension
from .parsers.class_ingest.base_targets import base_target_kinds
from .parsers.constant_nodes import PendingConstantType
from .parsers.import_processor import put_or_drop
from .parsers.js_ts.reexports import JsExport, JsMemberExport, JsNamespaceExport
from .parsers.native_trees import rules as tree_rules
from .services import IngestorProtocol
from .types_defs import (
    DeferredImportEdge,
    EngineDefinition,
    EngineFlowScan,
    GoDefinitionLink,
    GoDefinitionRow,
    GoFileProps,
    JsTsAccessorCaller,
    JsTsAccessorUse,
    JsTsCallEdge,
    JsTsCallEdges,
    JsTsCallee,
    JsTsCaller,
    JsTsCallsQuery,
    JsTsClaim,
    JsTsClassParents,
    JsTsCompilerCalls,
    JsTsCompilerLinks,
    JsTsDefinitionFile,
    JsTsExport,
    JsTsExtras,
    JsTsFileEdges,
    JsTsFileRows,
    JsTsFoldedFile,
    JsTsFollowed,
    JsTsImports,
    JsTsIndexOptions,
    JsTsIndexParts,
    JsTsLocalTypes,
    JsTsLocation,
    JsTsMemberGroups,
    JsTsNameQuery,
    JsTsParentRef,
    JsTsPrototypeParent,
    JsTsResolution,
    JsTsResolved,
    JsTsResolvedName,
    JsTsSlotDefinition,
    JsTsSlotFile,
    NodeIdentifier,
    NodeType,
    PropertyDict,
    SimpleNameLookup,
)

if TYPE_CHECKING:
    from .function_registry import FunctionRegistryTrie
    from .parsers.import_processor import ImportProcessor


def js_ts_read(
    repo_path: Path,
    claims: Sequence[JsTsClaim],
    project_name: str | None = None,
) -> list[JsTsDefinitionFile | None]:
    """Each file of `claims` read under `repo_path` by the engine and
    summarised, in order: its rows as pass 2 writes them, its Module's
    first, with every property but the file's paths and the run's marks;
    None for a file the engine could not read or parse, as pass 2 registers
    nothing of it. With `project_name`, each file's import tables too, its
    specifiers resolved by the engine's module resolution. Raises
    `RuntimeError` when the extension holds no JS/TS engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_READ):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    read = made.js_ts_read(
        repo_path,
        [(claim.path, claim.language, claim.module_qn) for claim in claims],
        tree_rules(),
        project_name,
    )
    return [None if file is None else _definition_file(file) for file in read]


def js_ts_resolve(
    repo_path: Path, project_name: str, requests: Sequence[tuple[str, str, bool]]
) -> JsTsResolution:
    """The engine's module resolution of the project at `repo_path`: each
    `(importer's path from the root, specifier, require)` of `requests`
    answered in order, what it writes of the manifests and tsconfigs it read
    in the project index hand-off, and each of them with the md5 of the
    bytes read. Raises `RuntimeError` when the extension holds none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_RESOLVE):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    answers, lines, reads = made.js_ts_resolve(repo_path, project_name, requests)
    return JsTsResolution(
        [JsTsResolved(*answer) for answer in answers],
        lines,
        tuple(reads),
    )


def fold_available() -> bool:
    """Whether the extension reads a run's files ahead of pass 2
    (`js_ts_read_ahead`) and folds them (`js_ts_index`), and holds the
    frame's naming it names their modules by."""
    made = engine_frame.engine()
    return (
        made is not None
        and engine_frame.naming_rules() is not None
        and hasattr(made, cs.EG_RUST_JS_TS_READ_AHEAD)
        and hasattr(made, cs.EG_RUST_JS_TS_INDEX)
    )


def js_ts_read_ahead(
    repo_path: Path,
    project_name: str,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    sources: Mapping[str, bytes],
    groups: JsTsMemberGroups,
) -> tuple[JsTsReadHandle, dict[str, JsTsSlotFile]]:
    """The JS/TS files of a run's walk (`claims`, as `js_ts_index` takes
    them) read before pass 2: those the run re-parses from the bytes it read
    itself (`sources`, by their path from the root), so the engine reads what
    the run hashed, however soon a file is edited again, and the others from
    the disk. What the disk says of the files' specifiers is asked now too: a
    file made while the run goes on is the next run's to see. Returns the
    handle `js_ts_index` folds them from, and what pass 2 registers of each
    file of `sources` at its place in the walk, by its path; one the engine
    could not read is left out. Raises `RuntimeError` when the extension reads
    none ahead, and `ValueError` where Python raises on a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_JS_TS_READ_AHEAD):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    family = {
        claim.rel_path for claim in claims if claim.language in cs.JS_TS_LANGUAGES
    }
    own = {path: data for path, data in sources.items() if path in family}
    held, found = made.js_ts_read_ahead(
        repo_path,
        project_name,
        naming,
        claims,
        engine_frame.DOT_SUFFIX,
        exclude,
        unignore,
        tree_rules(),
        own,
        list(own),
        parameters=groups.parameters,
        fields=groups.fields,
        variants=groups.variants,
        constant_limit=cs.CONSTANT_VALUE_MAX_CHARS if groups.constants else None,
        no_local_methods=groups.no_local_methods,
    )
    return held, {slots[0]: _slot_file(slots) for slots in found}


def _slot_file(slots: RawJsTsSlots) -> JsTsSlotFile:
    _path, digest, module_qn, definitions, locations, cut_names = slots
    return JsTsSlotFile(
        digest,
        module_qn,
        [
            JsTsSlotDefinition(
                natural, qn, name, NodeType(label), is_typed, line, column
            )
            for natural, qn, name, label, is_typed, line, column in definitions
        ],
        [JsTsLocation(*location) for location in locations],
        cut_names,
    )


def js_ts_index(
    repo_path: Path,  # NOSONAR
    project_name: str,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    held: Sequence[RawJsTsHeldName],
    others: Callable[[list[str]], list[RawJsTsOther]],
    rows_paths: Collection[str] | None = None,
    elements: Iterable[tuple[str, str | None]] = (),
    groups: JsTsMemberGroups | None = None,
    index: bool = False,
    calls: bool = False,
    compiler: JsTsCompilerLinks | None = None,
    read: JsTsReadHandle | None = None,
) -> JsTsIndexParts:
    """The engine's fold of a run's files: `claims` are every file the run
    parses, in walk order; `held` the names other languages hold under a
    JS/TS module's name (`held_names`); `others` answers the simple names
    the files' bases are searched by with the definitions outside JS/TS
    each finds (`other_bases`). The engine resolves the files' specifiers
    itself, from the manifests and tsconfigs it reads
    (`JsTsIndexParts.resolution_reads`). With `rows_paths` (from the root),
    each of those files the fold read also gets its definition rows, its
    Module contained by `elements`, the run's structure map `(folder from
    the root, package qn or None)`, its members those of the capture groups
    `groups` turns on, and what its pass 2 queues for after stage 6. With
    `read` (`js_ts_read_ahead`), the files are folded and their specifiers
    resolved as they were read ahead of pass 2, for the same `groups`; without
    it, both are read now. With `index`, the parts hold the simple names,
    each class's parents and the index text too, which the comparisons with
    Python's run read and no run does. With `calls`, they hold what the run's
    calls are asked with (`js_ts_local_types`). `compiler` is what the TypeScript compiler
    answered for the files' imports and bases, which stands before what the
    engine finds. Raises `RuntimeError` when the extension
    holds no JS/TS fold, and `ValueError` where Python raises on a
    pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    # An extension from before step 5 folds with Python's resolver, which
    # the fold no longer hands it.
    if (
        made is None
        or naming is None
        or not hasattr(made, cs.EG_RUST_JS_TS_INDEX)
        or not hasattr(made, cs.EG_RUST_JS_TS_RESOLVE)
    ):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    groups = groups or JsTsMemberGroups()
    wanted: JsTsIndexOptions = {}
    if calls:
        wanted["calls"] = True
    if compiler is not None:
        wanted["compiler"] = compiler
    if groups.constants:
        wanted["constant_limit"] = cs.CONSTANT_VALUE_MAX_CHARS
    if read is not None:
        wanted["read"] = read
    (
        modules,
        files,
        definitions,
        simple_names,
        parents,
        text,
        unreadable,
        rows,
        reads,
        *held_linked,
    ) = made.js_ts_index(
        repo_path,
        project_name,
        naming,
        claims,
        engine_frame.DOT_SUFFIX,
        exclude,
        unignore,
        held,
        tree_rules(),
        others,
        rows_paths=None if rows_paths is None else sorted(rows_paths),
        elements=list(elements),
        case_table=engine_frame.path_case_table(),
        parameters=groups.parameters,
        fields=groups.fields,
        variants=groups.variants,
        no_local_methods=groups.no_local_methods,
        index=index,
        **wanted,
    )
    folded = [_folded_file(file) for file in _emptied(files)]
    digests = {file.file.path: file.file.digest for file in folded}
    labels = {qn: NodeType(entry) for qn, *_, entry in definitions if entry is not None}
    return JsTsIndexParts(
        modules={qn: path for qn, path, _language in modules},
        files=folded,
        definitions=[
            EngineDefinition(qn, natural, NodeType(label), name, line, column, None)
            for qn, natural, label, name, line, column, _entry in _emptied(definitions)
        ],
        labels=labels,
        simple_names={name: frozenset(found) for name, found in simple_names},
        parents={qn: list(found) for qn, found in parents},
        index_text=text or "",
        unreadable=tuple(unreadable),
        rows=[
            _FileRows(rows, at, path, digests[path])
            for at, path in enumerate(rows.paths())
        ]
        if rows is not None
        else (),
        resolution_reads=tuple(reads),
        linked=held_linked[0] if held_linked else None,
    )


def js_ts_local_types(
    linked: JsTsLinkedHandle,
    callers: Mapping[str, Sequence[RawJsTsCaller]],
    expression_types: Mapping[tuple[str, int, int], str] | None = None,
) -> dict[str, list[JsTsLocalTypes | None]]:
    """The types of the variables of each JS/TS caller of `callers`, by
    module, as `CallProcessor._caller_local_types` answers them: None for a
    node its file does not hold. `expression_types` is the class the
    TypeScript compiler gives each expression, by `(path from the root, line,
    byte column)`. Raises `RuntimeError` when the extension holds none."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_LOCAL_TYPES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    found = made.js_ts_local_types(
        linked, expression_types or {}, list(callers.items())
    )
    return {
        module_qn: [None if one is None else JsTsLocalTypes(*one) for one in answers]
        for module_qn, answers in zip(callers, found, strict=True)
    }


def js_ts_accessor_uses(
    linked: JsTsLinkedHandle,
    callers: Mapping[str, Sequence[JsTsAccessorCaller]],
    expression_types: Mapping[tuple[str, int, int], str] | None = None,
) -> dict[str, list[list[JsTsAccessorUse] | None]]:
    """The getters and setters each JS/TS caller of `callers` runs by a member
    access, by module and in the order written, as
    `CallProcessor._ingest_js_ts_getter_reads` references them; the rest as in
    `js_ts_local_types`."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_ACCESSOR_USES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    found = made.js_ts_accessor_uses(
        linked, expression_types or {}, list(callers.items())
    )
    return {
        module_qn: [
            None if uses is None else [JsTsAccessorUse(*use) for use in uses]
            for uses in answers
        ]
        for module_qn, answers in zip(callers, found, strict=True)
    }


def js_ts_resolved_names(
    linked: JsTsLinkedHandle,
    asked: Mapping[str, Sequence[JsTsNameQuery]],
    expression_types: Mapping[tuple[str, int, int], str] | None = None,
) -> dict[str, list[JsTsResolvedName | None]]:
    """What the name of each JS/TS call of `asked` resolves to, by module, as
    `CallResolver.resolve_function_call` answers a module's calls in that
    order: None for one whose lookup gave up; the rest as in
    `js_ts_local_types`."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_RESOLVED_NAMES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    found = made.js_ts_resolved_names(
        linked, expression_types or {}, list(asked.items())
    )
    return {
        module_qn: [None if one is None else JsTsResolvedName(*one) for one in answers]
        for module_qn, answers in zip(asked, found, strict=True)
    }


def js_ts_callees(
    linked: JsTsLinkedHandle,
    asked: Mapping[str, Sequence[JsTsCallsQuery]],
    expression_types: Mapping[tuple[str, int, int], str] | None = None,
) -> dict[str, list[list[JsTsCallee | None] | None]]:
    """What each call of the JS/TS callers `asked` calls, by module, as
    `CallProcessor._resolve_call_callee` answers a module's calls in that
    order: None for a call whose lookup gave up; the rest as in
    `js_ts_local_types`."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_CALLEES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    found = made.js_ts_callees(linked, expression_types or {}, list(asked.items()))
    return {
        module_qn: [
            None
            if callees is None
            else [None if one is None else JsTsCallee(*one) for one in callees]
            for callees in answers
        ]
        for module_qn, answers in zip(asked, found, strict=True)
    }


def js_ts_call_edges(
    linked: JsTsLinkedHandle,
    asked: Mapping[str, Sequence[JsTsCallsQuery]],
    compiler: JsTsCompilerCalls | None = None,
) -> dict[str, list[list[JsTsCallEdges | None] | None]]:
    """The edges each call of the JS/TS callers `asked` writes, by module, as
    `CallProcessor._ingest_call_node` writes a module's calls in that order,
    but for the functions it follows through parameters and returns: None for
    a call whose lookup gave up; the rest as in `js_ts_local_types`.
    `compiler` is what the TypeScript compiler says of the calls
    (`TsBindings.calls`)."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_CALL_EDGES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    found = made.js_ts_call_edges(
        linked, compiler or JsTsCompilerCalls(), list(asked.items())
    )
    return {
        module_qn: [
            None
            if calls is None
            else [None if one is None else _call_edges(one) for one in calls]
            for calls in answers
        ]
        for module_qn, answers in zip(asked, found, strict=True)
    }


def js_ts_file_edges(
    linked: JsTsLinkedHandle,
    modules: Sequence[str],
    written: Callable[[str, JsTsFileEdges], None],
    compiler: JsTsCompilerCalls | None = None,
    strings: StringCallNames | None = None,
    before: JsTsFlowsHandle | None = None,
    io: bool = False,
) -> JsTsFollowed:
    """What each JS/TS file of `modules` writes of its calls and of what it
    refers to, as `CallProcessor.process_calls_in_file` writes it but for the
    edges other passes write from there; and what
    `CallProcessor.finalize_callable_param_flow` writes once all of them are
    walked. `written` takes each module with its file's, in the order of
    `modules`, while the engine reads the files after it: those of a large
    repository take gigabytes together. What it raises ends the walk and is
    raised here. A module that is no JS/TS file of the run writes nothing.
    `compiler` is as in `js_ts_call_edges`; `strings` are the dispatchers
    `.cgr.toml` declares (`string_call_names`). `before` is what the same
    updater's last run left (`JsTsFollowed.flows`) of the files `modules`
    leaves out, one of which may hand on or return a function that one of
    `modules` calls. With `io`, each file lists its callers as the I/O group's
    walks read them (`JsTsCaller`)."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_FILE_EDGES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    return JsTsFollowed(
        *made.js_ts_file_edges(
            linked,
            compiler or JsTsCompilerCalls(),
            modules,
            lambda module_qn, raw: written(module_qn, _file_edges(raw)),
            strings,
            before,
            io,
        )
    )


def _file_edges(raw: RawJsTsFileEdges) -> JsTsFileEdges:
    rows, unresolved, callers, digest = raw
    return JsTsFileEdges(rows, unresolved, [_caller(one) for one in callers], digest)


def _caller(raw: RawJsTsIoCaller) -> JsTsCaller:
    kind, start, end, qualified_name, label, callees = raw
    return JsTsCaller(
        kind=kind,
        start_byte=start,
        end_byte=end,
        qualified_name=qualified_name,
        label=label,
        callees={
            span: None if callee is None else (NodeType(callee[0]), callee[1])
            for span, callee in callees
        },
    )


def reads_flow() -> bool:
    """Whether the extension reads a file for `js_ts_flow_scans`."""
    made = engine_frame.engine()
    return made is not None and hasattr(made, cs.EG_RUST_JS_TS_FLOW_SCANS)


def js_ts_flow_scans(
    sources: Sequence[tuple[str, cs.SupportedLanguage, bytes]],
) -> list[EngineFlowScan | None]:
    """What the callable-flow closure of a sync reads of each JS/TS file of
    `sources`, its path, language and bytes, as `go_engine.go_flow_scans`
    reads Go's: in order, None for a parse that did not finish. Raises
    `RuntimeError` when the extension does not read them (`reads_flow`)."""
    made = engine_frame.engine()
    if made is None or not reads_flow():
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    return made.js_ts_flow_scans(sources)


class CallWriter:
    """Writes the engine's call pass into a run, as Go's is
    (`go_engine.hand_back_calls`): each file's rows through `sink` as the
    engine hands them over, then those that take every file, and the names
    each file's calls left unresolved beside those the run recorded for its
    module in `unresolved`."""

    def __init__(
        self, unresolved: MutableMapping[str, set[str]], sink: IngestorProtocol
    ) -> None:
        self.unresolved = unresolved
        self._sink = sink
        self.files = 0
        self._relationships = 0

    def write(self, module_qn: str, edges: JsTsFileEdges) -> None:
        # Before its rows: a file is begun even where the graph refuses them.
        self.files += 1
        self._relationships += write_call_rows(edges.rows, self._sink)
        if edges.unresolved:
            self.unresolved.setdefault(module_qn, set()).update(edges.unresolved)

    def finish(self, followed: JsTsFollowed) -> None:
        self._relationships += write_call_rows(followed.rows, self._sink)
        logger.debug(
            f"The Rust engine wrote JS/TS's calls: {self.files} files, {self._relationships} relationships"
        )


def _call_edges(raw: RawJsTsCallEdges) -> JsTsCallEdges:
    edges, unresolved = raw
    return JsTsCallEdges([JsTsCallEdge(*edge) for edge in edges], unresolved)


def _row(raw: RawGoDefinitionRow) -> GoDefinitionRow:
    label, qualified_name, properties = raw
    return GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))


def _identifier(raw: RawNodeId) -> NodeIdentifier:
    label, key, value = raw
    return (cs.NodeLabel(label), key, value)


def _link(raw: RawGoDefinitionLink) -> GoDefinitionLink:
    start, rel_type, end, properties = raw
    return GoDefinitionLink(
        _identifier(start),
        cs.RelationshipType(rel_type),
        _identifier(end),
        None if properties is None else dict(properties),
    )


class _FileRows(NamedTuple):
    """The rows of the file at `at` of those the engine holds, each list made
    as it is asked for and kept by whoever asks alone."""

    held: JsTsRowsHandle
    at: int
    path: str
    digest: str

    @property
    def nodes(self) -> list[GoDefinitionRow]:
        return [_row(row) for row in self.held.nodes(self.at)]

    @property
    def updates(self) -> list[GoDefinitionRow]:
        return [_row(row) for row in self.held.updates(self.at)]

    @property
    def relationships(self) -> list[GoDefinitionLink]:
        return [_link(link) for link in self.held.relationships(self.at)]

    @property
    def pending(self) -> GoPendingFacts:
        return _pending(self.held.pending(self.at))


def _pending(raw: RawJsTsPending) -> GoPendingFacts:
    """What one JS/TS file's pass 2 queues for after stage 6, as the
    engine read it, in the run's lists' shape."""
    language, module_qn, facts, parameters, fields, imports = raw
    owner = cs.SupportedLanguage(language)
    return pending_facts(
        facts,
        parameters,
        fields,
        [_deferred_import(module_qn, owner, entry) for entry in imports],
    )


def _deferred_import(
    module_qn: str, language: cs.SupportedLanguage, raw: RawJsTsImport
) -> DeferredImportEdge:
    """An IMPORTS entry as `_defer_module_import_edges` queues it, with the
    site the import processor records (`_site_props`), or none for the
    CommonJS destructuring fallback's."""
    full_name, site = raw
    return DeferredImportEdge(
        module_qn,
        full_name,
        language,
        None if site is None else _site_props(*site),
    )


def _emptied[Raw](raw: list[Raw]) -> Iterator[Raw]:
    """The entries of a list the extension made, in order, each let go of as
    the next is asked for: a repository's rows are not held twice while the
    run's own are made of them."""
    raw.reverse()
    while raw:
        yield raw.pop()


def _folded_file(raw: RawJsTsFolded) -> JsTsFoldedFile:
    (
        module_qn,
        file,
        bases,
        exports,
        symbols,
        overloads,
        reread,
        prototypes,
        registered,
        language,
    ) = raw
    return JsTsFoldedFile(
        module_qn,
        _definition_file(file),
        [(list(extends), list(implements)) for extends, implements in bases],
        {name: JsTsExport(target, kind) for name, target, kind in exports},
        frozenset(f"{module_qn}{cs.SEPARATOR_DOT}{name}" for name in symbols),
        None if overloads is None else frozenset(overloads),
        reread,
        [JsTsPrototypeParent(*link) for link in prototypes],
        registered,
        cs.SupportedLanguage(language),
    )


def is_js_ts_path(path: Path) -> bool:
    """Whether the file at `path`, on the disk, is indexed as JS/TS: by its
    extension, or the interpreter a script without one names (#3210)."""
    return get_indexed_language(parser_extension(path)) in cs.JS_TS_LANGUAGES


def held_names(
    registry: FunctionRegistryTrie, modules: Mapping[str, Path]
) -> list[RawJsTsHeldName]:
    """The names other languages' definitions hold under a JS/TS module's
    name, with their labels, which the fold must name JS/TS's around as pass
    2 does: Python registers every language in one registry, so a C# class
    `proj.Core.Util.Helper` of `namespace Util` in `Core.cs` leaves the
    `function Helper` of `Core/Util.ts` its `@line`, and a TypeScript
    interface beside another language's class keeps its name as the class's
    twin. A definition JS/TS registered is told apart by its language."""
    under = {
        qn
        for module_qn, path in modules.items()
        if is_js_ts_path(path)
        for qn in registry.names_under(module_qn)
        if registry.language_of(qn) not in cs.JS_TS_LANGUAGES
    }
    held = []
    for qn in sorted(under):
        name = registry.held_name(qn)
        label = registry.get(qn)
        held.append((*name, None if label is None else str(label)))
    return held


def other_bases(
    registry: FunctionRegistryTrie,
    simple_names: SimpleNameLookup,
    modules: Mapping[str, Path],
    walk_indices: Mapping[Path, int],
    names: list[str],
) -> list[RawJsTsOther]:
    """The definitions outside JS/TS a base written as one of `names` (or
    ending in one) may name: those the class pass takes (`is_nameable`),
    which are of unknown language or share their name with a JS/TS type. Each
    has its label, the walk index of the file declaring it, which says
    whether the class pass could see it, and the names among `names` it is found by: the base kinds of JS/TS
    (`base_target_kinds`) alone. Its file is the module of its own language
    its name extends furthest; one with none is left out."""
    kinds = base_target_kinds(cs.SupportedLanguage.JS)
    found: dict[str, tuple[str, int, list[str]]] = {}
    for name in names:
        for qn in sorted(simple_names.get(name, ())):
            language = registry.language_of(qn)
            label = registry.get(qn)
            if (
                language in cs.JS_TS_LANGUAGES
                or label not in kinds
                or not registry.is_nameable_in(qn, cs.SupportedLanguage.JS)
            ):
                continue
            if qn in found:
                found[qn][2].append(name)
            elif (
                walk := _declaring_walk_index(qn, language, modules, walk_indices)
            ) is not None:
                found[qn] = (str(label), walk, [name])
    return [(qn, label, walk, keys) for qn, (label, walk, keys) in found.items()]


def _declaring_walk_index(
    qn: str,
    language: cs.SupportedLanguage | None,
    modules: Mapping[str, Path],
    walk_indices: Mapping[Path, int],
) -> int | None:
    parts = qn.split(cs.SEPARATOR_DOT)
    for end in range(len(parts) - 1, 0, -1):
        path = modules.get(cs.SEPARATOR_DOT.join(parts[:end]))
        if path is None:
            continue
        own = get_indexed_language(parser_extension(path))
        if language is not None and own != language:
            continue
        if own in cs.JS_TS_LANGUAGES:
            continue
        return walk_indices.get(path)
    return None


def _definition_file(file: engine_frame.RawJsTsFile) -> JsTsDefinitionFile:
    path, digest, rows, extras, classes, imports = file
    direct_export, load_calls, default_export = extras
    return JsTsDefinitionFile(
        path,
        digest,
        [_row(row) for row in rows],
        JsTsExtras(direct_export, load_calls, default_export),
        [
            JsTsClassParents(
                name,
                label,
                append,
                [JsTsParentRef(*parent) for parent in extends],
                [JsTsParentRef(*parent) for parent in implements],
            )
            for name, label, append, extends, implements in classes
        ],
        None if imports is None else _imports(imports),
    )


def _imports(raw: engine_frame.RawJsTsImports) -> JsTsImports:
    (
        mapping,
        sites,
        bare,
        package,
        members,
        unbound,
        unresolved,
        missing,
        dynamic,
    ) = raw
    return JsTsImports(
        dict(mapping),
        {
            local: _site_props(site, alias, imported)
            for local, site, alias, imported in sites
        },
        frozenset(bare),
        frozenset(package),
        frozenset(members),
        [
            (target, _site_props(site, alias, imported))
            for target, site, alias, imported in unbound
        ],
        unresolved,
        missing,
        dict(dynamic),
    )


def _site_props(
    site: tuple[int, int, int, int], alias: str | None, imported: str | None
) -> PropertyDict:
    """An import binding's site as the import processor writes it
    (`_import_site_props`)."""
    line, col, end_line, end_col = site
    props: PropertyDict = {
        cs.KEY_LINE: line,
        cs.KEY_COL: col,
        cs.KEY_END_LINE: end_line,
        cs.KEY_END_COL: end_col,
    }
    if alias is not None:
        props[cs.KEY_ALIAS] = alias
    if imported is not None:
        props[cs.KEY_IMPORTED_NAME] = imported
    return props


def constant_types(found: Sequence[JsTsFileRows]) -> list[PendingConstantType]:
    """The declared types of the constants the engine's rows of `found`
    write, as `emit_constant_rows` queues them for the OF_TYPE pass: each
    typed constant with the module that defines it and the file's path."""
    queued = []
    for rows in found:
        types = {
            row.qualified_name: row.properties.get(cs.KEY_TYPE_NAME)
            for row in rows.nodes
            if row.label == cs.NodeLabel.CONSTANT
        }
        for link in rows.relationships:
            if link.rel_type != cs.RelationshipType.DEFINES_CONSTANT:
                continue
            _, _, module_qn = link.start
            _, _, constant_qn = link.end
            type_name = types.get(constant_qn or "")
            if module_qn and constant_qn and isinstance(type_name, str):
                queued.append(
                    PendingConstantType(constant_qn, module_qn, type_name, rows.path)
                )
    return queued


def write_definition_rows(
    found: Sequence[JsTsFileRows],
    file_props: Mapping[str, GoFileProps],
    sink: IngestorProtocol,
) -> None:
    """Write the engine's rows for JS/TS's files through `sink`: every file's
    node rows first, each with what `file_props` holds for its file (by its
    path from the root), a member's (a parameter's, a field's, an enum
    variant's) as a definition's, then what pass 2 writes again of them as it
    is; then every relationship row, so that no batch flush writes an edge
    before a node it joins.

    A write that raises stops none of the rest, as Go's
    (`go_engine.write_definition_rows`): the files' old subtrees are gone
    already. The first error is raised once every row was tried, and the run
    that raises it commits no hash, so the next one writes them all again."""
    attempts = Attempts()
    nodes = relationships = 0
    for file in found:
        props = file_props.get(file.path, GoFileProps({}, {}))
        for row in file.nodes:
            nodes += 1
            module = row.label == cs.NodeLabel.MODULE
            properties: PropertyDict = dict(row.properties)
            properties.update(props.module if module else props.definition)
            attempts.run(sink.ensure_node_batch, row.label, properties)
        for row in file.updates:
            attempts.run(sink.ensure_node_batch, row.label, dict(row.properties))
    for file in found:
        for link in file.relationships:
            relationships += 1
            attempts.run(write_link, sink, link)
    logger.debug(
        ls.JS_TS_ENGINE_DEFINITIONS_WRITTEN.format(
            files=len(found),
            nodes=nodes,
            relationships=relationships,
        )
    )
    attempts.raise_first()


def _js_export(export: JsTsExport) -> JsExport:
    """An exported name as the import processor holds it."""
    match export.kind:
        case cs.JsExportKind.NAMESPACE:
            return JsNamespaceExport(export.target, local=False)
        case cs.JsExportKind.MEMBER:
            return JsMemberExport(export.target, local=False)
        case cs.JsExportKind.LOCAL:
            return JsExport(export.target, local=True)
        case _:
            return JsExport(export.target, local=False)


def resolution_reads_changed(
    resolution_reads: Sequence[tuple[str, str | None]],
    hashes: Mapping[str, str] | None,
) -> list[str]:
    """Paths whose digest in `resolution_reads` disagrees with the walk
    snapshot `hashes` (excluding files the walk did not hash, or that both
    sides found unreadable)."""
    if hashes is None:
        return []
    return sorted(
        path
        for path, digest in resolution_reads
        if (walked := hashes.get(path)) is not None
        and (None if walked == cs.HASH_CACHE_UNREADABLE else walked) != digest
    )


def hand_back_exports(parts: JsTsIndexParts, imports: ImportProcessor) -> int:
    """Put the engine's export tables in the run's import processor for each
    JS/TS module the fold read, in place of what pass 2 recorded for it:
    each exported name and what it stands for (`js_export_bindings`), the
    definition its `export default` names (`esm_default_exports`) and the
    function a direct `module.exports = function` exports
    (`commonjs_direct_exports`). A table the engine holds nothing in drops
    Python's entry: pass 2 records one only for a module that exports
    something, and an earlier run's that a reused updater still holds is
    stale. Returns how many modules were handed back."""
    for folded in parts.files:
        module_qn = folded.module_qn
        put_or_drop(
            imports.js_export_bindings,
            module_qn,
            {name: _js_export(export) for name, export in folded.exports.items()},
        )
        extras = folded.file.extras
        put_or_drop(imports.esm_default_exports, module_qn, extras.default_export)
        put_or_drop(imports.commonjs_direct_exports, module_qn, extras.direct_export)
    return len(parts.files)
