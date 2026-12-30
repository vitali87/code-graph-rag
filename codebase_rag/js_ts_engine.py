"""The Rust engine's JavaScript, TypeScript and TSX, while their port is under
way (docs/reports/PHASE4_JSTS.md, sections 3 and 11).

Step 4a of phase 4 moves the read and the extraction: the engine reads every
JS/TS file of a run once on its pool, with the md5 of the bytes it read, and
summarises each as pass 2 registers it (`rust/cgr_graph_rs/src/engine/js_ts`):
the Module, the functions the function pass names, the classes, interfaces,
enums, type aliases and namespaces with their members and their parents as
written, and what the module extras register after them, each with the
properties pass 2 writes on its node, under the names the file's
registrations give them, with the tables the module extras fill (the direct
and the default export, what an invoked direct export calls at load). A run whose selection puts the family on Rust, which only
a preview can (`index_engine.PREVIEW`), reads its JS/TS files through the
engine at stage 6 and keeps the summaries (`GraphUpdater.js_ts_engine_files`);
nothing is written from them. Pass 2 still registers and writes every JS/TS
definition.

The fold (`js_ts_index`) names every file of the run as the frame names
modules, registers each JS/TS file's definitions in the project's registry in
walk order, around the names other languages hold under a JS/TS module's name
(`held_names`), resolves each class's bases as the class pass did, the
definitions outside JS/TS it takes included (`other_bases`), and fills JS/TS's own
tables: the import maps, the export tables, the default and CommonJS exports,
the Symbol constants, the workspace package imports and the folded overloads.
It writes the project index hand-off's JS/TS sections as well. Under the
preview the run keeps the fold beside its own registries
(`GraphUpdater.js_ts_engine_index`); nothing is handed back yet.

Step 4b writes JS/TS's definition rows from the engine: asked with
`rows_paths`, the fold also builds, for each JS/TS file pass 2 re-parsed,
the rows pass 2 and stage 6 write of it (`JsTsDefinitionRows`): its Module,
its definitions and what contains each, CONTAINS_MODULE, DEFINES and
DEFINES_METHOD, the deferred DEFINES resolved as stage 6 resolves them, and
the module extras' load-time CALLS, with the nodes pass 2 writes twice written
twice. The run writes them at stage 6, right after the
fold, with what is the file's rather than its source's
(`write_definition_rows`), in place of Python's. Pass 2 still runs for JS/TS,
for the registries and tables it records, so the run's sink holds back what
it writes for a JS/TS file (`JsTsRowsGate`) and lets through, once the
engine's rows are written, all but what those replace. A file the engine did
not read as pass 2 parsed it, or whose definitions it named otherwise than
pass 2 did, keeps pass 2's rows (`kept_files`), as does a run that stops
before stage 6. With no preview nothing here runs.

Step 4c, as #3974 does for Go, takes from the engine the rest of what pass 2
hands on for such a file. Its rows hold, when the run's capture groups ask
for them, each function's and method's Parameter nodes, each class's and
interface's Field nodes and each TypeScript enum's EnumVariant nodes, with
HAS_PARAMETER, HAS_FIELD and HAS_VARIANT, which the gate then drops of
Python's too. And each file's rows carry what its pass 2 queues for the
passes after stage 6 (`JsTsDefinitionRows.pending`): each function's and
method's type facts with the masked spans of its annotations, each
parameter's and field's declared type, and its IMPORTS entries with their
sites, each list in Python's order. The run takes those out of its lists
where pass 2 queued them for each JS/TS file and puts the engine's in their
place (`go_engine.GoFactsGate`, the gate Go's files go through), for the
files whose rows are the engine's; a kept file keeps Python's, as its rows
do. A file whose members the engine named otherwise than pass 2 did keeps
pass 2's rows and facts too.

Step 5 moves module resolution (PHASE4_JSTS.md, section 4): the engine reads
the project's workspace packages and tsconfigs itself on every run and
resolves each specifier it read (`rust/cgr_graph_rs/src/engine/js_ts/resolve`),
where step 4a's bridge handed each to Python's import processor. The fold's
`index.txt` sections then hold what resolution read (`js_package`,
`js_tsconfig`), and each manifest and tsconfig it read comes back with the
md5 of its bytes (`JsTsIndexParts.resolution_reads`): one edited since the
run's walk hashed it marks the run's JS/TS files to be read again
(`GraphUpdater._check_js_ts_resolution_reads`). `js_ts_resolve` asks the
resolution alone, as the differential test does.

Step 6 hands the export tables back (PHASE4_JSTS.md, section 3, "Stage 6").
The fold builds, as the imports pass and the module extras fill them, each
module's export table (each `export` statement's names, its `* as ns`
re-exports, and what a CommonJS module's `module.exports` publishes), its
ESM default export and the function a direct `module.exports = function`
exports. Right after the fold, those replace what pass 2 recorded for every
JS/TS module the fold read (`hand_back_exports`): the import processor's
`js_export_bindings`, `esm_default_exports` and `commonjs_direct_exports`,
which stage 6's deferred bases, the call pass's re-export walk and the
project index hand-off read. A run whose JS/TS files the engine read
otherwise than pass 2 parsed them, or named otherwise, keeps Python's
(`exports_read_as_pass_2`), as it keeps its rows. JS/TS writes no EXPORTS or
EXPORTS_MODULE row on either engine: those are C++'s module exports alone.

Step 7 moves the call pass, in parts. Asked with `calls`, the fold leaves
what the call pass reads (`JsTsIndexParts.linked`), and it is asked with it:
`js_ts_local_types` answers what types a caller's variables hold, as the
call pass types a receiver, `js_ts_accessor_uses` which getters and setters
its member accesses run, `js_ts_resolved_names` what a call's name resolves
to, `js_ts_callees` what the call then calls, `js_ts_call_edges` the edges it
writes, and `js_ts_file_edges` all that whole files write of their calls, of
the functions they pass on as values and of what their JSX renders, with the
edges to the functions one file hands to another's parameter. A run that
parses every file asks for the last, and writes what it answers
(`hand_back_calls`) in place of Python's call pass, which then neither walks
nor parses a JS/TS file (`GraphUpdater._run_js_ts_calls_on_the_engine`).
Python's pass still walks them on a sync or a re-ingest (step 8), on a run
that captures the I/O group (step 9), and where the engine read, named or
resolved a file otherwise than pass 2, as its index then is not the run's.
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
from typing import TYPE_CHECKING, ClassVar

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from . import logs as ls
from .engine_frame import (
    JsTsFlowsHandle,
    JsTsLinkedHandle,
    ModuleClaim,
    RawGoDefinitionLink,
    RawGoDefinitionRow,
    RawJsTsCallEdges,
    RawJsTsCaller,
    RawJsTsDefinitionRows,
    RawJsTsFolded,
    RawJsTsHeldName,
    RawJsTsImport,
    RawJsTsOther,
    RawJsTsPending,
    RawNodeId,
)
from .go_engine import (
    GoPendingFacts,
    GoRowsGate,
    StringCallNames,
    pending_facts,
    write_call_rows,
)
from .language_spec import get_language_for_extension
from .parsers.class_ingest.base_targets import base_target_kinds
from .parsers.constant_nodes import PendingConstantType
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
    JsTsCallsQuery,
    JsTsClaim,
    JsTsClassParents,
    JsTsCompilerCalls,
    JsTsCompilerLinks,
    JsTsDefinitionFile,
    JsTsDefinitionRows,
    JsTsExport,
    JsTsExtras,
    JsTsFileEdges,
    JsTsFoldedFile,
    JsTsImports,
    JsTsIndexOptions,
    JsTsIndexParts,
    JsTsLocalTypes,
    JsTsMemberGroups,
    JsTsNameQuery,
    JsTsParentRef,
    JsTsResolution,
    JsTsResolved,
    JsTsResolvedName,
    JsTsRunEdges,
    NodeIdentifier,
    NodeType,
    PropertyDict,
    SimpleNameLookup,
)
from .utils.path_utils import cached_relative_path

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
    """Whether the extension holds the fold (`js_ts_index`) and the frame's
    naming it names a run's modules by."""
    made = engine_frame.engine()
    return (
        made is not None
        and engine_frame.naming_rules() is not None
        and hasattr(made, cs.EG_RUST_JS_TS_INDEX)
    )


def js_ts_index(
    repo_path: Path,  # NOSONAR
    project_name: str,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    held: Sequence[RawJsTsHeldName],
    imports: ImportProcessor,
    others: Callable[[list[str]], list[RawJsTsOther]],
    rows_paths: Collection[str] | None = None,
    elements: Iterable[tuple[str, str | None]] = (),
    groups: JsTsMemberGroups | None = None,
    index: bool = True,
    calls: bool = False,
    compiler: JsTsCompilerLinks | None = None,
) -> JsTsIndexParts:
    """The engine's fold of a run's files: `claims` are every file the run
    parses, in walk order; `held` the names other languages hold under a
    JS/TS module's name (`held_names`); `others` answers the simple names
    the files' bases are searched by with the definitions outside JS/TS
    each finds (`other_bases`). The engine resolves the files' specifiers
    itself, from the manifests and tsconfigs it reads now
    (`JsTsIndexParts.resolution_reads`). With `rows_paths` (from the root),
    each of those files the fold read also gets its definition rows, its
    Module contained by `elements`, the run's structure map `(folder from
    the root, package qn or None)` and carrying the specifiers pass 2, by
    `imports`, the run's import processor, noted unresolved in it
    (`_as_noted`), its members those of the capture groups `groups` turns
    on, and what its pass 2 queues for after stage 6. Without `index`,
    stage 6 names no deferred base and the parts hold no parents or index
    text: the rows read neither. With `calls`, which needs the index, the
    parts hold what the run's calls are asked with
    (`js_ts_local_types`). `compiler` is what the TypeScript compiler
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
        index=index,
        **wanted,
    )
    folded = [_folded_file(file) for file in files]
    digests = {file.file.path: file.file.digest for file in folded}
    return JsTsIndexParts(
        modules={qn: path for qn, path, _language in modules},
        files=folded,
        definitions=[
            EngineDefinition(qn, natural, NodeType(label), name, line, column, None)
            for qn, natural, label, name, line, column, _entry in definitions
        ],
        labels={
            qn: NodeType(entry) for qn, *_, entry in definitions if entry is not None
        },
        simple_names={name: frozenset(found) for name, found in simple_names},
        parents={qn: list(found) for qn, found in parents},
        index_text=text or "",
        unreadable=tuple(unreadable),
        rows=[
            _definition_rows(found, digests, imports.unresolved_specifiers)
            for found in rows or ()
        ],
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
    compiler: JsTsCompilerCalls | None = None,
    strings: StringCallNames | None = None,
    before: JsTsFlowsHandle | None = None,
) -> JsTsRunEdges:
    """What each JS/TS file of `modules` writes of its calls and of what it
    refers to, as `CallProcessor.process_calls_in_file` writes it but for the
    edges other passes write from there; and what
    `CallProcessor.finalize_callable_param_flow` writes once all of them are
    walked. A module that is no JS/TS file of the run writes nothing.
    `compiler` is as in `js_ts_call_edges`; `strings` are the dispatchers
    `.cgr.toml` declares (`string_call_names`). `before` is what the same
    updater's last run left (`JsTsRunEdges.flows`) of the files `modules`
    leaves out, one of which may hand on or return a function that one of
    `modules` calls."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_FILE_EDGES):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    files, followed, flows = made.js_ts_file_edges(
        linked, compiler or JsTsCompilerCalls(), modules, strings, before
    )
    return JsTsRunEdges(
        {
            module_qn: JsTsFileEdges(*written)
            for module_qn, written in zip(modules, files, strict=True)
        },
        followed,
        flows,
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


def hand_back_calls(
    found: JsTsRunEdges,
    unresolved: MutableMapping[str, set[str]],
    sink: IngestorProtocol,
) -> None:
    """Write the engine's call pass into a run, as Go's
    (`go_engine.hand_back_calls`): each file's rows through `sink`, then those
    that take every file, and the names each file's calls left unresolved
    beside those the run recorded for its module."""
    relationships = 0
    for module_qn, edges in found.files.items():
        relationships += write_call_rows(edges.rows, sink)
        if edges.unresolved:
            unresolved.setdefault(module_qn, set()).update(edges.unresolved)
    relationships += write_call_rows(found.followed, sink)
    logger.debug(
        f"The Rust engine wrote JS/TS's calls: {len(found.files)} files, {relationships} relationships"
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


def _definition_rows(
    raw: RawJsTsDefinitionRows,
    digests: Mapping[str, str],
    noted: Mapping[str, Collection[str]],
) -> JsTsDefinitionRows:
    path, nodes, updates, links, pending = raw
    return JsTsDefinitionRows(
        path,
        [_row(row) for row in nodes],
        [_as_noted(_row(row), noted) for row in updates],
        [_link(link) for link in links],
        digests[path],
        _pending(pending),
    )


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


def _as_noted(
    row: GoDefinitionRow, noted: Mapping[str, Collection[str]]
) -> GoDefinitionRow:
    """A Module's update with the specifiers pass 2 noted unresolved in it
    (`ImportProcessor.unresolved_specifiers`), as pass 2 wrote it: the
    engine asked the resolver again at stage 6, and a file made since then
    would empty a note that is the only record of an import naming nothing,
    which must stay until pass 2 parses the importer again."""
    if (
        row.label != cs.NodeLabel.MODULE
        or cs.KEY_UNRESOLVED_SPECIFIERS not in row.properties
    ):
        return row
    properties = dict(row.properties)
    properties[cs.KEY_UNRESOLVED_SPECIFIERS] = sorted(noted.get(row.qualified_name, ()))
    return row._replace(properties=properties)


def _folded_file(raw: RawJsTsFolded) -> JsTsFoldedFile:
    module_qn, file, bases, exports, symbols, overloads, reread = raw
    return JsTsFoldedFile(
        module_qn,
        _definition_file(file),
        [(list(extends), list(implements)) for extends, implements in bases],
        {name: JsTsExport(target, kind) for name, target, kind in exports},
        frozenset(f"{module_qn}{cs.SEPARATOR_DOT}{name}" for name in symbols),
        None if overloads is None else frozenset(overloads),
        reread,
    )


def _is_js_ts_path(path: Path) -> bool:
    return get_language_for_extension(path.suffix) in cs.JS_TS_LANGUAGES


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
        if _is_js_ts_path(path)
        for qn, _label in registry.find_with_prefix(module_qn)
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
        own = get_language_for_extension(path.suffix)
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
    mapping, sites, bare, package, members, unbound, unresolved, missing = raw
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


class JsTsRowsGate(GoRowsGate):
    """The run's sink, which holds back what Python's pass 2 writes for a
    JS/TS file while the family's definition rows are the Rust engine's
    (docs/reports/PHASE4_JSTS.md, section 3, "The rows"), as `GoRowsGate`
    holds Go's: each JS/TS file's rows wait inside `holding`, and once the
    engine's rows are written, `release` lets through all but its Module,
    definition, CONTAINS_MODULE, DEFINES, DEFINES_METHOD and load-time CALLS
    rows, and, with `members`, its Parameter, Field, EnumVariant and Constant
    rows and what declares each, which the engine's rows hold too (steps 4c
    and 4d). Inside `replacing`, the deferred containment edges into
    the engine's definitions are dropped."""

    DEFINITION_LABELS: ClassVar[frozenset[str]] = cs.JS_TS_ENGINE_DEFINITION_LABELS
    DEFINITION_RELATIONSHIPS: ClassVar[frozenset[str]] = (
        cs.JS_TS_ENGINE_DEFINITION_RELATIONSHIPS
    )
    MEMBER_LABELS: ClassVar[frozenset[str]] = cs.JS_TS_ENGINE_MEMBER_LABELS
    MEMBER_RELATIONSHIPS: ClassVar[frozenset[str]] = (
        cs.JS_TS_ENGINE_MEMBER_RELATIONSHIPS
    )


def with_pass_2s_imports(
    found: Sequence[JsTsDefinitionRows],
    queued: Mapping[str, GoPendingFacts],
) -> dict[str, GoPendingFacts]:
    """What the engine read of each file of `found` for after stage 6, by
    its path from the root, with pass 2's IMPORTS entries (`queued`) in
    place of the engine's wherever the two differ. The engine resolves a
    file's imports at stage 6, against the files then on disk: one a file
    imports that moved in between leads its import elsewhere than pass 2's
    binding, which the rest of the run reads the name by."""
    facts: dict[str, GoPendingFacts] = {}
    for rows in found:
        if rows.pending is None:
            continue
        pending = rows.pending
        held = queued.get(rows.path)
        if held is not None and held.imports != pending.imports:
            pending = pending._replace(imports=held.imports)
        facts[rows.path] = pending
    return facts


def constant_types(found: Sequence[JsTsDefinitionRows]) -> list[PendingConstantType]:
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


def missing_files_as_pass_2(linked: JsTsLinkedHandle, imports: ImportProcessor) -> bool:
    """Whether the engine finds a file behind an import written with its
    extension (`./fmt.js`) just where the run's pass 2 did, which read the
    files it re-parsed alone. One made or deleted between the two reads leaves
    the import's module its name, and so its IMPORTS entry, while a call
    through it reaches the folder's index on one of them alone."""
    missing = linked.missing_modules()
    return all(
        (module_qn in missing) == is_missing
        for module_qn, is_missing in imports.js_file_modules_checked.items()
    )


def _named(found: JsTsDefinitionRows, labels: Collection[str]) -> set[tuple[str, str]]:
    return {
        (row.label, row.qualified_name)
        for row in (*found.nodes, *found.updates)
        if row.label in labels
    }


def engine_definitions(found: JsTsDefinitionRows) -> set[tuple[str, str]]:
    """Each Module and definition the engine's rows of one file write,
    `(label, qualified name)`."""
    return _named(found, cs.JS_TS_ENGINE_DEFINITION_LABELS)


def engine_members(found: JsTsDefinitionRows) -> set[tuple[str, str]]:
    """Each constant, parameter, field and enum variant the engine's rows of
    one file write, when the capture groups asked for them, `(label,
    qualified name)`."""
    return _named(found, cs.JS_TS_ENGINE_MEMBER_LABELS)


def kept_files(
    found: Sequence[JsTsDefinitionRows],
    parsed: Mapping[str, str | None],
    held: Mapping[str, Collection[tuple[str, str]]],
    held_members: Mapping[str, Collection[tuple[str, str]]] | None = None,
) -> frozenset[str]:
    """The files of `parsed` (by their path from the root, each with the md5
    of the bytes pass 2 parsed) that keep pass 2's rows: one the engine
    built no rows for, as it could not read it; one it read other bytes of,
    edited in between; and one whose Modules and definitions its rows name
    otherwise than pass 2's held rows do (`held`), or whose constants,
    parameters, fields and enum variants they name otherwise
    (`held_members`). A digest missing on either side matches nothing."""
    built = {rows.path: rows for rows in found}
    held_members = held_members or {}
    kept = set()
    for path, digest in parsed.items():
        rows = built.get(path)
        if (
            rows is None
            or digest is None
            or rows.digest != digest
            or engine_definitions(rows) != set(held.get(path, ()))
            or engine_members(rows) != set(held_members.get(path, ()))
        ):
            kept.add(path)
    return frozenset(kept)


def moved_files(
    folded: Sequence[JsTsFoldedFile],
    parsed: Collection[str],
    judged: Mapping[str, str],
) -> frozenset[str]:
    """The files the fold read that pass 2 did not re-parse (`parsed`, by
    their path from the root) and whose bytes are not those the run judged
    them by (`judged`, each file's md5): edited since, or never judged. The
    registry the run keeps holds what the judged bytes define, and the rows
    of every re-parsed file hang off it: a definition gone from one of these
    for the read would leave a member of another file to its module."""
    return frozenset(
        found.file.path
        for found in folded
        if found.file.path not in parsed
        and judged.get(found.file.path) != found.file.digest
    )


def _write_file_nodes(
    file: JsTsDefinitionRows,
    props: GoFileProps,
    sink: IngestorProtocol,
    written: set[tuple[str, str]],
) -> None:
    for row in file.nodes:
        properties: PropertyDict = dict(row.properties)
        if row.label == cs.NodeLabel.MODULE:
            properties.update(props.module)
        else:
            properties.update(props.definition)
            if row.label in cs.JS_TS_ENGINE_DEFINITION_LABELS:
                written.add((row.label, row.qualified_name))
        sink.ensure_node_batch(row.label, properties)
    for row in file.updates:
        sink.ensure_node_batch(row.label, dict(row.properties))


def _write_relationship_row(link: GoDefinitionLink, sink: IngestorProtocol) -> None:
    if link.properties is None:
        sink.ensure_relationship_batch(link.start, link.rel_type, link.end)
    else:
        # By keyword, as `emit_declared_parameters` and
        # `emit_declared_variants` pass a member's place.
        sink.ensure_relationship_batch(
            link.start, link.rel_type, link.end, properties=link.properties
        )


def write_definition_rows(
    found: Sequence[JsTsDefinitionRows],
    file_props: Mapping[str, GoFileProps],
    sink: IngestorProtocol,
    then: Callable[[frozenset[tuple[str, str]]], None] | None = None,
    after_file_relationships: Callable[[str], None] | None = None,
) -> frozenset[tuple[str, str]]:
    """Write the engine's rows for JS/TS's files through `sink`: every
    file's node rows, each with what `file_props` holds for its file (by its
    path from the root), then what pass 2 writes again of them as it is;
    then `then`, with each definition written, for what else must reach
    `sink` before them; then every relationship row, so that no batch flush
    writes an edge before a node it joins. Each member's row (a parameter's,
    a field's, an enum variant's) carries its file's paths as a definition's
    does. When `after_file_relationships` is given, it is called with each
    file's path after all of that file's relationships have been submitted.
    Returns each definition written, `(label, qualified name)`: the deferred
    links Python resolves into them are the engine's too
    (`JsTsRowsGate.replacing`)."""
    written: set[tuple[str, str]] = set()
    for file in found:
        props = file_props.get(file.path, GoFileProps({}, {}))
        _write_file_nodes(file, props, sink, written)
    if then is not None:
        then(frozenset(written))
    relationships = 0
    for file in found:
        for link in file.relationships:
            _write_relationship_row(link, sink)
            relationships += 1
        if after_file_relationships is not None:
            after_file_relationships(file.path)
    logger.debug(
        ls.JS_TS_ENGINE_DEFINITIONS_WRITTEN.format(
            files=len(found), nodes=len(written), relationships=relationships
        )
    )
    return frozenset(written)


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


def exports_read_as_pass_2(
    parts: JsTsIndexParts,
    parsed: Mapping[str, str | None],
    modules: Mapping[str, Path],
    repo_path: Path,
    judged: Mapping[str, str] | None = None,
    resolution_changed: bool = False,
) -> bool:
    """Whether the engine's export tables can stand for the run's: it read
    every JS/TS file of the walk, each file of `parsed` (by its path from
    the root, with the md5 of the bytes pass 2 parsed) as pass 2 parsed it,
    every unchanged file against `judged`, all resolution inputs matching the
    walk (`not resolution_changed`), and named each module the file the run's
    module map (`modules`) names. Otherwise the tables name definitions by
    other bytes, rules or names than the registries they are read against,
    which are still pass 2's, and the run keeps pass 2's tables, as it keeps
    its rows (`kept_files`). A digest missing on either side matches nothing."""
    if parts.unreadable or resolution_changed:
        return False
    if judged is not None and moved_files(parts.files, parsed, judged):
        return False
    for folded in parts.files:
        path = folded.file.path
        named = modules.get(folded.module_qn)
        if named is None or cached_relative_path(named, repo_path).as_posix() != path:
            return False
        if path in parsed and (
            (digest := parsed[path]) is None or digest != folded.file.digest
        ):
            return False
    return True


def _put[V](table: dict[str, V], module_qn: str, value: V | None) -> None:
    if value is None:
        table.pop(module_qn, None)
    else:
        table[module_qn] = value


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
        _put(
            imports.js_export_bindings,
            module_qn,
            {name: _js_export(export) for name, export in folded.exports.items()}
            or None,
        )
        extras = folded.file.extras
        _put(imports.esm_default_exports, module_qn, extras.default_export)
        _put(imports.commonjs_direct_exports, module_qn, extras.direct_export)
    return len(parts.files)
