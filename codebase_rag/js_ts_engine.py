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
and the default export, what an invoked direct export calls at load, the
prototype links). A run whose selection puts the family on Rust, which only
a preview can (`index_engine.PREVIEW`), reads its JS/TS files through the
engine at stage 6 and keeps the summaries (`GraphUpdater.js_ts_engine_files`);
nothing is written from them. Pass 2 still registers and writes every JS/TS
definition.

The fold (`js_ts_index`) names every file of the run as the frame names
modules, registers each JS/TS file's definitions in the project's registry in
walk order, around the names other languages hold under a JS/TS module's name
(`held_names`), resolves each class's bases as the class pass did, other
languages' definitions included (`other_bases`), and fills JS/TS's own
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
the module extras' prototype INHERITS and load-time CALLS, with the nodes pass
2 writes twice written twice. The run writes them at stage 6, right after the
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
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from loguru import logger

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from . import logs as ls
from .engine_frame import (
    ModuleClaim,
    RawGoDefinitionLink,
    RawGoDefinitionRow,
    RawJsTsDefinitionRows,
    RawJsTsFolded,
    RawJsTsHeldName,
    RawJsTsImport,
    RawJsTsOther,
    RawJsTsPending,
    RawNodeId,
)
from .go_engine import GoPendingFacts, GoRowsGate, pending_facts
from .language_spec import get_language_for_extension
from .parsers.class_ingest.base_targets import base_target_kinds
from .parsers.native_trees import rules as tree_rules
from .services import IngestorProtocol
from .types_defs import (
    DeferredImportEdge,
    EngineDefinition,
    GoDefinitionLink,
    GoDefinitionRow,
    GoFileProps,
    JsTsClaim,
    JsTsClassParents,
    JsTsDefinitionFile,
    JsTsDefinitionRows,
    JsTsExport,
    JsTsExtras,
    JsTsFoldedFile,
    JsTsImports,
    JsTsIndexParts,
    JsTsMemberGroups,
    JsTsParentRef,
    JsTsPrototypeLink,
    JsWorkspaceMemo,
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
    imports: ImportProcessor | None = None,
) -> list[JsTsDefinitionFile | None]:
    """Each file of `claims` read under `repo_path` by the engine and
    summarised, in order: its rows as pass 2 writes them, its Module's
    first, with every property but the file's paths and the run's marks;
    None for a file the engine could not read or parse, as pass 2 registers
    nothing of it. With `imports`, the import processor whose rules resolve
    the files' specifiers, each file's import tables too. Raises
    `RuntimeError` when the extension holds no JS/TS engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_READ):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    read = made.js_ts_read(
        repo_path,
        [(claim.path, claim.language, claim.module_qn) for claim in claims],
        tree_rules(),
        None if imports is None else partial(_resolve, imports),
    )
    return [None if file is None else _definition_file(file) for file in read]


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
    repo_path: Path,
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
) -> JsTsIndexParts:
    """The engine's fold of a run's files: `claims` are every file the run
    parses, in walk order; `held` the names other languages hold under a
    JS/TS module's name (`held_names`); `imports` the import processor whose
    rules resolve the files' specifiers; `others` answers the simple names
    the files' bases are searched by with the definitions of other languages
    each finds (`other_bases`). With `rows_paths` (from the root), each of
    those files the fold read also gets its definition rows, its Module
    contained by `elements`, the run's structure map `(folder from the
    root, package qn or None)` and carrying the specifiers pass 2 noted
    unresolved in it (`_as_noted`), its members those of the capture groups
    `groups` turns on, and what its pass 2 queues for after stage 6. Without
    `index`, stage 6 names no deferred base and the parts hold no parents or
    index text: the rows read neither. Raises `RuntimeError` when the
    extension holds no JS/TS fold, and `ValueError` where Python raises on
    a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_JS_TS_INDEX):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    groups = groups or JsTsMemberGroups()
    modules, files, definitions, simple_names, parents, text, unreadable, rows = (
        made.js_ts_index(
            repo_path,
            project_name,
            naming,
            claims,
            engine_frame.DOT_SUFFIX,
            exclude,
            unignore,
            held,
            tree_rules(),
            partial(_resolve, imports),
            sorted(imports._js_missing_file_modules),
            others,
            rows_paths=None if rows_paths is None else sorted(rows_paths),
            elements=list(elements),
            case_table=engine_frame.path_case_table(),
            parameters=groups.parameters,
            fields=groups.fields,
            variants=groups.variants,
            index=index,
        )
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
    )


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
    """The definitions of other languages a JS/TS base written as one of
    `names` (or ending in one) may name, each with its label, the walk index
    of the file declaring it, which says whether the class pass could see
    it, and the names among `names` it is found by: the base kinds of JS/TS
    (`base_target_kinds`) alone. Its file is the module of its own language
    its name extends furthest; one with none is left out."""
    kinds = base_target_kinds(cs.SupportedLanguage.JS)
    found: dict[str, tuple[str, int, list[str]]] = {}
    for name in names:
        for qn in sorted(simple_names.get(name, ())):
            language = registry.language_of(qn)
            label = registry.get(qn)
            if language in cs.JS_TS_LANGUAGES or label not in kinds:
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


def _resolve(
    imports: ImportProcessor, requests: Sequence[tuple[str, str, bool]]
) -> list[tuple[str, bool, bool]]:
    """The bridge to Python's module resolution, which moves to the engine
    in its own step (PHASE4_JSTS.md, section 4): each `(module, specifier,
    require)` the engine read, answered with the module or external name it
    resolves to, whether that is a workspace package, and whether it is a
    relative specifier naming no file, by the rules `imports` read. The
    import pass's marks of files that are missing stay as it left them, as
    the run's call resolution reads them, and a workspace package is looked
    up once for the whole batch, never through the import pass's cache."""
    answers = []
    workspace: JsWorkspaceMemo = {}
    for module_qn, specifier, require in requests:
        target = imports._resolve_js_import_target(
            specifier, module_qn, require, mark_missing=False, workspace_memo=workspace
        )
        answers.append(
            (
                target.module_qn,
                target.is_package,
                _names_no_file(
                    imports, module_qn, specifier, awaits_file=target.awaits_file
                ),
            )
        )
    return answers


def _names_no_file(
    imports: ImportProcessor,
    module_qn: str,
    specifier: str,
    *,
    awaits_file: bool = False,
) -> bool:
    """Whether `_note_unresolved_js_specifier` notes `specifier`: a relative
    specifier inside the project that names no file on disk, or a bare
    specifier awaiting a file under a project rule."""
    if not specifier.startswith(cs.PATH_CURRENT_DIR):
        return awaits_file
    parts = imports._js_relative_target_parts(specifier, module_qn)
    if len(parts) < 2 or parts[0] != imports.project_name:
        return False
    rel = cs.SEPARATOR_SLASH.join(parts[1:])
    return imports._js_module_rel_on_disk(rel) is None


def _definition_file(file: engine_frame.RawJsTsFile) -> JsTsDefinitionFile:
    path, digest, rows, extras, classes, imports = file
    direct_export, load_calls, default_export, links = extras
    return JsTsDefinitionFile(
        path,
        digest,
        [_row(row) for row in rows],
        JsTsExtras(
            direct_export,
            load_calls,
            default_export,
            [JsTsPrototypeLink(*link) for link in links],
        ),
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
    mapping, sites, bare, package, unbound, unresolved, missing = raw
    return JsTsImports(
        dict(mapping),
        {
            local: _site_props(site, alias, imported)
            for local, site, alias, imported in sites
        },
        frozenset(bare),
        frozenset(package),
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
    definition, CONTAINS_MODULE, DEFINES, DEFINES_METHOD, prototype INHERITS
    and load-time CALLS rows, and, with `members`, its Parameter, Field and
    EnumVariant rows and what declares each, which the engine's rows hold
    too (step 4c). Inside `replacing`, the deferred containment edges into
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
    """Each parameter, field and enum variant the engine's rows of one file
    write, when the capture groups asked for them, `(label, qualified
    name)`."""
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
    otherwise than pass 2's held rows do (`held`), or whose parameters,
    fields and enum variants they name otherwise (`held_members`). A digest
    missing on either side matches nothing."""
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
    elif link.rel_type in cs.JS_TS_ENGINE_MEMBER_RELATIONSHIPS:
        # By keyword, as `emit_declared_parameters` and
        # `emit_declared_variants` pass a member's place.
        sink.ensure_relationship_batch(
            link.start, link.rel_type, link.end, properties=link.properties
        )
    else:
        # Positionally, as the prototype pass passes a site.
        sink.ensure_relationship_batch(
            link.start, link.rel_type, link.end, link.properties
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
