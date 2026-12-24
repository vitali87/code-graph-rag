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
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from .engine_frame import ModuleClaim, RawJsTsFolded, RawJsTsHeldName, RawJsTsOther
from .language_spec import get_language_for_extension
from .parsers.class_ingest.base_targets import base_target_kinds
from .parsers.native_trees import rules as tree_rules
from .types_defs import (
    EngineDefinition,
    GoDefinitionRow,
    JsTsClaim,
    JsTsClassParents,
    JsTsDefinitionFile,
    JsTsExport,
    JsTsExtras,
    JsTsFoldedFile,
    JsTsImports,
    JsTsIndexParts,
    JsTsParentRef,
    JsTsPrototypeLink,
    JsWorkspaceMemo,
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
) -> JsTsIndexParts:
    """The engine's fold of a run's files: `claims` are every file the run
    parses, in walk order; `held` the names other languages hold under a
    JS/TS module's name (`held_names`); `imports` the import processor whose
    rules resolve the files' specifiers; `others` answers the simple names
    the files' bases are searched by with the definitions of other languages
    each finds (`other_bases`). Raises `RuntimeError` when the extension
    holds no JS/TS fold, and `ValueError` where Python raises on a
    pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_JS_TS_INDEX):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    modules, files, definitions, simple_names, parents, text, unreadable = (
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
        )
    )
    return JsTsIndexParts(
        modules={qn: path for qn, path, _language in modules},
        files=[_folded_file(file) for file in files],
        definitions=[
            EngineDefinition(qn, natural, NodeType(label), name, line, column, None)
            for qn, natural, label, name, line, column, _entry in definitions
        ],
        labels={
            qn: NodeType(entry) for qn, *_, entry in definitions if entry is not None
        },
        simple_names={name: frozenset(found) for name, found in simple_names},
        parents={qn: list(found) for qn, found in parents},
        index_text=text,
        unreadable=tuple(unreadable),
    )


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
        [
            GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))
            for label, qualified_name, properties in rows
        ],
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
