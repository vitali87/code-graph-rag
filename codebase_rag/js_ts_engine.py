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
definition. The module names come from the run, until the engine's fold
names them.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from .parsers.native_trees import rules as tree_rules
from .types_defs import (
    GoDefinitionRow,
    JsTsClaim,
    JsTsClassParents,
    JsTsDefinitionFile,
    JsTsExtras,
    JsTsImports,
    JsTsParentRef,
    JsTsPrototypeLink,
    PropertyDict,
)

if TYPE_CHECKING:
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


def _resolve(
    imports: ImportProcessor, requests: Sequence[tuple[str, str, bool]]
) -> list[tuple[str, bool, bool]]:
    """The bridge to Python's module resolution, which moves to the engine
    in its own step (PHASE4_JSTS.md, section 4): each `(module, specifier,
    require)` the engine read, answered with the module or external name it
    resolves to, whether that is a workspace package, and whether it is a
    relative specifier naming no file, by the rules `imports` read. The
    import pass's marks of files that are missing stay as it left them, as
    the run's call resolution reads them."""
    answers = []
    for module_qn, specifier, require in requests:
        target = imports._resolve_js_import_target(
            specifier, module_qn, require, mark_missing=False
        )
        answers.append(
            (
                target.module_qn,
                target.is_package,
                _names_no_file(imports, module_qn, specifier),
            )
        )
    return answers


def _names_no_file(imports: ImportProcessor, module_qn: str, specifier: str) -> bool:
    """Whether `_note_unresolved_js_specifier` notes `specifier`: a relative
    specifier inside the project that names no file on disk."""
    if not specifier.startswith(cs.PATH_CURRENT_DIR):
        return False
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
