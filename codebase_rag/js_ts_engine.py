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
from pathlib import Path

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
    JsTsParentRef,
    JsTsPrototypeLink,
)


def js_ts_read(
    repo_path: Path, claims: Sequence[JsTsClaim]
) -> list[JsTsDefinitionFile | None]:
    """Each file of `claims` read under `repo_path` by the engine and
    summarised, in order: its rows as pass 2 writes them, its Module's
    first, with every property but the file's paths and the run's marks;
    None for a file the engine could not read or parse, as pass 2 registers
    nothing of it. Raises `RuntimeError` when the extension holds no JS/TS
    engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_JS_TS_READ):
        raise RuntimeError(ex.JS_TS_ENGINE_MISSING)
    read = made.js_ts_read(
        repo_path,
        [(claim.path, claim.language, claim.module_qn) for claim in claims],
        tree_rules(),
    )
    return [None if file is None else _definition_file(file) for file in read]


def _definition_file(file: engine_frame.RawJsTsFile) -> JsTsDefinitionFile:
    path, digest, rows, extras, classes = file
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
    )
