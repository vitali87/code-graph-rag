"""The Rust engine's Python, while its port is under way
(docs/reports/PHASE4_PYTHON.md, sections 3 and 11).

Step 4a of phase 4 moves the read and the extraction: the engine reads every
Python file of a run once on its pool, with the md5 of the bytes it read, and
summarises each as pass 2 registers it (`rust/cgr_graph_rs/src/engine/py`):
the Module, the functions, and the classes with their methods, each with the
properties pass 2 writes on its node, under the names the file's
registrations give them; the names its `__all__` lists; its imports as
written; what those bind, as the import processor keeps it; and what the
module's names hold once it has run (`parsers/python_runtime_exports.py`). So
far it reads only: a run whose selection puts Python on Rust, which only a
preview can (`index_engine.PREVIEW`), reads its Python files through the
engine at stage 6 and keeps the summaries
(`GraphUpdater.python_engine_files`); nothing is written from them. Pass 2
still registers and writes every Python definition, a notebook's too, which
the engine does not read yet. The module names come from the run, until the
engine's fold names them, and so does where the project keeps its packages
(`PythonProject`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from .parsers.native_trees import rules as tree_rules
from .parsers.python_layout import PythonLayout
from .parsers.python_runtime_exports import (
    DeferredRuntimeBinding,
    PythonRuntimeExports,
    RuntimeBindingValue,
)
from .types_defs import (
    GoDefinitionRow,
    PropertyDict,
    PythonClaim,
    PythonDefinitionFile,
    PythonImport,
    PythonImportEdge,
    PythonImportTables,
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


def _edge_site(raw: engine_frame.RawPythonEdgeSite) -> PropertyDict:
    """An import's site as `_import_site_props` writes it."""
    (line, col, end_line, end_col), alias, imported_name, scope = raw
    site: PropertyDict = {
        cs.KEY_LINE: line,
        cs.KEY_COL: col,
        cs.KEY_END_LINE: end_line,
        cs.KEY_END_COL: end_col,
    }
    named = {
        cs.KEY_ALIAS: alias,
        cs.KEY_IMPORTED_NAME: imported_name,
        cs.KEY_IMPORT_SCOPE: scope,
    }
    site.update({key: value for key, value in named.items() if value is not None})
    return site


def _import_tables(raw: engine_frame.RawPythonBindings) -> PythonImportTables:
    mapping, order, scopes, rebinds, conditional, edges = raw
    return PythonImportTables(
        mapping=dict(mapping),
        binding_order=None if order is None else tuple(order),
        import_scopes={name: cs.ImportScope(scope) for name, scope in scopes},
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


def _definition_file(raw: engine_frame.RawPythonFile) -> PythonDefinitionFile:
    path, digest, rows, exported, imports, bindings, runtime = raw
    return PythonDefinitionFile(
        path=path,
        digest=digest,
        rows=[
            GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))
            for label, qualified_name, properties in rows
        ],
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
        bindings=_import_tables(bindings),
        runtime=None if runtime is None else _runtime_exports(runtime),
    )


def python_read(
    repo_path: Path, claims: Sequence[PythonClaim], project: PythonProject
) -> list[PythonDefinitionFile | None]:
    """Each file of `claims` read under `repo_path` by the engine and
    summarised, in order: its rows as pass 2 writes them, its Module's
    first, with every property but the file's paths, the run's marks and
    what other files decide, the names its `__all__` lists, its imports as
    they are written, what they bind in `project` and what its names hold once
    it has run; None for a file the engine could not read or parse, as pass 2
    registers nothing of it. Raises
    `RuntimeError` when the extension holds no Python engine."""
    made = engine_frame.engine()
    if made is None or not hasattr(made, cs.EG_RUST_PYTHON_READ):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)

    def decode(path: str, source: bytes) -> bytes:
        return encoded_source(source, cs.SupportedLanguage.PYTHON, repo_path / path)

    read = made.python_read(
        repo_path,
        [(claim.path, claim.module_qn) for claim in claims],
        tree_rules(),
        decode,
        (project.name, _raw_layout(project.layout)),
    )
    return [None if file is None else _definition_file(file) for file in read]
