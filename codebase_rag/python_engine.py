"""The Rust engine's Python, while its port is under way
(docs/reports/PHASE4_PYTHON.md, sections 3 and 11).

Step 4a of phase 4 moves the read and the extraction: the engine reads every
Python file of a run once on its pool, with the md5 of the bytes it read, and
summarises each as pass 2 registers it (`rust/cgr_graph_rs/src/engine/py`):
the Module, the functions, and the classes with their methods, each with the
properties pass 2 writes on its node; the names its `__all__` lists; its
imports as written; what those bind, as the import processor keeps it; and
what the module's names hold once it has run
(`parsers/python_runtime_exports.py`). The fold then names the modules from
the run's walk and registers every file's definitions in one registry, as
pass 2's does, around the names other languages and notebooks hold
(`held_names`), points each import at a module Python can load, as stage 6
does first, and answers where a name leads through the modules that re-export
it (`PythonIndexParts.linked`, `follow_reexports`). So far nothing is written
from it: a run whose selection puts Python on Rust, which only a preview can
(`index_engine.PREVIEW`), folds its Python files on the engine at stage 6 and
keeps the index (`GraphUpdater.python_engine_index`). Pass 2 still registers and writes every
Python definition, a notebook's too, which the engine does not read yet.
Where the project keeps its packages comes from the run (`PythonProject`).
"""

from __future__ import annotations

from collections.abc import Container, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

from . import constants as cs
from . import engine_frame
from . import exceptions as ex
from .engine_frame import ModuleClaim
from .function_registry import FunctionRegistryTrie, HeldName
from .parsers.native_trees import rules as tree_rules
from .parsers.notebook import is_notebook_path
from .parsers.python_layout import PythonLayout
from .parsers.python_runtime_exports import (
    DeferredRuntimeBinding,
    PythonRuntimeExports,
    RuntimeBindingValue,
)
from .types_defs import (
    EngineDefinition,
    FunctionLocation,
    FunctionSpanKey,
    GoDefinitionRow,
    NodeType,
    PropertyDict,
    PythonClaim,
    PythonDefinitionFile,
    PythonImport,
    PythonImportEdge,
    PythonImportTables,
    PythonIndexParts,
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
    path, module_qn, digest, rows, exported, imports, bindings, runtime = raw
    return PythonDefinitionFile(
        path=path,
        module_qn=module_qn,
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
    read = made.python_read(
        repo_path,
        [(claim.path, claim.module_qn) for claim in claims],
        tree_rules(),
        partial(_decoded, repo_path),
        (project.name, _raw_layout(project.layout)),
    )
    return [None if file is None else _definition_file(file) for file in read]


def _decoded(repo_path: Path, path: str, source: bytes) -> bytes:
    return encoded_source(source, cs.SupportedLanguage.PYTHON, repo_path / path)


def held_names(
    read: Container[Path],
    registry: FunctionRegistryTrie,
    modules: Mapping[str, Path],
    locations: Mapping[FunctionSpanKey, FunctionLocation],
    class_owners: Mapping[str, str],
    read_back: Mapping[str, str],
) -> list[HeldName]:
    """The names under a module's of the Python files `read` that none of them
    defines, which the fold must name theirs around as pass 2 does: another
    language's, as a run registers every language in one registry, and a
    notebook's, which pass 2 alone reads yet. `modules` are the run's, each
    with its file; `locations` says which module each function and method is
    in, and `class_owners` each class; `read_back` says by its file's path
    what a sync took from the graph instead, as it parses some files only."""
    read_by_pass_2 = {
        module_qn for module_qn, path in modules.items() if is_notebook_path(path)
    }
    declared = {
        location.qualified_name: module_qn
        for (module_qn, _line, _column), location in locations.items()
    }
    declared.update(class_owners)
    notebooks = {qn for qn, owner in declared.items() if owner in read_by_pass_2}
    notebooks.update(
        qn
        for qn, path in read_back.items()
        if qn not in declared and path.endswith(cs.EXT_IPYNB)
    )
    under = {
        qn
        for module_qn, path in modules.items()
        if path in read
        for qn in registry.names_under(module_qn)
        if qn in notebooks or registry.language_of(qn) != cs.SupportedLanguage.PYTHON
    }
    return [registry.held_name(qn) for qn in sorted(under)]


def python_index(
    repo_path: Path,
    project: PythonProject,
    claims: Sequence[ModuleClaim],
    exclude: frozenset[str] | None,
    unignore: frozenset[str] | None,
    held: Sequence[HeldName],
) -> PythonIndexParts:
    """The engine's fold of a run's Python files: each file of `claims`, every
    file the run parses in walk order, that is Python's and no notebook read as
    `python_read` reads it, under the module name the claims give it, and the
    definitions of them all registered as pass 2 registers them, around the
    names `held` (`held_names`). What they import is pointed at the modules
    Python loads, and `PythonIndexParts.linked` says where a name leads from
    there. Raises `RuntimeError` when the extension holds
    no fold of Python, and `ValueError` where Python raises on a pattern."""
    made = engine_frame.engine()
    naming = engine_frame.naming_rules()
    if made is None or naming is None or not hasattr(made, cs.EG_RUST_PYTHON_INDEX):
        raise RuntimeError(ex.PYTHON_ENGINE_MISSING)
    modules, files, definitions, unreadable, linked = made.python_index(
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
    )
    return PythonIndexParts(
        modules=dict(modules),
        files=[_definition_file(file) for file in files],
        definitions=[
            EngineDefinition(qn, natural, NodeType(label), name, line, column, None)
            for qn, natural, label, name, line, column in definitions
        ],
        unreadable=tuple(unreadable),
        linked=linked,
    )
