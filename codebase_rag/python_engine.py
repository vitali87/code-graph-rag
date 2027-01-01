"""The Rust engine's Python, while its port is under way
(docs/reports/PHASE4_PYTHON.md, sections 3 and 11).

Step 4a of phase 4 moves the read and the extraction: the engine reads every
Python file of a run once on its pool, with the md5 of the bytes it read, and
summarises each as pass 2 registers it (`rust/cgr_graph_rs/src/engine/py`):
the Module, the functions, and the classes with their methods, each with the
properties pass 2 writes on its node, under the names the file's
registrations give them. This first slice of the step reads only: a run whose
selection puts Python on Rust, which only a preview can
(`index_engine.PREVIEW`), reads its Python files through the engine at stage 6
and keeps the summaries (`GraphUpdater.python_engine_files`); nothing is
written from them. Pass 2 still registers and writes every Python definition,
a notebook's too, which the engine does not read yet. The module names come
from the run, until the engine's fold names them.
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
    PythonClaim,
    PythonDefinitionFile,
    PythonImport,
)
from .utils.source_encoding import encoded_source


def python_read(
    repo_path: Path, claims: Sequence[PythonClaim]
) -> list[PythonDefinitionFile | None]:
    """Each file of `claims` read under `repo_path` by the engine and
    summarised, in order: its rows as pass 2 writes them, its Module's
    first, with every property but the file's paths, the run's marks and
    what other files decide, the names its `__all__` lists and its imports
    as they are written; None for a file the engine could not read or
    parse, as pass 2 registers nothing of it. Raises `RuntimeError` when the
    extension holds no Python engine."""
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
    )
    return [
        None
        if file is None
        else PythonDefinitionFile(
            file[0],
            file[1],
            [
                GoDefinitionRow(cs.NodeLabel(label), qualified_name, dict(properties))
                for label, qualified_name, properties in file[2]
            ],
            None if file[3] is None else frozenset(file[3]),
            [
                PythonImport(
                    site,
                    None if scope is None else cs.ImportScope(scope),
                    conditional,
                    module,
                    names,
                    star,
                )
                for site, scope, conditional, module, names, star in file[4]
            ],
        )
        for file in read
    ]
