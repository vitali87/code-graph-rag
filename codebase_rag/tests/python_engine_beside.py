"""The Rust engine's fold of a run's Python files made beside a pass 2 that is
Python's, so that a test can hold the two to each other.

A run with Python on the engine registers and writes the fold in place of what
pass 2 would (docs/reports/PHASE4_PYTHON.md, step 4d), and then holds nothing of
pass 2's. Here the run is Python's from end to end, and the fold is made at
stage 6, where such a run makes it, and kept where it keeps it
(`GraphUpdater.python_engine_index`); nothing is written from it.
"""

from __future__ import annotations

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine, python_engine
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater


def fold_beside_pass_2(patch: pytest.MonkeyPatch) -> None:
    """Have each run that `patch` holds for make the fold beside its pass 2,
    which is Python's whatever selection the run is given: this build lists
    no language that Python still indexes."""
    patch.setattr(index_engine, "rust_engine_languages", lambda: cs.RUST_ONLY_LANGUAGES)
    patch.setattr(GraphUpdater, "_hand_back_python_index", _fold)


def _fold(updater: GraphUpdater) -> None:
    claims = updater._engine_claims(updater._walked_files())
    read = {
        updater.repo_path / claim.rel_path
        for claim in claims
        if claim.language == cs.SupportedLanguage.PYTHON
    }
    updater.python_engine_index = python_engine.python_index(
        updater.repo_path,
        updater._python_project(),
        claims,
        updater.exclude_paths,
        updater.unignore_paths,
        python_engine.held_names(
            read,
            updater.function_registry,
            updater.factory.definition_processor.module_qn_to_file_path,
        ),
        (
            (folder.as_posix(), qn)
            for folder, qn in updater.factory.structure_processor.structural_elements.items()
        ),
        settings.CAPTURE_FUNCTION_LOCAL_DEFINITIONS,
        updater._engine_member_groups(),
    )
