"""The C++ (libclang) `EmittingFrontend` adapter (issue #1178).

libclang contributes graph elements absent from tree-sitter, including
expanded macros and include edges. Return the facts to the builder, which
publishes them and records their origins alongside the registered names.

Two modes, and the phase is what distinguishes them:

- HYBRID (the default) layers macro `Function` nodes and `#include` IMPORTS
  onto the tree-sitter index and hands back macro uses to be joined to
  tree-sitter spans, so it must run AFTER_DEFINITIONS -- there is nothing to
  attribute to before that pass.
- LIBCLANG emits its own definition nodes and reports the files it covered so
  the definition pass can skip them, so it must run BEFORE_DEFINITIONS.

Getting the phase wrong does not raise. HYBRID running early would find no
spans and silently attribute nothing, which is why the phase is asserted in
`test_cpp_emitting_frontend.py` rather than left to review.
"""

from __future__ import annotations

from pathlib import Path

from ... import constants as cs
from ...config import settings
from ..cpp_frontend import (
    cpp_frontend_available,
    find_compile_commands,
)
from ..cpp_frontend.frontend import collect_cpp_facts
from .protocol import FrontendEmitContext, FrontendEmitResult, FrontendPhase
from .registry import register_emitting_frontend

_EMITTING_MODES = (cs.CppFrontend.LIBCLANG, cs.CppFrontend.HYBRID)


class CppLibclangFrontend:
    """libclang macro/include provider for C and C++."""

    language: cs.SupportedLanguage = cs.SupportedLanguage.CPP

    @property
    def phase(self) -> FrontendPhase:
        # Read at access time rather than bound at import: the mode is a
        # setting, and binding it here would freeze whichever value happened
        # to be loaded when this module was first imported.
        if settings.CPP_FRONTEND == cs.CppFrontend.LIBCLANG:
            return FrontendPhase.BEFORE_DEFINITIONS
        return FrontendPhase.AFTER_DEFINITIONS

    def available(self) -> bool:
        """Whether libclang can run at all.

        Answers rather than raises: a missing libclang must degrade to the
        tree-sitter backbone, which covers every file anyway.
        """
        return settings.CPP_FRONTEND in _EMITTING_MODES and cpp_frontend_available()

    def applies(self, repo_path: Path) -> bool:
        """True only when a compilation database is discoverable.

        libclang needs the real compile commands; without them there is
        nothing to parse, and the caller falls back rather than warning on
        every index of a repository with no C or C++ in it.
        """
        return find_compile_commands(repo_path) is not None

    def emit(self, ctx: FrontendEmitContext) -> FrontendEmitResult:
        return collect_cpp_facts(
            ctx.repo_path,
            ctx.project_name,
            ctx.compdb_dir,
            ctx.structural_elements,
            ctx.module_names,
            function_registry=ctx.function_registry,
            state_dir=ctx.state_dir,
            fingerprint=ctx.parser_fingerprint,
            hybrid=settings.CPP_FRONTEND == cs.CppFrontend.HYBRID,
        )


register_emitting_frontend(CppLibclangFrontend())
