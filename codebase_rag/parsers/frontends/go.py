"""The Go (go/packages) `LanguageFrontend` adapter (issue #1179). A thin
projection of the `run_go_frontend` fact bundle onto the generic `SemanticFacts`
contract -- zero behaviour change; the gotypes tool contract is untouched."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...constants.languages import SupportedLanguage
from ...go_type_checker import engine_go_facts
from ...utils.path_utils import frontend_ignored_dirs
from ..go_frontend import (
    GoSemanticFacts,
    find_go_module,
    go_frontend_available,
    run_go_frontend,
)
from .protocol import ImplementsPair, ResolvedCallSite, SemanticFacts
from .registry import register_frontend


def _adapt_go_semantic_facts(facts: GoSemanticFacts) -> SemanticFacts:
    # GoCallSite and ResolvedCallSite are structurally identical (name +
    # target_file/line/col), and GoImplements maps 1:1 onto ImplementsPair. The
    # Go frontend fills the two call families plus implements_pairs;
    # base_kinds/partial_groups/query_calls stay at their empty defaults.
    return SemanticFacts(
        resolved_call_sites={
            key: ResolvedCallSite(
                site.name, site.target_file, site.target_line, site.target_col
            )
            for key, site in facts.call_sites.items()
        },
        external_sites=set(facts.external_sites),
        implements_pairs=[
            ImplementsPair(
                pair.impl_file,
                pair.impl_line,
                pair.impl_col,
                pair.iface_file,
                pair.iface_line,
                pair.iface_col,
            )
            for pair in facts.implements
        ],
        analysed_roots=facts.analysed_modules,
        degraded_roots=facts.degraded_modules,
        checked_files=facts.checked_files,
        compared_types=facts.compared_types,
    )


class GoFrontend:
    """go/packages fact provider for Go."""

    language: SupportedLanguage = SupportedLanguage.GO

    def available(self) -> bool:
        return go_frontend_available()

    def applies(self, repo_path: Path) -> bool:
        return find_go_module(repo_path) is not None

    def run(
        self,
        repo_path: Path,
        files: Sequence[Path],
        rescued_files: frozenset[str] = frozenset(),
    ) -> SemanticFacts:
        # The frontend loads the whole project in one run: a narrowed file
        # list cannot bind calls whose targets live in the files it omits.
        del files
        return _adapt_go_semantic_facts(
            run_go_frontend(
                repo_path, ignored_dirs=frontend_ignored_dirs(rescued_files)
            )
        )

    def run_on_engine(
        self, repo_path: Path, rescued_files: frozenset[str] = frozenset()
    ) -> SemanticFacts:
        """`run` with the Rust engine's driver of the type checker
        (`go_type_checker.py`), which a run that puts Go on Rust reads its
        facts from (docs/reports/PHASE3_GO.md, section 2)."""
        return _adapt_go_semantic_facts(
            engine_go_facts(repo_path, frontend_ignored_dirs(rescued_files))
        )


register_frontend(GoFrontend())
