"""Opt-in Cargo workspace analysis using rust-analyzer's SCIP index."""

from collections.abc import Sequence
from pathlib import Path

from ...constants.languages import SupportedLanguage
from ..rust_frontend import frontend
from .protocol import SemanticFacts
from .registry import register_frontend


class RustScipFrontend:
    language = SupportedLanguage.RUST

    def available(self) -> bool:
        return frontend.rust_frontend_available()

    def applies(self, repo_path: Path) -> bool:
        return frontend.applies(repo_path)

    def run(
        self,
        repo_path: Path,
        files: Sequence[Path],
        rescued_files: frozenset[str] = frozenset(),
    ) -> SemanticFacts:
        # Handed the files the walk parsed, rescued ones included.
        del rescued_files
        return frontend.run_rust_frontend(repo_path, files)


register_frontend(RustScipFrontend())
