"""PHP names are an optional layer over the tree-sitter definitions."""

from collections.abc import Sequence
from pathlib import Path

from ...constants.languages import SupportedLanguage
from ..php_frontend.frontend import php_frontend_available, run_php_frontend
from .protocol import SemanticFacts
from .registry import register_frontend


class PhpParserFrontend:
    language = SupportedLanguage.PHP

    def available(self) -> bool:
        return php_frontend_available()

    def applies(self, repo_path: Path) -> bool:
        return repo_path.is_dir()

    def run(
        self,
        repo_path: Path,
        files: Sequence[Path],
        rescued_files: frozenset[str] = frozenset(),
    ) -> SemanticFacts:
        # Handed the files the walk parsed, rescued ones included.
        del rescued_files
        return run_php_frontend(repo_path, files)


register_frontend(PhpParserFrontend())
