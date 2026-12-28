"""One TypeScript program can bind calls across TS, TSX, JS and JSX files."""

from collections.abc import Sequence
from pathlib import Path

from ...constants.languages import SupportedLanguage
from ..ts_frontend.frontend import run_ts_frontend, ts_frontend_available
from .protocol import SemanticFacts
from .registry import register_frontend


class TypeScriptFrontend:
    def __init__(self, language: SupportedLanguage) -> None:
        self.language = language

    def available(self) -> bool:
        return ts_frontend_available()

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
        return run_ts_frontend(repo_path, files)


for _language in (SupportedLanguage.TS, SupportedLanguage.TSX, SupportedLanguage.JS):
    register_frontend(TypeScriptFrontend(_language))
