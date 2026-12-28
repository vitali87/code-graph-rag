"""Read opt-in Scala compiler facts without invoking project builds."""

from collections.abc import Sequence
from pathlib import Path

from ...constants.languages import SupportedLanguage
from ..scala_frontend import frontend
from .protocol import SemanticFacts
from .registry import register_frontend


class ScalaSemanticdbFrontend:
    language = SupportedLanguage.SCALA

    def available(self) -> bool:
        return True

    def applies(self, repo_path: Path) -> bool:
        return frontend.output_root(repo_path) is not None

    def run(
        self,
        repo_path: Path,
        files: Sequence[Path],
        rescued_files: frozenset[str] = frozenset(),
    ) -> SemanticFacts:
        # Handed the files the walk parsed, rescued ones included.
        del rescued_files
        return frontend.analyze(repo_path, files)


register_frontend(ScalaSemanticdbFrontend())
