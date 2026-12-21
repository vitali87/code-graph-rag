"""Resolve annotated Lua calls via LuaLS."""

from collections.abc import Sequence
from pathlib import Path

from ...constants.languages import SupportedLanguage
from ..lua_frontend import frontend
from .protocol import SemanticFacts
from .registry import register_frontend


class LuaLSFrontend:
    language = SupportedLanguage.LUA

    def available(self) -> bool:
        return frontend.lua_frontend_available()

    def applies(self, repo_path: Path) -> bool:
        return frontend.applies(repo_path)

    def run(
        self,
        repo_path: Path,
        files: Sequence[Path],
        rescued_files: frozenset[str] = frozenset(),
    ) -> SemanticFacts:
        return frontend.run_lua_frontend(repo_path, files)


register_frontend(LuaLSFrontend())
