"""Index an opt-in, source-only workspace without loading project LuaLS settings."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from ... import constants as cs
from ...config import settings
from ...utils.path_utils import is_regular_file, walk_eligible_files
from ..frontend_mode import resolve_frontend_mode

if TYPE_CHECKING:
    from ..frontends.protocol import SemanticFacts

_BINARY = "lua-language-server"
_CONFIG = ".luarc.lua"


def _binary() -> str | None:
    return shutil.which(_BINARY)


def lua_frontend_available() -> bool:
    return _binary() is not None


def resolve_lua_frontend() -> cs.LuaFrontend:
    return resolve_frontend_mode(
        settings.LUA_FRONTEND, cs.LuaFrontend.HEURISTIC, lua_frontend_available
    )


def lua_fingerprint() -> Iterator[str]:
    if settings.LUA_FRONTEND != cs.LuaFrontend.LUALS or not (binary := _binary()):
        return
    try:
        version = subprocess.run(
            [binary, "--version"], capture_output=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return
    yield cs.SETTING_LUA_FRONTEND
    yield (version.stdout or version.stderr).decode(errors="replace").strip()


def applies(repo: Path) -> bool:
    return settings.LUA_FRONTEND == cs.LuaFrontend.LUALS


def _sources(repo_path: Path, files: Sequence[Path]) -> Iterator[tuple[Path, bytes]]:
    repo = repo_path.resolve()
    for file in files or [
        repo_path / rel
        for _, name, rel in walk_eligible_files(repo)
        if name.endswith(cs.EXT_LUA)
    ]:
        rel = file.relative_to(repo_path) if file.is_relative_to(repo_path) else file
        if rel.is_absolute() or rel.suffix != cs.EXT_LUA or rel.name.lower() == _CONFIG:
            continue
        if cs.PATH_PARENT_DIR in rel.parts:
            continue
        path = repo / rel
        if is_regular_file(path) and path.resolve() == path:
            data = path.read_bytes()
            try:
                data.decode()
            except UnicodeDecodeError:
                continue
            yield rel, data


def _analyze(
    binary: str, root: Path, repo: Path, files: Sequence[Path]
) -> SemanticFacts:
    from ...parser_loader import load_parsers
    from ..frontends.protocol import SemanticFacts
    from .client import session
    from .symbols import SourceIndex

    if not (parser := load_parsers()[0].get(cs.SupportedLanguage.LUA)):
        return SemanticFacts()
    index = SourceIndex()
    docs: dict[str, str] = {}
    for rel, data in _sources(repo, files):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        uri = path.as_uri()
        docs[uri] = data.decode()
        index.add(rel.as_posix(), uri, parser.parse(data).root_node)
    if not index.annotated:
        return SemanticFacts()
    meta = root.parent / "meta"
    with session(binary, root, meta) as client:
        for uri, text in docs.items():
            client.open_document(uri, text)
        return index.facts(client, meta)


def run_lua_frontend(repo_path: Path, files: Sequence[Path]) -> SemanticFacts:
    from ..frontends.protocol import SemanticFacts

    if not applies(repo_path):
        return SemanticFacts()
    if not (binary := _binary()):
        logger.warning("lua-language-server is unavailable. Using Lua heuristics.")
        return SemanticFacts()
    try:
        with tempfile.TemporaryDirectory() as folder:
            return _analyze(
                str(Path(binary).absolute()),
                Path(folder).resolve() / "src",
                repo_path,
                files,
            )
    except (
        OSError,
        ValueError,
        EOFError,
        RecursionError,
        subprocess.SubprocessError,
    ) as exc:
        logger.warning("LuaLS failed ({error}). Using Lua heuristics.", error=repr(exc))
        return SemanticFacts()
