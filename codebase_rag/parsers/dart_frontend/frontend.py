"""Run the bundled analyzer snapshot outside the indexed checkout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from ... import constants as cs
from ...config import operator_cgr_home, settings
from ...utils.path_utils import (
    is_regular_file,
    is_symlink_entry,
    is_utf8_name,
    program_on_path,
    should_keep_dir,
    walk_eligible_files,
    walk_tree,
)
from ..build_lock import build_cached_artifact
from ..dart.package_paths import _pubspec_name
from ..frontend_mode import resolve_frontend_mode
from .payload import Unit, to_facts

if TYPE_CHECKING:
    from ..frontends.protocol import SemanticFacts

_TOOL_SRC = Path(__file__).resolve().parent
_SCRIPT = "analyze.dart"
_LOCKFILE = "pubspec.lock"
_TOOL_SOURCES = (_SCRIPT, cs.DEP_FILE_PUBSPEC, _LOCKFILE)
_DART = "dart"
_SDK = re.compile(r"Dart SDK version: (\d+)\.(\d+)\.")
_MIN_SDK = (3, 11)
_CACHE = "dart-analyzer"
_ARTIFACT = "analyze.dill"
_BUILD_LOCK = ".build-lock"
_ENV = {"DART_SUPPRESS_ANALYTICS": "true"}
_OPTIONS = "analysis_options.yaml"
_PACKAGE_CONFIG = Path(".dart_tool/package_config.json")
_TIMEOUT = 300
_ERRORS = (OSError, ValueError, subprocess.SubprocessError)


def _version() -> str | None:
    if not (binary := program_on_path(_DART)):
        return None
    try:
        result = subprocess.run(
            [binary, "--version"], capture_output=True, timeout=8, check=True
        )
        banner = (result.stdout or result.stderr).decode().strip()
    except _ERRORS:
        return None
    if not (match := _SDK.search(banner)) or tuple(map(int, match.groups())) < _MIN_SDK:
        return None
    return banner


def dart_frontend_available() -> bool:
    return _version() is not None


def resolve_dart_frontend() -> cs.DartFrontend:
    return resolve_frontend_mode(
        settings.DART_FRONTEND,
        cs.DartFrontend.TREESITTER,
        dart_frontend_available,
        auto=cs.DartFrontend.AUTO,
        auto_resolves_to=cs.DartFrontend.ANALYZER,
    )


def _inputs(repo: Path) -> Iterator[Path]:
    for directory, dirs, files in walk_tree(repo):
        folder = Path(directory)
        relative = folder.relative_to(repo)
        prefix = relative.as_posix() + cs.SEPARATOR_SLASH if relative.parts else ""
        dirs[:] = sorted(
            d
            for d in dirs
            if is_utf8_name(d) and should_keep_dir(d, prefix, None, None)
        )
        found = [
            folder / name
            for name in (cs.DEP_FILE_PUBSPEC, _LOCKFILE, _OPTIONS)
            if name in files
        ]
        if cs.DEP_FILE_PUBSPEC in files:
            packages = folder / _PACKAGE_CONFIG
            if not is_symlink_entry(packages.parent):
                found.append(packages)
        yield from (
            path
            for path in found
            if is_regular_file(path) and not is_symlink_entry(path)
        )


def applies(repo: Path) -> bool:
    return settings.DART_FRONTEND == cs.DartFrontend.ANALYZER or any(
        p.name == cs.DEP_FILE_PUBSPEC for p in _inputs(repo)
    )


def dart_fingerprint(repo: Path | None) -> list[str]:
    disabled = [f"{cs.SETTING_DART_FRONTEND}={cs.DartFrontend.TREESITTER}"]
    if (
        settings.DART_FRONTEND == cs.DartFrontend.TREESITTER
        or not program_on_path(_DART)
        or (repo is not None and not applies(repo))
    ):
        return disabled
    if not (version := _version()):
        return disabled
    fields = [f"{cs.SETTING_DART_FRONTEND}={cs.DartFrontend.ANALYZER}", version]
    if repo is not None:
        for path in _inputs(repo):
            try:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError:
                continue
            fields.append(f"{path.relative_to(repo).as_posix()}={digest}")
    return fields


def _build(binary: str, cache: Path, artifact: Path) -> bool:
    # Resolve the locked tool dependencies, never the project's pubspec.
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        staging = Path(temp)
        for name in _TOOL_SOURCES:
            shutil.copyfile(_TOOL_SRC / name, staging / name)
        for command in (
            ("pub", "get", "--enforce-lockfile", "--no-precompile"),
            ("compile", "kernel", "--no-embed-sources", "-o", _ARTIFACT, _SCRIPT),
        ):
            subprocess.run(
                [binary, *command],
                cwd=staging,
                capture_output=True,
                check=True,
                timeout=_TIMEOUT,
                env={**os.environ, **_ENV},
            )
        (staging / _ARTIFACT).replace(artifact)
    return True


def _cache() -> Path:
    return (operator_cgr_home() / _CACHE).resolve()


def _tool(binary: str, version: str, repo: Path) -> Path | None:
    digest = hashlib.sha256(version.encode())
    for name in _TOOL_SOURCES:
        digest.update((_TOOL_SRC / name).read_bytes())
    cache = _cache() / digest.hexdigest()
    if cache.is_relative_to(repo):
        return None
    cache.mkdir(parents=True, exist_ok=True)
    artifact = cache / _ARTIFACT
    return build_cached_artifact(
        cache,
        artifact,
        artifact.is_file,
        lambda: _build(binary, cache, artifact),
        _BUILD_LOCK,
        1200,
        0.5,
    ).path


def _selected(repo: Path, files: Sequence[Path]) -> list[str]:
    candidates = files or [
        Path(rel)
        for _, name, rel in walk_eligible_files(repo)
        if name.endswith(cs.EXT_DART)
    ]
    paths = set()
    for file in candidates:
        path = repo / file
        if (
            path.suffix == cs.EXT_DART
            and path.is_relative_to(repo)
            and is_regular_file(path)
            and path.resolve() == path
        ):
            paths.add(path.relative_to(repo).as_posix())
    return sorted(paths)


def _runnable(repo: Path, asked: bool) -> tuple[str, Path] | None:
    """The `dart` command and the analyzer built for it, with a word on what is
    missing when somebody asked for the analyzer."""
    binary = program_on_path(_DART)
    if not binary or not (version := _version()):
        if asked:
            logger.warning(
                "Dart analysis requires Dart SDK 3.11 or newer on PATH. Using tree-sitter."
            )
        return None
    artifact = _tool(binary, version, repo)
    return (binary, artifact) if artifact else None


def _read_units(output: bytes, selected: set[str]) -> list[Unit]:
    units = []
    for line in output.splitlines():
        try:
            unit = Unit.model_validate_json(line)
        except ValueError:
            continue
        if unit.file in selected:
            units.append(unit)
            selected.remove(unit.file)
    if selected:
        logger.warning(
            "Dart analyzer skipped {count} files. Using tree-sitter for those files.",
            count=len(selected),
        )
    return units


def analyze(
    repo_path: Path, files: Sequence[Path], *, force: bool = False
) -> list[Unit]:
    """Analyze selected sources. The eval oracle can explicitly request the compiler."""
    if not force and settings.DART_FRONTEND == cs.DartFrontend.TREESITTER:
        return []
    try:
        repo = repo_path.resolve()
        relative = [
            p.relative_to(repo_path) if p.is_relative_to(repo_path) else p
            for p in files
        ]
        paths = _selected(repo, relative)
        if not paths:
            return []
        manifests = [p for p in _inputs(repo) if p.name == cs.DEP_FILE_PUBSPEC]
        asked = force or settings.DART_FRONTEND == cs.DartFrontend.ANALYZER
        if not asked and not manifests:
            return []
        if (found := _runnable(repo, asked)) is None:
            return []
        binary, artifact = found
        packages: dict[str, str] = {}
        for path in sorted(manifests, key=lambda p: (len(p.parts), p)):
            if name := _pubspec_name(path):
                packages.setdefault(name, path.parent.relative_to(repo).as_posix())
        result = subprocess.run(
            [binary, str(artifact), str(repo)],
            input=json.dumps({"files": paths, "packages": packages}).encode(),
            cwd=artifact.parent,
            env={**os.environ, **_ENV},
            check=True,
            capture_output=True,
            timeout=_TIMEOUT,
        )
        return _read_units(result.stdout, set(paths))
    except _ERRORS as error:
        logger.warning(
            "Dart analyzer failed ({error}). Using tree-sitter.", error=error
        )
        return []


def run_dart_frontend(repo_path: Path, files: Sequence[Path]) -> SemanticFacts:
    return to_facts(analyze(repo_path, files))
