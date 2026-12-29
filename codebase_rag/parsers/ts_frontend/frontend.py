"""Run the pinned TypeScript checker over the graph builder's source selection."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from pydantic import BaseModel

from ... import constants as cs
from ...config import operator_cgr_home, settings
from ...utils.path_utils import (
    is_regular_file,
    is_symlink_entry,
    is_utf8_name,
    program_on_path,
    walk_tree,
)
from ..build_lock import build_cached_artifact, toolchain_runs
from ..frontend_mode import resolve_frontend_mode
from ..js_ts.module_paths import discover_js_workspace_packages

if TYPE_CHECKING:
    from ..frontends.protocol import SemanticFacts

_TOOL_SRC = Path(__file__).resolve().parent
_SCRIPT = "analyse.cjs"
_MANIFESTS = ("package.json", "package-lock.json")
_TOOL_SOURCES = (_SCRIPT, *_MANIFESTS)
_VERSION = "6.0.3"
_BUNDLE = Path("node_modules/typescript/lib/typescript.js")
_SETUP_TIMEOUT = 90
_RUN_TIMEOUT = 300
_MIN_HEAP_MB = 1024
_MAX_HEAP_MB = 4096
_BUILD_LOCK = ".build-lock"
_CACHE_ROOT = "typescript"
_CONFIG_PREFIXES = ("tsconfig", "jsconfig")
_PROJECT_NAMES = ("tsconfig.json", "jsconfig.json")
_TS_SOURCES = (*cs.TS_EXTENSIONS, cs.EXT_TSX)


def _cache() -> Path:
    return (operator_cgr_home() / _CACHE_ROOT).resolve()


def _compiler() -> Path:
    return _cache() / _VERSION / _BUNDLE


def ts_frontend_available() -> bool:
    return toolchain_runs(cs.TS_NODE_BINARY, 5, "--version") and (
        _compiler().is_file() or program_on_path(cs.TS_NPM_BINARY) is not None
    )


def resolve_ts_frontend() -> cs.TsFrontend:
    return resolve_frontend_mode(
        settings.TS_FRONTEND,
        cs.TsFrontend.TREESITTER,
        ts_frontend_available,
        auto=cs.TsFrontend.AUTO,
        auto_resolves_to=cs.TsFrontend.TYPESCRIPT,
    )


def _install() -> bool:
    npm = program_on_path(cs.TS_NPM_BINARY)
    if not npm:
        return False
    cache = _cache()
    # The project contributes neither the package manifest nor an npmrc.
    # npm ci verifies the tarball integrity recorded in the bundled lock.
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        staging = Path(temp)
        for name in _MANIFESTS:
            shutil.copyfile(_TOOL_SRC / name, staging / name)
        subprocess.run(
            [
                npm,
                "ci",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--no-bin-links",
                "--fetch-retries=1",
            ],
            cwd=staging,
            timeout=_SETUP_TIMEOUT,
            capture_output=True,
            check=True,
        )
        if not (staging / _BUNDLE).is_file():
            return False
        # Keep a partial cache out of the way after a failed manual copy.
        # The build lock serializes installs for this version.
        dest = cache / _VERSION
        if dest.exists():
            with tempfile.TemporaryDirectory(dir=cache) as backup:
                dest.rename(Path(backup) / "incomplete")
        staging.rename(dest)
    return True


def _keep_directory(name: str) -> bool:
    return (
        name not in cs.IGNORE_PATTERNS
        and name not in cs.TS_ALIAS_SKIP_DIRS
        and not name.startswith(cs.PATH_CURRENT_DIR)
        and is_utf8_name(name)
    )


def _is_own_file(path: Path) -> bool:
    return not is_symlink_entry(path) and is_regular_file(path)


def _project_files(repo: Path) -> tuple[list[Path], list[Path], bool]:
    configs: list[Path] = []
    manifests: list[Path] = []
    has_typescript = False
    for directory, subdirs, names in walk_tree(repo):
        subdirs[:] = sorted(d for d in subdirs if _keep_directory(d))
        named = sorted(filter(is_utf8_name, names))
        has_typescript = has_typescript or any(
            name.endswith(_TS_SOURCES) and _is_own_file(Path(directory, name))
            for name in named
        )
        for name in named:
            path = Path(directory, name)
            if not name.endswith(cs.EXT_JSON) or not _is_own_file(path):
                continue
            if name.startswith(_CONFIG_PREFIXES):
                configs.append(path)
            elif name == cs.DEP_FILE_PACKAGE_JSON:
                manifests.append(path)
    return configs, manifests, has_typescript


def _heap_limit() -> int:
    """The megabytes the checker's heap may grow to: a repository can write
    types that expand without end, and must not take the machine down with it
    (PR #4236 review). Past it Node stops, and tree-sitter's reading stays."""
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20
    except (AttributeError, OSError, ValueError):
        return _MIN_HEAP_MB
    return max(_MIN_HEAP_MB, min(memory // 4, _MAX_HEAP_MB))


def _config_inputs(repo: Path, configs: list[Path]) -> list[Path]:
    if not configs:
        return []
    # An extends chain can reach an arbitrarily named config via a relative
    # path or workspace package.
    from ..import_processor import tsconfig_inputs

    return tsconfig_inputs(repo, configs)


def _aliases(repo: Path) -> list[tuple[str, list[tuple[str, bool]]]]:
    """Per folder with a config, the names imports there may start with, or
    be, that the project maps to paths of its own."""
    from ..import_processor import load_tsconfig_index

    return [
        (directory, [(name, prefix) for name, _, prefix in rules.aliases])
        for directory, rules in load_tsconfig_index(repo).governing.items()
    ]


def ts_fingerprint(repo: Path | None) -> list[str]:
    disabled = [f"{cs.SETTING_TS_FRONTEND}={cs.TsFrontend.TREESITTER}"]
    if settings.TS_FRONTEND == cs.TsFrontend.TREESITTER:
        return disabled
    inputs: list[Path] = []
    if repo is not None:
        repo = repo.resolve()
        if _cache().is_relative_to(repo):
            return disabled
        configs, manifests, typescript = _project_files(repo)
        if (
            not any(cfg.name in _PROJECT_NAMES for cfg in configs)
            and not typescript
            and settings.TS_FRONTEND == cs.TsFrontend.AUTO
        ):
            return disabled
        inputs = _config_inputs(repo, configs) + manifests
    if resolve_ts_frontend() == cs.TsFrontend.TREESITTER:
        return disabled
    entries = [f"{cs.SETTING_TS_FRONTEND}={_VERSION}"]
    # A sync after a failed first install must notice a subsequently
    # populated cache, even when no project source changed.
    if not _compiler().is_file():
        entries.append("typescript=uncached")
    for path in inputs:
        try:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            continue
        if repo is not None:
            entries.append(f"{path.relative_to(repo).as_posix()}={digest}")
    return entries


type _Target = tuple[str, str, int, int]


class _File(BaseModel):
    file: str
    calls: list[tuple[int, int, str, _Target | None]]
    conflicts: list[tuple[int, int, str]]
    imports: list[tuple[str, bool, str | None]]
    bases: list[tuple[int, int, str, str, list[_Target]]]
    types: list[tuple[int, int, _Target]]
    members: list[tuple[int, int, str, list[_Target]]]
    implementers: list[tuple[_Target, _Target]]


class _Payload(BaseModel):
    rows: list[_File]
    failed: list[str]


def _add_member_sites(facts: SemanticFacts, rows: Sequence[_File]) -> None:
    from ..frontends.protocol import ResolvedCallSite

    # A member's functions can be in any file, so they are gathered first.
    assigned: dict[_Target, set[_Target]] = {}
    for row in rows:
        for member, function in row.implementers:
            assigned.setdefault(member, set()).add(function)
    for row in rows:
        for line, col, name, members in row.members:
            found: set[_Target] = set()
            for member in members:
                found.update(assigned.get(member, ()))
            if found:
                facts.member_sites[row.file, line, col, name] = tuple(
                    ResolvedCallSite(*function) for function in sorted(found)
                )


def _facts(output: bytes) -> SemanticFacts:
    from ..frontends.protocol import ResolvedCallSite, SemanticFacts

    result = _Payload.model_validate_json(output)
    facts = SemanticFacts(
        checked_files=frozenset(row.file for row in result.rows),
        degraded_roots=tuple(result.failed),
    )
    _add_member_sites(facts, result.rows)
    for row in result.rows:
        for line, col, name, target in row.calls:
            site = (row.file, line, col, name)
            if target is None:
                facts.external_sites.add(site)
            else:
                facts.resolved_call_sites[site] = ResolvedCallSite(*target)
        facts.ambiguous_sites.update((row.file, *site) for site in row.conflicts)
        for spec, require, dest in row.imports:
            facts.module_resolutions[row.file, spec, require] = dest
        for line, col, name, relation, targets in row.bases:
            facts.base_kinds.setdefault((row.file, line), {})[name] = relation
            facts.base_targets[row.file, line, col] = tuple(
                ResolvedCallSite(*t) for t in targets
            )
        for line, col, value in row.types:
            facts.expression_types[row.file, line, col] = ResolvedCallSite(*value)
    if result.failed:
        logger.warning(
            "TypeScript compiler could not analyse {count} files or project configurations",
            count=len(result.failed),
        )
    return facts


def _selected(repo: Path, files: Sequence[Path]) -> list[str]:
    paths: list[str] = []
    for file in files:
        path = repo / file
        if path.suffix not in cs.TS_COMPILER_SOURCES or is_symlink_entry(path):
            continue
        if not is_regular_file(path):
            continue
        path = path.resolve()
        if path.is_relative_to(repo):
            paths.append(path.relative_to(repo).as_posix())
    return sorted(set(paths))


def run_ts_frontend(repo_path: Path, files: Sequence[Path]) -> SemanticFacts:
    from ..frontends.protocol import empty_facts

    if settings.TS_FRONTEND == cs.TsFrontend.TREESITTER:
        return empty_facts()
    try:
        repo = repo_path.resolve()
        selected = _selected(repo, files)
        if not selected or _cache().is_relative_to(repo):
            return empty_facts()
        configs, _, _ = _project_files(repo)
        if (
            settings.TS_FRONTEND == cs.TsFrontend.AUTO
            and not any(cfg.name in _PROJECT_NAMES for cfg in configs)
            and not any(name.endswith(_TS_SOURCES) for name in selected)
        ):
            return empty_facts()
        node = program_on_path(cs.TS_NODE_BINARY)
        if not node or not ts_frontend_available():
            if settings.TS_FRONTEND == cs.TsFrontend.TYPESCRIPT:
                logger.warning("TypeScript compiler unavailable, using tree-sitter")
            return empty_facts()
        cache = _cache()
        cache.mkdir(parents=True, exist_ok=True)
        compiler = build_cached_artifact(
            cache, _compiler(), _compiler().is_file, _install, _BUILD_LOCK, 240, 0.5
        ).path
        if not compiler:
            return empty_facts()
        packages = discover_js_workspace_packages(repo)
        data = {
            "root": str(repo),
            "files": selected,
            "workspaces": [(name, str(path)) for name, path in packages],
            "aliases": _aliases(repo),
            "configs": [
                str(cfg)
                for name in _PROJECT_NAMES
                for cfg in configs
                if cfg.name == name
            ],
        }
        result = subprocess.run(
            [
                node,
                f"--max-old-space-size={_heap_limit()}",
                str(_TOOL_SRC / _SCRIPT),
                str(compiler),
            ],
            input=json.dumps(data).encode(),
            cwd=cache,
            capture_output=True,
            check=True,
            timeout=_RUN_TIMEOUT,
        )
        return _facts(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logger.warning(
            "TypeScript frontend failed, using tree-sitter: {error}", error=error
        )
        return empty_facts()
