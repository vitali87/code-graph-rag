"""Discover Cargo workspaces and cache rust-analyzer's per-workspace indexes."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from google.protobuf.message import DecodeError
from loguru import logger
from pydantic import BaseModel

from ... import constants as cs
from ... import logs as ls
from ...config import operator_cgr_home, settings
from ...utils.path_utils import (
    is_regular_file,
    is_symlink_entry,
    is_utf8_name,
    program_on_path,
    walk_eligible_files,
    walk_tree,
)
from ..build_lock import acquire_build_lock, release_build_lock
from ..frontend_mode import resolve_frontend_mode

if TYPE_CHECKING:
    from ..frontends.protocol import SemanticFacts

_ANALYZER = "rust-analyzer"
_CARGO = "cargo"
_TOOLCHAINS = frozenset({"rust-toolchain", "rust-toolchain.toml"})
_INPUTS = frozenset({cs.PKG_CARGO_TOML, "Cargo.lock"}) | _TOOLCHAINS
_CONFIGS = frozenset({"config", "config.toml"})
_CARGO_DIR = ".cargo"
_CARGO_HOME = "CARGO_HOME"
# What selects the code Cargo and rustc compile, from outside the repository.
# `CARGO_TARGET_DIR` is set for the run itself.
_BUILD_SETTINGS = frozenset(
    {
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "RUSTC_BOOTSTRAP",
        "RUSTUP_TOOLCHAIN",
    }
)
_BUILD_PREFIXES = ("CARGO_BUILD_", "CARGO_TARGET_", "CARGO_PROFILE_", "CARGO_UNSTABLE_")
_CACHE = "rust-scip"
_SUFFIX = ".scip"
_LOCK = ".build-lock"
_TARGET = "CARGO_TARGET_DIR"
_PROBE_TIMEOUT = 8
_METADATA_TIMEOUT = 60
_TIMEOUT = 600
_FLAGS = ("scip", ".", "--num-threads", "2", "--output")
_ERRORS = (OSError, ValueError, subprocess.SubprocessError, DecodeError)


def _installed(command: str) -> str:
    # These run inside the checkout, whose folders must not supply them.
    if binary := program_on_path(command):
        return binary
    raise FileNotFoundError(command)


def _versions(root: Path | None = None) -> tuple[str, ...]:
    versions = []
    for command in (_ANALYZER, _CARGO):
        try:
            result = subprocess.run(
                [_installed(command), "--version"],
                cwd=root,
                capture_output=True,
                check=True,
                timeout=_PROBE_TIMEOUT,
            )
            banner = result.stdout.decode().strip()
        except _ERRORS:
            return ()
        if not banner:
            return ()
        versions.append(banner)
    return tuple(versions)


def _repository_versions(repo: Path) -> tuple[str, ...]:
    # A rustup shim picks the toolchain of its working directory, and
    # rust-toolchain.toml can be what adds rust-analyzer. So ask in the
    # repository, not where cgr or its MCP server happened to start.
    pinned = {path.parent for path in _inputs(repo) if path.name in _TOOLCHAINS}
    for folder in (repo, *sorted(pinned - {repo})):
        if versions := _versions(folder):
            return versions
    return ()


def rust_frontend_available() -> bool:
    # A rustup shim can exist on PATH even without the component installed.
    return bool(_versions())


def resolve_rust_frontend() -> cs.RustFrontend:
    return resolve_frontend_mode(
        settings.RUST_FRONTEND,
        cs.RustFrontend.TREESITTER,
        rust_frontend_available,
        auto=cs.RustFrontend.AUTO,
        auto_resolves_to=cs.RustFrontend.SCIP,
    )


def _keep_directory(name: str) -> bool:
    if name == _CARGO_DIR:
        return True
    return (
        is_utf8_name(name)
        and name not in cs.IGNORE_PATTERNS
        and not name.startswith(cs.PATH_CURRENT_DIR)
    )


def _inputs(root: Path) -> Iterator[Path]:
    for directory, dirs, files in walk_tree(root):
        dirs[:] = sorted(d for d in dirs if _keep_directory(d))
        folder = Path(directory)
        wanted = _INPUTS | _CONFIGS if folder.name == _CARGO_DIR else _INPUTS
        for path in (folder / name for name in sorted(wanted.intersection(files))):
            if not is_symlink_entry(path) and is_regular_file(path):
                yield path


def applies(root: Path) -> bool:
    return any(p.name == cs.PKG_CARGO_TOML for p in _inputs(root))


def _config_hashes(root: Path) -> Iterator[str]:
    for path in _inputs(root):
        try:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            continue
        yield f"{path.relative_to(root).as_posix()}={digest}"


def _build_settings(root: Path) -> Iterator[str]:
    """What a build in `root` takes from outside it: Cargo reads a config from
    every folder above, and one from its home, and settings from the
    environment. A change of one can select other declarations with no file
    of the repository changed (PR #4237 review)."""
    folders = [parent / _CARGO_DIR for parent in root.resolve().parents]
    home = os.environ.get(_CARGO_HOME)
    folders.append(Path(home) if home else Path.home() / _CARGO_DIR)
    for path in (folder / name for folder in folders for name in sorted(_CONFIGS)):
        try:
            if is_regular_file(path):
                yield f"{path}={hashlib.sha256(path.read_bytes()).hexdigest()}"
        except OSError:
            continue
    for name, value in sorted(os.environ.items()):
        if name != _TARGET and (
            name in _BUILD_SETTINGS or name.startswith(_BUILD_PREFIXES)
        ):
            yield f"{name}={hashlib.sha256(os.fsencode(value)).hexdigest()}"


def rust_fingerprint(repo: Path | None) -> list[str]:
    disabled = [f"{cs.SETTING_RUST_FRONTEND}={cs.RustFrontend.TREESITTER}"]
    if settings.RUST_FRONTEND == cs.RustFrontend.TREESITTER:
        return disabled
    if repo is not None and not applies(repo):
        return disabled
    versions = _repository_versions(repo) if repo is not None else _versions()
    if not versions:
        return disabled
    inputs = (*_config_hashes(repo), *_build_settings(repo)) if repo is not None else ()
    return [f"{cs.SETTING_RUST_FRONTEND}={cs.RustFrontend.SCIP}", *versions, *inputs]


class _Package(BaseModel):
    manifest_path: Path


class _Metadata(BaseModel):
    workspace_root: Path
    packages: list[_Package]


def _metadata(manifest: Path) -> _Metadata:
    result = subprocess.run(
        [
            _installed(_CARGO),
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
            "--manifest-path",
            str(manifest),
        ],
        cwd=manifest.parent,
        check=True,
        capture_output=True,
        timeout=_METADATA_TIMEOUT,
    )
    return _Metadata.model_validate_json(result.stdout)


def _sources(repo: Path, files: Sequence[Path]) -> dict[str, bytes]:
    candidates = files or [
        Path(rel)
        for _, name, rel in walk_eligible_files(repo)
        if name.endswith(cs.EXT_RS)
    ]
    sources = {}
    for file in candidates:
        if file.suffix != cs.EXT_RS:
            continue
        path = repo / file
        try:
            if (
                not path.is_relative_to(repo)
                or not is_regular_file(path)
                or path.resolve() != path
            ):
                continue
            sources[path.relative_to(repo).as_posix()] = path.read_bytes()
        except OSError:
            continue
    return sources


def _workspaces(
    repo: Path, sources: Mapping[str, bytes], failed: set[str]
) -> set[Path]:
    roots: set[Path] = set()
    seen: set[Path] = set()
    manifests = {path for path in _inputs(repo) if path.name == cs.PKG_CARGO_TOML}
    needed = set()
    for source in sources:
        for parent in (repo / source).parents:
            if (candidate := parent / cs.PKG_CARGO_TOML) in manifests:
                needed.add(candidate)
                break
    for manifest in sorted(needed):
        if manifest in seen:
            continue
        try:
            metadata = _metadata(manifest)
            workspace = metadata.workspace_root.resolve()
            if not workspace.is_relative_to(repo):
                failed.add(manifest.parent.relative_to(repo).as_posix())
                continue
            roots.add(workspace)
            seen.update(pkg.manifest_path for pkg in metadata.packages)
        except _ERRORS as error:
            failed.add(manifest.parent.relative_to(repo).as_posix())
            logger.warning(ls.RUST_SCIP_FAILED, path=manifest, error=error)
    return roots


def _cache_key(
    workspace: Path, sources: Mapping[str, bytes], versions: tuple[str, ...]
) -> str:
    digest = hashlib.sha256()
    for entry in (
        *versions,
        *_FLAGS,
        *_config_hashes(workspace),
        *_build_settings(workspace),
    ):
        digest.update(entry.encode() + b"\0")
    for name, source in sorted(sources.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(source).digest())
    return digest.hexdigest()


def _cache() -> Path:
    return (operator_cgr_home() / _CACHE).resolve()


def _workspace_facts(
    repo: Path, workspace: Path, sources: Mapping[str, bytes]
) -> SemanticFacts:
    from .syntax import rust_facts

    versions = _versions(workspace)
    if not versions:
        raise FileNotFoundError(_ANALYZER)
    prefix = workspace.relative_to(repo).as_posix()
    directory = hashlib.sha256(str(workspace).encode()).hexdigest()
    cache = _cache() / directory
    if cache.is_relative_to(repo):
        raise ValueError(cache)
    cache.mkdir(parents=True, exist_ok=True)
    lock = acquire_build_lock(cache / _LOCK, lambda: False, 1200, 0.5)
    if lock is None:
        raise TimeoutError(workspace)
    try:
        key = _cache_key(workspace, sources, versions)
        artifact = cache / (key + _SUFFIX)
        if is_regular_file(artifact) and not is_symlink_entry(artifact):
            try:
                facts = rust_facts(artifact.read_bytes(), sources, prefix)
                if facts.checked_files:
                    logger.debug("Reusing Rust SCIP index for {path}", path=workspace)
                    return facts
            except (OSError, DecodeError, ValueError):
                pass
        logger.info("Running rust-analyzer scip for {path}", path=workspace)
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            output = Path(temp) / artifact.name
            subprocess.run(
                [_installed(_ANALYZER), *_FLAGS, str(output)],
                cwd=workspace,
                timeout=_TIMEOUT,
                capture_output=True,
                check=True,
                env={**os.environ, _TARGET: str(cache / "target")},
            )
            facts = rust_facts(output.read_bytes(), sources, prefix)
            if not facts.checked_files:
                raise ValueError(output)
            # A first Cargo load can create the lockfile. Publish under the
            # final key and keep just one validated index per workspace.
            artifact = cache / (_cache_key(workspace, sources, versions) + _SUFFIX)
            output.replace(artifact)
            for previous in cache.glob(f"*{_SUFFIX}"):
                if previous != artifact and len(previous.stem) == 64:
                    previous.unlink(missing_ok=True)
            return facts
    finally:
        release_build_lock(lock)


def _merge(target: SemanticFacts, part: SemanticFacts) -> None:
    target.checked_files |= part.checked_files
    target.resolved_call_sites.update(part.resolved_call_sites)
    target.external_sites.update(part.external_sites)
    target.base_kinds.update(part.base_kinds)
    target.base_targets.update(part.base_targets)
    target.implements_pairs.extend(part.implements_pairs)
    target.override_pairs.update(part.override_pairs)
    target.invisible_constructs.extend(part.invisible_constructs)


def run_rust_frontend(repo_path: Path, files: Sequence[Path]) -> SemanticFacts:
    from ..frontends.protocol import SemanticFacts

    facts = SemanticFacts()
    if settings.RUST_FRONTEND == cs.RustFrontend.TREESITTER:
        return facts
    repo = repo_path.resolve()
    if not _repository_versions(repo):
        if settings.RUST_FRONTEND == cs.RustFrontend.SCIP:
            logger.warning(
                "Rust SCIP needs a working rust-analyzer and Cargo, using tree-sitter"
            )
        return facts
    relative = [
        file.relative_to(repo_path) if file.is_relative_to(repo_path) else file
        for file in files
    ]
    sources = _sources(repo, relative)
    failed: set[str] = set()
    analysed = []
    workspaces = _workspaces(repo, sources, failed)
    for workspace in sorted(workspaces, key=lambda p: (-len(p.parts), str(p))):
        prefix = workspace.relative_to(repo).as_posix()
        selected = {
            name: source
            for name, source in sources.items()
            if (repo / name).is_relative_to(workspace)
            and name not in facts.checked_files
        }
        if not selected:
            continue
        try:
            _merge(facts, _workspace_facts(repo, workspace, selected))
            analysed.append(prefix)
        except _ERRORS as error:
            logger.warning(ls.RUST_SCIP_FAILED, path=workspace, error=error)
            failed.add(prefix)
    facts.analysed_roots = tuple(analysed)
    facts.degraded_roots = tuple(sorted(failed))
    return facts
