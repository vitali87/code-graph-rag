"""Obtain declared PHP names without loading the indexed project's code."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger
from pydantic import TypeAdapter

from ... import constants as cs
from ... import logs as ls
from ...config import operator_cgr_home, settings
from ...constants import PhpNameKind as Kind
from ...utils.path_utils import program_on_path
from ..build_lock import toolchain_runs
from ..frontend_mode import resolve_frontend_mode
from ..php.class_names import ascii_fold

if TYPE_CHECKING:
    from ..frontends.protocol import ResolvedCallSite, SemanticFacts

_TOOL_SRC = Path(__file__).resolve().parent
_TOOL_SOURCES = _NAMES, _COLLECTOR = ("names.php", "collector.php")
_RUN_TIMEOUT = 120
_PHP = cs.SupportedLanguage.PHP.value
_STAN_TIMEOUT = 300
_INSTALLED = "composer/installed.json"


class _Site(NamedTuple):
    line: int
    col: int
    kind: Kind
    spelling: str
    paths: tuple[str, ...]


type _Declaration = tuple[Kind, str, int, int]
type _Source = tuple[str, list[_Declaration], list[_Site]]
type _Receiver = tuple[str, int, int, str, str]
type _Declarations = dict[tuple[Kind, str], list[ResolvedCallSite]]


def _vendor() -> Path:
    return (operator_cgr_home() / _PHP / cs.PHP_VENDOR).resolve()


def php_frontend_available() -> bool:
    vendor = _vendor()
    return (
        (vendor / cs.PHP_AUTOLOAD).is_file()
        and (vendor / cs.PHP_PARSER_FACTORY).is_file()
        and toolchain_runs(_PHP, 10, "--version")
    )


def resolve_php_frontend() -> cs.PhpFrontend:
    mode = resolve_frontend_mode(
        settings.PHP_FRONTEND, cs.PhpFrontend.TREESITTER, php_frontend_available
    )
    if mode == cs.PhpFrontend.PHPSTAN and not (_vendor() / cs.PHPSTAN_CLI).is_file():
        return cs.PhpFrontend.PHP_PARSER
    return mode


def php_fingerprint() -> str:
    mode = resolve_php_frontend()
    if mode == cs.PhpFrontend.TREESITTER:
        return mode.value
    try:
        packages = hashlib.sha256((_vendor() / _INSTALLED).read_bytes()).hexdigest()
    except OSError:
        return mode.value
    return f"{mode.value}:{packages}"


def _sources(repo: Path, files: Sequence[Path]) -> dict[str, str]:
    paths: dict[str, str] = {}
    root = repo.resolve()
    for path in files:
        path = root / path
        if (
            path.suffix not in cs.PHP_EXTENSIONS
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            paths[resolved.relative_to(root).as_posix()] = str(resolved)
    return paths


def _names(php: str, scratch: Path, paths: dict[str, str]) -> list[_Source]:
    result = subprocess.run(
        [php, str(_TOOL_SRC / _NAMES), str(_vendor())],
        input=json.dumps(paths).encode(),
        capture_output=True,
        cwd=scratch,
        timeout=_RUN_TIMEOUT,
        check=True,
    )
    source: TypeAdapter[_Source] = TypeAdapter(_Source)
    return [source.validate_json(row) for row in result.stdout.splitlines()]


def _neon_paths(paths: Sequence[str]) -> str:
    # NEON accepts quoted strings in inline arrays. Percent signs introduce
    # container parameters, even in quoted paths.
    return json.dumps(paths, ensure_ascii=False).replace("%", "%%")


def _receivers(
    php: str, scratch: Path, paths: dict[str, str], repo: Path
) -> list[_Receiver]:
    config = scratch / cs.PHPSTAN_CONFIG
    output = scratch / "receivers.json"
    text = (
        "parameters:\n    level: 0\n    tmpDir: temp\n"
        "    parallel:\n        maximumNumberOfProcesses: 2\n"
        f"    paths: {_neon_paths(list(paths.values()))}\n"
    )
    # Read Composer-installed dependency declarations as data. The project's
    # autoload file, plugins and phpstan.neon can all execute arbitrary PHP.
    vendor = repo / cs.PHP_VENDOR
    if vendor.is_dir() and not vendor.is_symlink():
        text += f"    scanDirectories: {_neon_paths([str(vendor.resolve())])}\n"
    config.write_text(text + cs.PHPSTAN_SERVICES, encoding=cs.ENCODING_UTF8)
    proc = subprocess.run(
        [
            php,
            str(_vendor() / cs.PHPSTAN_CLI),
            "analyse",
            "--configuration",
            str(config),
            "--autoload-file",
            str(_TOOL_SRC / _COLLECTOR),
            "--memory-limit=512M",
            "--no-progress",
            "--no-interaction",
        ],
        cwd=scratch,
        env={**os.environ, cs.PHPSTAN_OUTPUT: str(output)},
        capture_output=True,
        timeout=_STAN_TIMEOUT,
        check=False,
    )
    # Exit 1 is also the ordinary result of analysing a project with diagnostics.
    if proc.returncode not in (0, 1) or not output.is_file():
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
    return TypeAdapter(list[_Receiver]).validate_json(output.read_bytes())


def _add_receivers(
    sources: list[_Source], receivers: list[_Receiver], paths: dict[str, str]
) -> None:
    # A trait body can be analysed once per user with differing answers.
    sites = {paths[key]: calls for key, _, calls in sources}
    owners: dict[tuple[str, int, int, str], set[str]] = {}
    for file, line, col, spelling, owner in receivers:
        if file in sites:
            owners.setdefault((file, line, col, spelling), set()).add(owner)
    for (file, line, col, spelling), classes in owners.items():
        if len(classes) == 1:
            sites[file].append(_Site(line, col, Kind.METHOD, spelling, tuple(classes)))


def _dotted(name: str) -> str:
    return name.replace(cs.PHP_NAMESPACE_SEPARATOR, cs.SEPARATOR_DOT)


def _facts(sources: list[_Source], complete: bool) -> SemanticFacts:
    from ..frontends.protocol import SemanticFacts

    facts = SemanticFacts(checked_files=frozenset(key for key, _, _ in sources))
    declarations = _declarations(sources)
    named = ((key, site) for key, _, sites in sources for site in sites if site.paths)
    for key, (line, col, kind, spelling, paths) in named:
        facts.php_names[key, line, col] = tuple(map(_dotted, paths))
        if kind in (Kind.BASE, Kind.INSTANCEOF):
            continue
        call = (key, line, col, spelling)
        found = _declared_target(declarations, kind, spelling, paths)
        if found is None:
            if complete:
                facts.external_sites.add(call)
        elif len(found) == 1:
            facts.resolved_call_sites[call] = found[0]
    return facts


def _declarations(sources: list[_Source]) -> _Declarations:
    from ..frontends.protocol import ResolvedCallSite

    declarations: _Declarations = {}
    for key, definitions, _ in sources:
        for kind, name, line, col in definitions:
            declarations.setdefault((kind, ascii_fold(name)), []).append(
                ResolvedCallSite(_dotted(name), key, line, col)
            )
    return declarations


def _declared_target(
    declarations: _Declarations, kind: Kind, spelling: str, paths: Sequence[str]
) -> list[ResolvedCallSite] | None:
    """The project's declarations of the first path it holds, None when it
    holds none of them. Empty: a local class can inherit the method or acquire
    it from a trait."""
    target = Kind.CLASS if kind == Kind.NEW else kind
    for path in paths:
        name = f"{path}::{spelling}" if kind == Kind.METHOD else path
        if matches := declarations.get((target, ascii_fold(name))):
            return matches
        if kind == Kind.METHOD and (Kind.CLASS, ascii_fold(path)) in declarations:
            return []
    return None


def run_php_frontend(repo_path: Path, files: Sequence[Path]) -> SemanticFacts:
    from ..frontends.protocol import empty_facts

    mode = resolve_php_frontend()
    php = program_on_path(_PHP)
    if not php or mode == cs.PhpFrontend.TREESITTER:
        return empty_facts()
    if mode != settings.PHP_FRONTEND:
        logger.warning("PHPStan unavailable, using php-parser names only")
    try:
        paths = _sources(repo_path, files)
        if not paths or _vendor().is_relative_to(repo_path.resolve()):
            return empty_facts()
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            sources = _names(php, scratch, paths)
            if mode == cs.PhpFrontend.PHPSTAN:
                try:
                    _add_receivers(
                        sources, _receivers(php, scratch, paths, repo_path), paths
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    logger.warning(ls.PHP_FRONTEND_FAILED, mode=mode, error=error)
        return _facts(sources, len(sources) == len(paths))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        logger.warning(
            ls.PHP_FRONTEND_FAILED, mode=cs.PhpFrontend.PHP_PARSER, error=error
        )
        return empty_facts()
