"""Bundled javac fact provider for Java (issue #1181).

Java's resolution is the largest pure-heuristic stack in the repo: it matches
by name and arity where the language resolves overloads BY ARGUMENT TYPE. The
JDK ships the authoritative answer in the Compiler Tree API, so a small
bundled tool parses and ATTRIBUTES the repo's sources and emits the two
standard fact families.

Stage 1 attributes without the project classpath: intra-repo binding is still
exact, and a symbol that resolves outside repo source becomes an external
proof. An unattributed site (a genuinely missing dependency) emits nothing at
all, leaving the heuristics in charge -- a miss is never mistaken for a proof.
Any missing piece (no JDK, a build failure, a crash) degrades to pure
tree-sitter, the standing frontend invariant.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from ... import constants as cs
from ... import logs as ls
from ...config import operator_cgr_home, settings
from ...utils.path_utils import program_on_path
from ..build_lock import build_cached_artifact, toolchain_runs
from ..frontend_mode import resolve_frontend_mode
from ..frontends.protocol import CallSiteKey

_TOOL_SRC = Path(__file__).parent / "javac"
_TOOL_SOURCE = "cgr/Frontend.java"
_MAIN_CLASS = "cgr.Frontend"
# Names a file listing the rescued sources (one repo-relative path a line) the
# tool compiles beside its own walk, which skips every default-excluded name.
EXTRA_SOURCES_ENV = "CGR_EXTRA_SOURCES"
_EXTRA_SOURCES_FILE = "extra-sources.txt"
_CLASS_FILE = "cgr/Frontend.class"
_BUILD_LOCK = ".build-lock"
_STAGING_DIR = "staging"
_LOCK_TRIES = 600
_LOCK_POLL_SECONDS = 0.5
_BUILD_TIMEOUT = 120
_RUN_TIMEOUT = 900
_PROBE_TIMEOUT = 10.0


class JavaCallSite(NamedTuple):
    """The declaration a call binds to, per javac's attribution."""

    name: str
    target_file: str
    target_line: int
    target_col: int


class JavaSemanticFacts(NamedTuple):
    """Everything one javac run learned about the repo."""

    call_sites: dict[CallSiteKey, JavaCallSite]
    external_sites: set[CallSiteKey]


def _empty_facts() -> JavaSemanticFacts:
    # A fresh instance per failure path: the maps are handed to mutable
    # processor state, so a shared constant would alias across runs.
    return JavaSemanticFacts({}, set())


def _toolchain_runs(binary: str) -> bool:
    return toolchain_runs(binary, _PROBE_TIMEOUT)


def java_frontend_available() -> bool:
    return _toolchain_runs(cs.JAVAC_BIN) and _toolchain_runs(cs.JAVA_BIN)


def resolve_java_frontend() -> cs.JavaFrontend:
    # Only two modes: anything not explicitly HEURISTIC means JAVAC when the
    # toolchain runs, so the non-fallback branch always lands on JAVAC.
    return resolve_frontend_mode(
        settings.JAVA_FRONTEND,
        cs.JavaFrontend.HEURISTIC,
        java_frontend_available,
        auto_resolves_to=cs.JavaFrontend.JAVAC,
    )


def _cache_dir() -> Path:
    return operator_cgr_home() / "java_javac"


def _class_fresh(out_dir: Path) -> bool:
    compiled = out_dir / _CLASS_FILE
    if not compiled.is_file():
        return False
    return compiled.stat().st_mtime >= (_TOOL_SRC / _TOOL_SOURCE).stat().st_mtime


def _build_tool(javac: str) -> Path | None:
    cache = _cache_dir()
    out_dir = cache / "out"
    return build_cached_artifact(
        cache,
        out_dir,
        lambda: _class_fresh(out_dir),
        lambda: _compile_tool(javac, cache, out_dir),
        _BUILD_LOCK,
        _LOCK_TRIES,
        _LOCK_POLL_SECONDS,
    ).path


def _compile_tool(javac: str, cache: Path, out_dir: Path) -> bool:
    # Compile into a staging directory and publish by rename: a build killed
    # mid-write would otherwise leave a truncated class file whose mtime looks
    # fresh, and every later run would launch it, fail, and degrade -- for
    # good. A crash between the two steps leaves no build at all, which the
    # next run simply repeats.
    staging = cache / _STAGING_DIR
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [javac, "-d", str(staging), str(_TOOL_SRC / _TOOL_SOURCE)],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=_BUILD_TIMEOUT,
        )
    except (subprocess.SubprocessError, OSError) as error:
        # A stalled toolchain must not hold indexing hostage: the frontend
        # degrades to tree-sitter like every other failure.
        logger.warning(ls.JAVA_FRONTEND_BUILD_FAILED.format(stderr=error))
        shutil.rmtree(staging, ignore_errors=True)
        return False
    if proc.returncode != 0:
        logger.warning(ls.JAVA_FRONTEND_BUILD_FAILED.format(stderr=proc.stderr.strip()))
        shutil.rmtree(staging, ignore_errors=True)
        return False
    try:
        shutil.rmtree(out_dir, ignore_errors=True)
        staging.rename(out_dir)
    except OSError as error:
        logger.warning(ls.JAVA_FRONTEND_BUILD_FAILED.format(stderr=error))
        shutil.rmtree(staging, ignore_errors=True)
        return False
    return True


def _parse_payload(stdout: str, stderr: str = "") -> JavaSemanticFacts:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        logger.error(ls.JAVA_FRONTEND_PARSE_FAILED.format(stdout=stdout, stderr=stderr))
        return _empty_facts()
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        logger.error(ls.JAVA_FRONTEND_PARSE_FAILED.format(stdout=stdout, stderr=stderr))
        return _empty_facts()
    if not isinstance(payload, dict):
        logger.error(ls.JAVA_FRONTEND_PARSE_FAILED.format(stdout=stdout, stderr=stderr))
        return _empty_facts()
    calls = payload.get("calls", [])
    externals = payload.get("externals", [])
    facts = _empty_facts()
    if not isinstance(calls, list) or not isinstance(externals, list):
        # Well-formed JSON carrying the wrong types for the fact arrays: a
        # tool contract violation, not a per-row defect.
        logger.error(ls.JAVA_FRONTEND_PARSE_FAILED.format(stdout=stdout, stderr=stderr))
        return facts
    for site in calls:
        try:
            key: CallSiteKey = (
                site["file"],
                int(site["line"]),
                int(site["col"]),
                site["name"],
            )
            facts.call_sites[key] = JavaCallSite(
                site["name"],
                site["tfile"],
                int(site["tline"]),
                int(site["tcol"]),
            )
        except (KeyError, TypeError, ValueError):
            # A malformed row drops rather than failing the payload: those
            # sites fall back to the heuristics.
            continue
    for site in externals:
        try:
            facts.external_sites.add(
                (site["file"], int(site["line"]), int(site["col"]), site["name"])
            )
        except (KeyError, TypeError, ValueError):
            continue
    return facts


def run_java_frontend(
    repo_path: Path, rescued_files: frozenset[str] = frozenset()
) -> JavaSemanticFacts:
    """javac facts for the repo's sources plus the rescued ones.

    The tool still skips every default-excluded name and compiles each rescued
    `.java` file by itself. Releasing the name instead let every untracked
    source under any directory of that name into the compilation, where a
    duplicate class could take a binding from the class the graph holds
    (review of PR 2490). A file rather than the environment carries the list,
    which a repo committing generated sources can make long.
    """
    javac = program_on_path(cs.JAVAC_BIN)
    java = program_on_path(cs.JAVA_BIN)
    if javac is None or java is None:
        return _empty_facts()
    out_dir = _build_tool(javac)
    if out_dir is None:
        return _empty_facts()
    logger.info("javac frontend: attributing Java sources")
    extra = sorted(rel for rel in rescued_files if rel.endswith(cs.EXT_JAVA))
    env = {**os.environ, "CGR_IGNORE_DIRS": ",".join(sorted(cs.IGNORE_PATTERNS))}
    try:
        with tempfile.TemporaryDirectory() as scratch:
            if extra:
                listing = Path(scratch) / _EXTRA_SOURCES_FILE
                listing.write_text("\n".join(extra), encoding=cs.ENCODING_UTF8)
                env[EXTRA_SOURCES_ENV] = str(listing)
            proc = subprocess.run(
                [java, "-cp", str(out_dir), _MAIN_CLASS, str(repo_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=_RUN_TIMEOUT,
                env=env,
            )
    except (subprocess.SubprocessError, OSError) as error:
        logger.warning(ls.JAVA_FRONTEND_RUN_FAILED.format(error=error))
        return _empty_facts()
    if proc.returncode != 0:
        # Partial JSON from a run that then failed would be a partial view of
        # the repo presented as a complete one.
        logger.warning(
            ls.JAVA_FRONTEND_RUN_FAILED.format(
                error=proc.stderr.strip() or proc.returncode
            )
        )
        return _empty_facts()
    return _parse_payload(proc.stdout, proc.stderr)
