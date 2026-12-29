# Roslyn semantic frontend for C# hybrid mode (issue #738). Runs a bundled net
# console tool (`roslyn/`) that loads the target repo's real .csproj/.sln via
# MSBuildWorkspace and emits location-keyed semantic facts the tree-sitter
# heuristics cannot derive: per-type base classifications (INHERITS vs
# IMPLEMENTS), per-invocation exact call targets (overloads by argument types,
# extension methods via the reduced form), partial-type declaration groups, and
# LINQ query-operator calls (query syntax has no invocation nodes). Every join
# key that misses falls back to the heuristics, and no dotnet, no project, or a
# build/restore failure all leave the facts empty, so indexing stays pure
# tree-sitter.
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from ... import constants as cs
from ... import logs as ls
from ...config import operator_cgr_home, settings
from ...utils import safe_xml
from ...utils.path_utils import is_regular_file, program_on_path, rglob_files
from ..build_lock import artifact_fresh, build_cached_artifact, newest_source_mtime
from ..frontend_mode import resolve_frontend_mode
from .schemas import MemberFacts, parse_members

# Base-classification join key: (rel_file, type_start_line) -> {base_simple_name: kind}.
BaseKindMap = dict[tuple[str, int], dict[str, str]]

# Call-site join key: (rel_file, name_token_line, name_token_col, simple_name).
# The NAME token, not the expression start: nested invocations
# (`Make().Handle(x)` wraps `Make()`) share a start position, but their name
# tokens never collide. Columns are BYTE offsets on both sides: the tool
# re-measures Roslyn's UTF-16 columns in UTF-8 bytes to match tree-sitter.
CallSiteKey = tuple[str, int, int, str]


class CSharpCallSite(NamedTuple):
    """Resolved target of one invocation: the declaration cgr ingested."""

    name: str
    target_file: str
    target_line: int
    target_col: int
    output_ordinals: tuple[int, ...] = ()


class CSharpQueryCall(NamedTuple):
    """One LINQ query operator call, keyed on the enclosing member's decl."""

    caller_file: str
    caller_line: int
    caller_col: int
    target_file: str
    target_line: int
    target_col: int


class CSharpSemanticFacts(NamedTuple):
    """Everything one Roslyn frontend run learned about the repo."""

    base_kinds: BaseKindMap
    call_sites: dict[CallSiteKey, CSharpCallSite]
    partial_groups: list[list[tuple[str, int]]]
    query_calls: list[CSharpQueryCall]
    # Sites Roslyn resolved to a METADATA method (no first-party
    # declaration): the compiler proof that the call leaves the repo, so
    # the name-trie fallback must not fabricate a first-party edge there.
    external_sites: set[CallSiteKey]
    # Per invocation argument, the locals/parameters Roslyn's definite-
    # assignment analysis proves reach it (issue #1187): the compiler's
    # answer where the lexical flow walk guesses from syntax.
    arg_flows: dict[CallSiteKey, dict[int, frozenset[str]]]
    # Per local declarator, the locals/parameters that reach its INITIALIZER:
    # without these the tainted value stops at the initializer expression and
    # the bound variable looks clean to every later read.
    bind_flows: dict[CallSiteKey, frozenset[str]]

    # Per call site, the argument INDEX -> the local/parameter the callee writes
    # through an `out`/`ref` parameter. The mirror of arg_flows: without these a
    # variable filled by `TryParse(s, out var n)` looks untouched, so a sink fed
    # from it has no edge.
    out_writes: dict[CallSiteKey, dict[int, str]]
    members: MemberFacts | None = None


def _empty_facts() -> CSharpSemanticFacts:
    # A fresh instance per failure path: the maps are handed to mutable
    # processor state, so a shared constant would alias across runs.
    return CSharpSemanticFacts({}, {}, [], [], set(), {}, {}, {})


_DOTNET = "dotnet"
# What dotnet itself counts as an SDK: a version directory with its CLI in it.
_SDK_DIR = "sdk"
_SDK_ENTRY = "*/dotnet.dll"
_LIST_SDKS_ARG = "--list-sdks"
_SDK_PROBE_TIMEOUT = 30
_TOOL_SRC = Path(__file__).parent / "roslyn"
_TOOL_SOURCES = (
    "Frontend.csproj",
    "Program.cs",
    "Frontend.cs",
    "ValueFlow.cs",
    "SemanticMembers.cs",
)
_DLL_NAME = "Frontend.dll"
_BUILD_LOCK = ".build-lock"
# Same mkdir-lock discipline as the eval oracle: build the assembly ONCE, then
# parallel workers run the DLL read-only and never race a shared MSBuild output.
_LOCK_TRIES = 600
_LOCK_POLL_SECONDS = 0.5
_RESTORE_TIMEOUT = 600
# `dotnet build` may restore packages, so it is bounded above a warm rebuild
# but below the run timeout: a wedged build must degrade to the tree-sitter
# backbone rather than block indexing (issue #1462).
_BUILD_TIMEOUT = 600
_RUN_TIMEOUT = 900
_DOTNET_ENV = {"DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1"}
_IGNORE_DIRS = frozenset({"bin", "obj", ".git", "node_modules", "vendor", "packages"})


def _has_sdk(dotnet: str) -> bool:
    # A `dotnet` on PATH may be a runtime alone, which runs programs but can
    # build none, so the tool never compiles there. SDKs sit beside the real
    # binary, which answers for a usual install without a process; one that
    # keeps them elsewhere, behind a wrapper script, is asked. A probe that
    # timed out or could not start is no answer: a slow machine is not a
    # missing SDK, and the build degrades on its own.
    if any((Path(dotnet).resolve().parent / _SDK_DIR).glob(_SDK_ENTRY)):
        return True
    try:
        proc = subprocess.run(
            [dotnet, _LIST_SDKS_ARG],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            errors="replace",
            check=False,
            timeout=_SDK_PROBE_TIMEOUT,
            env={**os.environ, **_DOTNET_ENV},
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return proc.returncode == 0 and bool(proc.stdout.strip())


def csharp_frontend_available() -> bool:
    dotnet = program_on_path(_DOTNET)
    return dotnet is not None and _has_sdk(dotnet)


def resolve_csharp_frontend() -> cs.CSharpFrontend:
    # The single source of truth for the EFFECTIVE frontend: without a
    # .NET SDK every Roslyn-backed mode (AUTO, and an explicit
    # HYBRID/ROSLYN, which the graph build degrades to tree-sitter with a
    # warning) resolves to TREESITTER; with one, AUTO means HYBRID.
    return resolve_frontend_mode(
        settings.CSHARP_FRONTEND,
        cs.CSharpFrontend.TREESITTER,
        csharp_frontend_available,
        auto=cs.CSharpFrontend.AUTO,
        auto_resolves_to=cs.CSharpFrontend.HYBRID,
    )


def _project_candidates(repo_path: Path) -> list[Path]:
    def not_ignored(p: Path) -> bool:
        return not any(part in _IGNORE_DIRS for part in p.relative_to(repo_path).parts)

    # Found by `rglob_files`, not the indexer's walk, so a pipe of one of these
    # names reaches here, and reading the solution would block on it for
    # good (#3721): only a regular file is a candidate.
    def shortest_first(pattern: str) -> list[Path]:
        return sorted(
            (
                p
                for p in rglob_files(repo_path, pattern)
                if not_ignored(p) and is_regular_file(p)
            ),
            key=lambda p: len(str(p)),
        )

    # Both solution formats count: repos migrated to the XML format ship a
    # .slnx and no .sln (e.g. Polly), and missing it degrades the whole run
    # to the facts of one fallback csproj.
    for pattern in ("*.sln", "*.slnx", "*.csproj"):
        if candidates := shortest_first(pattern):
            return candidates
    return []


def find_csharp_project(repo_path: Path) -> Path | None:
    candidates = _project_candidates(repo_path)
    return candidates[0] if candidates else None


# Matches the project path (second quoted field) of a classic .sln entry:
# Project("{type-guid}") = "Name", "rel\path.csproj", "{project-guid}".
_SLN_PROJECT_RE = re.compile(r'^Project\("[^"]*"\)\s*=\s*"[^"]*",\s*"([^"]+)"', re.M)


def _solution_member_projects(project: Path) -> set[Path]:
    # The set of .csproj files a solution covers, resolved absolute. A bare
    # .csproj input covers only itself.
    suffix = project.suffix.lower()
    base = project.parent
    if suffix == ".sln":
        text = project.read_text(encoding="utf-8", errors="replace")
        rels = [
            m.replace("\\", "/")
            for m in _SLN_PROJECT_RE.findall(text)
            if m.lower().endswith(".csproj")
        ]
        return {(base / rel).resolve() for rel in rels}
    if suffix == ".slnx":
        try:
            entries = safe_xml.find_all(project, "Project")
        except (*safe_xml.XML_CONTENT_ERRORS, OSError):
            return set()
        return {
            (base / path.replace("\\", "/")).resolve()
            for entry in entries
            if (path := entry.get("Path")) is not None
            and path.lower().endswith(".csproj")
        }
    return {project.resolve()}


def uncovered_csharp_projects(repo_path: Path, project: Path) -> list[Path]:
    # Repos routinely keep bench/samples projects OUTSIDE the solution
    # (Polly's bench/), so a solution-scoped workspace emits no facts for
    # their files and every call in them degrades to tree-sitter
    # heuristics. These uncovered projects load additively.
    members = _solution_member_projects(project)

    def not_ignored(p: Path) -> bool:
        return not any(part in _IGNORE_DIRS for part in p.relative_to(repo_path).parts)

    return sorted(
        p
        for p in rglob_files(repo_path, "*.csproj")
        if not_ignored(p) and is_regular_file(p) and p.resolve() not in members
    )


def _cache_dir() -> Path:
    return operator_cgr_home() / "csharp_roslyn"


def _newest_source_mtime() -> float:
    return newest_source_mtime(_TOOL_SRC, _TOOL_SOURCES)


def _compile_tool(dotnet: str, src: Path, out: Path) -> bool:
    src.mkdir(parents=True, exist_ok=True)
    for name in _TOOL_SOURCES:
        shutil.copy2(_TOOL_SRC / name, src / name)
    try:
        proc = subprocess.run(
            [
                dotnet,
                "build",
                str(src),
                "-c",
                "Release",
                "-o",
                str(out),
                "--verbosity",
                "quiet",
            ],
            capture_output=True,
            text=True,
            check=False,
            encoding=cs.ENCODING_UTF8,
            timeout=_BUILD_TIMEOUT,
            env={**os.environ, **_DOTNET_ENV},
        )
    except subprocess.TimeoutExpired as error:
        # A wedged build degrades exactly like a failed one; the caller falls
        # back to tree-sitter (issue #1462). Raising would turn a hung
        # toolchain into a failed index.
        logger.warning(ls.CSHARP_FRONTEND_BUILD_FAILED.format(output=error))
        return False
    if proc.returncode != 0:
        # MSBuild prints its errors on stdout, and dotnet its own on stderr.
        output = f"{proc.stdout}{proc.stderr}".strip()
        logger.warning(ls.CSHARP_FRONTEND_BUILD_FAILED.format(output=output))
    return proc.returncode == 0


def _build_tool(dotnet: str) -> Path | None:
    # Build from a copy in the writable cache, never the bundled source dir,
    # which is read-only under a pip install (obj/ intermediates would fail).
    cache = _cache_dir()
    src = cache / "src"
    out = cache / "out"
    dll = out / _DLL_NAME
    return build_cached_artifact(
        cache,
        dll,
        lambda: artifact_fresh(dll, _newest_source_mtime),
        lambda: _compile_tool(dotnet, src, out),
        _BUILD_LOCK,
        _LOCK_TRIES,
        _LOCK_POLL_SECONDS,
    ).path


def _restore(dotnet: str, project: Path) -> None:
    # Best-effort: MSBuildWorkspace needs project.assets.json to resolve NuGet +
    # framework references. A restore failure (offline, private feed) just leaves
    # unresolved bases as kind "unknown" -> the Python heuristic handles those.
    try:
        subprocess.run(
            [dotnet, "restore", str(project), "--verbosity", "quiet"],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=_RESTORE_TIMEOUT,
            env={**os.environ, **_DOTNET_ENV},
        )
    except (subprocess.SubprocessError, OSError):
        return


def _parse_payload(stdout: str, stderr: str = "") -> CSharpSemanticFacts:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        # No output at all: the tool crashed before printing its JSON line.
        logger.error(
            ls.CSHARP_FRONTEND_PARSE_FAILED.format(stdout=stdout, stderr=stderr)
        )
        return _empty_facts()
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        # A decode failure means the tool emitted non-JSON after building;
        # surface both streams so it can be debugged, not silently degraded.
        logger.error(
            ls.CSHARP_FRONTEND_PARSE_FAILED.format(stdout=stdout, stderr=stderr)
        )
        return _empty_facts()
    facts = CSharpSemanticFacts(
        base_kinds={
            (type_fact["file"], int(type_fact["line"])): _base_kinds(
                type_fact.get("bases", [])
            )
            for type_fact in payload.get("types", [])
        },
        call_sites={
            (
                site["file"],
                int(site["line"]),
                int(site["col"]),
                site["name"],
            ): CSharpCallSite(
                site["name"],
                site["tfile"],
                int(site["tline"]),
                int(site["tcol"]),
                tuple(site.get("outputs", ())),
            )
            for site in payload.get("calls", [])
        },
        partial_groups=[
            [(decl["file"], int(decl["line"])) for decl in group]
            for group in payload.get("partials", [])
        ],
        query_calls=[
            CSharpQueryCall(
                query["file"],
                int(query["line"]),
                int(query["col"]),
                query["tfile"],
                int(query["tline"]),
                int(query["tcol"]),
            )
            for query in payload.get("queries", [])
        ],
        external_sites={
            (site["file"], int(site["line"]), int(site["col"]), site["name"])
            for site in payload.get("externals", [])
        },
        arg_flows=_arg_flows(payload.get("arg_flows", [])),
        bind_flows=_bind_flows(payload.get("bind_flows", [])),
        out_writes=_out_writes(payload.get("out_writes", [])),
        members=parse_members(payload),
    )
    if not any(facts) and stderr.strip():
        # A well-formed but entirely empty payload means the workspace load
        # went wrong (SDK pin mismatch, unloadable solution); surface the
        # tool's diagnostics instead of looking identical to success.
        logger.warning(
            f"C# Roslyn frontend produced no facts; every join falls back to tree-sitter. Tool diagnostics:\n{stderr.strip()}"
        )
    return facts


def _arg_flows(rows: list) -> dict[CallSiteKey, dict[int, frozenset[str]]]:
    # Keyed exactly like the call facts, so the resolver's existing
    # location join applies unchanged. A malformed row is dropped rather
    # than failing the whole payload: worst case those arguments fall back
    # to the lexical evaluation.
    flows: dict[CallSiteKey, dict[int, frozenset[str]]] = {}
    for row in rows:
        try:
            key: CallSiteKey = (
                row["file"],
                int(row["line"]),
                int(row["col"]),
                row["name"],
            )
            index = int(row["index"])
            symbols = frozenset(
                symbol for symbol in row["symbols"] if isinstance(symbol, str)
            )
        except (KeyError, TypeError, ValueError):
            continue
        if symbols:
            flows.setdefault(key, {})[index] = symbols
    return flows


def _bind_flows(rows: list) -> dict[CallSiteKey, frozenset[str]]:
    # Keyed at the declarator's NAME token, the same (file, line, byte col,
    # name) shape as every other family. Malformed rows drop.
    flows: dict[CallSiteKey, frozenset[str]] = {}
    for row in rows:
        try:
            key: CallSiteKey = (
                row["file"],
                int(row["line"]),
                int(row["col"]),
                row["name"],
            )
            symbols = frozenset(
                symbol for symbol in row["symbols"] if isinstance(symbol, str)
            )
        except (KeyError, TypeError, ValueError):
            continue
        if symbols:
            flows[key] = symbols
    return flows


def _out_writes(rows: list) -> dict[CallSiteKey, dict[int, str]]:
    # Keyed exactly like the call facts. Malformed rows drop: worst case that
    # argument keeps today's lexical behaviour.
    writes: dict[CallSiteKey, dict[int, str]] = {}
    for row in rows:
        try:
            key: CallSiteKey = (
                row["file"],
                int(row["line"]),
                int(row["col"]),
                row["name"],
            )
            index = int(row["index"])
            symbol = row["symbol"]
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(symbol, str) and symbol:
            writes.setdefault(key, {})[index] = symbol
    return writes


def _base_kinds(bases: list[dict[str, str]]) -> dict[str, str]:
    # Fold one type's bases to {simple_name: kind}. Two bases sharing a simple
    # name but differing in kind (e.g. `: A.Widget, B.Widget`, one class + one
    # interface) cannot be told apart by simple name on either side, so the
    # name is dropped and split_csharp_bases falls back to the heuristic rather
    # than letting the last-written kind silently win.
    kinds: dict[str, str] = {}
    conflicting: set[str] = set()
    for base in bases:
        name, kind = base["name"], base["kind"]
        if name in kinds and kinds[name] != kind:
            conflicting.add(name)
        else:
            kinds.setdefault(name, kind)
    for name in conflicting:
        kinds.pop(name, None)
    return kinds


def run_csharp_frontend(
    repo_path: Path, ignored_dirs: frozenset[str] = cs.IGNORE_PATTERNS
) -> CSharpSemanticFacts:
    dotnet = program_on_path(_DOTNET)
    if dotnet is None:
        return _empty_facts()
    project = find_csharp_project(repo_path)
    if project is None:
        return _empty_facts()
    dll = _build_tool(dotnet)
    if dll is None:
        # The build, the lock it waits on, or the tool it left has already
        # said why; a second warning here repeated it, or named a build that
        # never ran (#3794).
        return _empty_facts()
    _restore(dotnet, project)
    uncovered = uncovered_csharp_projects(repo_path, project)
    for extra in uncovered:
        _restore(dotnet, extra)
    try:
        proc = subprocess.run(
            [dotnet, str(dll), str(repo_path), str(project), *map(str, uncovered)],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=_RUN_TIMEOUT,
            env={
                **os.environ,
                **_DOTNET_ENV,
                "CGR_IGNORE_DIRS": ",".join(sorted(ignored_dirs)),
            },
        )
    except (subprocess.SubprocessError, OSError) as error:
        logger.warning(
            f"C# Roslyn frontend tool did not finish ({error}); using tree-sitter"
        )
        return _empty_facts()
    return _parse_payload(proc.stdout, proc.stderr)
