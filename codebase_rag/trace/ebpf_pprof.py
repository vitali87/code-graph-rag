"""Convert eBPF continuous-profiler pprof profiles to the interchange format.

eBPF profilers (Parca, Pyroscope, the OpenTelemetry eBPF profiler, ``perf``
-> pprof) sample stacks from outside the process at the kernel level: zero
instrumentation of the target, fleet-wide, continuous. Their output is the
same pprof wire format the Go/Rust converters decode, so production call
chains fuse through the existing ingest door as ``dynamic_sampled`` edges.

Three things separate a fleet profile from ``go test -cpuprofile`` output, all
handled here rather than in the shared decoder:

* **Mappings** (pprof field 3) name the binary each location came from; a fleet
  profile mixes the target service, libc, and the kernel. Locations are filtered
  to a target build-id or mapping filename, and unsymbolised locations are
  counted per mapping instead of being dropped silently.
* **Sample labels** (Sample field 3) carry ``pid``/``service``/``endpoint`` tags.
  A label filters to the target service, and a chosen label becomes the edge's
  ``workloads`` -- production's analogue of "which test exercised this edge".
* **Path re-anchoring.** Production binaries are built elsewhere
  (``/build/src/...``, container prefixes), so a ``--path-map`` rewrites the
  build prefix to the repository prefix before the in-repo check; unmapped
  frames keep their path and are counted as misses.

Symbol grammars are reused from the per-runtime converters, keyed off the
selected language: Go (``pprof``), Rust (``rust_pprof``), and C/C++ (the
already-demangled grammar in ``instrumented``; Parca server-side-symbolizes and
demangles, which this path assumes).

Interpreted runtimes (``--language python``) are the other axis: the eBPF
profiler unwinds the interpreter stack in-kernel and reports source-level frames
(``<module>``, a bare ``func``, or ``Class.method``) against the real ``.py``
file, so those frames carry no native symbol to demangle and no native mapping
to filter on. This path normalises the name (dropping the ``py::`` prefix the
perf-map symbolisation route prepends), filters to the project by source-path
containment, and emits ``language=python`` so ingestion routes the records to
Python's existing frame resolver -- the same resolver the ``sys.monitoring``
tracer feeds.

JVM frames (``--language jvm``) are managed the same way but carry no usable
path at all: both symbolisation routes -- the JDK's own perf map
(``-XX:+DumpPerfMapAtExit`` / ``jcmd Compiler.perfmap``, which perf-map-reading
profilers surface verbatim) and the OpenTelemetry profiler's HotSpot demangler
-- emit ``long workload.Service$Inner.spin(workload.Service, int)``. The
package in the symbol is the path: ``workload/Service`` joins a repository
source file by suffix, the same package-derived convention the in-process JVM
agent emits, so ingestion routes ``language=jvm`` records to the existing
``JvmFrameResolver`` unchanged.
"""

from __future__ import annotations

import posixpath
import re
from collections import Counter
from typing import TYPE_CHECKING

from loguru import logger

from .. import constants as cs
from .instrumented import _bare_name as _cpp_bare_name
from .pprof import (
    _bare_name as _go_bare_name,
)
from .pprof import (
    _load_profile,
    _Location,
    _Profile,
    _Sample,
    _string_at,
)
from .records import (
    CallRecord,
    FramePoint,
    TraceFormatError,
    write_trace_records,
)
from .rust_pprof import _bare_name as _rust_bare_name

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Bare-member demanglers reused from the per-runtime converters.
_DEMANGLERS: dict[str, Callable[[str], str]] = {
    cs.TRACE_LANGUAGE_GO: _go_bare_name,
    cs.TRACE_LANGUAGE_RUST: _rust_bare_name,
    cs.TRACE_LANGUAGE_CPP: _cpp_bare_name,
}

# Perf-map symbolisation prepends `py::` to Python frames; strip before passing to FrameResolver.
_PY_PERF_PREFIX = "py::"


def _interpreted_name(name: str) -> str:
    """A pprof interpreted-frame name as the language resolver expects it."""
    if name.startswith(_PY_PERF_PREFIX):
        return name[len(_PY_PERF_PREFIX) :]
    return name


_INTERPRETED_NAME_FNS: dict[str, Callable[[str], str]] = {
    cs.TRACE_LANGUAGE_PYTHON: _interpreted_name,
}

# JVM frames are managed-runtime frames too, using a package-derived path builder.
_INTERPRETED_LANGUAGES = frozenset(_INTERPRETED_NAME_FNS) | {cs.TRACE_LANGUAGE_JVM}

_SUPPORTED_LANGUAGES = frozenset(_DEMANGLERS) | _INTERPRETED_LANGUAGES

# Synthetic lambda classes carry an address hash after the class chain:
# ``Service$$Lambda$1/0x00007d62f8000c20`` (slash or dot depending on demangler).
_JVM_LAMBDA_HASH = re.compile(r"[/.]0x[0-9a-fA-F]+$")

_JVM_SOURCE_EXTENSIONS = cs.JAVA_EXTENSIONS + cs.SCALA_EXTENSIONS


def _jvm_symbol_parts(name: str) -> tuple[str, str, str] | None:
    """A JVM frame symbol's (package, class chain, method), or ``None``."""
    head = name.split("(", 1)[0].rsplit(" ", 1)[-1]
    class_fqn, sep, method = head.rpartition(cs.SEPARATOR_DOT)
    if not sep or not method:
        return None
    class_fqn = _JVM_LAMBDA_HASH.sub("", class_fqn)
    package, _, simple = class_fqn.rpartition(cs.SEPARATOR_DOT)
    if not simple:
        return None
    return package, simple, method


def _prefix_matches(path: str, prefix: str) -> bool:
    """Whether ``prefix`` matches ``path`` at a path-component boundary."""
    if not path.startswith(prefix):
        return False
    rest = path[len(prefix) :]
    return prefix.endswith("/") or rest == "" or rest.startswith("/")


def _reanchor(path: str, path_map: list[tuple[str, str]]) -> str:
    """Rewrite a build-time path prefix to the repository prefix, first match."""
    for build_prefix, repo_prefix in path_map:
        if _prefix_matches(path, build_prefix):
            return repo_prefix + path[len(build_prefix) :]
    return path


def _within_repo(path: str, root_prefix: str) -> bool:
    """Whether a normalised path is the repo root or sits inside it."""
    return path == root_prefix.rstrip("/") or path.startswith(root_prefix)


class _CachedFrameBuilder:
    """Shared memoisation and unmapped-path tracking for eBPF frame builders."""

    def __init__(self, profile: _Profile) -> None:
        self._profile = profile
        self._cache: dict[int, FramePoint | None] = {}
        self.unmapped_paths: Counter[str] = Counter()

    def frame(self, function_id: int) -> FramePoint | None:
        if function_id not in self._cache:
            self._cache[function_id] = self._build(function_id)
        return self._cache[function_id]

    def _build(self, function_id: int) -> FramePoint | None:
        raise NotImplementedError


class _FrameBuilder(_CachedFrameBuilder):
    """Resolves function ids to in-repo frames, tracking symbolisation gaps."""

    def __init__(
        self,
        profile: _Profile,
        root_prefix: str,
        path_map: list[tuple[str, str]],
        name_fn: Callable[[str], str],
    ) -> None:
        super().__init__(profile)
        self._root_prefix = root_prefix
        self._path_map = path_map
        self._name_fn = name_fn

    def _build(self, function_id: int) -> FramePoint | None:
        function = self._profile.functions.get(function_id)
        strings = self._profile.strings
        if function is None or not 0 < function.filename_index < len(strings):
            return None
        original = strings[function.filename_index]
        # Collapse `..` before checking repo containment so re-anchoring cannot escape.
        path = posixpath.normpath(_reanchor(original, self._path_map))
        if not _within_repo(path, self._root_prefix):
            self.unmapped_paths[original] += 1
            return None
        name = (
            strings[function.name_index]
            if 0 < function.name_index < len(strings)
            else ""
        )
        return FramePoint(
            path=path,
            qualname=self._name_fn(name),
            line=max(function.start_line, 0),
        )


class _JvmFrameBuilder(_CachedFrameBuilder):
    """Resolves JVM symbol frames to package-derived in-project frames (#1246)."""

    def __init__(self, profile: _Profile, repo_root: Path) -> None:
        super().__init__(profile)
        # Precompute every path suffix of JVM source files for O(1) lookup.
        extensions = set(_JVM_SOURCE_EXTENSIONS)
        self._source_suffixes: set[str] = set()
        for path in repo_root.rglob("*"):
            if path.suffix not in extensions or not path.is_file():
                continue
            parts = path.relative_to(repo_root).as_posix().split(cs.SEPARATOR_SLASH)
            self._source_suffixes.update(
                cs.SEPARATOR_SLASH.join(parts[index:]) for index in range(len(parts))
            )

    def _build(self, function_id: int) -> FramePoint | None:
        function = self._profile.functions.get(function_id)
        strings = self._profile.strings
        if function is None or not 0 < function.name_index < len(strings):
            return None
        symbol = strings[function.name_index]
        parts = _jvm_symbol_parts(symbol)
        if parts is None:
            self.unmapped_paths[symbol] += 1
            return None
        package, simple, method = parts
        path = self._project_path(package, simple)
        if path is None:
            self.unmapped_paths[_jvm_source_stem(package, simple)] += 1
            return None
        return FramePoint(
            path=path,
            qualname=f"{simple}{cs.SEPARATOR_DOT}{method}",
            line=max(function.start_line, 0),
        )

    def _project_path(self, package: str, simple: str) -> str | None:
        stem = _jvm_source_stem(package, simple)
        matches = [
            stem + ext
            for ext in _JVM_SOURCE_EXTENSIONS
            if stem + ext in self._source_suffixes
        ]
        return matches[0] if len(matches) == 1 else None


def _jvm_source_stem(package: str, simple: str) -> str:
    """Package-derived source path of a class chain without extension (outermost class names file)."""
    outer = simple.split(cs.TRACE_JVM_NESTED_MARKER, 1)[0]
    return posixpath.join(package.replace(cs.SEPARATOR_DOT, cs.SEPARATOR_SLASH), outer)


def _mapping_selected(
    location: _Location, profile: _Profile, build_id: str | None
) -> bool:
    """Whether a location's binary is the target (no filter selects every one)."""
    if build_id is None:
        return True
    mapping = profile.mappings.get(location.mapping_id)
    if mapping is None:
        return False
    return build_id in (
        _string_at(profile.strings, mapping.build_id_index),
        _string_at(profile.strings, mapping.filename_index),
    ) or _string_at(profile.strings, mapping.filename_index).endswith(build_id)


def _sample_matches(sample: _Sample, service: tuple[str, str] | None) -> bool:
    return service is None or sample.labels.get(service[0]) == service[1]


def _sample_workload(
    sample: _Sample, workload_label: str | None, default: str | None
) -> str | None:
    if workload_label is not None:
        return sample.labels.get(workload_label) or default
    return default


def _mapping_name(profile: _Profile, location: _Location) -> str:
    mapping = profile.mappings.get(location.mapping_id)
    return _string_at(profile.strings, mapping.filename_index) if mapping else ""


def _resolved_frames(
    sample: _Sample,
    profile: _Profile,
    builder: _CachedFrameBuilder,
    build_id: str | None,
    unsymbolised: Counter[str],
    *,
    select_mapping: bool = True,
) -> list[FramePoint]:
    """In-repo frames of `sample`, root-first, seeing through foreign/unsymbolised locations."""
    frames: list[FramePoint] = []
    for location_id in reversed(sample.location_ids):
        location = profile.locations.get(location_id)
        if location is None or (
            select_mapping and not _mapping_selected(location, profile, build_id)
        ):
            continue
        if not location.function_ids:
            unsymbolised[_mapping_name(profile, location) or "<unknown>"] += 1
            continue
        frames.extend(
            frame
            for function_id in reversed(location.function_ids)
            if (frame := builder.frame(function_id)) is not None
        )
    return frames


def _accumulate(
    profile: _Profile,
    builder: _CachedFrameBuilder,
    *,
    build_id: str | None,
    service: tuple[str, str] | None,
    workload_label: str | None,
    default_workload: str | None,
    interpreted: bool = False,
) -> tuple[dict[tuple[FramePoint, FramePoint], tuple[int, set[str]]], Counter[str]]:
    """Adjacent in-repo frames per leaf-first stack, with per-edge workloads."""
    edges: dict[tuple[FramePoint, FramePoint], tuple[int, set[str]]] = {}
    unsymbolised: Counter[str] = Counter()
    for sample in profile.samples:
        if not _sample_matches(sample, service):
            continue
        workload = _sample_workload(sample, workload_label, default_workload)
        frames = _resolved_frames(
            sample,
            profile,
            builder,
            build_id,
            unsymbolised,
            select_mapping=not interpreted,
        )
        for ancestor, frame in zip(frames, frames[1:], strict=False):
            count, workloads = edges.get((ancestor, frame), (0, set()))
            if workload:
                workloads.add(workload)
            edges[(ancestor, frame)] = (count + sample.weight, workloads)
    return edges, unsymbolised


def _report(unsymbolised: Counter[str], unmapped_paths: Counter[str]) -> None:
    """Log symbolisation and path-anchoring gaps so they are visible."""
    total_unsymbolised = sum(unsymbolised.values())
    if total_unsymbolised:
        logger.info(
            f"eBPF symbolisation: {total_unsymbolised} unsymbolised locations across {len(unsymbolised)} mappings"
        )
        for name, count in unsymbolised.most_common():
            logger.info(f"  unsymbolised[{name}]={count}")
    total_unmapped = sum(unmapped_paths.values())
    if total_unmapped:
        logger.info(
            cs.TRACE_MSG_EBPF_UNMAPPED.format(
                count=total_unmapped, paths=len(unmapped_paths)
            )
        )


def convert_ebpf_pprof(
    profile_path: Path,
    repo_root: Path,
    output: Path,
    *,
    workload: str | None = None,
    path_map: list[tuple[str, str]] | None = None,
    build_id: str | None = None,
    service: tuple[str, str] | None = None,
    workload_label: str | None = None,
    language: str = cs.TRACE_LANGUAGE_GO,
) -> int:
    """Convert an eBPF-profiler pprof profile to project call edges."""
    interpreted = language in _INTERPRETED_LANGUAGES
    if language not in _SUPPORTED_LANGUAGES:
        raise TraceFormatError(
            "Unsupported eBPF profile language {language!r}; supported: {supported}.".format(
                language=language, supported=", ".join(sorted(_SUPPORTED_LANGUAGES))
            )
        )
    profile = _load_profile(profile_path, with_metadata=True)

    builder: _CachedFrameBuilder
    if language == cs.TRACE_LANGUAGE_JVM:
        builder = _JvmFrameBuilder(profile, repo_root)
    else:
        root_prefix = repo_root.resolve().as_posix() + "/"
        name_fn = _INTERPRETED_NAME_FNS.get(language) or _DEMANGLERS[language]
        builder = _FrameBuilder(profile, root_prefix, path_map or [], name_fn)
    edges, unsymbolised = _accumulate(
        profile,
        builder,
        build_id=build_id,
        service=service,
        workload_label=workload_label,
        default_workload=workload,
        interpreted=interpreted,
    )
    _report(unsymbolised, builder.unmapped_paths)

    fallback = (workload,) if workload else ()
    records = [
        CallRecord(
            caller=caller,
            callee=callee,
            count=count,
            workloads=tuple(sorted(workloads)) if workloads else fallback,
            receiver_types=(),
        )
        for (caller, callee), (count, workloads) in edges.items()
    ]
    return write_trace_records(
        output,
        records,
        language=language,
        repo_root=repo_root,
        tracer=cs.TRACE_TOOL_NAME_EBPF,
        sampled=True,
    )
