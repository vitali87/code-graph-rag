"""Annotation-processor generated-source discovery (issue #1140, tier 2).

Java codebases ship a large slice of their API surface as generated code
(Lombok, Dagger, MapStruct, AutoValue); the checked-in tree hides it under
`target/` and `build/`, which the walk prunes wholesale, so every call into a
generated method dangles. This module finds the standard generated-source
locations NEXT TO a build file (never by walking inside the pruned dirs
generally), so the indexer can carve them out of the prune, register them as
Java import-probe roots, and stamp their modules `generated: true`.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from .. import constants as cs
from ..utils.java_build import GRADLE_GENERATED, MAVEN_GENERATED
from ..utils.java_build import build_dirs as _build_dirs
from ..utils.path_utils import (
    is_enterable_dir,
    is_junction_left_out,
    is_regular_file,
    is_symlink_entry,
    is_utf8_name,
    matches_ignore_patterns,
    walk_tree,
)


def _package_roots(generated_dir: Path, depth: int) -> list[Path]:
    # The processor-named (maven: annotations/, protobuf/) or
    # sourceSet-named (gradle: java/main/) level(s) under the generated dir
    # are the package-tree roots the import probe needs. One whose name is
    # not UTF-8 is no root, for the reason `_build_dirs` gives.
    roots = [generated_dir]
    for _ in range(depth):
        roots = [child for parent in roots for child in _child_dirs(parent)]
    return roots


def _child_dirs(parent: Path) -> list[Path]:
    # A child folder cgr may not enter holds no root: the walk indexes
    # nothing in it (#3748). The listing keeps its own catch: `parent` passed
    # that check, but a build can remove or lock it before it is listed, and
    # the error would end the whole scan.
    try:
        children = sorted(parent.iterdir())
    except OSError:
        return []
    return [child for child in children if _can_probe(child, parent)]


_PACKAGE = re.compile(rb"(?m)^[ \t]*+package\s++([\w.$\x80-\xff]++)\s*+;")
_HEADER_BYTES = 64 * 1024


def _can_probe(path: Path, repo: Path) -> bool:
    return (
        is_utf8_name(path.name)
        and path.name not in cs.VCS_METADATA_DIRS
        and not is_symlink_entry(path)
        and not is_junction_left_out(path, repo)
        and is_enterable_dir(path)
    )


def _source_root(path: Path, base: Path) -> tuple[Path | None, bool]:
    """The folder a generated file's packages start at, and whether the file's
    own `package` line says so.

    Generated files from one processor can have several source sets, e.g.
    protobuf/java and protobuf/grpc-java. Trust only a declaration matching
    the exact directory suffix below the processor.
    """
    if is_symlink_entry(path) or not is_regular_file(path):
        return None, False
    try:
        with path.open("rb") as source:
            match = _PACKAGE.search(source.read(_HEADER_BYTES))
    except OSError:
        return None, False
    if match is None:
        # The default package starts at the file's own folder.
        return path.parent, False
    package = tuple(match[1].decode(cs.ENCODING_UTF8, errors="replace").split("."))
    directory = path.parent.relative_to(base)
    if directory.parts[-len(package) :] != package:
        return base, False
    return path.parent.parents[len(package) - 1], True


def _excluded(path: Path, suffix: str, repo: Path, excluded: frozenset[str]) -> bool:
    return bool(excluded) and matches_ignore_patterns(
        path.relative_to(repo).as_posix() + suffix, excluded
    )


def _folder_roots(
    folder: Path, names: list[str], base: Path, repo: Path, excluded: frozenset[str]
) -> set[Path]:
    """The source roots of the Java files that lie in one folder."""
    roots: set[Path] = set()
    for name in sorted(names):
        path = folder / name
        if (
            not name.endswith(cs.EXT_JAVA)
            or not is_utf8_name(name)
            or _excluded(path, "", repo, excluded)
        ):
            continue
        root, declared = _source_root(path, base)
        if root is not None:
            roots.add(root)
        if declared:
            # The folder's other files lie below the same root.
            break
    return roots


def _source_roots(base: Path, repo: Path, excluded: frozenset[str]) -> set[Path]:
    if _excluded(base, "/", repo, excluded):
        logger.warning("Excluded generated Java source root {path}", path=base)
        return set()
    roots: set[Path] = set()
    for folder, dirs, files in walk_tree(base):
        parent = Path(folder)
        dirs[:] = [
            d
            for d in dirs
            if _can_probe(parent / d, repo)
            and not _excluded(parent / d, "/", repo, excluded)
        ]
        roots |= _folder_roots(parent, files, base, repo, excluded)
    # An empty tree still has its conventional root.
    return roots or {base}


def _generated_bases(build_dir: Path, repo_path: Path) -> Iterator[Path]:
    """The source folders on disk of each processor of one build."""
    for layout, depth in ((MAVEN_GENERATED, 1), (GRADLE_GENERATED, 2)):
        if all(
            _can_probe(build_dir.joinpath(*layout[:i]), repo_path)
            for i in range(1, len(layout) + 1)
        ):
            yield from _package_roots(build_dir.joinpath(*layout), depth)


def discover_generated_source_roots(
    repo_path: Path, exclude_paths: frozenset[str] | None = None
) -> list[tuple[str, ...]]:
    """Repo-relative package-tree roots of on-disk generated sources."""
    repo_path = repo_path.resolve()
    found = {
        root.relative_to(repo_path)
        for build_dir in _build_dirs(repo_path)
        for base in _generated_bases(build_dir, repo_path)
        for root in _source_roots(base, repo_path, exclude_paths or frozenset())
    }
    return sorted(
        rel.parts
        for rel in found
        if rel.as_posix().isprintable()
        and not cs.TRACKED_PATH_PATTERN_CHARS.search(rel.as_posix())
    )


def unignore_patterns_for(roots: list[tuple[str, ...]]) -> frozenset[str]:
    # Concrete anchored patterns only: a `**/target/...` wildcard would defeat
    # the prune under every ignored directory in the repo.
    return frozenset(f"{'/'.join(root)}/**/*{cs.EXT_JAVA}" for root in roots)


def generated_prefixes_for(roots: list[tuple[str, ...]]) -> list[str]:
    return [f"{'/'.join(root)}/" for root in roots]


def generator_hint(rel_path: str, prefixes: list[str]) -> str | None:
    # The processor name is the path segment naming the generated tree's
    # subdirectory: maven's target/generated-sources/<processor>/..., or
    # gradle's .../annotationProcessor/java/<sourceSet>/... where the fixed
    # `annotationProcessor` segment is the honest hint.
    for prefix in prefixes:
        if rel_path.startswith(prefix):
            parts = prefix.rstrip("/").split("/")
            if "annotationProcessor" in parts:
                return "annotationProcessor"
            if MAVEN_GENERATED[-1] in parts:
                index = parts.index(MAVEN_GENERATED[-1]) + 1
                if index < len(parts):
                    return parts[index]
            return parts[-1]
    return None
