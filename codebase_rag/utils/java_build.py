"""The build locations shared by Java discovery and Git exclusion rules."""

import os
from pathlib import Path

from .path_utils import (
    is_utf8_name,
    should_keep_dir,
    walk_tree,
)

_BUILD_FILES = ("pom.xml", "build.gradle", "build.gradle.kts")
MAVEN_GENERATED = ("target", "generated-sources")
GRADLE_GENERATED = ("build", "generated", "sources", "annotationProcessor")


def build_dirs(repo_path: Path) -> list[Path]:
    # Directories holding a build file, found with the standard prune so
    # vendored trees never contribute (the generated dirs themselves are
    # probed by EXACT subpath, never walked into here). Its name rule too:
    # a root under a folder whose name is not UTF-8 would carry it into the
    # import map and the graph (#3722).
    out: list[Path] = []
    repo_str = str(repo_path)
    prefix_len = len(repo_str) + 1
    for dirpath, dirnames, filenames in walk_tree(repo_str):
        rel_dir = (
            dirpath[prefix_len:].replace(os.sep, "/")
            if len(dirpath) >= prefix_len
            else ""
        )
        dir_prefix = f"{rel_dir}/" if rel_dir else ""
        dirnames[:] = sorted(
            d
            for d in dirnames
            if should_keep_dir(d, dir_prefix, None, None) and is_utf8_name(d)
        )
        if any(name in filenames for name in _BUILD_FILES):
            out.append(Path(dirpath))
    return out
