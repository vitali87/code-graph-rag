from __future__ import annotations

import re
from pathlib import Path

from loguru import logger

from ... import constants as cs
from ...utils.path_utils import (
    is_regular_file,
    is_utf8_name,
    should_keep_dir,
    walk_tree,
)

_PUBSPEC_NAME = re.compile(
    "^name:[ \\t]*['\\\"]?([A-Za-z_][A-Za-z0-9_]*)['\\\"]?[ \\t]*(?:#.*)?$",
    re.MULTILINE,
)


def discover_dart_packages(
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> dict[str, str]:
    # A Dart package imports its own libraries as `package:<name>/<path>`,
    # where `<name>` is its pubspec's `name:` and `<path>` sits under its
    # `lib/` -- and `test/` or `bin/` can reach `lib/` no other way (issue
    # #3278). Map every first-party pubspec name to the dotted, repo-relative
    # `lib/` directory it stands for. A monorepo of packages maps each one.
    found: list[tuple[int, str, str]] = []
    for directory, subdirs, filenames in walk_tree(repo_path):
        package_dir = Path(directory)
        here = package_dir.relative_to(repo_path).parts
        dir_prefix = f"{cs.SEPARATOR_SLASH.join(here)}/" if here else ""
        # Pruned by the indexer's own predicate: `.dart_tool`, `build` and
        # vendored trees hold pubspec copies that name no package of this
        # project, an excluded package's modules are not in the graph, and
        # an unignored one's are. Its name rule too: a package under a folder
        # whose name is not UTF-8 would carry it into the import map (#3722).
        subdirs[:] = sorted(
            d
            for d in subdirs
            if should_keep_dir(d, dir_prefix, exclude_paths, unignore_paths)
            and is_utf8_name(d)
        )
        if cs.DEP_FILE_PUBSPEC not in filenames or not should_keep_dir(
            cs.DART_PACKAGE_LIB_DIR, dir_prefix, exclude_paths, unignore_paths
        ):
            continue
        if (name := _pubspec_name(package_dir / cs.DEP_FILE_PUBSPEC)) is None:
            continue
        rel = (package_dir / cs.DART_PACKAGE_LIB_DIR).relative_to(repo_path)
        found.append((len(rel.parts), rel.as_posix(), name))
    packages: dict[str, str] = {}
    # Deterministic: a name two pubspecs claim goes to the shallower one.
    for _depth, rel_posix, name in sorted(found):
        if name in packages:
            continue
        packages[name] = rel_posix.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)
        logger.debug("Dart package: {package} -> {path}", package=name, path=rel_posix)
    return packages


def _pubspec_name(pubspec: Path) -> str | None:
    """The `name:` a pubspec declares, or None when it has none or can't be read.

    The package walk is not the indexer's, so it must leave out a pipe of this
    name, or a link to one, itself: the read would block on it for good
    (#3721).
    """
    if not is_regular_file(pubspec):
        return None
    try:
        text = pubspec.read_text(encoding=cs.ENCODING_UTF8_SIG)
    except (OSError, ValueError):
        return None
    if (match := _PUBSPEC_NAME.search(text)) is None:
        return None
    return match.group(1)
