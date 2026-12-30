from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from loguru import logger

from .. import constants as cs
from ..utils.path_utils import (
    is_enterable_dir,
    is_regular_file,
    is_symlink_entry,
    is_utf8_name,
    should_keep_dir,
    should_skip_path,
    walk_tree,
)


def _dotted(rel_dir: Path) -> str:
    return str(rel_dir).replace(os.sep, cs.SEPARATOR_DOT)


def _package_layout(pyproject: Path) -> tuple[dict[str, str], list[str]]:
    """Setuptools remaps and source directories declared by the build tool."""
    # Found by a walk of its own, not the indexer's, so a pipe of this name, or
    # a link to one, reaches here, and the read below would block on it for
    # good (#3721).
    if not is_regular_file(pyproject):
        return {}, []
    try:
        tools = tomllib.loads(pyproject.read_text(encoding=cs.ENCODING_UTF8_SIG)).get(
            "tool"
        )
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}, []
    if not isinstance(tools, dict):
        return {}, []
    remaps: dict[str, str] = {}
    match tools.get("setuptools"):
        case {"package-dir": dict(mapping)}:
            remaps = {
                name: rel for name, rel in mapping.items() if isinstance(rel, str)
            }
    dirs: list[str] = []
    match tools.get("setuptools"):
        case {"packages": {"find": {"where": list(locations)}}}:
            dirs.extend(place for place in locations if isinstance(place, str))
    match tools.get("poetry"):
        case {"packages": list(packages)}:
            for package in packages:
                match package:
                    case {"from": str(place)}:
                        dirs.append(place)
    match tools.get("hatch"):
        case {"build": {"targets": {"wheel": {"packages": list(wheel)}}}}:
            dirs.extend(str(Path(pkg).parent) for pkg in wheel if isinstance(pkg, str))
    return remaps, dirs


def _setuptools_package_dir(pyproject: Path) -> dict[str, str]:
    return _package_layout(pyproject)[0]


def _remap_target(base: Path, rel: str, repo_path: Path) -> tuple[Path, str] | None:
    """The directory a package-dir value names and its repo-relative dotted path.

    None for a target that is not a directory or escapes the repo.
    """
    try:
        target = (base / rel).resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    # A folder cgr may not enter is no source root: the walk indexes nothing
    # in it (#3748, #3750).
    if not is_enterable_dir(target):
        return None
    try:
        return target, _dotted(target.relative_to(repo_path))
    except ValueError:
        return None


def _default_remap_children(target: Path, dotted_dir: str) -> list[tuple[str, str]]:
    """The importable children of a default (`"" = "lib"`) remap directory."""
    remaps: list[tuple[str, str]] = []
    # `target` passed `is_enterable_dir`, but it can still vanish or be
    # locked before it is listed, and the error would end the run (#3748).
    try:
        children = sorted(target.iterdir())
    except OSError:
        return []
    for child in children:
        if os.path.isdir(child):
            # Nor is a child folder cgr may not enter (#3748, #3750).
            if is_enterable_dir(child):
                remaps.append(
                    (child.name, f"{dotted_dir}{cs.SEPARATOR_DOT}{child.name}")
                )
        elif child.suffix == cs.EXT_PY and child.name != cs.INIT_PY:
            remaps.append((child.stem, f"{dotted_dir}{cs.SEPARATOR_DOT}{child.stem}"))
    return remaps


def _package_dir_remaps(pyproject: Path, repo_path: Path) -> list[tuple[str, str]]:
    # setuptools `[tool.setuptools.package-dir]` maps an import name to the
    # directory that IS that package (`mypkg = "lib"` -> lib/__init__.py is mypkg).
    # The empty-string key is the DEFAULT remap (`"" = "lib"`), so lib's children
    # become the importable top-level names. A remap escaping the repo is skipped.
    remaps: list[tuple[str, str]] = []
    base = pyproject.parent
    for name, rel in _setuptools_package_dir(pyproject).items():
        resolved = _remap_target(base, rel, repo_path)
        if resolved is None:
            continue
        target, dotted_dir = resolved
        if name:
            remaps.append((name, dotted_dir))
        else:
            remaps.extend(_default_remap_children(target, dotted_dir))
    return remaps


def _nested_package_root(
    current: Path, rel: Path, filenames: list[str], repo_path: Path
) -> list[tuple[str, str]]:
    # The package signal: a package (__init__.py) whose parent is NOT a package.
    # A package inside another is reachable as a submodule of it, and a
    # root-level one already resolves via import name == path, so neither is a
    # source root.
    if cs.INIT_PY not in filenames:
        return []
    if (current.parent / cs.INIT_PY).is_file() or current == repo_path:
        return []
    return [(current.name, _dotted(rel))]


def _src_dir_roots(
    current: Path, rel: Path, dirnames: list[str], filenames: list[str]
) -> list[tuple[str, str]]:
    # The `src` signal: the importable names a `src` directory exposes. Child
    # directories WITHOUT __init__.py (PEP 420 namespace packages; those with it
    # are caught by the package signal instead), plus single-module files.
    # The __init__.py filter is load-bearing, not merely a dedup mirror: when
    # `src` is ITSELF a package the package signal skips `src/child` (its parent
    # is a package), so nothing else would record it and dropping the filter
    # would invent a root.
    if current.name != cs.LANG_SRC_DIR:
        return []
    roots = [
        (child, _dotted(rel / child))
        for child in dirnames
        # A child cgr may not enter is no root: the walk indexes nothing in
        # it, and asking for its `__init__.py` raised PermissionError on
        # Python 3.12 and 3.13, which ended the run (#3748, #3750).
        if is_enterable_dir(current / child)
        and not is_regular_file(current / child / cs.INIT_PY)
    ]
    for filename in filenames:
        if filename.endswith(cs.EXT_PY) and filename != cs.INIT_PY:
            stem = filename[: -len(cs.EXT_PY)]
            roots.append((stem, _dotted(rel / stem)))
    return roots


def _pyproject_roots(
    current: Path, filenames: list[str], repo_path: Path
) -> list[tuple[str, str]]:
    # The pyproject signal: setuptools `package-dir` remaps declared here.
    if cs.PYPROJECT_PATH not in filenames:
        return []
    return _package_dir_remaps(current / cs.PYPROJECT_PATH, repo_path)


def _walkable(
    dirnames: list[str],
    dir_prefix: str = "",
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> list[str]:
    # A folder the walk leaves out for its name is no source root either: its
    # dotted path would reach the graph, which cannot store it (#3722).
    return sorted(
        d
        for d in dirnames
        if not d.startswith(cs.SEPARATOR_DOT)
        and is_utf8_name(d)
        and should_keep_dir(d, dir_prefix, exclude_paths, unignore_paths)
    )


def _collect_pyproject_import_targets(
    current: Path,
    repo_path: Path,
    roots: set[Path],
    remapped: list[tuple[str, Path]],
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> None:
    remaps, dirs = _package_layout(current / cs.PYPROJECT_PATH)
    for name, rel in [*remaps.items(), *(("", place) for place in dirs)]:
        if (target := _remap_target(current, rel, repo_path)) is None:
            continue
        directory, _ = target
        if directory != repo_path and should_skip_path(
            directory, repo_path, exclude_paths, unignore_paths, is_file=False
        ):
            continue
        if not name:
            roots.add(directory)
        else:
            remapped.append((name.partition(cs.SEPARATOR_DOT)[0], directory))


def _has_eligible_source(directory: Path, modules: dict[Path, list[str]]) -> bool:
    return any(
        mod_dir == directory or directory in mod_dir.parents for mod_dir in modules
    )


def _root_package_names(
    directory: Path,
    repo_path: Path,
    roots: set[Path],
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> set[str]:
    # Bare directories (docs, data, ...) and PEP 420 namespace fragments
    # without `__init__.py` cannot shadow an installed regular package
    # (Codex P2, #4102).
    names: set[str] = set()
    for parent in directory.parents:
        if parent in roots:
            top = directory.relative_to(parent).parts[0]
            init_py = parent / top / cs.INIT_PY
            if (
                is_regular_file(init_py)
                and not is_symlink_entry(init_py)
                and not should_skip_path(
                    init_py, repo_path, exclude_paths, unignore_paths, is_file=True
                )
            ):
                names.add(top)
        if parent == repo_path:
            break
    return names


def _collect_root_module_names(
    repo_path: Path,
    roots: set[Path],
    modules: dict[Path, list[str]],
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> set[str]:
    names: set[str] = set()
    for directory, files in modules.items():
        if directory in roots:
            names.update(Path(f).stem for f in files if f != cs.INIT_PY)
        names.update(
            _root_package_names(
                directory, repo_path, roots, exclude_paths, unignore_paths
            )
        )
    return names


def _is_eligible_manifest(
    current: Path,
    filenames: list[str],
    repo_path: Path,
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> bool:
    if cs.PYPROJECT_PATH not in filenames:
        return False
    pyproject = current / cs.PYPROJECT_PATH
    return not is_symlink_entry(pyproject) and not should_skip_path(
        pyproject, repo_path, exclude_paths, unignore_paths, is_file=True
    )


def _inside_package(directory: Path, repo_path: Path) -> bool:
    """Whether `directory` or an ancestor up to `repo_path` is a package."""
    candidate = directory
    while True:
        if is_regular_file(candidate / cs.INIT_PY):
            return True
        if candidate in (repo_path, candidate.parent):
            return False
        candidate = candidate.parent


def _python_sources(
    current: Path,
    filenames: list[str],
    repo_path: Path,
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> list[str]:
    return [
        f
        for f in filenames
        if f.endswith(cs.EXT_PY)
        and is_utf8_name(f)
        and not is_symlink_entry(current / f)
        and not should_skip_path(
            current / f, repo_path, exclude_paths, unignore_paths, is_file=True
        )
    ]


def python_import_paths(
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> tuple[list[str], frozenset[str]]:
    """Filesystem search paths and import names, even for a caller-only refresh.

    A named package-dir alias need not be importable by adding a directory.
    Keep the name anyway so an installed copy cannot prove it external.
    """
    roots: set[Path] = {repo_path}
    remapped: list[tuple[str, Path]] = []
    modules: dict[Path, list[str]] = {}
    for dirpath, dirnames, filenames in walk_tree(repo_path):
        current = Path(dirpath)
        rel = current.relative_to(repo_path)
        dir_prefix = "" if rel == Path(cs.PATH_CURRENT_DIR) else f"{rel.as_posix()}/"
        dirnames[:] = _walkable(dirnames, dir_prefix, exclude_paths, unignore_paths)
        sources = _python_sources(
            current, filenames, repo_path, exclude_paths, unignore_paths
        )
        if sources:
            modules[current] = sources
        if (
            cs.INIT_PY in sources
            and current != repo_path
            and not _inside_package(current.parent, repo_path)
        ):
            roots.add(current.parent)
        if current.name == cs.LANG_SRC_DIR and not _inside_package(current, repo_path):
            roots.add(current)
        if _is_eligible_manifest(
            current, filenames, repo_path, exclude_paths, unignore_paths
        ):
            _collect_pyproject_import_targets(
                current, repo_path, roots, remapped, exclude_paths, unignore_paths
            )
    paths = sorted(roots, key=lambda path: (len(path.parts), path))
    names = {
        name for name, directory in remapped if _has_eligible_source(directory, modules)
    }
    names.update(
        _collect_root_module_names(
            repo_path, roots, modules, exclude_paths, unignore_paths
        )
    )
    return [str(path) for path in paths], frozenset(names)


def _record_root(
    roots: dict[str, list[tuple[str, str]]], name: str, dotted_dir: str
) -> None:
    # A directory whose dotted path already equals its import name needs no
    # remap. Same-named roots keep every candidate, deduplicated by pair;
    # resolution disambiguates by which one holds the imported submodule.
    if dotted_dir == name:
        return
    top_level = name.split(cs.SEPARATOR_DOT, maxsplit=1)[0]
    candidates = roots.setdefault(top_level, [])
    if (name, dotted_dir) not in candidates:
        candidates.append((name, dotted_dir))
        logger.debug("Python source root: {name} -> {path}", name=name, path=dotted_dir)


def discover_python_source_roots(repo_path: Path) -> dict[str, list[tuple[str, str]]]:
    # Map each importable top-level name to (import_prefix, dotted_dir) pairs,
    # where import_prefix is the name the directory answers for (a bare name, or a
    # dotted one from a `"acme.widgets" = "lib/widgets"` package-dir remap) and
    # dotted_dir is its repo-relative dotted path. Only packages NOT at the repo
    # root are mapped. Three signals contribute, each in its own helper above.
    roots: dict[str, list[tuple[str, str]]] = {}
    repo_path = repo_path.resolve()
    for dirpath, dirnames, filenames in walk_tree(repo_path):
        dirnames[:] = _walkable(dirnames)
        current = Path(dirpath)
        rel = current.relative_to(repo_path)
        found = [
            *_nested_package_root(current, rel, filenames, repo_path),
            *_src_dir_roots(current, rel, dirnames, filenames),
            *_pyproject_roots(current, filenames, repo_path),
        ]
        for name, dotted_dir in found:
            _record_root(roots, name, dotted_dir)
    return roots


def _matching_roots(
    candidates: Sequence[tuple[str, str]], module_name: str
) -> list[tuple[str, str]]:
    """(rest, dotted_dir) for every candidate whose prefix covers `module_name`.

    Sorted so the longest prefix (shortest rest) is tried first.
    """
    matches: list[tuple[str, str]] = []
    for prefix, dotted_dir in candidates:
        if module_name == prefix:
            matches.append(("", dotted_dir))
        elif module_name.startswith(prefix + cs.SEPARATOR_DOT):
            matches.append((module_name[len(prefix) + 1 :], dotted_dir))
    matches.sort(key=lambda m: len(m[0]))
    return matches


def _dotted_module_path(dotted_dir: str, rest: str) -> str:
    """The dotted QN for `rest` inside the root at `dotted_dir`."""
    return f"{dotted_dir}{cs.SEPARATOR_DOT}{rest}" if rest else dotted_dir


def _exists_on_disk(repo_path: Path, dotted_dir: str, rest: str) -> bool:
    """Whether the root at `dotted_dir` holds `rest` as a package or module."""
    target = repo_path / dotted_dir.replace(cs.SEPARATOR_DOT, os.sep)
    if rest:
        target = target / rest.replace(cs.SEPARATOR_DOT, os.sep)
    # Never raises: `Path.is_dir` did on Python 3.12 and 3.13 for a target
    # inside a folder cgr may not enter, and the import parse that asked lost
    # every import of its file (#3750).
    return os.path.isdir(target) or is_regular_file(target.with_suffix(cs.EXT_PY))


def resolve_via_source_roots(
    repo_path: Path,
    roots: Mapping[str, Sequence[tuple[str, str]]],
    module_name: str,
) -> str | None:
    # Translate an absolute import name (`pkg.impls`) whose top-level package lives
    # under a nested source root into the path-based dotted QN cgr registers nodes
    # under (`packages.a.src.pkg.impls`). Candidates whose import_prefix is dotted
    # match by longest prefix (a `"acme.widgets"` remap answers `acme.widgets.impl`).
    # Among matching roots, the one that contains the imported submodule on disk
    # wins; with no on-disk confirmation, a sole match is trusted.
    top_level = module_name.split(cs.SEPARATOR_DOT, maxsplit=1)[0]
    matches = _matching_roots(roots.get(top_level, ()), module_name)
    for rest, dotted_dir in matches:
        if _exists_on_disk(repo_path, dotted_dir, rest):
            return _dotted_module_path(dotted_dir, rest)
    if len(matches) == 1:
        rest, dotted_dir = matches[0]
        return _dotted_module_path(dotted_dir, rest)
    return None
