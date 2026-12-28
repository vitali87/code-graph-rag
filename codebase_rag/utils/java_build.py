"""The build locations shared by Java discovery and Git exclusion rules."""

import os
from pathlib import Path

from .. import constants as cs
from .path_utils import (
    is_utf8_name,
    matches_ignore_patterns,
    ordered_block_lines,
    ordered_ignore_block,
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


# One build's generated-source folder, after the output folders around it:
# `("app/target", "app/target/generated-sources")`.
type GeneratedFolder = tuple[str, ...]


def generated_folders(repo_path: Path) -> list[GeneratedFolder]:
    """Where each build would write generated sources, on disk or not."""
    found: list[GeneratedFolder] = []
    for folder in build_dirs(repo_path):
        for layout in (MAVEN_GENERATED, GRADLE_GENERATED):
            chain = tuple(
                folder.joinpath(*layout[:depth]).relative_to(repo_path).as_posix()
                for depth in range(1, len(layout) + 1)
            )
            root = chain[-1]
            if root.isprintable() and not cs.TRACKED_PATH_PATTERN_CHARS.search(root):
                found.append(chain)
    return found


def _ignores(rule: str, folder: str) -> bool:
    return matches_ignore_patterns(f"{folder}/", frozenset({rule}))


def _reopening_lines(rule: str, chain: GeneratedFolder) -> list[str]:
    # Git checks each parent. Reopen just the path to the folder, leaving
    # sibling outputs (classes, reports, caches) excluded.
    lines: list[str] = []
    for parent in chain[:-1]:
        if _ignores(rule, parent):
            lines += [f"!/{parent}/", f"/{parent}/*"]
    return [*lines, f"!/{chain[-1]}/", f"!/{chain[-1]}/**"]


def _segment_matches(segment: str, name: str) -> bool:
    return segment == name or matches_ignore_patterns(name, frozenset({f"/{segment}"}))


def _line_inside(line: str, folder: str) -> list[str]:
    """An ignore line, spelled so that it reaches only what is in `folder`."""
    sign = cs.GITIGNORE_NEGATION if line.startswith(cs.GITIGNORE_NEGATION) else ""
    rule = line.removeprefix(sign)
    dir_only = cs.SEPARATOR_SLASH if rule.endswith(cs.SEPARATOR_SLASH) else ""
    segments = tuple(rule.strip(cs.SEPARATOR_SLASH).split(cs.SEPARATOR_SLASH))
    # What is left of the line once it has matched the folders so far.
    left = {segments}
    for name in folder.split(cs.SEPARATOR_SLASH):
        any_depth = {rest for rest in left if rest[:1] == (cs.GLOB_DOUBLE_STAR,)}
        left = any_depth | {
            rest[1:]
            for rest in left | {rest[1:] for rest in any_depth}
            if rest and _segment_matches(rest[0], name)
        }
    return [
        f"{sign}/{folder}/{cs.SEPARATOR_SLASH.join(rest)}{dir_only}"
        for rest in sorted(left)
        if rest
    ]


def _names_at_any_depth(line: str) -> bool:
    rule = line.removeprefix(cs.GITIGNORE_NEGATION)
    return cs.SEPARATOR_SLASH not in rule.removesuffix(cs.SEPARATOR_SLASH)


def _repeated_inside(line: str, folders: list[str]) -> list[str]:
    if not _names_at_any_depth(line):
        return [own for folder in folders for own in _line_inside(line, folder)]
    # One line per layout serves every build of a repository of many modules.
    sign = cs.GITIGNORE_NEGATION if line.startswith(cs.GITIGNORE_NEGATION) else ""
    return [
        f"{sign}{cs.GLOB_DOUBLE_STAR}/{'/'.join(layout)}/{cs.GLOB_DOUBLE_STAR}/{line.removeprefix(sign)}"
        for layout in (MAVEN_GENERATED, GRADLE_GENERATED)
        if any(folder.endswith("/".join(layout)) for folder in folders)
    ]


def reopen_generated_folders(rule: str, builds: list[GeneratedFolder]) -> str:
    """One Git exclude, without its hold on the generated-source folders it
    covers only by covering the build output around them.

    A line about something inside such a folder keeps its say there: a user
    who also names a generated file or folder keeps it out of the graph.
    """
    reopened = [chain for chain in builds if _ignores(rule, chain[-1])]
    if not reopened:
        return rule
    lines = ordered_block_lines(rule)
    folders = [chain[-1] for chain in reopened]
    covering = {
        number
        for number, line in enumerate(lines)
        if not line.startswith(cs.GITIGNORE_NEGATION)
        and any(_ignores(line, folder) for folder in folders)
    }
    end = max(covering, default=len(lines) - 1) + 1
    return ordered_ignore_block(
        [
            *lines[:end],
            *(line for chain in reopened for line in _reopening_lines(rule, chain)),
            *(
                own
                for number, line in enumerate(lines[:end])
                if number not in covering
                for own in _repeated_inside(line, folders)
            ),
            *lines[end:],
        ]
    )
