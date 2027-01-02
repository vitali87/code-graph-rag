"""What the repository's tsconfig, jsconfig and Vite configs say of module
resolution, and which files they are read from.

The Rust engine reads them (`rust/cgr_graph_rs/src/engine/js_ts/resolve`), for
its own resolution and for whoever asks here: change detection, which has to
know every file a rule is read from, the edit tools and the TypeScript
compiler's inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from ..engine_frame import require_engine
from ..types_defs import TsconfigRules
from ..utils.path_utils import is_utf8_name


class ExtendedConfigs(NamedTuple):
    """The files the `extends` chains of the found configs name."""

    # Each of them, and where each config read through a link resolves to,
    # there or not: a base under any name or at any depth decides `baseUrl`
    # and `customConditions` for the configs extending it, and no search by
    # file name finds it, so a sync knows it only from this list. Both
    # spellings of an entry are kept, so a base created later under the one
    # TypeScript would pick is a change to the rules too.
    keys: frozenset[str]
    # The digest of the bytes read for each: empty where the read found no
    # file, so a base that appears after it is not recorded as resolved by.
    digests: dict[str, str]
    # Whether an `extends` walk stopped before its chain's end, so the files
    # the rest of it names are unknown.
    cut: bool


class TsconfigIndex(NamedTuple):
    """What the repository's tsconfig and jsconfig files say about resolution."""

    configs: tuple[TsconfigRules, ...]
    # The config governing each folder that holds one, by its
    # `TsconfigRules.directory`.
    governing: dict[str, TsconfigRules]
    extended: ExtendedConfigs
    # The configs there but unreadable when these were read, and the found
    # configs whose chains reached one, repo-relative: these rules are not
    # the ones they set.
    unread: frozenset[str]
    # The digest of every config these were read from.
    observed_digests: dict[str, str]

    def nearest(self, folders: Sequence[str]) -> TsconfigRules | None:
        """The config governing the files of a folder, given as its path's
        parts from the root: TypeScript reads the nearest one's options and no
        other's, so a sibling package's `paths` and `baseUrl` never reach it.
        Whole parts are compared: `packages/mylib` governs nothing in
        `packages/mylib.extra`."""
        if not self.governing:
            return None
        return _nearest_config(
            self.governing, "".join(f"{part}{cs.SEPARATOR_SLASH}" for part in folders)
        )


def _nearest_config(
    by_folder: Mapping[str, TsconfigRules], directory: str
) -> TsconfigRules | None:
    """The entry of the nearest folder at or above `directory`, a path prefix
    ending in `/`, "" at the root."""
    while directory:
        if (config := by_folder.get(directory)) is not None:
            return config
        above = directory.rstrip(cs.SEPARATOR_SLASH).rpartition(cs.SEPARATOR_SLASH)
        directory = above[0] + above[1]
    return by_folder.get("")


def load_tsconfig_index(repo_path: Path) -> TsconfigIndex:
    """Read the repository's configs."""
    rules, extended, observed, unread, cut, warnings = require_engine().js_ts_configs(
        repo_path, cs.TSCONFIG_EXTENDS_VISIT_BUDGET
    )
    for warning in warnings:
        _warn(*warning)
    configs = tuple(
        TsconfigRules(
            path=path,
            directory=directory,
            aliases=tuple(aliases),
            governs=governs,
            base_url=base_url,
            custom_conditions=frozenset(conditions),
        )
        for path, directory, aliases, governs, base_url, conditions in rules
    )
    return TsconfigIndex(
        configs,
        {rule.directory: rule for rule in configs if rule.governs},
        ExtendedConfigs(frozenset(extended), extended, cut),
        frozenset(unread),
        observed,
    )


@lru_cache(maxsize=256)
def _warn(kind: str, path: Path, _digest: str) -> None:
    # Once per config, or per version of one that is no JSON: the rules are
    # read for every run and re-ingest.
    logger.warning(
        ls.TSCONFIG_WARNINGS[kind],
        path=path,
        budget=cs.TSCONFIG_EXTENDS_VISIT_BUDGET,
    )


def tsconfig_inputs(repo_path: Path, configs: Iterable[Path]) -> list[Path]:
    """Every config TypeScript reads for `configs`: they themselves, the
    projects they reference, and what the `extends` chains of both name, a
    file there or not."""
    return require_engine().js_ts_config_inputs(
        repo_path, cs.TSCONFIG_EXTENDS_VISIT_BUDGET, list(configs)
    )


def workspace_packages(repo_path: Path) -> list[tuple[str, Path]]:
    """Every first-party package.json name and its folder, the longest name
    first, so a nested package goes before an enclosing one whose name starts
    its own."""
    return [
        (name, repo_path / folder)
        for name, folder in require_engine().js_ts_packages(repo_path)
    ]


def _is_tsconfig_folder(name: str) -> bool:
    # Dependency, build and VCS trees hold configs of other projects, node_modules
    # thousands of them. A folder the walk leaves out for its name goes too: an
    # alias into it would carry that name into the import map (#3722).
    return (
        name not in cs.TS_ALIAS_SKIP_DIRS
        and not name.startswith(cs.PATH_CURRENT_DIR)
        and is_utf8_name(name)
    )


def is_js_resolution_config(key: str) -> bool:
    """Whether the rules a JS/TS import resolves by are read from the file at
    the repo-relative `key` by its name and place alone: a Vite config, tsconfig
    or jsconfig the search for them finds, or a package.json the workspace walk
    (`discover_js_workspace`) reads. A base that only an `extends` names, and
    the file a config reached through a link resolves to, are in
    `ExtendedConfigs.keys` instead."""
    *folders, name = PurePosixPath(key).parts
    if name == cs.DEP_FILE_PACKAGE_JSON:
        return not any(folder in cs.IGNORE_PATTERNS for folder in folders)
    return name in cs.JS_RESOLUTION_CONFIGS and all(map(_is_tsconfig_folder, folders))
