"""Asking git about an analysed repository without running what it names.

A repository's own git config can name programs that git starts while it only
reads: a file-system monitor, hooks, the filters `status` and `diff` pass a
changed file through, and the transport that fetches an object a partial
clone lacks. A repository unpacked from an archive brings its config along,
and so does a git directory committed as an ordinary folder. Every git call
on an analysed tree is therefore built here.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

from . import constants as cs


def project_git(
    folder: Path, *args: str, env: Mapping[str, str] | None = None
) -> tuple[list[str], dict[str, str]]:
    """The command and environment for `git <args>` in `folder`.

    Raises `OSError` when git cannot say which filters the repository
    defines: a comparison would then run them.
    """
    environment = {**(os.environ if env is None else env), **cs.GIT_RUN_NOTHING_ENV}
    subcommand, *rest = args
    if subcommand in cs.GIT_COMPARING_SUBCOMMANDS:
        environment |= _as_git_config(_filters(folder, environment), environment)
        # Looking for edits inside a submodule runs git there, on the
        # submodule's own config.
        rest.insert(0, "--ignore-submodules=dirty")
    return _command(subcommand, *rest), environment


def _command(*args: str) -> list[str]:
    return [cs.SHELL_CMD_GIT, *cs.GIT_RUN_NOTHING_ARGS, *args]


def _filters(folder: Path, environment: Mapping[str, str]) -> dict[str, str]:
    """Settings that put the user's value, or none, in place of each filter
    setting the repository defines.

    Only of those: git leaves `clean` out once `process` has any value, so an
    empty one of cgr's own would switch the user's filter off.
    """
    chosen: dict[str, str] = {}
    defined: dict[str, str] = {}
    for scope, entry in _config_entries(folder, environment):
        key, valued, value = entry.partition("\n")
        driver, _, variable = key.rpartition(".")
        if not driver.startswith("filter."):
            continue
        if scope in cs.GIT_USER_CONFIG_SCOPES:
            chosen[key] = value if valued else "true"
        elif variable in cs.GIT_FILTER_OFF:
            defined[key] = cs.GIT_FILTER_OFF[variable]
    return {key: chosen.get(key, off) for key, off in defined.items()}


def _config_entries(
    folder: Path, environment: Mapping[str, str]
) -> Iterable[tuple[str, str]]:
    """Each `(scope, "key\\nvalue")` of the config git reads in `folder`."""
    scoped = _config_list(folder, environment, "--show-scope")
    if scoped is not None:
        return zip(scoped[::2], scoped[1::2], strict=False)
    # Before git 2.26 a value does not say where it is from, so each counts
    # as the repository's.
    unscoped = _config_list(folder, environment)
    if unscoped is None:
        raise OSError(f"git cannot list the configuration it uses in {folder}")
    return (("", entry) for entry in unscoped)


def _config_list(
    folder: Path, environment: Mapping[str, str], *options: str
) -> list[str] | None:
    try:
        listed = subprocess.run(
            _command("config", "--list", "-z", *options),
            cwd=folder,
            env=environment,
            capture_output=True,
            check=False,
            timeout=cs.GIT_LS_FILES_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None
    return os.fsdecode(listed.stdout).split("\0") if listed.returncode == 0 else None


def _as_git_config(
    settings: Mapping[str, str], environment: Mapping[str, str]
) -> dict[str, str]:
    """`settings` as the variables git reads config from, after any it has.

    `-c name=value` cannot carry them: a filter's name may hold a `=`.
    """
    if not settings:
        return {}
    # The listing succeeded in this environment, so git accepts the count.
    first = int(environment.get(cs.GIT_CONFIG_COUNT) or 0)
    variables = {cs.GIT_CONFIG_COUNT: str(first + len(settings))}
    for index, (key, value) in enumerate(settings.items(), first):
        variables[f"GIT_CONFIG_KEY_{index}"] = key
        variables[f"GIT_CONFIG_VALUE_{index}"] = value
    return variables
