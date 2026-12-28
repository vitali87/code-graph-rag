from __future__ import annotations

import os
from collections.abc import Sequence

from . import constants as fc

# Longest first, so a joined argument is read as clang reads it: by the
# longest option name it starts with.
_KEPT_VALUE_OPTIONS = sorted(fc.COMPDB_KEPT_VALUE_OPTIONS, key=len, reverse=True)


def _usable_value(value: str) -> bool:
    # An empty value would leave the option bare, and clang would then take
    # the next argument for it; a value starting with `-` is how a longer
    # option (`-include-pch`, `-isystem-after`) reads when split at a shorter
    # one's name, and no include path, macro or language name starts so.
    return bool(value) and not value.startswith(fc.CLANG_OPTION_PREFIX)


def _affects_parsing_only(arg: str) -> bool:
    if arg.startswith(fc.COMPDB_KEPT_JOINED_PREFIXES):
        return True
    if arg.startswith(fc.COMPDB_WARNING_PREFIX):
        return fc.COMPDB_PASSTHROUGH_SEPARATOR not in arg
    if arg.startswith(fc.COMPDB_FEATURE_PREFIX):
        name, valued, _ = arg.partition("=")
        return not arg.startswith(fc.COMPDB_DROPPED_FEATURE_PREFIXES) and (
            not valued or name in fc.COMPDB_KEPT_FEATURE_VALUES
        )
    if arg.startswith(fc.COMPDB_TARGET_PREFIX):
        return "=" not in arg and not arg.startswith(fc.COMPDB_DROPPED_TARGET_PREFIXES)
    return False


def _kept_single(arg: str) -> list[str]:
    if arg in fc.COMPDB_KEPT_FLAGS:
        return [arg]
    for option in _KEPT_VALUE_OPTIONS:
        if arg.startswith(option):
            value = arg[len(option) :]
            return [option + value] if _usable_value(value) else []
    return [arg] if _affects_parsing_only(arg) else []


def _kept_with_value(option: str, value: str) -> list[str]:
    if not _usable_value(value):
        return []
    if option in fc.COMPDB_KEPT_VALUE_OPTIONS:
        joined = option + value
        # `-iwithprefix before` joined is another option's name.
        named = next(name for name in _KEPT_VALUE_OPTIONS if joined.startswith(name))
        return [joined] if named == option else [option, value]
    spelling = fc.COMPDB_JOINED_SPELLINGS.get(option)
    return [spelling + value] if spelling else [option, value]


def _place_of(source: str, inputs: Sequence[tuple[str, int]], end: int) -> int:
    """Where among the kept arguments `source` goes: at its own place, so a
    preceding `-x` still applies to it.

    The value of an option this filter does not know looks like an input too,
    and so do the files of a link. The entry's own is therefore found by its
    name, and is the last of them when the command spells it otherwise.
    """
    name = os.path.basename(source)
    own = (at for given, at in inputs if os.path.basename(given) == name)
    return next(own, inputs[-1][1] if inputs else end)


def parse_arguments(arguments: Sequence[str], source: str) -> list[str]:
    """The compile command's arguments that matter to parsing, for libclang.

    ``arguments`` follows the compiler name (``command.arguments[1:]``);
    ``source`` is the entry's file. A compile command also says where to
    write the object, dependency files, diagnostics and the like, and
    libclang acts on several of those while it parses, so this keeps only the
    options that change how the source parses (include paths, macros,
    language, standard, target, -f and -W options other than those that
    write files or load code) and drops the rest with any value they take.

    Every kept option with a value comes back as one joined argument where
    clang allows it, so no kept argument can be taken as another option's
    value. ``source`` replaces the command's inputs.
    """
    # A file named like an option would be read as one.
    if source.startswith(fc.CLANG_OPTION_PREFIX):
        source = os.path.join(os.curdir, source)
    kept: list[str] = []
    inputs: list[tuple[str, int]] = []
    pending = iter(arguments)
    for arg in pending:
        if arg == fc.CLANG_END_OF_OPTIONS:
            inputs.extend((given, len(kept)) for given in pending)
            break
        if not arg.startswith(fc.CLANG_OPTION_PREFIX) or arg == fc.CLANG_OPTION_PREFIX:
            inputs.append((arg, len(kept)))
            continue
        if arg in fc.COMPDB_DROPPED_SEPARATE_OPTIONS or arg.startswith(
            fc.COMPDB_DROPPED_SEPARATE_PREFIXES
        ):
            next(pending, None)
            continue
        if (
            arg in fc.COMPDB_KEPT_VALUE_OPTIONS
            or arg in fc.COMPDB_KEPT_SEPARATE_OPTIONS
        ):
            kept.extend(_kept_with_value(arg, next(pending, "")))
            continue
        kept.extend(_kept_single(arg))
    if source:
        kept.insert(_place_of(source, inputs, len(kept)), source)
    return kept
