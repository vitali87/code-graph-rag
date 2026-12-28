"""Find the headers a compiler keeps for itself, such as `stdarg.h`."""

import subprocess
from functools import lru_cache
from pathlib import Path

from ...utils.path_utils import is_regular_file, program_on_path

_CLANG = "clang"
_PROBE = "probe.c"
_TIMEOUT = 5
_RESOURCE_DIR = "-resource-dir"
_OWN_CHOICE = (_RESOURCE_DIR, "-nostdinc", "-nobuiltininc")


@lru_cache(maxsize=1)
def _library_has_headers() -> bool:
    import clang.cindex as ci

    try:
        unit = ci.Index.create().parse(
            _PROBE, unsaved_files=[(_PROBE, "#include <stdarg.h>\n")]
        )
    except ci.TranslationUnitLoadError:
        return False
    return not any(d.severity >= ci.Diagnostic.Error for d in unit.diagnostics)


def resource_dir() -> str | None:
    """The installed clang's resource directory, when libclang needs one.

    The libclang wheel is the library alone. Without these headers a file that
    reaches `stdarg.h` or `stddef.h` keeps unknown types, and its calls no
    target. The compiler asked is the one on PATH, never one the current
    directory holds or the repository's compile database names. It is looked up
    each time, so a process that keeps running sees one installed or replaced.
    """
    if _library_has_headers() or not (clang := program_on_path(_CLANG)):
        return None
    try:
        return _ask(clang, Path(clang).stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=1)
def _ask(clang: str, changed: int) -> str | None:
    del changed  # Part of the cache's key: a replaced clang is asked again.
    try:
        answer = subprocess.run(
            [clang, "-print-resource-dir"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=_TIMEOUT,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    path = Path(answer)
    if not path.is_absolute() or not is_regular_file(path / "include" / "stdarg.h"):
        return None
    return answer


def with_compiler_headers(args: list[str]) -> list[str]:
    if any(arg.startswith(_OWN_CHOICE) for arg in args):
        return args
    found = resource_dir()
    return [_RESOURCE_DIR, found, *args] if found else args
