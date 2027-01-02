#!/usr/bin/env python3
"""Write codebase_rag/parsers/py_stdlib.txt from CPython itself.

The graph says of an import from Python's standard library whether it names a
module or something a module defines, and of a method whether it overrides one
of the standard library's. Asked of the interpreter cgr runs in, the answers
change with that interpreter's version and platform, and the Rust engine has
none to ask. Both read this table instead.

It holds, over every release cgr supports:

- the modules, each under its package, and the names a package binds to
  something else than its submodule of that name (`unittest.main` is a class);
- the classes: their bases, the names their bodies bind, and the other paths
  they are imported by.

A module or class is in the table when any of the releases has it, a class with
its bases in the newest one that does and the names it binds in any: a visitor
written for `ast.NodeVisitor.visit_Constant` overrides it whatever 3.14 did
with it. What only another platform has (`winreg`'s classes) is left out, so
write it on Linux.

Run it with the releases' interpreters (`uv python install 3.12 3.13 3.14`):

    python scripts/generate_python_stdlib.py PYTHON [PYTHON ...]

`--check` compares instead of writing. codebase_rag/tests/test_py_stdlib.py holds
the table to the Python running the suite.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import importlib
import io
import json
import os
import subprocess  # nosec B404 - runs the interpreters it is given
import sys
import sysconfig
import types
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

OUTPUT = (
    Path(__file__).resolve().parents[1] / "codebase_rag" / "parsers" / "py_stdlib.txt"
)
ENCODING = "utf-8"
DUMP = "--dump"
INIT = "__init__"
MAIN = "__main__"
SOURCE = ".py"
BUILTINS = "builtins"
# Tests, caches and what a user installs beside the library.
SKIPPED_FOLDERS = frozenset(
    {"test", "tests", "idle_test", "__pycache__", "site-packages", "lib-dynload"}
)
# Importing the first opens a browser and the second prints a poem.
NOT_IMPORTED = frozenset({"antigravity", "this", MAIN})
# Packages nobody derives a class from: their classes would be a third of the
# table. They are not imported either: where there is a screen to open its window
# on, importing `idlelib.idle` runs IDLE until somebody closes it.
CLASSLESS = frozenset(
    {"encodings", "ensurepip", "idlelib", "lib2to3", "pydoc_data", "turtledemo"}
)
# No import of a library takes this long, so one that does waits for something.
DUMP_SECONDS = 300
# What `object` is said to bind for the classes that leave it out below.
EVERY_CLASS = frozenset({"__dict__", "__doc__", "__module__", "__weakref__"})
# Bound in every class body by the interpreter: they say nothing of a class,
# and which of them there are changes from release to release.
CLASS_NOISE = frozenset(
    {
        "__annotate__",
        "__annotate_func__",
        "__annotations__",
        "__annotations_cache__",
        "__classdictcell__",
        "__dict__",
        "__doc__",
        "__firstlineno__",
        "__module__",
        "__static_attributes__",
        "__weakref__",
    }
)
HEADER = (
    "# Python's standard library, as both engines know it. Written by\n"
    "# scripts/generate_python_stdlib.py, which says what each line holds; do not\n"
    "# edit.\n"
)


class ClassEntry(TypedDict):
    bases: list[str]
    names: list[str]


class Library(TypedDict):
    release: str
    modules: list[str]
    bound: list[str]
    classes: dict[str, ClassEntry]
    aliases: dict[str, str]


def _module_of(folder: tuple[str, ...], file: str) -> str | None:
    """The dotted name of a source file of the library, if it is a module."""
    stem = file.removesuffix(SOURCE)
    if stem in (file, MAIN) or not stem.isidentifier():
        return None
    return ".".join(folder if stem == INIT else (*folder, stem))


def _library_modules() -> set[str]:
    """Every module of the running interpreter's library, tests left out."""
    root = Path(sysconfig.get_paths()["stdlib"])
    found = set(sys.stdlib_module_names)
    for folder, folders, files in os.walk(root):
        parts = Path(folder).relative_to(root).parts
        folders[:] = [
            name
            for name in folders
            if name not in SKIPPED_FOLDERS
            and (parts or name in sys.stdlib_module_names)
        ]
        modules = {_module_of(parts, file) for file in files}
        found |= {
            name
            for name in modules
            if name and name.partition(".")[0] in sys.stdlib_module_names
        }
    return found


def _imported(name: str) -> types.ModuleType | None:
    if name in NOT_IMPORTED or name.partition(".")[0] in CLASSLESS:
        return None
    # A library module may print or warn while it is imported, and one of
    # another platform fails however it likes, by leaving the program too.
    with (
        contextlib.suppress(Exception, SystemExit),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        module = importlib.import_module(name)
        # `concurrent.futures` binds its executors only once somebody asks for
        # them, and names them in `__all__`.
        for attribute in getattr(module, "__all__", ()):
            getattr(module, attribute, None)
        return module
    return None


def _class_id(cls: type) -> str:
    # `dict` is a name of its own; the class of a function is none.
    if vars(builtins).get(cls.__qualname__) is cls:
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _is_listed(path: str) -> bool:
    """Whether a class goes in by this path. `argparse._SubParsersAction` does:
    projects subclass it. A private module's classes have a public path too,
    and `__loader__` is each module's own."""
    module, _, name = path.rpartition(".")
    private = any(part.startswith("_") for part in module.split("."))
    return not private and not name.startswith("__")


def _entry(cls: type) -> ClassEntry:
    own = {name for name in vars(cls) if name not in CLASS_NOISE}
    if cls is object:
        own |= EVERY_CLASS
    bases: list[str] = []
    for base in cls.__bases__:
        if _class_id(base) == _class_id(cls):
            # `class TokenInfo(namedtuple("TokenInfo", ...))`: one class to
            # everybody but the interpreter.
            under = _entry(base)
            own.update(under["names"])
            bases += under["bases"]
        else:
            bases.append(_class_id(base))
    return ClassEntry(bases=bases, names=sorted(own))


def _is_bound_elsewhere(name: str) -> bool:
    """Whether a package binds its submodule's name to something else, asked
    before the submodule is imported, which would bind it anew."""
    package, _, leaf = name.rpartition(".")
    held = vars(sys.modules[package]).get(leaf) if package in sys.modules else None
    return held is not None and not isinstance(held, types.ModuleType)


def _classes_of(name: str, module: types.ModuleType) -> dict[str, type]:
    """A module's classes by the path they are imported by."""
    prefix = "" if name == BUILTINS else f"{name}."
    return {
        path: value
        for attribute, value in vars(module).items()
        if isinstance(value, type) and _is_listed(path := f"{prefix}{attribute}")
    }


def dump() -> Library:
    """What the running interpreter's library holds."""
    modules = _library_modules()
    bound: list[str] = []
    paths: dict[str, type] = {}
    # Each class as it was when it was first met: `tkinter.tix` gives
    # `tkinter.Widget` one more base when it is imported, which a program that
    # does not import it never sees. By identity: `typing._UnionGenericAlias`
    # calls itself equal to `typing.Union`.
    met: dict[int, ClassEntry] = {}
    for name in sorted(modules):
        if _is_bound_elsewhere(name):
            bound.append(name)
        if (module := _imported(name)) is None:
            continue
        here = _classes_of(name, module)
        paths |= here
        for cls in here.values():
            for base in cls.__mro__:
                if id(base) not in met:
                    met[id(base)] = _entry(base)
    # A module no file holds (`os.path`) is there once its package is.
    modules.update(
        name
        for name in sys.modules
        if name.partition(".")[0] in sys.stdlib_module_names
        and not SKIPPED_FOLDERS.intersection(name.split("."))
    )
    classes: dict[str, ClassEntry] = {}
    aliases: dict[str, str] = {}
    # A class found by its own name goes before another one that has the name.
    for path, cls in sorted(paths.items(), key=lambda at: at[0] != _class_id(at[1])):
        if path != (own := _class_id(cls)):
            aliases[path] = own
        for base in cls.__mro__:
            classes.setdefault(_class_id(base), met.get(id(base)) or _entry(base))
    return Library(
        release=".".join(map(str, sys.version_info[:3])),
        modules=sorted(modules),
        bound=bound,
        classes=classes,
        aliases=aliases,
    )


def library_of(python: str) -> Library:
    """What the library of the interpreter at `python` holds."""
    # Isolated and without `site`: nothing of the caller's environment or of
    # what is installed beside the library is read.
    result = subprocess.run(  # nosec B603 - a fixed argument list, no shell
        [python, "-I", "-S", __file__, DUMP],
        # What it says when it fails goes to the caller's own error stream.
        stdout=subprocess.PIPE,
        text=True,
        encoding=ENCODING,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=DUMP_SECONDS,
    )
    library: Library = json.loads(result.stdout)
    return library


def _release_key(library: Library) -> tuple[int, ...]:
    return tuple(map(int, library["release"].split(".")))


def merged(libraries: Iterable[Library]) -> Library:
    """The releases' libraries as one."""
    ordered = sorted(libraries, key=_release_key)
    modules: set[str] = set()
    bound: set[str] = set()
    classes: dict[str, ClassEntry] = {}
    aliases: dict[str, str] = {}
    for library in ordered:
        here = set(library["modules"])
        modules |= here
        bound = (bound - here) | set(library["bound"])
        for name, entry in library["classes"].items():
            older = classes.get(name, entry)["names"]
            classes[name] = ClassEntry(
                bases=entry["bases"], names=sorted({*older, *entry["names"]})
            )
        aliases.update(library["aliases"])
        # A path that led elsewhere in an older release leads home now.
        for path in library["classes"].keys() & aliases.keys():
            if path not in library["aliases"]:
                del aliases[path]
    return Library(
        release=" ".join(library["release"] for library in ordered),
        modules=sorted(modules),
        bound=sorted(bound),
        classes=classes,
        aliases=aliases,
    )


def _grouped(names: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name in names:
        parent, _, leaf = name.rpartition(".")
        groups.setdefault(parent, []).append(leaf)
    return groups


def rendered(library: Library) -> str:
    """One line for each fact, its fields parted by tabs and the names in a
    field by spaces, so that a change to one module changes one line."""
    lines = [f"releases\t{library['release']}"]
    for kind, names in (("modules", library["modules"]), ("bound", library["bound"])):
        lines += [
            f"{kind}\t{parent}\t{' '.join(sorted(leaves))}"
            for parent, leaves in sorted(_grouped(names).items())
        ]
    for name, entry in sorted(library["classes"].items()):
        bases = " ".join(entry["bases"])
        lines.append(f"class\t{name}\t{bases}\t{' '.join(entry['names'])}")
    lines += [
        f"alias\t{path}\t{own}" for path, own in sorted(library["aliases"].items())
    ]
    return HEADER + "\n".join(lines) + "\n"


def main() -> int:
    if sys.argv[1:] == [DUMP]:
        # One of the modules imported reads the command line.
        del sys.argv[1:]
        json.dump(dump(), sys.stdout)
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pythons", nargs="+", metavar="PYTHON")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = rendered(merged(map(library_of, args.pythons)))
    if args.check:
        if OUTPUT.read_text(encoding=ENCODING) == text:
            return 0
        sys.stderr.write(f"{OUTPUT} is not what these interpreters give\n")
        return 1
    OUTPUT.write_text(text, encoding=ENCODING, newline="\n")
    sys.stdout.write(f"wrote {OUTPUT}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
