"""Where a repository keeps its Python packages, and which imports a change of
that moves.

`import acme.work` names a module of the repository when the root holds
`acme`, or when a folder further down is a source root that answers for it
(`python_source_roots`). A new `__init__.py`, `src` folder, top-level name or
`package-dir` entry can therefore move an import while the file that writes it
stays as it is, and no edge leads from that file to what changed. So a run
keeps the layout its graph was resolved by, and a sync compares it with the
one on disk: `moved_names` says which names changed their meaning, and
`imports_any_of` which files import one. The files' text is asked, not the
graph's edges: an import that led to a module the project lacks has none.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from .. import constants as cs
from ..types_defs import JsonValue
from .python_source_roots import discover_python_source_roots

# An import prefix and the dotted folder that answers for it.
Root = tuple[str, str]


class PythonLayout(NamedTuple):
    # The root is itself a package, whose children import only under its name.
    package: bool
    # `proj/proj`: `proj.x` names a module of the inner folder.
    named: bool
    # What the root itself answers for: its folders and its Python files.
    tops: frozenset[str]
    # The source roots by the first part of the names they answer for.
    roots: Mapping[str, tuple[Root, ...]]


def _top_level_names(repo_path: Path) -> Iterator[str]:
    try:
        names = os.listdir(repo_path)
    except OSError:
        return
    for name in names:
        stem, extension = os.path.splitext(name)
        if os.path.isdir(repo_path / name):
            yield name
        elif extension in cs.PY_EXTENSIONS:
            yield stem


def read_python_layout(repo_path: Path, project_name: str) -> PythonLayout:
    package = (repo_path / cs.INIT_PY).is_file()
    return PythonLayout(
        package=package,
        # `os.path.isdir` tolerates ENAMETOOLONG when the name is over 255
        # bytes (#3687).
        named=not package and os.path.isdir(repo_path / project_name),
        tops=frozenset(_top_level_names(repo_path)),
        roots={
            top: tuple(found)
            for top, found in discover_python_source_roots(repo_path).items()
        },
    )


def layout_as_json(layout: PythonLayout) -> dict[str, JsonValue]:
    tops: list[JsonValue] = [*sorted(layout.tops)]
    roots: dict[str, JsonValue] = {
        top: [[prefix, folder] for prefix, folder in found]
        for top, found in layout.roots.items()
    }
    return {
        cs.PyLayoutKey.PACKAGE: layout.package,
        cs.PyLayoutKey.NAMED: layout.named,
        cs.PyLayoutKey.TOPS: tops,
        cs.PyLayoutKey.ROOTS: roots,
    }


def _roots_from_json(raw: JsonValue) -> tuple[Root, ...] | None:
    if not isinstance(raw, list):
        return None
    roots: list[Root] = []
    for item in raw:
        match item:
            case [str(prefix), str(folder)]:
                roots.append((prefix, folder))
            case _:
                return None
    return tuple(roots)


def layout_from_json(raw: JsonValue) -> PythonLayout | None:
    """The layout a run kept, or none for a file that holds none."""
    match raw:
        case {
            cs.PyLayoutKey.PACKAGE: bool(package),
            cs.PyLayoutKey.NAMED: bool(named),
            cs.PyLayoutKey.TOPS: list(tops),
            cs.PyLayoutKey.ROOTS: dict(kept),
        }:
            roots = {top: _roots_from_json(found) for top, found in kept.items()}
            read = {top: found for top, found in roots.items() if found is not None}
            if len(read) < len(roots):
                return None
            names = frozenset(top for top in tops if isinstance(top, str))
            return PythonLayout(package, named, names, read)
    return None


def _below(name: str, prefix: str) -> str | None:
    """What `name` adds to `prefix`, dot included, or none when it is not at
    or under it."""
    if name == prefix:
        return ""
    if name.startswith(prefix + cs.SEPARATOR_DOT):
        return name[len(prefix) :]
    return None


def _module_place(key: str) -> str:
    path = PurePosixPath(key)
    folders = path.parent.parts
    parts = folders if path.stem == cs.PY_PACKAGE_INIT else (*folders, path.stem)
    return cs.SEPARATOR_DOT.join(parts)


def _renamed_roots(old: PythonLayout, new: PythonLayout) -> Iterator[str]:
    for top in old.roots.keys() | new.roots.keys():
        before, after = old.roots.get(top, ()), new.roots.get(top, ())
        if before != after:
            # The same roots in another order: another one may answer first.
            yield from {prefix for prefix, _ in set(before) ^ set(after)} or {top}


def _names_of_files(
    old: PythonLayout, new: PythonLayout, keys: Iterable[str], project_name: str
) -> Iterator[str]:
    """The names that files which came or went have by the source roots, where
    the files there decide which root answers: of several with one name the one
    that holds the module, and for the clone's own name whether one does."""
    roots: set[Root] = set()
    for top in old.roots.keys() | new.roots.keys():
        found = {*old.roots.get(top, ()), *new.roots.get(top, ())}
        if len(found) > 1 or top == project_name:
            roots |= found
    for key in keys if roots else ():
        place = _module_place(key)
        for prefix, folder in roots:
            if (rest := _below(place, folder)) is not None:
                yield prefix + rest


def moved_names(
    old: PythonLayout | None,
    new: PythonLayout,
    keys: Collection[str],
    project_name: str,
) -> frozenset[str] | None:
    """The import names that may lead elsewhere by `new` than by `old`, each
    with the names below it, once the Python files `keys` came or went. None
    when any may: the layout before is not known, or the project's own name
    changed its meaning."""
    if old is None or (old.package, old.named) != (new.package, new.named):
        return None
    tops = old.tops ^ new.tops
    names = {
        *tops,
        *_renamed_roots(old, new),
        *_names_of_files(old, new, keys, project_name),
    }
    if project_name in old.roots or project_name in new.roots:
        # A source folder holds the package the clone is named after, and
        # `proj.x` is the clone's own `x` only while the root has one.
        names.update(f"{project_name}{cs.SEPARATOR_DOT}{top}" for top in tops)
    return frozenset(names)


_GAP = r"(?:[ \t\f]|\\\r?\n)"
_REST_OF_STATEMENT = r"(?:[^\n\\#;]+|\\\r?\n|\\)*"
# The module a from-import names, or the modules an import statement lists. A
# notebook's cells are read as the JSON that holds them, whose line ends are
# escapes.
_IMPORT = re.compile(
    rf"\bfrom{_GAP}+(?P<source>[\w.]+){_GAP}*import\b"
    rf"|\bimport{_GAP}+(?P<listed>{_REST_OF_STATEMENT})"
)
_DOTTED_NAME = re.compile(r"[\w.]+")


def _prefixes(name: str) -> Iterator[str]:
    parts = name.split(cs.SEPARATOR_DOT)
    for end in range(1, len(parts) + 1):
        yield cs.SEPARATOR_DOT.join(parts[:end])


def _imported_modules(text: str) -> Iterator[tuple[str, bool]]:
    """Every module `text` may import from (True) or import, by its name."""
    for found in _IMPORT.finditer(text):
        if (source := found["source"]) is not None:
            yield source, True
            continue
        for listed in found["listed"].split(cs.CHAR_COMMA):
            if (name := _DOTTED_NAME.search(listed)) is not None:
                yield name[0], False


def imports_any_of(text: str, names: frozenset[str]) -> bool:
    """Whether `text` may import one of `names` or a module below it. What a
    string or a comment says counts too, which costs one parse too many."""
    # `from acme import work` names `acme.work`.
    packages = {
        prefix for name in names for prefix in _prefixes(name) if prefix != name
    }
    return any(
        (is_source and module in packages) or not names.isdisjoint(_prefixes(module))
        for module, is_source in _imported_modules(text)
    )
