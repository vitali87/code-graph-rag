"""Cache the inputs to the cross-unit join, before resolving declarations."""

import hashlib
import json
import os
import re
import tempfile
from contextlib import suppress
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ValidationError

from ...types_defs import PropertyDict
from ...utils.path_utils import is_regular_file
from ..cpp_calls import Declaration, Invocation
from . import constants as fc

_UNIT_DIR = "cpp-units"
_SEARCH_PATHS = ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "INCLUDE")
_ENVIRONMENT = (*_SEARCH_PATHS, "SDKROOT")
# The options that add a folder to look for headers in.
_SEARCH_OPTION = re.compile(r"(?:-I|-isystem|-iquote|-idirafter)=?(?P<folder>.*)", re.S)
# The header names a source looks up: `#include "a.h"`, `__has_include(<b.h>)`.
# A `__has_include` of anything else asks for a name only the preprocessor
# knows; `#define __has_include(x)` is the usual stand-in for an old compiler.
_INCLUDED = re.compile(
    rb"""#[ \t]*(?:include(?:_next)?|import)[ \t]*[<"]([^>"\r\n]+)[>"]"""
)
_ASKED = re.compile(
    rb"""(?P<call>__has_(?:include(?:_next)?|embed)\s*\()(?:\s*[<"](?P<name>[^>"\r\n]+)[>"])?"""
)
_STAND_IN = re.compile(rb"#[ \t]*define[ \t]+__has_\w+\(")
type EdgeKey = tuple[str, str, str, str, str]
type Span = tuple[int, int, int, int]


class UnitFacts(BaseModel):
    modules: dict[str, PropertyDict]
    nodes: list[tuple[str, str, PropertyDict, bool]]
    edges: set[EdgeKey]
    includes: set[tuple[str, str, int, int, str, str]]
    macros: dict[str, set[str]]
    uses: set[tuple[str, Span, str, str]]
    expansions: set[tuple[str, int, str, str, int]]
    definitions: dict[str, set[Declaration]]
    invocations: set[Invocation]


class _Lookups(BaseModel):
    """Every header a unit looks for and every folder it may lie in. One that
    appears in a folder searched before is a change no included file shows
    (PR #4232 review)."""

    folders: list[str]
    names: list[str]
    found: str


class _Entry(BaseModel):
    signature: str
    inputs: dict[str, str]
    lookups: _Lookups
    facts: UnitFacts


class _Input(NamedTuple):
    digest: str
    names: frozenset[str]
    # Whether each of its lookups names its header.
    named: bool


class UnitKey(NamedTuple):
    file: Path
    source: str
    digest: str
    folders: frozenset[str]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _read_input(content: bytes) -> _Input:
    stand_ins = {define.end() for define in _STAND_IN.finditer(content)}
    asked = [
        question["name"]
        for question in _ASKED.finditer(content)
        if question.end("call") not in stand_ins
    ]
    included = [include[1] for include in _INCLUDED.finditer(content)]
    return _Input(
        hashlib.sha256(content).hexdigest(),
        frozenset(os.fsdecode(name) for name in (*included, *asked) if name),
        all(asked),
    )


def _search_folders(args: list[str]) -> frozenset[str]:
    """The folders a compile command and the environment name for headers."""
    base = ""
    if args and args[0] == fc.CLANG_WORKING_DIRECTORY_FLAG:
        base = args[1]
    folders = [
        folder
        for variable in _SEARCH_PATHS
        for folder in os.environ.get(variable, "").split(os.pathsep)
    ]
    for number, arg in enumerate(args):
        if option := _SEARCH_OPTION.fullmatch(arg):
            joined = option["folder"]
            folders += [joined] if joined else args[number + 1 : number + 2]
    return frozenset(os.path.join(base, folder) for folder in folders if folder)


def _folders_of(headers: set[str], names: frozenset[str]) -> set[str]:
    """The folders headers were found in, a built-in one among them: `<a/b.h>`
    read from `/usr/include/a/b.h` was looked up in `/usr/include`."""
    folders = {os.path.dirname(header) for header in headers}
    for header in headers:
        folder, tail = os.path.split(header)
        name = tail
        while tail:
            if name in names:
                folders.add(folder)
            folder, tail = os.path.split(folder)
            name = f"{tail}/{name}"
    return folders


class UnitCache:
    def __init__(self, state: Path, fingerprint: str, modules: dict[str, str]) -> None:
        self.directory = state / _UNIT_DIR
        self.inputs: dict[str, _Input] = {}
        self._there: dict[str, bool] = {}
        env = [os.environ.get(key) for key in _ENVIRONMENT]
        try:
            version = metadata.version("libclang")
        except metadata.PackageNotFoundError:
            version = ""
        self.signature = _hash(
            json.dumps((fingerprint, version, env, modules), sort_keys=True)
        )

    def _input(self, source: str) -> _Input:
        if source not in self.inputs:
            path = Path(source)
            if not is_regular_file(path):
                raise FileNotFoundError(source)
            self.inputs[source] = _read_input(path.read_bytes())
        return self.inputs[source]

    def _found(self, folders: list[str], names: list[str]) -> str:
        """Which of the headers are in which of the folders now."""
        found: list[str] = []
        for folder in folders:
            for name in names:
                path = os.path.join(folder, name)
                if (there := self._there.get(path)) is None:
                    there = self._there[path] = os.path.isfile(path)
                if there:
                    found.append(path)
        return _hash(json.dumps(found))

    def key(self, source: str, args: list[str]) -> UnitKey | None:
        # A response file is itself a set of compiler inputs. Leave these
        # commands uncached until the driver has expanded it for us.
        if any(arg.startswith("@") for arg in args):
            return None
        try:
            digest = self._input(source).digest
        except OSError:
            return None
        slot = _hash(json.dumps((source, args)))
        return UnitKey(self.directory / slot, source, digest, _search_folders(args))

    def read(self, key: UnitKey) -> UnitFacts | None:
        if not is_regular_file(key.file):
            return None
        try:
            entry = _Entry.model_validate_json(key.file.read_bytes())
            if (
                entry.signature != self.signature
                or entry.inputs.get(key.source) != key.digest
            ):
                return None
            if any(
                self._input(path).digest != digest
                for path, digest in entry.inputs.items()
            ):
                return None
            lookups = entry.lookups
            if self._found(lookups.folders, lookups.names) != lookups.found:
                return None
        except (OSError, ValidationError):
            return None
        return entry.facts

    def write(self, key: UnitKey, headers: set[str], facts: UnitFacts) -> None:
        pending: Path | None = None
        try:
            read = {path: self._input(path) for path in headers | {key.source}}
            if not all(source.named for source in read.values()):
                return
            names = frozenset().union(*(source.names for source in read.values()))
            folders = sorted(key.folders | _folders_of(set(read), names))
            looked_up = sorted(names)
            entry = _Entry(
                signature=self.signature,
                inputs={path: source.digest for path, source in read.items()},
                lookups=_Lookups(
                    folders=folders,
                    names=looked_up,
                    found=self._found(folders, looked_up),
                ),
                facts=facts,
            )
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as f:
                pending = Path(f.name)
                f.write(entry.model_dump_json().encode())
            pending.replace(key.file)
        except OSError:
            # A read-only checkout state or disappearing header costs a parse.
            if pending is not None:
                with suppress(OSError):
                    pending.unlink(missing_ok=True)
