"""Cache the inputs to the cross-unit join, before resolving declarations."""

import hashlib
import json
import os
import tempfile
from contextlib import suppress
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ValidationError

from ...types_defs import PropertyDict
from ...utils.path_utils import is_regular_file
from ..cpp_calls import Declaration, Invocation

_UNIT_DIR = "cpp-units"
_ENVIRONMENT = ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "SDKROOT", "INCLUDE")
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
    definitions: dict[str, Declaration]
    invocations: set[Invocation]


class _Entry(BaseModel):
    signature: str
    inputs: dict[str, str]
    facts: UnitFacts


class UnitKey(NamedTuple):
    file: Path
    source: str
    digest: str


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class UnitCache:
    def __init__(self, state: Path, fingerprint: str, modules: dict[str, str]) -> None:
        self.directory = state / _UNIT_DIR
        self.digests: dict[str, str] = {}
        env = [os.environ.get(key) for key in _ENVIRONMENT]
        try:
            version = metadata.version("libclang")
        except metadata.PackageNotFoundError:
            version = ""
        self.signature = _hash(
            json.dumps((fingerprint, version, env, modules), sort_keys=True)
        )

    def _digest(self, source: str) -> str:
        if source not in self.digests:
            path = Path(source)
            if not is_regular_file(path):
                raise FileNotFoundError(source)
            with path.open("rb") as stream:
                self.digests[source] = hashlib.file_digest(stream, "sha256").hexdigest()
        return self.digests[source]

    def key(self, source: str, args: list[str]) -> UnitKey | None:
        # A response file is itself a set of compiler inputs. Leave these
        # commands uncached until the driver has expanded it for us.
        if any(arg.startswith("@") for arg in args):
            return None
        try:
            digest = self._digest(source)
        except OSError:
            return None
        slot = _hash(json.dumps((source, args)))
        return UnitKey(self.directory / slot, source, digest)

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
            if any(self._digest(path) != value for path, value in entry.inputs.items()):
                return None
        except (OSError, ValidationError):
            return None
        return entry.facts

    def write(self, key: UnitKey, headers: set[str], facts: UnitFacts) -> None:
        pending: Path | None = None
        try:
            inputs = {path: self._digest(path) for path in headers}
            inputs[key.source] = key.digest
            entry = _Entry(signature=self.signature, inputs=inputs, facts=facts)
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
