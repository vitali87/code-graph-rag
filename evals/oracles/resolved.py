"""Compiler declarations and directed edges for the resolved metrics (#1190)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal, NamedTuple

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from codebase_rag.utils.path_utils import walk_eligible_files

from .. import constants as ec
from .. import logs as ls
from ..constants import ResolvedLanguage as Language
from ..ignore_rules import ignore_rules
from . import csharp_oracle
from ._common import (
    OracleUnavailable,
    ensure_node_deps,
    node_oracle_skip_reason,
    reason_stderr,
)

_ROOT = Path(__file__).parent
_SUFFIXES = {
    Language.JAVA: (ec.JAVA_SUFFIX,),
    Language.GO: (ec.GO_SUFFIX,),
    Language.TYPESCRIPT: ec.TS_SUFFIXES,
    Language.CSHARP: (ec.CS_SUFFIX,),
}
_GO_MOD = "go.mod"
_GO_MOD_READONLY = "-mod=readonly"
_GO_WORK = "GOWORK"
_OFF = "off"
type Relation = Literal["INHERITS", "IMPLEMENTS", "OVERRIDES", "CALLS"]


class Declaration(NamedTuple):
    file: str
    line: PositiveInt
    column: NonNegativeInt
    name: str
    qualified: str

    @property
    def key(self) -> str:
        return f"{self.file}:{self.line}:{self.column}"

    @property
    def identity(self) -> str:
        # Compiler names need the declaration position too. TypeScript
        # overload signatures share a fully qualified name.
        return f"{self.qualified} ({self.key})"


class ResolvedFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    files: frozenset[str] = Field(min_length=1)
    declarations: list[Declaration]
    imports: set[tuple[str, str, bool]]
    edges: set[tuple[Relation, str, str]]
    flow_scopes: frozenset[str] = frozenset()
    flows: set[tuple[str, str]] = Field(default_factory=set)

    def check(self, selected: set[str]) -> None:
        keys = {d.key for d in self.declarations}
        if (
            not self.files <= selected
            or len(keys) != len(self.declarations)
            or any(
                d.file not in self.files or not d.name or not d.qualified
                for d in self.declarations
            )
            or any(src not in self.files or not dep for src, dep, _ in self.imports)
            or any(a not in keys or b not in keys for _, a, b in self.edges)
            or not self.flow_scopes <= keys
            or any(scope not in self.flow_scopes for scope, _ in self.flows)
        ):
            raise OracleUnavailable(ls.RESOLVED_INVALID_REFERENCES)


def _require(binary: str) -> str:
    if path := shutil.which(binary):
        return path
    raise OracleUnavailable(ls.RESOLVED_MISSING.format(binary=binary))


def _command(language: Language, root: Path) -> tuple[list[str], Path]:
    if language == Language.GO:
        if not (root / _GO_MOD).is_file():
            raise OracleUnavailable(ls.RESOLVED_GO_MODULE)
        return [
            _require(ec.GO_BIN),
            ec.GO_RUN,
            _GO_MOD_READONLY,
            ".",
        ], _ROOT / ec.RESOLVED_GO
    if language == Language.JAVA:
        return [
            _require(ec.JAVA_BIN),
            str(_ROOT / ec.JAVA_ORACLE_DIRNAME / ec.RESOLVED_JAVA),
        ], _ROOT
    if language == Language.CSHARP:
        binary = _require(ec.DOTNET_BIN)
        if reason := csharp_oracle.csharp_oracle_skip_reason():
            raise OracleUnavailable(reason)
        if not csharp_oracle._ensure_built(binary):
            raise OracleUnavailable(
                ls.RESOLVED_MISSING.format(binary=ec.CSHARP_ORACLE_DLL)
            )
        return [binary, str(csharp_oracle._DLL)], _ROOT
    node = _require(ec.NODE_BIN)
    directory = _ROOT / ec.TS_ORACLE_DIRNAME
    ensure_node_deps(directory)
    if reason := node_oracle_skip_reason(directory):
        raise OracleUnavailable(reason)
    return [node, str(directory / ec.RESOLVED_TS)], directory


def run_compiler(root: Path, language: Language) -> ResolvedFacts:
    root = root.resolve()
    selected = {
        rel
        for _, name, rel in walk_eligible_files(root, *ignore_rules(root))
        if name.endswith(_SUFFIXES[language])
    }
    if not selected:
        raise OracleUnavailable(
            ls.RESOLVED_NO_FILES.format(language=language, target=root)
        )
    if any("\n" in path or "\r" in path for path in selected):
        raise OracleUnavailable(ls.RESOLVED_INVALID_REFERENCES)
    try:
        args, cwd = _command(language, root)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / ec.RESOLVED_MANIFEST
            manifest.write_bytes(("\n".join(sorted(selected)) + "\n").encode())
            response = subprocess.run(
                [*args, str(root), str(manifest)],
                cwd=cwd,
                env={**os.environ, _GO_WORK: _OFF, **csharp_oracle._DOTNET_ENV},
                timeout=ec.RESOLVED_TIMEOUT_S,
                capture_output=True,
                check=True,
            )
        facts = ResolvedFacts.model_validate_json(response.stdout)
        facts.check(selected)
    except subprocess.CalledProcessError as exc:
        output = exc.stderr or exc.stdout
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        raise OracleUnavailable(
            ls.RESOLVED_INVALID.format(
                language=language, error=reason_stderr(output or str(exc))
            )
        ) from exc
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        raise OracleUnavailable(
            ls.RESOLVED_INVALID.format(language=language, error=exc)
        ) from exc
    logger.info(
        ls.RESOLVED_FILES,
        language=language,
        checked=len(facts.files),
        selected=len(selected),
        symbols=len(facts.declarations),
        flows=len(facts.flow_scopes),
    )
    return facts
