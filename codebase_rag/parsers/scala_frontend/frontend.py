"""Select existing SemanticDB outputs without following paths from the wire."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

from google.protobuf.message import DecodeError
from loguru import logger

from ... import constants as cs
from ... import logs as ls
from ...config import settings
from ...utils.path_utils import (
    is_regular_file,
    is_symlink_entry,
    is_utf8_name,
    walk_eligible_files,
    walk_tree,
)

if TYPE_CHECKING:
    from codec import semanticdb_pb2 as pb

    from ..frontends.protocol import SemanticFacts

_SUFFIX = ".semanticdb"
_V4 = 4
_SCALA = 1
_MAX_BYTES = 64 * 1024 * 1024


def output_root(repo: Path) -> Path | None:
    configured = settings.SCALA_SEMANTICDB_ROOT
    if configured is None:
        return None
    try:
        root = repo / configured.expanduser()
    except (OSError, RuntimeError):
        return None
    return root if root.is_dir() and not is_symlink_entry(root) else None


def _outputs(root: Path) -> Iterator[Path]:
    for folder, dirs, files in walk_tree(root):
        dirs[:] = sorted(
            d
            for d in dirs
            if is_utf8_name(d) and not is_symlink_entry(Path(folder) / d)
        )
        for name in sorted(files):
            if name.endswith(_SUFFIX) and is_utf8_name(name):
                path = Path(folder) / name
                if is_regular_file(path) and not is_symlink_entry(path):
                    yield path


def scala_fingerprint(repo: Path | None) -> Iterator[str]:
    if settings.SCALA_SEMANTICDB_ROOT is None:
        return
    yield cs.SETTING_SCALA_SEMANTICDB_ROOT
    if repo is None or (root := output_root(repo)) is None:
        return
    for path in _outputs(root):
        try:
            if path.stat().st_size > _MAX_BYTES:
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            continue
        yield f"{path.relative_to(root).as_posix()}={digest}"


def _selected(repo_path: Path, files: Sequence[Path]) -> dict[str, Path]:
    repo = repo_path.resolve()
    selected: dict[str, Path] = {}
    for file in files or [
        Path(rel)
        for _, name, rel in walk_eligible_files(repo)
        if name.endswith(cs.SCALA_EXTENSIONS)
    ]:
        rel = file.relative_to(repo_path) if file.is_relative_to(repo_path) else file
        path = repo / rel
        if path.suffix not in cs.SCALA_EXTENSIONS or not path.is_relative_to(repo):
            continue
        if is_regular_file(path) and path.resolve() == path:
            selected[path.relative_to(repo).as_posix()] = path
    return selected


def _matches(doc: pb.TextDocument, source: bytes) -> bool:
    # SemanticDB4 can omit the source, in which case its checksum is the
    # only evidence the offsets still describe this working tree.
    if doc.text:
        return doc.text.encode() == source
    return (
        bool(doc.md5)
        and hashlib.md5(source, usedforsecurity=False).hexdigest() == doc.md5.lower()
    )


def _documents(
    root: Path, selected: dict[str, Path]
) -> dict[str, tuple[pb.TextDocument, bytes]]:
    documents: dict[str, tuple[pb.TextDocument, bytes]] = {}
    conflicts: set[str] = set()
    for path in _outputs(root):
        for doc in _payload(path):
            name = unquote(doc.uri)
            if (
                doc.schema != _V4
                or doc.language != _SCALA
                or name not in selected
                or name in conflicts
            ):
                continue
            data = _source(selected[name])
            if data is None or not _matches(doc, data):
                continue
            if name in documents and documents[name][0] != doc:
                # Multiple build targets disagree. Neither gets precedence.
                conflicts.add(name)
                del documents[name]
                continue
            documents[name] = doc, data
    return documents


def _payload(path: Path) -> Sequence[pb.TextDocument]:
    from codec import semanticdb_pb2 as pb

    try:
        if path.stat().st_size > _MAX_BYTES:
            return ()
        return pb.TextDocuments.FromString(path.read_bytes()).documents
    except (OSError, DecodeError) as exc:
        logger.warning(ls.SCALA_SEMANTICDB_FAILED, path=path, error=exc)
        return ()


def _source(path: Path) -> bytes | None:
    try:
        data = path.read_bytes()
        data.decode()
    except (OSError, UnicodeError) as exc:
        logger.warning(ls.SCALA_SEMANTICDB_FAILED, path=path, error=exc)
        return None
    return data


def analyze(repo_path: Path, files: Sequence[Path]) -> SemanticFacts:
    from ..frontends.protocol import SemanticFacts
    from .symbols import facts_for

    if settings.SCALA_SEMANTICDB_ROOT is None:
        return SemanticFacts()
    root = output_root(repo_path)
    if root is None:
        logger.warning(
            "No Scala SemanticDB output at {path}. Using tree-sitter.",
            path=settings.SCALA_SEMANTICDB_ROOT,
        )
        return SemanticFacts()
    selected = _selected(repo_path, files)
    if not selected:
        return SemanticFacts()
    return facts_for(_documents(root, selected), frozenset(selected))
