"""Write a graph export to disk as JSON, a page at a time."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING

from . import constants as cs
from .types_defs import GraphMetadata

if TYPE_CHECKING:
    from .services.graph_service import MemgraphIngestor


def _stream_rows(f: IO[str], rows: Iterable[dict]) -> int:
    """Write *rows* as compact JSON array elements; return how many there were."""
    count = 0
    for row in rows:
        if count:
            f.write(", ")
        f.write(json.dumps(row, ensure_ascii=False))
        count += 1
    return count


def write_graph_json(
    ingestor: MemgraphIngestor, output_path: Path, project_names: Sequence[str]
) -> GraphMetadata:
    """Write the export one id-range page at a time (issue #3149).

    A finished export replaces the file in one step, so a failed or a second
    export never leaves half of one behind. What is no regular file (a pipe,
    `/dev/stdout`) cannot be replaced and is written straight to.
    """
    try:
        target = output_path.stat().st_mode
    except FileNotFoundError:
        umask = os.umask(0o077)
        os.umask(umask)
        target_mode = 0o666 & ~umask
    else:
        if not stat.S_ISREG(target):
            # By the path as given: `/dev/stdout` leads to a pipe that has no
            # path of its own to resolve to.
            with open(output_path, "w", encoding=cs.ENCODING_UTF8) as f:
                return _write_graph_rows(f, ingestor, project_names)
        target_mode = stat.S_IMODE(target)
    # The file a symbolic link names is what an export writes, not the link.
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=".cgr-export-",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=cs.ENCODING_UTF8) as f:
            metadata = _write_graph_rows(f, ingestor, project_names)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return metadata


def _write_graph_rows(
    f: IO[str], ingestor: MemgraphIngestor, project_names: Sequence[str]
) -> GraphMetadata:
    """The export's JSON, in the shape ``graph_loader`` and the SDK snippet read
    ({"nodes": [...], "relationships": [...], "metadata": {...}}).

    The rows stream from the ingestor in bounded pages instead of being
    collected in memory first, and the metadata, whose totals are only known
    once every row is written, closes the object.
    """
    f.write('{"nodes": [')
    total_nodes = _stream_rows(f, ingestor.iter_export_nodes(project_names))
    f.write('], "relationships": [')
    total_relationships = _stream_rows(
        f, ingestor.iter_export_relationships(project_names)
    )
    metadata = ingestor.export_graph_metadata(
        project_names, total_nodes, total_relationships
    )
    f.write('], "metadata": ')
    f.write(json.dumps(metadata, ensure_ascii=False))
    f.write("}")
    return metadata
