import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs
from .. import engine_frame
from ..engine_frame import ContainedRow, RelationshipRow
from ..language_spec import LANGUAGE_SPECS
from ..services import IngestorProtocol
from ..types_defs import LanguageQueries, NodeIdentifier
from ..utils.path_utils import cached_resolve_posix


class StructureSummary(NamedTuple):
    packages: int
    folders: int


def _row_path(row: ContainedRow) -> str | None:
    for key, value in row.node.properties:
        if key == cs.KEY_PATH:
            return value
    return None


class StructureProcessor:
    __slots__ = (
        "ingestor",
        "repo_path",
        "project_name",
        "queries",
        "structural_elements",
        "unignore_paths",
        "exclude_paths",
        "frame_elements",
        "file_rows",
    )

    def __init__(
        self,
        ingestor: IngestorProtocol,
        repo_path: Path,
        project_name: str,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        unignore_paths: frozenset[str] | None = None,
        exclude_paths: frozenset[str] | None = None,
    ):
        self.ingestor = ingestor
        self.repo_path = repo_path
        self.project_name = project_name
        self.queries = queries
        self.structural_elements: dict[Path, str | None] = {}
        self.unignore_paths = unignore_paths
        self.exclude_paths = exclude_paths
        # The frame's map from the last structure derivation, which its File
        # rows read (engine_frame.py).
        self.frame_elements: tuple[tuple[str, str | None], ...] | None = None
        # The File rows a run built for the files it is indexing, each
        # written as its file is processed.
        self.file_rows: dict[Path, ContainedRow] = {}

    @staticmethod
    def package_indicator_names() -> set[str]:
        """Filenames whose presence makes a directory a package.

        Package detection needs only the static language specs, never a
        loaded grammar; iterating `self.queries.values()` would force every
        lazy grammar to load (issue #68).

        A method rather than an inline set because `reingest` needs the same
        answer to decide whether an edited file could have changed a
        directory's kind (issue #1798), and two copies of this would drift
        the moment a language added an indicator.
        """
        names: set[str] = set()
        for lang_config in LANGUAGE_SPECS.values():
            names.update(lang_config.package_indicators)
        return names

    def is_package_dir(self, directory: Path) -> bool:
        """Whether this directory has a package indicator ON DISK, right now.

        Pure: reads the filesystem and writes nothing. `identify_structure`
        answers the same question but EMITS the Package/Folder nodes as a
        side effect, which a read-only prologue must not do -- an aborted
        scoped re-ingest that had already emitted one left the graph holding
        two container nodes for one directory while reporting that nothing
        changed (greptile-local, issue #1798).
        """
        return self._has_package_indicator(directory, self.package_indicator_names())

    @staticmethod
    def _has_package_indicator(directory: Path, indicators: Iterable[str]) -> bool:
        """Whether any of these indicator files is in the directory.

        `os.path.exists`, never `Path.exists`: on Python 3.12 and 3.13 the
        latter raised PermissionError for a directory the walk lists but
        may not enter (mode 000), which ended the whole run. Python 3.14 and
        `os.path.exists` read that as absent, so such a directory is a
        Folder on every version (issue #3748).
        """
        return any(os.path.exists(directory / indicator) for indicator in indicators)

    def _elements_for_frame(self) -> tuple[tuple[str, str | None], ...]:
        if self.frame_elements is not None:
            return self.frame_elements
        return tuple(
            (key.as_posix(), qn) for key, qn in self.structural_elements.items()
        )

    def _get_parent_identifier(
        self, parent_rel_path: Path, parent_container_qn: str | None
    ) -> NodeIdentifier:
        if parent_rel_path == Path(cs.PATH_CURRENT_DIR):
            return (cs.NodeLabel.PROJECT, cs.KEY_NAME, self.project_name)
        if parent_container_qn:
            return (cs.NodeLabel.PACKAGE, cs.KEY_QUALIFIED_NAME, parent_container_qn)
        return (
            cs.NodeLabel.FOLDER,
            cs.KEY_ABSOLUTE_PATH,
            cached_resolve_posix(self.repo_path / parent_rel_path),
        )

    def _rebind_scoped_row(
        self, row: ContainedRow, kept_keys: set[str]
    ) -> ContainedRow:
        rel = _row_path(row)
        if rel is None or rel == cs.PATH_CURRENT_DIR:
            return row
        parent_rel = Path(rel).parent
        if (
            parent_rel == Path(cs.PATH_CURRENT_DIR)
            or parent_rel.as_posix() in kept_keys
            or parent_rel not in self.structural_elements
        ):
            return row
        start = self._get_parent_identifier(
            parent_rel, self.structural_elements[parent_rel]
        )
        if start == row.relationship.start:
            return row
        return ContainedRow(
            node=row.node,
            relationship=RelationshipRow(
                start=start,
                rel_type=row.relationship.rel_type,
                end=row.relationship.end,
            ),
        )

    def _write(self, row: ContainedRow) -> None:
        """Write a node, then the edge from what contains it."""
        self.ingestor.ensure_node_batch(row.node.label, dict(row.node.properties))
        relationship = row.relationship
        self.ingestor.ensure_relationship_batch(
            relationship.start, relationship.rel_type, relationship.end
        )

    def identify_structure(
        self, only: set[str] | None = None, *, emit: bool = True
    ) -> StructureSummary:
        """Derive every directory's kind in the Rust frame (#3766), emitting
        Package and Folder nodes.

        `only` restricts updates and emission to the given repo-relative
        directories (and the repo root, which every parent lookup needs).
        A scoped re-ingest uses it so unrelated directories on disk do not
        gain duplicate container nodes (Greptile, PR #1835).

        `emit=False` populates `structural_elements` and writes NOTHING
        (issue #1872).

        Returns how many packages and folders it derived, which a full run
        reports in place of one line per directory (issue #2398).
        """
        self.file_rows.clear()
        package_indicators = self.package_indicator_names()
        found = engine_frame.require_structure(
            self.repo_path,
            self.project_name,
            package_indicators,
            self.exclude_paths,
            self.unignore_paths,
        )
        if only is None:
            # The whole map is re-derived, so it holds only what this walk
            # admits (#2884).
            self.structural_elements.clear()
            self.structural_elements.update(
                (Path(key), qn) for key, qn in found.elements
            )
            self.frame_elements = found.elements
            rows = list(found.rows)
        else:
            kept_keys = {cs.PATH_CURRENT_DIR, *only}
            self.structural_elements.update(
                (Path(key), qn) for key, qn in found.elements if key in kept_keys
            )
            self.frame_elements = tuple(
                (key.as_posix(), qn) for key, qn in self.structural_elements.items()
            )
            rows = [
                self._rebind_scoped_row(row, kept_keys)
                for row in found.rows
                if _row_path(row) in kept_keys
            ]
        if emit:
            for row in rows:
                self._write(row)
        return StructureSummary(
            packages=sum(row.node.label == cs.NodeLabel.PACKAGE for row in rows),
            folders=sum(row.node.label == cs.NodeLabel.FOLDER for row in rows),
        )

    def process_generic_file(self, file_path: Path, file_name: str) -> None:
        """Write the file's File node and its parent containment edge from the
        Rust frame (#3766)."""
        row = self.file_rows.pop(file_path, None)
        if row is None:
            (row,) = engine_frame.require_file_rows(
                self.repo_path,
                self.project_name,
                self._elements_for_frame(),
                [file_path],
            )
        if row is None:
            # Surface the same path error a bad path raises (outside repo_path
            # or an unresolvable link loop).
            file_path.relative_to(self.repo_path)
            file_path.parent.resolve()
            raise ValueError(f"Cannot derive File row for {file_path}")
        self._write(row)

    def settle_file_rows(self, paths: Sequence[Path]) -> None:
        """Build the File rows of the files a run is about to index in the
        Rust frame (#3766), for `process_generic_file` to write as each file
        is processed."""
        self.file_rows.clear()
        rows = engine_frame.require_file_rows(
            self.repo_path,
            self.project_name,
            self._elements_for_frame(),
            paths,
        )
        self.file_rows.update(
            (path, row)
            for path, row in zip(paths, rows, strict=True)
            if row is not None
        )
