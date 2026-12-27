# Structural search/replace over the project using ast-grep patterns (#415).
# Purely additive: no graph, parser, or index dependency. Language is chosen
# per file from its extension, structural-tier languages (Ruby, Kotlin, ...)
# included; a language ast-grep has no grammar for (SQL) is skipped.
# Metavariables in a rewrite are interpolated here because ast-grep's
# node.replace() does not substitute them.
from __future__ import annotations

import difflib
import os
import re
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from .. import constants as cs
from .. import logs as ls
from .. import tool_errors as te
from ..config import load_ignore_patterns
from ..editing.transaction import TransactionConflict, TransactionError, repo_write_lock
from ..language_spec import get_language_for_extension, parser_extension
from ..sensitive_paths import is_git_internal
from ..types_defs import StructuralReplaceChange, StructuralSearchMatch
from ..utils.path_utils import is_regular_file, is_symlink_entry, should_skip_path
from ..utils.source_encoding import (
    SourceEncodingError,
    decode_for_edit,
    encode_for_edit,
)

if TYPE_CHECKING:
    from ast_grep_py import SgNode


@cache
def _structural_tier_ids() -> dict[str, str]:
    """File extension -> ast-grep id for each structural-tier language.

    Ruby, Kotlin, Swift, Elixir, Haskell, Solidity, Bash and Nix have no
    SupportedLanguage, only a pattern config naming its ast-grep grammar;
    leaving them out refused them by name and skipped their files (issue
    #2783). Empty when the configs cannot be loaded.
    """
    from ..parsers.ast_grep_tier import grammar_available, load_pattern_configs
    from ..parsers.legacy.model import NAMES as LEGACY_READERS

    try:
        configs = load_pattern_configs()
    except Exception:  # noqa: BLE001
        return {}
    return {
        extension: config.ast_grep_id
        for extension, config in configs.items()
        if config.ast_grep_id not in LEGACY_READERS
        and grammar_available(config.ast_grep_id)
    }


def _ast_grep_lang_ids() -> frozenset[str]:
    # ast-grep's own language ids (e.g. "csharp"), accepted alongside the
    # repo's SupportedLanguage values (e.g. "c_sharp") so either spelling
    # selects C#; a structural-tier language's name is its id.
    return frozenset(cs.AST_GREP_LANGUAGES.values()) | frozenset(
        _structural_tier_ids().values()
    )


def _deepest_cause(error: str) -> str:
    """The last numbered cause of an ast-grep error, or its first line.

    `cannot get matcher` is all the first line says; the cause that names
    the problem (`No AST root is detected`, a standalone `$$$`) sits at the
    end of the chain, above a backtrace no agent can act on (issue #3244).
    """
    chain = error.split("Stack backtrace:", 1)[0]
    causes = [
        match.group("cause")
        for line in chain.splitlines()
        if (match := cs.AST_GREP_CAUSE.match(line))
    ]
    return causes[-1] if causes else chain.strip().split("\n", 1)[0]


def format_skipped_files(output: str, skipped: list[str]) -> str:
    """Append a skipped-undecodable-files note when any file was skipped."""
    if not skipped:
        return output
    notes = "\n".join(f"- {note}" for note in skipped)
    return f"{output}\n\n{'Skipped undecodable file(s):'}\n{notes}"


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    """Replace `path` via a unique sibling temp file, preserving permissions."""
    try:
        mode = path.stat().st_mode & cs.EDIT_MODE_MASK
    except OSError:
        mode = None
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=cs.TMP_EXTENSION,
    )
    temp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        if mode is not None:
            os.chmod(temp_path, mode)
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _verify_planned_unchanged(
    project_root: Path,
    planned: list[tuple[Path, str, bytes, bytes]],
) -> None:
    for abs_path, rel, raw, _encoded in planned:
        if is_symlink_entry(abs_path) or not is_regular_file(abs_path):
            raise TransactionConflict(cs.EDIT_CONFLICT.format(path=rel))
        resolved = abs_path.resolve()
        if not resolved.is_relative_to(project_root):
            raise TransactionError(
                ls.FILE_OUTSIDE_ROOT.format(action=cs.FileAction.EDIT)
            )
        if is_git_internal(resolved, project_root):
            raise TransactionError(te.GIT_INTERNAL_WRITE_REFUSED.format(path=rel))
        try:
            current = abs_path.read_bytes()
        except OSError as exc:
            raise TransactionConflict(cs.EDIT_CONFLICT.format(path=rel)) from exc
        if current != raw:
            raise TransactionConflict(cs.EDIT_CONFLICT.format(path=rel))


def _rollback_applied_writes(
    applied: list[tuple[Path, str, bytes, bytes]],
) -> list[str]:
    """Restore each written file only when disk still holds the bytes we wrote."""
    conflicts: list[str] = []
    for abs_path, rel, raw, encoded in reversed(applied):
        try:
            if is_symlink_entry(abs_path) or not is_regular_file(abs_path):
                conflicts.append(rel)
                continue
            if abs_path.read_bytes() != encoded:
                conflicts.append(rel)
                logger.warning(
                    ls.EDIT_TX_RESTORE_FAILED,
                    path=rel,
                    error="concurrent modification detected during rollback",
                )
                continue
            _atomic_write_bytes(abs_path, raw)
        except OSError as restore_error:
            conflicts.append(rel)
            logger.error(ls.EDIT_TX_RESTORE_FAILED, path=rel, error=restore_error)
    return conflicts


def _commit_planned_writes(
    project_root: Path,
    planned: list[tuple[Path, str, bytes, bytes]],
) -> None:
    """Verify every planned file still matches disk, then replace atomically."""
    with repo_write_lock(project_root):
        _verify_planned_unchanged(project_root, planned)
        applied: list[tuple[Path, str, bytes, bytes]] = []
        try:
            for entry in planned:
                _verify_planned_unchanged(project_root, [entry])
                abs_path, rel, raw, encoded = entry
                _atomic_write_bytes(abs_path, encoded)
                applied.append((abs_path, rel, raw, encoded))
        except Exception as write_exc:
            conflicts = _rollback_applied_writes(applied)
            if conflicts:
                raise TransactionConflict(
                    f"Write failed ({write_exc}); rollback skipped concurrently modified file(s): {cs.SEPARATOR_COMMA_SPACE.join(conflicts)}"
                ) from write_exc
            raise


class AstGrepService:
    __slots__ = ("project_root", "exclude_paths", "unignore_paths")

    def __init__(self, project_root: str = ".") -> None:
        self.project_root = Path(project_root).resolve()
        # honour the same .gitignore/.cgrignore scope as graph ingestion, so
        # a rewrite never touches paths the repo excludes from indexing.
        patterns = load_ignore_patterns(self.project_root)
        self.exclude_paths = patterns.exclude
        self.unignore_paths = patterns.unignore

    def _resolve_language(self, language: str) -> str:
        try:
            supported = cs.SupportedLanguage(language)
        except ValueError:
            supported = None
        if supported is not None:
            ast_grep_lang = cs.AST_GREP_LANGUAGES.get(supported)
            if ast_grep_lang is not None:
                return ast_grep_lang
        # also accept ast-grep's own ids directly (e.g. "csharp" as well as the
        # repo's "c_sharp"), which callers and the tool descriptions use.
        if language in _ast_grep_lang_ids():
            return language
        raise ValueError(
            "Unknown or unsupported language '{language}'. Supported: {supported}".format(
                language=language,
                supported=", ".join(sorted(_ast_grep_lang_ids())),
            )
        )

    def _classify_file(
        self, abs_path: Path, wanted: str | None
    ) -> tuple[str, str] | None:
        # (rel_posix, ast_grep_lang) if the file is one ast-grep can parse
        # and passes the ignore rules / language filter, else None.
        # The same symlink rule as graph ingestion (issue #2451): a linked
        # file was searched twice and rewritten through the link twice. And
        # the same rule for a named pipe, whose read blocks until something
        # writes to it (issue #3737).
        if (
            is_symlink_entry(abs_path)
            or not is_regular_file(abs_path)
            or should_skip_path(
                abs_path,
                self.project_root,
                exclude_paths=self.exclude_paths,
                unignore_paths=self.unignore_paths,
                is_file=True,
            )
        ):
            return None
        extension = parser_extension(abs_path)
        lang = get_language_for_extension(extension)
        ast_grep_lang = (
            cs.AST_GREP_LANGUAGES.get(lang)
            if lang is not None
            else _structural_tier_ids().get(extension)
        )
        if ast_grep_lang is None:
            return None
        if wanted is not None and ast_grep_lang != wanted:
            return None
        return abs_path.relative_to(self.project_root).as_posix(), ast_grep_lang

    def _iter_source_files(self, language: str | None) -> list[tuple[Path, str, str]]:
        # (abs_path, rel_posix, ast_grep_lang) for every file ast-grep can
        # parse, honouring the same ignore rules as graph ingestion.
        wanted = self._resolve_language(language) if language else None
        out: list[tuple[Path, str, str]] = []
        for dirpath, dirnames, filenames in os.walk(self.project_root):
            dir_path = Path(dirpath)
            dirnames[:] = [
                d
                for d in dirnames
                if not should_skip_path(
                    dir_path / d,
                    self.project_root,
                    exclude_paths=self.exclude_paths,
                    unignore_paths=self.unignore_paths,
                    is_file=False,
                )
            ]
            for fname in filenames:
                abs_path = dir_path / fname
                classified = self._classify_file(abs_path, wanted)
                if classified is not None:
                    rel, ast_grep_lang = classified
                    out.append((abs_path, rel, ast_grep_lang))
        out.sort(key=lambda item: item[1])
        return out

    @staticmethod
    def _read_with_codec(
        path: Path, rel: str, skipped: list[str] | None = None
    ) -> tuple[str, str, bytes] | None:
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        try:
            text, codec, _errors = decode_for_edit(
                raw, path, allow_surrogateescape=False, display_path=rel
            )
            return text, codec, raw
        except SourceEncodingError as exc:
            logger.warning(f"ast-grep skipped undecodable file {rel}: {exc}")
            if skipped is not None:
                skipped.append(str(exc))
            return None

    @staticmethod
    def _read(path: Path) -> str | None:
        decoded = AstGrepService._read_with_codec(path, str(path))
        return decoded[0] if decoded is not None else None

    @staticmethod
    def _root(source: str, ast_grep_lang: str) -> SgNode:
        from ast_grep_py import SgRoot

        return SgRoot(source, ast_grep_lang).root()

    @staticmethod
    def _find_all(root: SgNode, pattern: str) -> list[SgNode]:
        # ast-grep raises RuntimeError for a matcher-less pattern (empty, "$$$");
        # surface it as ValueError so the tool layer reports it instead of
        # crashing the turn.
        try:
            return root.find_all(pattern=pattern)
        except RuntimeError as exc:
            raise ValueError(
                f"Invalid ast-grep pattern '{pattern}': {_deepest_cause(str(exc))}"
            ) from exc

    def search(
        self,
        pattern: str,
        language: str | None = None,
        max_results: int = cs.AST_GREP_MAX_RESULTS,
        *,
        skipped: list[str] | None = None,
    ) -> list[StructuralSearchMatch]:
        results: list[StructuralSearchMatch] = []
        for abs_path, rel, ast_grep_lang in self._iter_source_files(language):
            decoded = self._read_with_codec(abs_path, rel, skipped)
            if decoded is None:
                continue
            source, _codec, _raw = decoded
            for match in self._find_all(self._root(source, ast_grep_lang), pattern):
                rng = match.range()
                results.append(
                    StructuralSearchMatch(
                        file=rel,
                        line=rng.start.line + 1,
                        column=rng.start.column,
                        end_line=rng.end.line + 1,
                        end_column=rng.end.column,
                        text=match.text(),
                    )
                )
                if len(results) >= max_results:
                    logger.info(cs.AST_GREP_TRUNCATED.format(limit=max_results))
                    return results
        return results

    def _interpolate(self, rewrite: str, match: SgNode, source: str) -> str:
        # $$$NAME -> the source from the first captured node to the last,
        # $NAME -> the single capture. Unknown single metavars are left
        # literal. The captured nodes are the statements or arguments only:
        # joining their texts dropped the newline between two statements,
        # which broke a JS body without semicolons, and the space after each
        # comma (issue #2669).
        def _sub(m: re.Match[str]) -> str:
            multi, single = m.group(1), m.group(2)
            if multi is not None:
                nodes = match.get_multiple_matches(multi)
                if not nodes:
                    return ""
                return source[
                    nodes[0].range().start.index : nodes[-1].range().end.index
                ]
            node = match.get_match(single) if single is not None else None
            return node.text() if node is not None else m.group(0)

        return cs.AST_GREP_METAVAR_RE.sub(_sub, rewrite)

    def _plan_file_replace(
        self,
        file_entry: tuple[Path, str, str],
        pattern: str,
        rewrite: str,
        dry_run: bool,
        skipped: list[str] | None,
    ) -> tuple[bytes, bytes, StructuralReplaceChange] | None:
        abs_path, rel, ast_grep_lang = file_entry
        decoded = self._read_with_codec(abs_path, rel, skipped)
        if decoded is None:
            return None
        source, codec, raw = decoded
        root = self._root(source, ast_grep_lang)
        matches = self._find_all(root, pattern)
        if not matches:
            return None
        edits = [m.replace(self._interpolate(rewrite, m, source)) for m in matches]
        new_source = root.commit_edits(edits)
        if new_source == source:
            return None
        encoded = encode_for_edit(new_source, codec, abs_path, display_path=rel)
        diff = "".join(
            difflib.unified_diff(
                source.splitlines(keepends=True),
                new_source.splitlines(keepends=True),
                fromfile=rel,
                tofile=rel,
            )
        )
        return (
            raw,
            encoded,
            StructuralReplaceChange(
                file=rel,
                matches=len(matches),
                diff=diff,
                applied=not dry_run,
            ),
        )

    def replace(
        self,
        pattern: str,
        rewrite: str,
        language: str | None = None,
        dry_run: bool = True,
        *,
        skipped: list[str] | None = None,
    ) -> list[StructuralReplaceChange]:
        changes: list[StructuralReplaceChange] = []
        planned: list[tuple[Path, str, bytes, bytes]] = []
        for file_entry in self._iter_source_files(language):
            plan = self._plan_file_replace(
                file_entry, pattern, rewrite, dry_run, skipped
            )
            if plan is None:
                continue
            raw, encoded, change = plan
            planned.append((file_entry[0], file_entry[1], raw, encoded))
            changes.append(change)
        if not dry_run and planned:
            _commit_planned_writes(self.project_root, planned)
        return changes
