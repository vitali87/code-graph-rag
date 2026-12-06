"""Graph-native symbol body/definition replacement: `replace_symbol` (issue #3867)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from .. import constants as cs
from .. import graph_query
from ..graph_query import QueryFn
from ..graph_updater import ReingestAborted
from ..parser_loader import load_parsers
from .contract import Expectation, Reingest, measure, verify
from .crud_shared import (
    EDITABLE_LABELS,
    detect_newline,
    find_definition_node,
    import_insertion_edit,
    line_indent,
    outer_definition_node,
    parse_source,
    reindent_block,
    validate_repo_path,
)
from .crud_types import CrudRefused, ReplaceSymbolReport
from .extract_transaction import _commit, _enforce
from .patcher import Patcher
from .transaction import EditTransaction


class SymbolReplacer:
    """Replace an existing symbol definition by qualified name in one transaction."""

    def __init__(
        self,
        repo_root: Path,
        fetch_all: QueryFn,
        project_name: str,
        reingest: Reingest | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.fetch_all = fetch_all
        self.project = project_name
        self.reingest = reingest
        self._parsers = dict(load_parsers()[0])

    def _plan(
        self, qn: str, new_source: str, imports: Sequence[str]
    ) -> tuple[str, Patcher]:
        if not new_source.strip():
            raise CrudRefused(cs.CRUD_EMPTY_SOURCE)
        definition = graph_query.definition(
            self.fetch_all, self.project, qn, self.repo_root
        )
        if not definition["found"] or not definition["path"]:
            raise CrudRefused(cs.EDIT_UNKNOWN_DEFINITION.format(qn=qn))
        label = str(definition["label"] or "")
        if label not in EDITABLE_LABELS:
            raise CrudRefused(cs.CRUD_NOT_EDITABLE.format(qn=qn, label=label))
        path = validate_repo_path(self.repo_root, definition["path"])
        patcher = Patcher(self.repo_root, parsers=self._parsers)
        file_bytes = patcher.source(path)
        language, root = parse_source(path, file_bytes, self._parsers)
        name = definition["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        node = find_definition_node(
            root,
            file_bytes,
            language,
            definition["start_line"] or 1,
            definition["end_line"] or 1,
            name,
        )
        if node is None:
            raise CrudRefused(cs.EDIT_NO_DEFINITION.format(qn=qn, path=path))
        outer = outer_definition_node(node)
        newline = detect_newline(file_bytes)
        indent = line_indent(file_bytes, outer.start_byte)
        line_start = file_bytes.rfind(b"\n", 0, outer.start_byte) + 1
        shares_prefix = bool(file_bytes[line_start : outer.start_byte].strip())
        replace_start = outer.start_byte if shares_prefix else line_start
        formatted = reindent_block(new_source, indent, newline)
        if shares_prefix:
            formatted = formatted.lstrip(" \t")
        replacement = formatted.encode(cs.ENCODING_UTF8)
        if imp_edit := import_insertion_edit(file_bytes, root, imports, newline):
            if imp_edit.end < replace_start or imp_edit.start >= outer.end_byte:
                patcher.replace_span(
                    path, (imp_edit.start, imp_edit.end), imp_edit.text
                )
            elif imp_edit.start == imp_edit.end == replace_start:
                replacement = (
                    imp_edit.text + newline.encode(cs.ENCODING_UTF8) + replacement
                )
        patcher.replace_span(path, (replace_start, outer.end_byte), replacement)
        return path, patcher

    def preview(
        self, qn: str, source: str, imports: Sequence[str] = ()
    ) -> ReplaceSymbolReport:
        path, patcher = self._plan(qn, source, imports)
        tx = EditTransaction(self.repo_root)
        results = patcher.stage_into(tx)
        broken = [k for k, r in results.items() if r.parses is False]
        diff = tx.diff()
        tx.rollback()
        if broken:
            return ReplaceSymbolReport(
                qualified_name=qn,
                path=path,
                applied=False,
                transaction_id="",
                files=(path,),
                diff=diff,
                message=cs.CRUD_REPLACE_PARSE_FAILED.format(files=", ".join(broken)),
            )
        return ReplaceSymbolReport(
            qualified_name=qn,
            path=path,
            applied=False,
            transaction_id="",
            files=(path,),
            diff=diff,
            message=cs.CRUD_REPLACE_PLANNED.format(qn=qn, path=path),
        )

    def apply(
        self,
        qn: str,
        source: str,
        imports: Sequence[str] = (),
        *,
        strict: bool = False,
    ) -> ReplaceSymbolReport:
        path, patcher = self._plan(qn, source, imports)
        outcome, broken = _commit(patcher, self.repo_root, None)
        if broken or outcome is None:
            return ReplaceSymbolReport(
                qualified_name=qn,
                path=path,
                applied=False,
                transaction_id="",
                files=(path,),
                diff="",
                message=cs.CRUD_REPLACE_PARSE_FAILED.format(
                    files=", ".join(broken) or path
                ),
            )
        report = ReplaceSymbolReport(
            qualified_name=qn,
            path=path,
            applied=outcome.applied,
            transaction_id=outcome.transaction_id,
            files=outcome.files,
            diff=outcome.diff,
            message=outcome.message,
        )
        if not (outcome.applied and (reingest := self.reingest) is not None):
            return report
        expectation = Expectation(
            operation=cs.CONTRACT_OP_REPLACE_SYMBOL,
            symbol_count_unchanged=False,
            caller_count_unchanged=False,
            no_unexpected_rename=False,
            no_dangling=True,
            no_new_cycle=True,
            no_new_duplicate=True,
            affected_callers=(qn,),
        )
        if strict:
            enforced = _enforce(
                outcome.files,
                outcome.transaction_id,
                outcome.message,
                expectation,
                self.fetch_all,
                self.project,
                self.repo_root,
                reingest,
                cs.CRUD_REPLACE_CONTRACT_FAILED,
            )
            return report._replace(
                applied=enforced.applied,
                message=enforced.message,
                verdict=enforced.verdict,
                graph_incomplete=enforced.graph_incomplete,
            )
        return self._attach_verdict(
            report, outcome.files, outcome.message, expectation, reingest
        )

    def _attach_verdict(
        self,
        report: ReplaceSymbolReport,
        files: tuple[str, ...],
        message: str,
        expectation: Expectation,
        reingest: Reingest,
    ) -> ReplaceSymbolReport:
        try:
            delta = measure(
                self.fetch_all, self.project, self.repo_root, files, reingest
            )
        except Exception as error:  # noqa: BLE001
            unmeasured = cs.EDIT_CONTRACT_UNMEASURED.format(error=error)
            logger.warning(unmeasured)
            return report._replace(
                message=unmeasured,
                graph_incomplete=not isinstance(error, ValueError | ReingestAborted),
            )
        verdict = verify(expectation, delta)
        return report._replace(message=message, verdict=verdict)
