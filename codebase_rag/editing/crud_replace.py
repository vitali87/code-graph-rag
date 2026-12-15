"""Graph-native symbol body/definition replacement: `replace_symbol` (issue #3867)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .. import constants as cs
from .. import graph_query
from ..graph_query import QueryFn
from ..parser_loader import load_parsers
from .contract import Expectation, Reingest
from .crud_shared import (
    EDITABLE_LABELS,
    CrudEnforcementContext,
    ReplaceImportContext,
    defined_names_in_snippet,
    detect_newline,
    enforce_crud,
    find_definition_node,
    import_insertion_edits,
    line_indent,
    outer_definition_node,
    parse_source,
    reindent_block,
    validate_repo_path,
)
from .crud_types import CrudRefused, ReplaceSymbolReport
from .extract_transaction import _commit
from .patcher import Patcher, SpanEdit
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

    @staticmethod
    def _apply_replace_import_edits(
        patcher: Patcher,
        path: str,
        file_bytes: bytes,
        imp_edits: Sequence[SpanEdit],
        replace_span: tuple[int, int],
        newline: str,
    ) -> tuple[bytes, int]:
        replace_start, outer_end = replace_span
        prefix = b""
        line_shift = 0
        for imp_edit in imp_edits:
            if imp_edit.end < replace_start or imp_edit.start >= outer_end:
                patcher.replace_span(
                    path, (imp_edit.start, imp_edit.end), imp_edit.text
                )
                if imp_edit.end < replace_start:
                    line_shift += imp_edit.text.count(b"\n") - file_bytes[
                        imp_edit.start : imp_edit.end
                    ].count(b"\n")
            elif imp_edit.start == imp_edit.end == replace_start:
                prefix_bytes = imp_edit.text + newline.encode(cs.ENCODING_UTF8)
                line_shift += prefix_bytes.count(b"\n")
                prefix = prefix_bytes + prefix
        return prefix, line_shift

    def _plan(
        self, qn: str, new_source: str, imports: Sequence[str]
    ) -> tuple[str, Patcher, tuple[str, int, int], int, int]:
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
            start_col=definition["start_col"],
        )
        if node is None:
            raise CrudRefused(cs.EDIT_NO_DEFINITION.format(qn=qn, path=path))
        if not defined_names_in_snippet(
            new_source,
            language,
            self._parsers,
            inside_class=label == cs.NodeLabel.METHOD.value,
            existing_root=root,
            extra_imports=imports,
        ):
            raise CrudRefused(cs.CRUD_NO_DEFINITION_IN_SOURCE)
        outer = outer_definition_node(node)
        newline = detect_newline(file_bytes)
        indent = line_indent(file_bytes, outer.start_byte)
        line_start = file_bytes.rfind(b"\n", 0, outer.start_byte) + 1
        shares_prefix = bool(file_bytes[line_start : outer.start_byte].strip())
        replace_start = outer.start_byte if shares_prefix else line_start
        formatted = reindent_block(
            new_source, indent, newline, language=language, parsers=self._parsers
        )
        if shares_prefix:
            formatted = formatted.lstrip(" \t")
        replacement = formatted.encode(cs.ENCODING_UTF8)
        orig_start_line = file_bytes[:replace_start].count(b"\n") + 1
        orig_end_line = file_bytes[: outer.end_byte].count(b"\n") + 1
        imp_edits = import_insertion_edits(
            file_bytes,
            root,
            imports,
            newline,
            before_byte=replace_start,
            language=language,
            replace_ctx=ReplaceImportContext(
                before_byte=replace_start,
                replace_end=outer.end_byte,
                new_source=formatted,
                language=language,
                parsers=self._parsers,
            ),
        )
        prefix, line_shift = self._apply_replace_import_edits(
            patcher,
            path,
            file_bytes,
            imp_edits,
            (replace_start, outer.end_byte),
            newline,
        )
        patcher.replace_span(
            path, (replace_start, outer.end_byte), prefix + replacement
        )
        new_start_line = orig_start_line + line_shift
        new_end_line = new_start_line + formatted.count("\n")
        return (
            path,
            patcher,
            (path, new_start_line, new_end_line),
            orig_end_line,
            new_end_line - orig_end_line,
        )

    def _preexisting_target_arity(
        self,
        path: str,
        qn: str,
        orig_end_line: int,
        line_delta: int,
    ) -> frozenset[str]:
        from .. import structural_delta

        caller_paths = {path}
        for row in graph_query.callers(self.fetch_all, self.project, qn):
            if row_path := row.get(cs.KEY_PATH):
                caller_paths.add(row_path)
        before_snap = structural_delta.snapshot(
            self.fetch_all, self.project, sorted(caller_paths)
        )
        findings = structural_delta._arity_findings(before_snap, self.repo_root)
        target_prefix = f"{qn}{cs.SEPARATOR_DOT}"
        keys: set[str] = set()
        for site in findings:
            callee = site["callee"]
            if callee != qn and not callee.startswith(target_prefix):
                continue
            line = site["line"]
            if site["path"] == path and isinstance(line, int) and line > orig_end_line:
                line += line_delta
            keys.add(f"{site['path']}:{line}:{site['col']}")
        return frozenset(keys)

    def preview(
        self, qn: str, source: str, imports: Sequence[str] = ()
    ) -> ReplaceSymbolReport:
        path, patcher, _span, _orig_end, _delta = self._plan(qn, source, imports)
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
            message=f"Replace {qn} in {path}",
        )

    def apply(
        self,
        qn: str,
        source: str,
        imports: Sequence[str] = (),
        *,
        strict: bool = False,
    ) -> ReplaceSymbolReport:
        if strict and self.reingest is None:
            raise CrudRefused(
                "strict=True requires a re-ingest callback to verify postconditions before writing"
            )
        path, patcher, affected_span, orig_end_line, line_delta = self._plan(
            qn, source, imports
        )
        preexisting_arity = (
            self._preexisting_target_arity(path, qn, orig_end_line, line_delta)
            if self.reingest is not None
            else frozenset()
        )
        outcome, broken = _commit(
            patcher, self.repo_root, None, project=self.project, check_unchanged=True
        )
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
            no_dangling_importers=True,
            no_new_cycle=True,
            no_new_duplicate=True,
            affected_callers=(qn,),
            affected_span=affected_span,
            preexisting_target_arity=preexisting_arity,
        )
        enforced = enforce_crud(
            CrudEnforcementContext(
                files=outcome.files,
                transaction_id=outcome.transaction_id,
                message=outcome.message,
                expectation=expectation,
                fetch_all=self.fetch_all,
                project=self.project,
                repo_root=self.repo_root,
                reingest=reingest,
                failure_template="Replace symbol rolled back, postcondition failed: {reasons}",
                strict=strict,
            )
        )
        return report._replace(
            applied=enforced.applied,
            message=enforced.message,
            verdict=enforced.verdict,
            graph_incomplete=enforced.graph_incomplete,
            rollback_failed=enforced.rollback_failed,
        )
