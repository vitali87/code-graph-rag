"""Graph-native safe symbol deletion: `delete_symbol` (issue #3867)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from tree_sitter import Node

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..graph_query import QueryFn
from ..parser_loader import load_parsers
from ..types_defs import ResultValue
from ..utils.path_utils import base_module_qn
from .contract import Expectation, Reingest
from .crud_shared import (
    EDITABLE_LABELS,
    detect_newline,
    find_definition_node,
    line_indent,
    outer_definition_node,
    parse_source,
    validate_repo_path,
)
from .crud_types import CrudRefused, DeleteSymbolReport, SymbolUsage
from .extract_transaction import _commit, _enforce
from .inline_operation import (
    _import_site,
    _names,
    _statement_at,
    _statement_cut,
    _statement_text,
    _without_entry,
)
from .move import _cut_span
from .patcher import Patcher, SpanEdit, apply_span_edits, line_col_to_byte
from .transaction import EditTransaction

_ALL_ENTRY_PATTERN = r"""(?P<prefix>,\s*)?['"]{name}['"](?P<suffix>\s*,)?"""


def _is_inside_deleted(owner: str, qn: str) -> bool:
    return owner == qn or owner.startswith(f"{qn}{cs.SEPARATOR_DOT}")


def _to_int(value: ResultValue | None) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _to_str(value: ResultValue | None) -> str | None:
    return value if isinstance(value, str) else None


UsageRecorder = Callable[[SymbolUsage], None]


class SymbolDeleter:
    """Safely delete a definition from the codebase and graph in one transaction."""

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

    def _descendant_targets(self, qn: str, label: str) -> list[tuple[str, str]]:
        targets = [(qn, label)]
        prefix = f"{qn}{cs.SEPARATOR_DOT}"
        rows = self.fetch_all(
            cq.CYPHER_GRAPH_DEFINITIONS_UNDER,
            {cs.KEY_PROJECT_PREFIX: prefix},
        )
        for row in rows:
            child_qn = _to_str(row.get(cs.KEY_QUALIFIED_NAME))
            if not child_qn or child_qn == qn:
                continue
            child_def = graph_query.definition(
                self.fetch_all, self.project, child_qn, None
            )
            if child_def["found"] and child_def["label"]:
                targets.append((child_qn, str(child_def["label"])))
        return targets

    def _add_reexport_usages(self, path: str, name: str, record: UsageRecorder) -> None:
        module_qn = base_module_qn(Path(path), self.project)
        for row in graph_query.importers(self.fetch_all, self.project, module_qn):
            site = _import_site(row, name)
            if site is None or site.path == path:
                continue
            if Path(site.path).name != cs.INIT_PY:
                continue
            record(
                SymbolUsage(
                    kind=cs.RelationshipType.IMPORTS.value,
                    owner=row["module"],
                    path=site.path,
                    line=site.line,
                    col=site.col,
                    resolution=cs.EdgeResolution.EXACT.value,
                )
            )

    def _collect_usages(
        self,
        qn: str,
        label: str,
        path: str,
        name: str,
        is_module_level: bool,
    ) -> list[SymbolUsage]:
        project_prefix = f"{self.project}{cs.SEPARATOR_DOT}"
        usages: list[SymbolUsage] = []
        seen: set[tuple[str, str, str | None, int | None, int | None]] = set()

        def record(usage: SymbolUsage) -> None:
            if _is_inside_deleted(usage["owner"], qn):
                return
            key = (
                usage["kind"],
                usage["owner"],
                usage["path"],
                usage["line"],
                usage["col"],
            )
            if key not in seen:
                seen.add(key)
                usages.append(usage)

        for target_qn, target_label in self._descendant_targets(qn, label):
            self._add_caller_usages(target_qn, record)
            self._add_edge_usages(target_qn, target_label, project_prefix, record)
            self._add_hierarchy_usages(target_qn, target_label, record)
        if is_module_level:
            self._add_reexport_usages(path, name, record)
        return usages

    def _add_caller_usages(self, target_qn: str, record: UsageRecorder) -> None:
        for row in graph_query.callers(self.fetch_all, self.project, target_qn):
            record(
                SymbolUsage(
                    kind=cs.RelationshipType.CALLS.value,
                    owner=row["qualified_name"],
                    path=row["path"],
                    line=row["line"],
                    col=row["col"],
                    resolution=row["resolution"],
                )
            )

    def _add_edge_usages(
        self,
        target_qn: str,
        target_label: str,
        project_prefix: str,
        record: UsageRecorder,
    ) -> None:
        params = {
            cs.KEY_QN: target_qn,
            cs.KEY_LABEL: target_label,
            cs.KEY_PROJECT_PREFIX: project_prefix,
        }
        for query in (cq.CYPHER_GRAPH_REFERENCES, cq.CYPHER_GRAPH_TYPE_EDGES):
            for row in self.fetch_all(query, params):
                owner = _to_str(row.get(cs.KEY_QUALIFIED_NAME)) or ""
                if not owner:
                    continue
                record(
                    SymbolUsage(
                        kind=_to_str(row.get(cs.KEY_REL_TYPE)) or "REFERENCE",
                        owner=owner,
                        path=_to_str(row.get(cs.KEY_PATH)),
                        line=_to_int(row.get(cs.KEY_LINE)),
                        col=_to_int(row.get(cs.KEY_COL)),
                        resolution=_to_str(row.get(cs.KEY_RESOLUTION)),
                    )
                )

    def _add_hierarchy_usages(
        self, target_qn: str, target_label: str, record: UsageRecorder
    ) -> None:
        if target_label == cs.NodeLabel.METHOD.value:
            project_prefix = f"{self.project}{cs.SEPARATOR_DOT}"
            rows = self.fetch_all(
                cq.CYPHER_GRAPH_OVERRIDERS_OF,
                {cs.KEY_QNS: [target_qn], cs.KEY_PROJECT_PREFIX: project_prefix},
            )
            for row in rows:
                owner = _to_str(row.get(cs.KEY_QUALIFIED_NAME)) or ""
                if not owner:
                    continue
                record(
                    SymbolUsage(
                        kind=cs.RelationshipType.OVERRIDES.value,
                        owner=owner,
                        path=_to_str(row.get(cs.KEY_PATH)),
                        line=None,
                        col=None,
                        resolution=cs.EdgeResolution.EXACT.value,
                    )
                )
        if target_label in (cs.NodeLabel.CLASS.value, cs.NodeLabel.INTERFACE.value):
            for row in graph_query.implementors(
                self.fetch_all, self.project, target_qn
            ):
                record(
                    SymbolUsage(
                        kind=row["relationship"],
                        owner=row["qualified_name"],
                        path=row["path"],
                        line=None,
                        col=None,
                        resolution=cs.EdgeResolution.EXACT.value,
                    )
                )

    def _needs_python_pass(self, language: cs.SupportedLanguage, outer: Node) -> bool:
        if language != cs.SupportedLanguage.PYTHON:
            return False
        parent = outer.parent
        if parent is None or parent.type != "block":
            return False
        siblings = [
            child
            for child in parent.named_children
            if child != outer and child.type != cs.TS_COMMENT
        ]
        return len(siblings) == 0

    def _remove_from_py_all(self, source: bytes, name: str) -> list[SpanEdit]:
        """Remove `name` from a simple `__all__ = [...]` or `(...)` literal in Python."""
        text = source.decode(cs.ENCODING_UTF8, errors="replace")
        match = re.search(r"__all__\s*=\s*([\[\(])([^\]\)]*)[\]\)]", text)
        if match is None:
            return []
        opener = match.group(1)
        inner_start, inner_end = match.span(2)
        inner = text[inner_start:inner_end]
        entry = re.search(_ALL_ENTRY_PATTERN.format(name=re.escape(name)), inner)
        if entry is None:
            return []
        if entry.group("prefix") and entry.group("suffix"):
            new_inner = inner[: entry.start()] + "," + inner[entry.end() :]
        else:
            new_inner = inner[: entry.start()] + inner[entry.end() :]
        if opener == "(" and new_inner.strip() and "," not in new_inner:
            new_inner = new_inner.rstrip() + ","
        start_b = len(text[:inner_start].encode(cs.ENCODING_UTF8))
        end_b = len(text[:inner_end].encode(cs.ENCODING_UTF8))
        return [SpanEdit(start_b, end_b, new_inner.encode(cs.ENCODING_UTF8))]

    def _clean_importers(self, patcher: Patcher, path: str, name: str) -> list[str]:
        module = base_module_qn(Path(path), self.project)
        cleaned: list[str] = []
        for row in graph_query.importers(self.fetch_all, self.project, module):
            site = _import_site(row, name)
            if site is None or site.path == path:
                continue
            local = site.alias or name
            if Path(site.path).name == cs.INIT_PY:
                continue
            imp_source = patcher.source(site.path)
            statement = _statement_text(imp_source, site)
            replacement = _without_entry(statement, local)
            if replacement == statement:
                continue
            start = line_col_to_byte(imp_source, site.line, site.col)
            end = line_col_to_byte(imp_source, site.end_line, site.end_col)
            if replacement is None:
                _, imp_root = parse_source(site.path, imp_source, self._parsers)
                stmt_node = _statement_at(imp_root, start, end)
                if stmt_node is None:
                    continue
                cut_start, cut_end = _statement_cut(imp_source, stmt_node)
                edit = SpanEdit(cut_start, cut_end, b"")
            else:
                edit = SpanEdit(start, end, replacement.encode(cs.ENCODING_UTF8))
            after = apply_span_edits(imp_source, [edit])
            _, after_root = parse_source(site.path, after, self._parsers)
            if _names(after_root, local):
                continue
            patcher.replace_span(site.path, (edit.start, edit.end), edit.text)
            cleaned.append(site.path)
        return sorted(set(cleaned))

    def _queue_deletion_edits(
        self,
        patcher: Patcher,
        path: str,
        node: Node,
        name: str,
        is_module_level: bool,
    ) -> list[str]:
        source = patcher.source(path)
        language, _ = parse_source(path, source, self._parsers)
        outer = outer_definition_node(node)
        cut = _cut_span(source, node)
        # Never cut past the definition onto code shared with an enclosing
        # container or sibling (for example `class Box { only() {} }`).
        if (
            source[cut.start : outer.start_byte].strip()
            or source[outer.end_byte : cut.end].strip()
        ):
            cut = SpanEdit(outer.start_byte, outer.end_byte, b"")
        if self._needs_python_pass(language, outer):
            indent = line_indent(source, outer.start_byte)
            newline = detect_newline(source)
            patcher.replace_span(path, (cut.start, cut.end), f"{indent}pass{newline}")
        else:
            patcher.replace_span(path, (cut.start, cut.end), "")
        if not is_module_level:
            return []
        if language == cs.SupportedLanguage.PYTHON:
            for all_edit in self._remove_from_py_all(source, name):
                if all_edit.end <= cut.start or all_edit.start >= cut.end:
                    patcher.replace_span(
                        path, (all_edit.start, all_edit.end), all_edit.text
                    )
        return self._clean_importers(patcher, path, name)

    def _plan(
        self, qn: str, force: bool
    ) -> tuple[str, list[SymbolUsage], list[str], Patcher]:
        definition = graph_query.definition(
            self.fetch_all, self.project, qn, self.repo_root
        )
        if not definition["found"] or not definition["path"]:
            raise CrudRefused(cs.EDIT_UNKNOWN_DEFINITION.format(qn=qn))
        label = str(definition["label"] or "")
        if label not in EDITABLE_LABELS:
            raise CrudRefused(cs.CRUD_NOT_EDITABLE.format(qn=qn, label=label))
        path = validate_repo_path(self.repo_root, definition["path"])
        name = (definition["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]).split(
            "(", maxsplit=1
        )[0]
        module_qn = base_module_qn(Path(path), self.project)
        is_module_level = qn == f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        usages = self._collect_usages(qn, label, path, name, is_module_level)
        if usages and not force:
            raise CrudRefused(
                cs.CRUD_DELETE_HAS_USAGES.format(qn=qn, count=len(usages)),
                usages=usages,
            )
        patcher = Patcher(self.repo_root, parsers=self._parsers)
        source = patcher.source(path)
        language, root = parse_source(path, source, self._parsers)
        node = find_definition_node(
            root,
            source,
            language,
            definition["start_line"] or 1,
            definition["end_line"] or 1,
            name,
        )
        if node is None:
            raise CrudRefused(cs.EDIT_NO_DEFINITION.format(qn=qn, path=path))
        removed_imports = self._queue_deletion_edits(
            patcher, path, node, name, is_module_level
        )
        return path, usages, removed_imports, patcher

    def preview(self, qn: str, force: bool = False) -> DeleteSymbolReport:
        path, usages, removed_imports, patcher = self._plan(qn, force)
        tx = EditTransaction(self.repo_root)
        results = patcher.stage_into(tx)
        broken = [k for k, r in results.items() if r.parses is False]
        diff = tx.diff()
        files = tuple(sorted(results))
        tx.rollback()
        if broken:
            return DeleteSymbolReport(
                qualified_name=qn,
                path=path,
                removed_imports=tuple(removed_imports),
                usages=tuple(usages),
                applied=False,
                transaction_id="",
                files=files,
                diff=diff,
                message=cs.CRUD_DELETE_PARSE_FAILED.format(files=", ".join(broken)),
            )
        return DeleteSymbolReport(
            qualified_name=qn,
            path=path,
            removed_imports=tuple(removed_imports),
            usages=tuple(usages),
            applied=False,
            transaction_id="",
            files=files,
            diff=diff,
            message=cs.CRUD_DELETE_PLANNED.format(qn=qn, path=path),
        )

    def apply(self, qn: str, force: bool = False) -> DeleteSymbolReport:
        path, usages, removed_imports, patcher = self._plan(qn, force)
        outcome, broken = _commit(patcher, self.repo_root, None)
        if broken or outcome is None:
            return DeleteSymbolReport(
                qualified_name=qn,
                path=path,
                removed_imports=tuple(removed_imports),
                usages=tuple(usages),
                applied=False,
                transaction_id="",
                files=(path,),
                diff="",
                message=cs.CRUD_DELETE_PARSE_FAILED.format(
                    files=", ".join(broken) or path
                ),
            )
        report = DeleteSymbolReport(
            qualified_name=qn,
            path=path,
            removed_imports=tuple(removed_imports),
            usages=tuple(usages),
            applied=outcome.applied,
            transaction_id=outcome.transaction_id,
            files=outcome.files,
            diff=outcome.diff,
            message=outcome.message,
        )
        if outcome.applied and (reingest := self.reingest) is not None:
            expectation = Expectation(
                operation=cs.CONTRACT_OP_DELETE_SYMBOL,
                removed=(qn,),
                symbol_count_unchanged=False,
                caller_count_unchanged=False,
                no_unexpected_rename=True,
                no_dangling=not force,
                no_new_cycle=True,
                no_new_duplicate=True,
            )
            enforced = _enforce(
                outcome.files,
                outcome.transaction_id,
                outcome.message,
                expectation,
                self.fetch_all,
                self.project,
                self.repo_root,
                reingest,
                cs.CRUD_DELETE_CONTRACT_FAILED,
            )
            report = report._replace(
                applied=enforced.applied,
                message=enforced.message,
                verdict=enforced.verdict,
                graph_incomplete=enforced.graph_incomplete,
            )
        return report
