"""Graph-native safe symbol deletion: `delete_symbol` (issue #3867)."""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .. import cypher_queries as cq
from .. import graph_query
from ..graph_query import QueryFn
from ..parser_loader import load_parsers
from ..types_defs import ResultValue
from .contract import Expectation, Reingest
from .crud_shared import (
    EDITABLE_LABELS,
    CrudEnforcementContext,
    detect_newline,
    enforce_crud,
    find_definition_node,
    indexed_module_qn,
    line_indent,
    outer_definition_node,
    parse_source,
    validate_repo_path,
)
from .crud_types import CrudRefused, DeleteSymbolReport, SymbolUsage
from .extract_transaction import _commit
from .imports import ImportSite
from .inline_operation import (
    _IDENTIFIERS,
    _NON_READ_FIELDS,
    _import_site,
    _read_field,
    _statement_at,
    _statement_cut,
    _statement_text,
    _text,
    _walk,
    _without_entry,
)
from .move import _cut_span
from .patcher import Patcher, SpanEdit, apply_span_edits, line_col_to_byte
from .transaction import EditTransaction

_DELETE_REQUIRED_RELS = frozenset(
    {
        cs.RelationshipType.CALLS,
        cs.RelationshipType.REFERENCES,
        cs.RelationshipType.IMPORTS,
        cs.RelationshipType.OVERRIDES,
        cs.RelationshipType.INHERITS,
        cs.RelationshipType.IMPLEMENTS,
    }
)


def _trim_preceding_blank_lines(source: bytes, start: int, end: int) -> int:
    """Reclaim orphan blank separator lines before a deleted final symbol (#3934).

    When the deleted span starts at a line boundary and nothing but whitespace
    (or a closing container brace `}`) follows it, walk `start` back over
    immediately preceding blank lines so `add_symbol` followed by `delete_symbol`
    restores the file byte-for-byte.
    """
    if start == 0 or source[start - 1 : start] != b"\n":
        return start
    trailing = source[end:].lstrip(b" \t\r\n")
    if trailing and not trailing.startswith(b"}"):
        return start
    pos = start
    while pos > 0:
        line_start = source.rfind(b"\n", 0, pos - 1) + 1
        if source[line_start:pos].strip():
            break
        pos = line_start
    return pos


def _is_inside_deleted(owner: str, qn: str) -> bool:
    return owner == qn or owner.startswith(f"{qn}{cs.SEPARATOR_DOT}")


def _to_int(value: ResultValue | None) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _to_str(value: ResultValue | None) -> str | None:
    return value if isinstance(value, str) else None


def _identifier_uses(root: Node, name: str) -> bool:
    """Whether `name` still appears as a code identifier (excluding plain strings)."""
    for n in _walk(root):
        if (
            (n.type in _IDENTIFIERS or n.type == cs.TS_SHORTHAND_PROPERTY_IDENTIFIER)
            and _text(n) == name
            and _read_field(n) not in _NON_READ_FIELDS
        ):
            return True
    return False


def _py_dunder_all_rhs(stmt: Node) -> Node | None:
    if stmt.type != cs.TS_EXPRESSION_STATEMENT:
        return None
    assign = next(
        (
            sub
            for sub in stmt.named_children
            if sub.type in ("assignment", "augmented_assignment")
        ),
        None,
    )
    if assign is None:
        return None
    if assign.type == "augmented_assignment":
        op = assign.child_by_field_name("operator")
        if op is None or op.text != b"+=":
            return None
    left = assign.child_by_field_name(cs.FIELD_LEFT)
    right = assign.child_by_field_name(cs.FIELD_RIGHT)
    if (
        left is not None
        and left.type == cs.TS_IDENTIFIER
        and left.text == b"__all__"
        and right is not None
        and right.type in ("list", "tuple")
    ):
        return right
    return None


def _py_dunder_all_containers(root: Node) -> list[Node]:
    """Top-level list/tuple RHS nodes of `__all__ = [...]` and `__all__ += [...]`."""
    return [rhs for child in root.named_children if (rhs := _py_dunder_all_rhs(child))]


def _py_string_literal_value(node: Node) -> str | None:
    if node.type not in (cs.TS_STRING, "concatenated_string") or not node.text:
        return None
    raw = node.text.decode(cs.ENCODING_UTF8, errors="replace").strip()
    try:
        decoded = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return None
    return decoded if isinstance(decoded, str) else None


def _py_dunder_all_names(root: Node) -> set[str]:
    names: set[str] = set()
    for container in _py_dunder_all_containers(root):
        for elem in container.named_children:
            if (val := _py_string_literal_value(elem)) is not None:
                names.add(val)
    return names


def _js_reexports_name(root: Node, local: str, statement: str) -> bool:
    stripped = statement.lstrip()
    if stripped.startswith("export "):
        return True
    for node in root.named_children:
        if node.type != "export_statement":
            continue
        if _identifier_uses(node, local):
            return True
    return False


def _preceding_comma_start(source: bytes, container: Node, start: int) -> int:
    head = start
    while head > container.start_byte and source[head - 1 : head] in (
        b" ",
        b"\t",
        b"\r",
        b"\n",
    ):
        head -= 1
    if head > container.start_byte and source[head - 1 : head] == b",":
        return head - 1
    return start


def _expand_to_empty_line(
    source: bytes, container: Node, start: int, end: int
) -> tuple[int, int]:
    line_start = source.rfind(b"\n", 0, start) + 1
    line_end = source.find(b"\n", end)
    if (
        line_end >= 0
        and line_start > container.start_byte
        and not source[line_start:start].strip()
        and not source[end:line_end].strip()
    ):
        return line_start, line_end + 1
    return start, end


def _delete_all_item_span(
    source: bytes,
    container: Node,
    elem: Node,
    *,
    preserve_preceding_comma: bool = False,
) -> SpanEdit:
    """Compute an in-place byte span deleting `elem` while keeping comments intact."""
    start, end = elem.start_byte, elem.end_byte
    # Consume a trailing comma (and horizontal space after it on the same line).
    tail = end
    while tail < container.end_byte and source[tail : tail + 1] in (b" ", b"\t"):
        tail += 1
    if tail < container.end_byte and source[tail : tail + 1] == b",":
        end = tail + 1
        while end < container.end_byte and source[end : end + 1] in (b" ", b"\t"):
            end += 1
    elif not preserve_preceding_comma:
        start = _preceding_comma_start(source, container, start)
    start, end = _expand_to_empty_line(source, container, start, end)
    return SpanEdit(start, end, b"")


def _edits_for_all_with_comments(
    source: bytes, container: Node, removed: list[Node], kept: list[Node]
) -> list[SpanEdit]:
    single_tuple = container.type == "tuple" and len(kept) == 1
    edits = [
        _delete_all_item_span(
            source, container, elem, preserve_preceding_comma=single_tuple
        )
        for elem in removed
    ]
    if single_tuple:
        sole = kept[0]
        has_surviving_comma = any(
            child.type == ","
            and child.start_byte >= sole.end_byte
            and not any(e.start <= child.start_byte < e.end for e in edits)
            for child in container.children
        )
        if not has_surviving_comma:
            edits.append(SpanEdit(sole.end_byte, sole.end_byte, b","))
    return edits


UsageRecorder = Callable[[SymbolUsage], None]


class _DeleteTarget(NamedTuple):
    qn: str
    label: str
    path: str
    name: str
    is_module_level: bool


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

    def _is_explicit_reexport(
        self, patcher: Patcher, imp_path: str, local: str, statement: str
    ) -> bool:
        if Path(imp_path).name == cs.INIT_PY:
            return True
        try:
            imp_source = patcher.source(imp_path)
            language, imp_root = parse_source(imp_path, imp_source, self._parsers)
        except Exception:  # noqa: BLE001
            return False
        if language == cs.SupportedLanguage.PYTHON:
            return local in _py_dunder_all_names(imp_root)
        if language in cs.JS_TS_LANGUAGES:
            return _js_reexports_name(imp_root, local, statement)
        return False

    def _add_reexport_usages(
        self, patcher: Patcher, path: str, name: str, record: UsageRecorder
    ) -> None:
        module_qn = indexed_module_qn(self.fetch_all, self.project, path)
        for row in graph_query.importers(self.fetch_all, self.project, module_qn):
            site = _import_site(row, name)
            if site is None or site.path == path:
                continue
            local = site.alias or name
            try:
                statement = _statement_text(patcher.source(site.path), site)
            except Exception:  # noqa: BLE001
                statement = ""
            if not self._is_explicit_reexport(patcher, site.path, local, statement):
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
        patcher: Patcher,
        qn: str,
        label: str,
        path: str,
        name: str,
        *,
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
            self._add_reexport_usages(patcher, path, name, record)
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

    @staticmethod
    def _format_clean_all_container(
        source: bytes, container: Node, kept: list[Node]
    ) -> bytes:
        opener = b"[" if container.type == "list" else b"("
        closer = b"]" if container.type == "list" else b")"
        if not kept:
            return opener + closer
        body = b", ".join(source[n.start_byte : n.end_byte] for n in kept)
        if container.type == "tuple" and len(kept) == 1:
            body += b","
        return opener + body + closer

    def _remove_from_py_all(
        self, source: bytes, root: Node, name: str
    ) -> list[SpanEdit]:
        """Remove `name` from module-level `__all__` AST assignments (never docstrings)."""
        edits: list[SpanEdit] = []
        for container in _py_dunder_all_containers(root):
            children = list(container.named_children)
            has_comments = any(c.type == cs.TS_COMMENT for c in children)
            elements = [c for c in children if c.type != cs.TS_COMMENT]
            removed = [c for c in elements if _py_string_literal_value(c) == name]
            if not removed:
                continue
            kept = [c for c in elements if _py_string_literal_value(c) != name]
            if has_comments:
                edits.extend(
                    _edits_for_all_with_comments(source, container, removed, kept)
                )
            else:
                payload = self._format_clean_all_container(source, container, kept)
                edits.append(
                    SpanEdit(container.start_byte, container.end_byte, payload)
                )
        return edits

    @staticmethod
    def _import_removal_edit(imp_source: bytes, stmt_node: Node) -> SpanEdit:
        line_start = imp_source.rfind(b"\n", 0, stmt_node.start_byte) + 1
        has_line_prefix = bool(imp_source[line_start : stmt_node.start_byte].strip())
        parent = stmt_node.parent
        if has_line_prefix and parent is not None and parent.type == cs.TS_PY_BLOCK:
            siblings = [c for c in parent.named_children if c.type != cs.TS_COMMENT]
            if len(siblings) == 1 and siblings[0].id == stmt_node.id:
                return SpanEdit(stmt_node.start_byte, stmt_node.end_byte, b"pass")
        cut_start, cut_end = _statement_cut(imp_source, stmt_node)
        return SpanEdit(cut_start, cut_end, b"")

    def _plan_single_importer_clean(
        self, patcher: Patcher, site: ImportSite, local: str
    ) -> SpanEdit | None:
        imp_source = patcher.source(site.path)
        start = line_col_to_byte(imp_source, site.line, site.col)
        end = line_col_to_byte(imp_source, site.end_line, site.end_col)
        statement = imp_source[start:end].decode(cs.ENCODING_UTF8, errors="replace")
        if self._is_explicit_reexport(patcher, site.path, local, statement):
            return None
        replacement = _without_entry(statement, local)
        if replacement == statement:
            return None
        if replacement is None:
            _, imp_root = parse_source(site.path, imp_source, self._parsers)
            stmt_node = _statement_at(imp_root, start, end)
            if stmt_node is None:
                return None
            edit = self._import_removal_edit(imp_source, stmt_node)
        else:
            edit = SpanEdit(start, end, replacement.encode(cs.ENCODING_UTF8))
        after = apply_span_edits(imp_source, [edit])
        _, after_root = parse_source(site.path, after, self._parsers)
        if _identifier_uses(after_root, local):
            return None
        return edit

    def _clean_importers(
        self, patcher: Patcher, qn: str, path: str, name: str, *, force: bool
    ) -> list[str]:
        module = indexed_module_qn(self.fetch_all, self.project, path)
        cleaned: list[str] = []
        unremovable: list[SymbolUsage] = []
        for row in graph_query.importers(self.fetch_all, self.project, module):
            site = _import_site(row, name)
            if site is None or site.path == path:
                continue
            local = site.alias or name
            edit = self._plan_single_importer_clean(patcher, site, local)
            if edit is None:
                if not force:
                    unremovable.append(
                        SymbolUsage(
                            kind=cs.RelationshipType.IMPORTS.value,
                            owner=row["module"],
                            path=site.path,
                            line=site.line,
                            col=site.col,
                            resolution=cs.EdgeResolution.EXACT.value,
                        )
                    )
                continue
            patcher.replace_span(site.path, (edit.start, edit.end), edit.text)
            cleaned.append(site.path)
        if unremovable and not force:
            sites = ", ".join(f"{u['path']}:{u['line']}" for u in unremovable)
            raise CrudRefused(
                f"Refusing to delete {qn}: importer(s) could not be cleaned safely ({sites}); pass force to delete anyway",
                usages=unremovable,
            )
        return sorted(set(cleaned))

    def _queue_deletion_edits(
        self,
        patcher: Patcher,
        target: _DeleteTarget,
        node: Node,
        *,
        force: bool,
    ) -> list[str]:
        source = patcher.source(target.path)
        language, root = parse_source(target.path, source, self._parsers)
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
            patcher.replace_span(
                target.path, (cut.start, cut.end), f"{indent}pass{newline}"
            )
        else:
            start = _trim_preceding_blank_lines(source, cut.start, cut.end)
            cut = SpanEdit(start, cut.end, b"")
            patcher.replace_span(target.path, (cut.start, cut.end), "")
        if not target.is_module_level:
            return []
        if language == cs.SupportedLanguage.PYTHON:
            for all_edit in self._remove_from_py_all(source, root, target.name):
                if all_edit.end <= cut.start or all_edit.start >= cut.end:
                    patcher.replace_span(
                        target.path, (all_edit.start, all_edit.end), all_edit.text
                    )
        return self._clean_importers(
            patcher, target.qn, target.path, target.name, force=force
        )

    def _check_capture_coverage(self, force: bool) -> None:
        if force:
            return
        gap = graph_query.capture_gap(
            self.fetch_all, self.project, _DELETE_REQUIRED_RELS
        )
        if gap is not None:
            raise CrudRefused(
                "Refusing safe delete in {project!r}: index omitted usage relationships ({relationships}; re-index with {groups}) or pass force".format(
                    project=self.project,
                    groups=", ".join(gap["groups"]),
                    relationships=", ".join(gap["relationships"]),
                )
            )

    def _plan(
        self, qn: str, force: bool
    ) -> tuple[str, list[SymbolUsage], list[str], Patcher]:
        self._check_capture_coverage(force)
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
        module_qn = indexed_module_qn(self.fetch_all, self.project, path)
        is_module_level = qn == f"{module_qn}{cs.SEPARATOR_DOT}{name}"
        patcher = Patcher(self.repo_root, parsers=self._parsers)
        usages = self._collect_usages(
            patcher, qn, label, path, name, is_module_level=is_module_level
        )
        if usages and not force:
            raise CrudRefused(
                f"Refusing to delete {qn}: {len(usages)} live usage(s) remain; pass force to delete anyway",
                usages=usages,
            )
        source = patcher.source(path)
        language, root = parse_source(path, source, self._parsers)
        node = find_definition_node(
            root,
            source,
            language,
            definition["start_line"] or 1,
            definition["end_line"] or 1,
            name,
            start_col=definition["start_col"],
        )
        if node is None:
            raise CrudRefused(cs.EDIT_NO_DEFINITION.format(qn=qn, path=path))
        target = _DeleteTarget(qn, label, path, name, is_module_level)
        removed_imports = self._queue_deletion_edits(patcher, target, node, force=force)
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
            message=f"Delete {qn} from {path}",
        )

    def apply(self, qn: str, force: bool = False) -> DeleteSymbolReport:
        path, usages, removed_imports, patcher = self._plan(qn, force)
        outcome, broken = _commit(
            patcher, self.repo_root, None, project=self.project, check_unchanged=True
        )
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
                operation="delete_symbol",
                removed=(qn,),
                symbol_count_unchanged=False,
                caller_count_unchanged=False,
                no_unexpected_rename=True,
                no_dangling=not force,
                no_new_cycle=True,
                no_new_duplicate=True,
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
                    failure_template="Delete symbol rolled back, postcondition failed: {reasons}",
                    strict=True,
                )
            )
            report = report._replace(
                applied=enforced.applied,
                message=enforced.message,
                verdict=enforced.verdict,
                graph_incomplete=enforced.graph_incomplete,
                rollback_failed=enforced.rollback_failed,
            )
        return report
