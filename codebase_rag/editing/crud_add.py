"""Graph-native symbol creation: `add_symbol` (issue #3867)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .. import graph_query
from ..graph_query import DefinitionRow, QueryFn
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from .contract import Expectation, Reingest
from .crud_shared import (
    CLASS_CONTAINER_LABELS,
    CrudEnforcementContext,
    class_insertion_edit,
    defined_names_in_scope,
    defined_names_in_snippet,
    detect_newline,
    enforce_crud,
    find_definition_node,
    import_insertion_edit,
    indexed_module_qn,
    parse_source,
    predicted_new_module_qn,
    reindent_block,
    validate_repo_path,
)
from .crud_types import AddSymbolReport, CrudRefused
from .extract_transaction import _commit
from .patcher import Patcher, SpanEdit, apply_span_edits
from .transaction import EditTransaction


class _TargetPlan(NamedTuple):
    path: str
    scope_qn: str
    is_class: bool
    class_node: Node | None
    is_new_file: bool
    sibling_disambiguation: bool = False
    rekeyed_owners: frozenset[str] = frozenset()


class SymbolAdder:
    """Plan and apply transactional insertion of a new symbol into a module or class."""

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

    def _resolve_exact_graph_target(
        self, target: str
    ) -> tuple[str, DefinitionRow] | None:
        definition = graph_query.definition(
            self.fetch_all, self.project, target, self.repo_root
        )
        if definition["found"] and definition["path"]:
            return target, definition
        return None

    def _resolve_fuzzy_graph_target(
        self, target: str
    ) -> tuple[str, DefinitionRow] | None:
        matches = graph_query.resolve(self.fetch_all, self.project, target)
        if len(matches) == 1:
            resolved_qn = matches[0]["qualified_name"]
            resolved_def = graph_query.definition(
                self.fetch_all, self.project, resolved_qn, self.repo_root
            )
            if resolved_def["found"] and resolved_def["path"]:
                return resolved_qn, resolved_def
        if len(matches) > 1:
            candidates = ", ".join(m["qualified_name"] for m in matches[:5])
            raise CrudRefused(
                f"Target {target!r} matches multiple definitions ({candidates}); pass a qualified name to disambiguate"
            )
        return None

    def _plan_class_target(
        self, qn: str, definition: DefinitionRow, path: str, patcher: Patcher
    ) -> _TargetPlan:
        source = patcher.source(path)
        language, root = parse_source(path, source, self._parsers)
        name = definition["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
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
            raise CrudRefused(cs.CRUD_NO_CLASS_BODY.format(qn=qn, path=path))
        return _TargetPlan(path, qn, True, node, False)

    def _plan_graph_container(
        self, target: str, qn: str, definition: DefinitionRow, patcher: Patcher
    ) -> _TargetPlan:
        path = validate_repo_path(self.repo_root, definition["path"] or "")
        label = str(definition["label"] or "")
        if label in CLASS_CONTAINER_LABELS:
            return self._plan_class_target(qn, definition, path, patcher)
        if label == cs.NodeLabel.MODULE.value:
            return _TargetPlan(path, qn, False, None, False)
        raise CrudRefused(
            f"{target!r} is a {label}; add_symbol requires a class, interface, enum, module, or file path"
        )

    def _resolve_target(self, target: str, patcher: Patcher) -> _TargetPlan:
        # Exact graph container QNs (including extension-disambiguated modules like
        # `project.util.py`) always take precedence over suffix-based path inference.
        if exact := self._resolve_exact_graph_target(target):
            return self._plan_graph_container(target, exact[0], exact[1], patcher)
        if get_language_for_extension(Path(target).suffix) is None:
            if resolved := self._resolve_fuzzy_graph_target(target):
                return self._plan_graph_container(
                    target, resolved[0], resolved[1], patcher
                )

        # Match a repo-relative file path (existing or new).
        rel = validate_repo_path(self.repo_root, target)
        full = self.repo_root / rel
        if full.is_file():
            module_qn = indexed_module_qn(self.fetch_all, self.project, rel)
            return _TargetPlan(rel, module_qn, False, None, False)
        if Path(rel).suffix:
            # Verify grammar exists before creating a new source file.
            parse_source(rel, b"", self._parsers)
            module_qn, cross_lang, rekeyed_owners = predicted_new_module_qn(
                self.fetch_all, self.project, self.repo_root, rel
            )
            return _TargetPlan(
                rel, module_qn, False, None, True, cross_lang, rekeyed_owners
            )
        raise CrudRefused(
            f"No module, class, or file matches {target!r} in project {self.project!r}"
        )

    @staticmethod
    def _duplicate_snippet_names(names: list[str]) -> list[str]:
        seen: set[str] = set()
        duplicates: list[str] = []
        for name in names:
            if name in seen and name not in duplicates:
                duplicates.append(name)
            seen.add(name)
        return duplicates

    def _check_collisions(
        self,
        target: str,
        scope_qn: str,
        names: list[str],
        *,
        rekeyed_owners: frozenset[str] = frozenset(),
        local_names: frozenset[str] = frozenset(),
    ) -> tuple[list[str], tuple[str, ...]]:
        if not names:
            raise CrudRefused(cs.CRUD_NO_DEFINITION_IN_SOURCE)
        if duplicate_in_snippet := self._duplicate_snippet_names(names):
            raise CrudRefused(
                cs.CRUD_NAME_COLLISION.format(
                    target=target, names=", ".join(duplicate_in_snippet)
                )
            )
        expected_qns = [f"{scope_qn}{cs.SEPARATOR_DOT}{name}" for name in names]
        colliding: list[str] = []
        rekeyed_qns: list[str] = []
        for name, qn in zip(names, expected_qns, strict=True):
            if name in local_names:
                colliding.append(name)
                continue
            existing = graph_query.definition(self.fetch_all, self.project, qn, None)
            if not existing["found"]:
                continue
            if existing["path"] in rekeyed_owners:
                rekeyed_qns.append(qn)
            else:
                colliding.append(name)
        if colliding:
            raise CrudRefused(
                cs.CRUD_NAME_COLLISION.format(target=target, names=", ".join(colliding))
            )
        return expected_qns, tuple(rekeyed_qns)

    def _stage_new_file(
        self,
        path: str,
        snippet: str,
        imports: Sequence[str],
    ) -> tuple[bytes, bool]:
        language, _ = parse_source(path, b"", self._parsers)
        body = reindent_block(
            snippet, "", "\n", language=language, parsers=self._parsers
        )
        raw = f"{body}\n".encode(cs.ENCODING_UTF8)
        _, root = parse_source(path, raw, self._parsers)
        if imp_edit := import_insertion_edit(raw, root, imports, "\n"):
            # Separate newly inserted imports cleanly from the following declaration.
            extra = b"\n" if not raw[imp_edit.end :].startswith(b"\n") else b""
            padded = SpanEdit(imp_edit.start, imp_edit.end, imp_edit.text + extra)
            raw = apply_span_edits(raw, [padded])
            _, root = parse_source(path, raw, self._parsers)
        return raw, not root.has_error

    def _plan_existing(
        self,
        plan: _TargetPlan,
        snippet: str,
        imports: Sequence[str],
        patcher: Patcher,
    ) -> list[str]:
        source = patcher.source(plan.path)
        language, root = parse_source(plan.path, source, self._parsers)
        names = defined_names_in_snippet(
            snippet,
            language,
            self._parsers,
            inside_class=plan.is_class,
            existing_root=root,
            extra_imports=imports,
        )
        local_names = frozenset(
            defined_names_in_scope(root, plan.class_node if plan.is_class else None)
        )
        expected_qns, _ = self._check_collisions(
            plan.scope_qn, plan.scope_qn, names, local_names=local_names
        )
        newline = detect_newline(source)
        edits: list[SpanEdit] = []
        if imp_edit := import_insertion_edit(source, root, imports, newline):
            edits.append(imp_edit)
        if plan.is_class and plan.class_node is not None:
            edits.append(
                class_insertion_edit(
                    source,
                    language,
                    plan.class_node,
                    snippet,
                    newline,
                    parsers=self._parsers,
                )
            )
        else:
            block = (
                reindent_block(
                    snippet, "", newline, language=language, parsers=self._parsers
                )
                + newline
            )
            if source.strip():
                sep = newline * 2 if source.endswith(b"\n") else newline * 3
                if source.endswith((b"\n\n", b"\r\n\r\n")):
                    sep = newline
                block = sep + block
            edits.append(
                SpanEdit(len(source), len(source), block.encode(cs.ENCODING_UTF8))
            )
        for edit in edits:
            patcher.replace_span(plan.path, (edit.start, edit.end), edit.text)
        return expected_qns

    def _run_new_file(
        self,
        target: str,
        plan: _TargetPlan,
        source: str,
        imports: Sequence[str],
        dry_run: bool,
    ) -> tuple[
        AddSymbolReport | None,
        list[str],
        tuple[str, ...],
        tuple[str, ...],
        str,
        str,
        str,
    ]:
        language, _ = parse_source(plan.path, b"", self._parsers)
        names = defined_names_in_snippet(
            source, language, self._parsers, extra_imports=imports
        )
        expected_qns, rekeyed_qns = self._check_collisions(
            target, plan.scope_qn, names, rekeyed_owners=plan.rekeyed_owners
        )
        raw, parses = self._stage_new_file(plan.path, source, imports)
        if not parses:
            early = AddSymbolReport(
                target=target,
                path=plan.path,
                added_symbols=tuple(expected_qns),
                applied=False,
                transaction_id="",
                files=(plan.path,),
                diff="",
                message=cs.CRUD_ADD_PARSE_FAILED.format(files=plan.path),
            )
            return early, expected_qns, rekeyed_qns, (), "", "", ""
        tx = EditTransaction(self.repo_root, project=self.project)
        tx.stage(plan.path, raw, expected_before=None)
        if dry_run:
            diff = tx.diff()
            tx.rollback()
            early = AddSymbolReport(
                target=target,
                path=plan.path,
                added_symbols=tuple(expected_qns),
                applied=False,
                transaction_id="",
                files=(plan.path,),
                diff=diff,
                message=cs.CRUD_ADD_PLANNED.format(path=plan.path),
            )
            return early, expected_qns, rekeyed_qns, (), "", "", ""
        outcome = tx.commit()
        return (
            None,
            expected_qns,
            rekeyed_qns,
            outcome.files,
            outcome.transaction_id,
            outcome.diff,
            outcome.message,
        )

    def _run_existing(
        self,
        target: str,
        plan: _TargetPlan,
        source: str,
        imports: Sequence[str],
        patcher: Patcher,
        dry_run: bool,
    ) -> tuple[AddSymbolReport | None, list[str], tuple[str, ...], str, str, str]:
        expected_qns = self._plan_existing(plan, source, imports, patcher)
        if dry_run:
            tx = EditTransaction(self.repo_root, project=self.project)
            results = patcher.stage_into(tx)
            broken = [k for k, r in results.items() if r.parses is False]
            diff = tx.diff()
            tx.rollback()
            msg = (
                cs.CRUD_ADD_PARSE_FAILED.format(files=", ".join(broken))
                if broken
                else cs.CRUD_ADD_PLANNED.format(path=plan.path)
            )
            early = AddSymbolReport(
                target=target,
                path=plan.path,
                added_symbols=tuple(expected_qns),
                applied=False,
                transaction_id="",
                files=(plan.path,),
                diff=diff,
                message=msg,
            )
            return early, expected_qns, (), "", "", ""
        outcome, broken = _commit(
            patcher, self.repo_root, None, project=self.project, check_unchanged=True
        )
        if broken or outcome is None:
            early = AddSymbolReport(
                target=target,
                path=plan.path,
                added_symbols=tuple(expected_qns),
                applied=False,
                transaction_id="",
                files=(plan.path,),
                diff="",
                message=cs.CRUD_ADD_PARSE_FAILED.format(
                    files=", ".join(broken) or plan.path
                ),
            )
            return early, expected_qns, (), "", "", ""
        return (
            None,
            expected_qns,
            outcome.files,
            outcome.transaction_id,
            outcome.diff,
            outcome.message,
        )

    def _enforce_add(
        self,
        report: AddSymbolReport,
        expected_qns: list[str],
        allow_duplicates: bool,
        reingest: Reingest,
        *,
        sibling_disambiguation: bool = False,
        rekeyed_qns: tuple[str, ...] = (),
    ) -> AddSymbolReport:
        expectation = Expectation(
            operation="add_symbol",
            added=tuple(expected_qns),
            require_added=True,
            symbol_count_unchanged=False,
            caller_count_unchanged=False,
            # Adding `util.py` beside an already-indexed `util.js` legitimately
            # re-keys the sibling's module qn to `project.util.js`.
            no_unexpected_rename=not sibling_disambiguation,
            no_dangling=True,
            no_new_cycle=True,
            no_new_duplicate=not allow_duplicates,
        )
        enforced = enforce_crud(
            CrudEnforcementContext(
                files=report.files,
                transaction_id=report.transaction_id,
                message=report.message,
                expectation=expectation,
                fetch_all=self.fetch_all,
                project=self.project,
                repo_root=self.repo_root,
                reingest=reingest,
                failure_template="Add symbol rolled back, postcondition failed: {reasons}",
                strict=True,
                rekeyed_added=tuple((qn, report.path) for qn in rekeyed_qns),
            )
        )
        delta_added = (
            tuple(enforced.verdict.delta["symbols"]["added"])
            if enforced.verdict and enforced.verdict.delta
            else ()
        )
        measured_added = tuple(dict.fromkeys([*delta_added, *enforced.verified_added]))
        return report._replace(
            applied=enforced.applied,
            added_symbols=measured_added,
            message=enforced.message,
            verdict=enforced.verdict,
            graph_incomplete=enforced.graph_incomplete,
            rollback_failed=enforced.rollback_failed,
        )

    def _run(
        self,
        target: str,
        source: str,
        imports: Sequence[str],
        allow_duplicates: bool,
        dry_run: bool,
    ) -> AddSymbolReport:
        if not source.strip():
            raise CrudRefused(cs.CRUD_EMPTY_SOURCE)
        patcher = Patcher(self.repo_root, parsers=self._parsers)
        plan = self._resolve_target(target, patcher)
        rekeyed_qns: tuple[str, ...] = ()
        if plan.is_new_file:
            early, expected_qns, rekeyed_qns, files, tx_id, diff, msg = (
                self._run_new_file(target, plan, source, imports, dry_run)
            )
        else:
            early, expected_qns, files, tx_id, diff, msg = self._run_existing(
                target, plan, source, imports, patcher, dry_run
            )
        if early is not None:
            return early
        report = AddSymbolReport(
            target=target,
            path=plan.path,
            added_symbols=tuple(expected_qns),
            applied=bool(files),
            transaction_id=tx_id,
            files=files,
            diff=diff,
            message=msg,
        )
        if report.applied and (reingest := self.reingest) is not None:
            return self._enforce_add(
                report,
                expected_qns,
                allow_duplicates,
                reingest,
                sibling_disambiguation=plan.sibling_disambiguation,
                rekeyed_qns=rekeyed_qns,
            )
        return report

    def preview(
        self,
        target: str,
        source: str,
        imports: Sequence[str] = (),
        allow_duplicates: bool = False,
    ) -> AddSymbolReport:
        return self._run(target, source, imports, allow_duplicates, dry_run=True)

    def apply(
        self,
        target: str,
        source: str,
        imports: Sequence[str] = (),
        allow_duplicates: bool = False,
    ) -> AddSymbolReport:
        return self._run(target, source, imports, allow_duplicates, dry_run=False)
