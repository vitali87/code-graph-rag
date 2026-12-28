"""Edit algebra op 2: `change_signature(qn, new_params, mapping)` (issue #1533).

A parameter list changed by hand is where call sites drift: one caller
missed, a positional value silently shifted into the wrong slot. The graph
knows every site, so the change is a graph operation:

1. read the definition's parameter list and, for a method on a hierarchy,
   the list of every override in both directions (they must agree);
2. work out where each new parameter's value comes from at a call site: an
   old parameter carried by name or by index, or a literal the mapping
   supplies for every site;
3. rewrite the definition(s) and every graph-known call site through the
   span patcher (issue #1529), stage the result in a transaction (issue
   #1528), and commit, or roll back and report why.

A site the mapping cannot complete -- a value the caller never passed for a
parameter without a default, a splat, a surplus argument, a keyword the
definition does not declare -- is left exactly as written and reported as
`unmapped`; so is a site the graph bound by guesswork (`heuristic`,
`overload`, `dynamic`) unless the caller accepts the risk with
`allow_heuristic`. With a re-ingest the applied change is measured through
the structural delta and undone when its postcondition contract (issue
#1531) fails: every site of the changed signature must read as mapped or
be in the unmapped list.

Headers and argument lists are read and written through a dialect per
language: Python, and JavaScript (`signature_js.py`, `signature_js_bind.py`). A definition in any
other language refuses (issue #1908).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from tree_sitter import Node, Parser

from .. import constants as cs
from .. import graph_query
from ..graph_query import QueryFn
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from ..sensitive_paths import is_sensitive_path
from ..utils.source_encoding import grammar_bytes
from .contract import Reingest
from .patcher import Patcher, PatcherError
from .signature_bind import (
    _bind_arguments,
    _check_hierarchy,
    _definition_edits,
    _find_definition,
    _params_of,
    _refuse_body_callee_changes,
    _refuse_body_conflicts,
    _refuse_overlapping_edits,
    _render_arguments,
    _render_site,
    _take_receiver,
    _text,
    explicit_body_edits,
)
from .signature_c import C
from .signature_c_proto import PrototypePlan, apply_c_cpp_prototype_edits
from .signature_contract import enforce_contract
from .signature_cpp import CPP
from .signature_csharp import CSHARP
from .signature_go import GO
from .signature_java import JAVA
from .signature_js_bind import JAVASCRIPT
from .signature_rust import RUST
from .signature_spec import (
    _CALL,
    _DEFINITION,
    LANGUAGES_ISSUE,
    ParamSpec,
    SignatureDialect,
    SignatureRefused,
    SignatureReport,
    SignatureSite,
    UnmappedSite,
    _Candidate,
    _check_literal,
    _Edit,
    _Header,
    _new_specs,
    _parse_new_param,
    _resolve_sources,
    _Source,
    _Unmapped,
)
from .signature_ts import TSX, TYPESCRIPT
from .sites import AMBIGUOUS, call_node_at, hierarchy
from .transaction import EditTransaction, unified_diff


def _check_literal_sources(
    dialect: SignatureDialect,
    new: Sequence[ParamSpec],
    sources: Sequence[_Source | None],
) -> None:
    for spec, source in zip(new, sources, strict=True):
        if source is not None and source.literal is not None:
            dialect.check_literal(spec, source.literal)


def _apply_body_replacements(
    headers: Sequence[_Header],
    body_replacements: Mapping[str, str] | None,
    edits: list[_Edit],
) -> list[_Edit]:
    if not body_replacements:
        return []
    if len(headers) != 1 or headers[0].language != cs.SupportedLanguage.PYTHON:
        raise SignatureRefused(
            "Body replacements require one Python definition, without overrides"
        )
    body_edits = explicit_body_edits(headers[0], body_replacements)
    edits.extend(body_edits)
    _refuse_overlapping_edits(edits)
    return body_edits


def _python_compiles(path: str, content: bytes) -> bool:
    """Whether staged Python bytes compile without syntax errors (no execution)."""
    if get_language_for_extension(Path(path).suffix) != cs.SupportedLanguage.PYTHON:
        return True
    try:
        compile(content, path, "exec")
    except (SyntaxError, ValueError):
        return False
    return True


class _SensitiveRefused(SignatureRefused):
    """Refusal raised directly by a sensitive-path permission gate."""


class SignatureChanger:
    """Plan and apply one signature change against a project's graph."""

    def __init__(
        self,
        repo_root: Path,
        fetch_all: QueryFn,
        project_name: str,
        reingest: Reingest | None = None,
        *,
        allow_sensitive: bool = True,
        allow_sensitive_reads: bool = True,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.fetch_all = fetch_all
        self.project = project_name
        # With a re-ingest the change is held to its postcondition contract
        # (issue #1531): the delta of what it wrote is measured and the
        # transaction undone when the contract fails.
        self.reingest = reingest
        self.allow_sensitive = allow_sensitive
        self.allow_sensitive_reads = allow_sensitive_reads
        self._sensitive_seen: str | None = None
        parsers, _queries = load_parsers()
        self._parsers: dict[cs.SupportedLanguage, Parser] = dict(parsers)

    # -- planning --

    def plan(
        self,
        qn: str,
        new_params: Sequence[str],
        mapping: Mapping[str, str] | None,
        allow_heuristic: bool,
    ) -> tuple[SignatureReport, list[_Edit]]:
        """Everything the change touches, and the edits that do it."""
        report, edits, _patcher, _renames, _strict = self._plan(
            qn, new_params, mapping, allow_heuristic
        )
        return report, edits

    def _plan(
        self,
        qn: str,
        new_params: Sequence[str],
        mapping: Mapping[str, str] | None,
        allow_heuristic: bool,
        body_replacements: Mapping[str, str] | None = None,
    ) -> tuple[
        SignatureReport, list[_Edit], Patcher, tuple[tuple[str, str], ...], bool
    ]:
        self._sensitive_seen = None
        try:
            return self._plan_inner(
                qn, new_params, mapping, allow_heuristic, body_replacements
            )
        except SignatureRefused as error:
            raise self._sanitize_refusal(error) from error

    def _plan_inner(
        self,
        qn: str,
        new_params: Sequence[str],
        mapping: Mapping[str, str] | None,
        allow_heuristic: bool,
        body_replacements: Mapping[str, str] | None = None,
    ) -> tuple[
        SignatureReport, list[_Edit], Patcher, tuple[tuple[str, str], ...], bool
    ]:
        """`plan`, plus the patcher holding the bytes every edit was read from.

        `_stage` splices the edits into those same bytes: a file re-read from
        disk after planning may have moved under the recorded offsets.
        """
        patcher = Patcher(self.repo_root, parsers=self._parsers)
        found_hierarchy = hierarchy(self.fetch_all, self.project, qn)
        if found_hierarchy.guessed and not allow_heuristic:
            raise SignatureRefused(
                "Cannot change the signature of {qn}: its override hierarchy includes guessed member(s) ({members}); pass allow_heuristic to rewrite them".format(
                    qn=qn,
                    members=cs.SEPARATOR_COMMA_SPACE.join(
                        sorted(found_hierarchy.guessed)
                    ),
                )
            )
        members = found_hierarchy.members
        require_read = bool(body_replacements)
        headers = [
            self._header(member, patcher, require_read=require_read)
            for member in members
        ]
        dialect = _DIALECTS[headers[0].language]
        old = headers[0].params
        old_names = [p.name for p in old]
        _check_hierarchy(qn, headers, old_names)
        new = _new_specs(
            new_params,
            old,
            dialect.parse_new_param,
            dialect.defaults_last,
            python_keywords=headers[0].language == cs.SupportedLanguage.PYTHON,
        )
        sources = _resolve_sources(new, old, mapping or {})
        _check_literal_sources(dialect, new, sources)
        # A bare old name carries that parameter's own spelling over (each
        # override keeps its own); spelling a kept parameter out again
        # re-annotates it.
        #
        # Read from the WRITTEN text, not from spec equality: a bare name
        # resolves to the PRIMARY's spec, so an explicitly spelled `a: int`
        # that happens to match the primary compared equal and counted as
        # carried -- leaving an override declaring `a: str` un-annotated,
        # which is the opposite of what was asked (Copilot, PR #1533).
        #
        # An old name is a name in every dialect, so membership is the test:
        # a Python identifier pattern would miss JavaScript's `$a`.
        carried = {text.strip() for text in new_params if text.strip() in old_names}
        # An old parameter fed to a new one of another name is renamed, and
        # the body must follow or the definition would be broken.
        renamed = [
            (old_names[source.index], spec.name)
            for spec, source in zip(new, sources, strict=True)
            if source is not None
            and source.index is not None
            and old_names[source.index] != spec.name
        ]
        dialect.refuse_body_conflicts(headers, old_names, new, renamed)
        sites: list[SignatureSite] = []
        edits: list[_Edit] = []
        header_texts: dict[str, str] = {}
        for header in headers:
            def_edits = dialect.definition_edits(header, new, carried, renamed)
            edits.extend(def_edits)
            if def_edits:
                header_texts[header.qn] = def_edits[0].text
            sites.append(
                SignatureSite(
                    _DEFINITION,
                    header.path,
                    header.line,
                    header.col,
                    header.qn,
                    (
                        cs.EdgeResolution.HEURISTIC
                        if header.qn in found_hierarchy.guessed
                        else cs.EdgeResolution.EXACT
                    ),
                )
            )
        body_edits = _apply_body_replacements(headers, body_replacements, edits)
        apply_c_cpp_prototype_edits(
            headers,
            PrototypePlan(
                self.repo_root, new, sources, carried, self._parsers, patcher
            ),
            edits,
            sites,
        )
        expected_renames = self._expected_renames(dialect, headers, header_texts)
        unmapped: list[UnmappedSite] = []
        candidates = self._candidates(headers, old, allow_heuristic, patcher, unmapped)
        if body_edits:
            _refuse_body_callee_changes(
                headers[0], body_edits, candidates, self._parsers[headers[0].language]
            )
        unmapped.extend(
            self._render_candidates(
                headers[0].language, candidates, new, sources, sites, edits
            )
        )
        report = SignatureReport(
            qualified_name=qn,
            old_params=tuple(old_names),
            new_params=tuple(spec.name for spec in new),
            applied=False,
            transaction_id="",
            files=(),
            sites=tuple(sites),
            unmapped=self._redact_unmapped(unmapped),
            hierarchy=tuple(members),
            diff="",
            message=cs.SIGNATURE_PLANNED.format(
                count=sum(1 for s in sites if s.kind == _CALL), skipped=len(unmapped)
            ),
        )
        strict = bool(body_replacements) or any(p.keyword_only for p in (*old, *new))
        return report, edits, patcher, expected_renames, strict

    def _expected_renames(
        self,
        dialect: SignatureDialect,
        headers: Sequence[_Header],
        header_texts: Mapping[str, str],
    ) -> tuple[tuple[str, str], ...]:
        """Compute `(old_qn, new_qn)` pairs for signature-qualified dialects."""
        if dialect.new_qn is None:
            return ()
        hierarchy_qns = {header.qn for header in headers}
        pairs: list[tuple[str, str]] = []
        for header in headers:
            params_text = header_texts.get(header.qn)
            if params_text is None:
                continue
            target_qn = dialect.new_qn(header, params_text)
            if target_qn == header.qn:
                continue
            if (
                target_qn not in hierarchy_qns
                and graph_query.definition(
                    self.fetch_all, self.project, target_qn, None
                )["found"]
            ):
                raise SignatureRefused(
                    cs.SIGNATURE_OVERLOAD_COLLISION.format(
                        qn=header.qn, target=target_qn
                    )
                )
            pairs.append((header.qn, target_qn))
        return tuple(pairs)

    def _check_sensitive_path(self, path: str) -> None:
        if not self.allow_sensitive and is_sensitive_path(self.repo_root / path):
            raise _SensitiveRefused(cs.MCP_WRITE_SENSITIVE_REFUSED.format(path=path))

    def _check_sensitive_read(self, path: str) -> None:
        if not self.allow_sensitive_reads and is_sensitive_path(self.repo_root / path):
            raise _SensitiveRefused(cs.MCP_READ_SENSITIVE_REFUSED.format(path=path))

    def _note_sensitive(self, path: str) -> None:
        if (
            not self.allow_sensitive_reads
            and self._sensitive_seen is None
            and is_sensitive_path(self.repo_root / path)
        ):
            self._sensitive_seen = path

    def _sanitize_refusal(self, error: SignatureRefused) -> SignatureRefused:
        if (
            isinstance(error, _SensitiveRefused)
            or self.allow_sensitive_reads
            or self._sensitive_seen is None
        ):
            return error
        return SignatureRefused(
            cs.MCP_READ_SENSITIVE_REFUSED.format(path=self._sensitive_seen)
        )

    def _redact_unmapped(
        self, unmapped: Sequence[UnmappedSite]
    ) -> tuple[UnmappedSite, ...]:
        if self.allow_sensitive_reads:
            return tuple(unmapped)
        return tuple(
            site._replace(reason=cs.MCP_DIFF_SENSITIVE_REDACTED.format(path=site.path))
            if site.path and is_sensitive_path(self.repo_root / site.path)
            else site
            for site in unmapped
        )

    def _header(
        self, qn: str, patcher: Patcher, *, require_read: bool = False
    ) -> _Header:
        definition = graph_query.definition(self.fetch_all, self.project, qn, None)
        path = definition["path"]
        if not definition["found"] or not path:
            raise SignatureRefused(cs.RENAME_UNKNOWN.format(qn=qn))
        self._check_sensitive_path(path)
        if require_read:
            self._check_sensitive_read(path)
        self._note_sensitive(path)
        language = get_language_for_extension(Path(path).suffix)
        dialect = _DIALECTS.get(language) if language is not None else None
        if language is None or dialect is None:
            raise SignatureRefused(
                f"Cannot change the signature of {qn}: {path} is in a language it does not support yet; Python, JavaScript, TypeScript, Go, Rust, Java, C#, C and C++ are supported (issue #{LANGUAGES_ISSUE})"
            )
        try:
            source = patcher.source(path)
        except PatcherError as error:
            raise SignatureRefused(
                f"Cannot change the signature of {qn}: its file {path} cannot be read ({error}). The index names a file the tree no longer has; re-index and retry."
            ) from error
        start = definition["start_line"] or 1
        end = definition["end_line"] or start
        name = definition["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]
        root = self._parsers[language].parse(source).root_node
        node = dialect.find_definition(root, name, start, end)
        if node is None:
            raise SignatureRefused(cs.SIGNATURE_NO_HEADER.format(qn=qn, path=path))
        params = (
            dialect.params_node(node)
            if dialect.params_node is not None
            else node.child_by_field_name(cs.FIELD_PARAMETERS)
        )
        if params is None:
            raise SignatureRefused(cs.SIGNATURE_NO_HEADER.format(qn=qn, path=path))
        specs = dialect.params_of(params, source, qn)
        receiver = dialect.take_receiver(qn, definition["label"], specs, node, source)
        return _Header(
            qn,
            path,
            (params.start_byte, params.end_byte),
            params.start_point[0] + 1,
            params.start_point[1],
            receiver,
            specs,
            node,
            source,
            language,
        )

    def _render_candidates(
        self,
        language: cs.SupportedLanguage,
        candidates: Sequence[_Candidate],
        new: Sequence[ParamSpec],
        sources: Sequence[_Source | None],
        sites: list[SignatureSite],
        edits: list[_Edit],
    ) -> list[UnmappedSite]:
        unmapped: list[UnmappedSite] = []
        render = _DIALECTS[language].render_arguments
        # Innermost first, so a site nested in another's arguments (or a
        # body rename inside a recursive call) is already planned when the
        # enclosing site folds it into its value text.
        order = sorted(
            range(len(candidates)),
            key=lambda i: (
                candidates[i].site.path,
                candidates[i].span[1] - candidates[i].span[0],
                candidates[i].span[0],
            ),
        )
        mapped: set[int] = set()
        for index in order:
            candidate = candidates[index]
            try:
                edit = _render_site(candidate, new, sources, edits, render)
            except _Unmapped as skip:
                unmapped.append(
                    UnmappedSite(
                        candidate.site.owner,
                        candidate.site.path,
                        candidate.site.line,
                        candidate.site.col,
                        str(skip),
                    )
                )
                continue
            mapped.add(index)
            # Into the plan at once: an enclosing site folds it in.
            if edit is not None:
                edits.append(edit)
        # The report lists sites in the order the graph gave them.
        sites.extend(c.site for i, c in enumerate(candidates) if i in mapped)
        return unmapped

    def _candidates(
        self,
        headers: Sequence[_Header],
        old: Sequence[ParamSpec],
        allow_heuristic: bool,
        patcher: Patcher,
        unmapped: list[UnmappedSite],
    ) -> list[_Candidate]:
        """Every graph-known call site the mapping can read, once each."""
        candidates: list[_Candidate] = []
        seen: set[tuple[object, ...]] = set()
        for header in headers:
            for row in graph_query.callers(self.fetch_all, self.project, header.qn):
                # pytest calls a fixture and passes what its parameters name:
                # no caller has arguments to change.
                if row.get(cs.KEY_VIA) == cs.PYTEST_INJECTION:
                    continue
                # Chained calls share a start and differ in their end, so
                # the whole span identifies a site; sites without a
                # location are each listed, since nothing tells them apart.
                key = (
                    row["path"],
                    row["line"],
                    row["col"],
                    row["end_line"],
                    row["end_col"],
                )
                if None in key[:3] or key not in seen:
                    seen.add(key)
                    self._consider(
                        row, header, old, allow_heuristic, patcher, candidates, unmapped
                    )
        return candidates

    def _consider(
        self,
        row: graph_query.CallSiteRow,
        header: _Header,
        old: Sequence[ParamSpec],
        allow_heuristic: bool,
        patcher: Patcher,
        candidates: list[_Candidate],
        unmapped: list[UnmappedSite],
    ) -> None:
        try:
            candidates.append(
                self._candidate(row, header, old, allow_heuristic, patcher)
            )
        except _Unmapped as skip:
            unmapped.append(
                UnmappedSite(
                    row["qualified_name"],
                    row["path"] or "",
                    row["line"],
                    row["col"],
                    str(skip),
                )
            )

    def _candidate(
        self,
        row: graph_query.CallSiteRow,
        header: _Header,
        old: Sequence[ParamSpec],
        allow_heuristic: bool,
        patcher: Patcher,
    ) -> _Candidate:
        path, line, col = row["path"], row["line"], row["col"]
        resolution = row["resolution"]
        if path is None or line is None or col is None:
            raise _Unmapped(
                f"site carries no location ({resolution or cs.EdgeResolution.DYNAMIC.value})"
            )
        self._check_sensitive_path(path)
        self._note_sensitive(path)
        if resolution in AMBIGUOUS and not allow_heuristic:
            raise _Unmapped(
                f"site was resolved by {resolution}; pass allow_heuristic to rewrite it"
            )
        # A call from another language reaches the definition through some
        # binding layer this operation cannot read. `.ts` and `.tsx` share one
        # TypeScript dialect and commonly call across files.
        site_language = get_language_for_extension(Path(path).suffix)
        if site_language is None or not _same_dialect_family(
            site_language, header.language
        ):
            raise _Unmapped(f"{path} is not in the definition's language")
        dialect = _DIALECTS[header.language]
        try:
            source = patcher.source(path)
        except PatcherError as error:
            raise _Unmapped(f"file cannot be read ({error})") from error
        end_line, end_col = row["end_line"], row["end_col"]
        recorded_end = (
            (end_line - 1, end_col)
            if end_line is not None and end_col is not None
            else None
        )
        root = self._parsers[site_language].parse(source).root_node
        call = call_node_at(root, line, col, recorded_end)
        if call is None:
            raise _Unmapped("no call found at the recorded position")
        args = dialect.site_arguments(header, call, source)
        bound = dialect.bind_arguments(args, source, old)
        fn_node = call.child_by_field_name(cs.FIELD_FUNCTION)
        callee_span = (
            (fn_node.start_byte, fn_node.end_byte)
            if fn_node is not None
            else (call.start_byte, args.start_byte)
        )
        site = SignatureSite(_CALL, path, line, col, row["qualified_name"], resolution)
        return _Candidate(
            site,
            (args.start_byte, args.end_byte),
            _text(args, source),
            bound,
            callee_span,
        )

    # -- staging and applying --

    def _stage(
        self, edits: Iterable[_Edit], planned: Patcher
    ) -> tuple[EditTransaction, dict[str, object], list[str]]:
        """Patch every edit into a transaction; nothing touches the tree.

        The edits are spliced into the bytes `plan` read (`planned` holds
        them), never into a fresh read: their offsets were measured there.
        A file that changed on disk since is refused, since the transaction
        would otherwise record the new bytes as the baseline it overwrites.
        """
        edit_list = list(edits)
        for edit in edit_list:
            self._check_sensitive_path(edit.path)
            self._note_sensitive(edit.path)
        tx = EditTransaction(self.repo_root, project=self.project)
        try:
            for edit in edit_list:
                planned.replace_span(edit.path, edit.span, edit.text)
            results = planned.stage_into(tx)
        except PatcherError as error:
            # A plan the patcher cannot apply (an overlap the folding did
            # not foresee) is a refusal, never a traceback past the tool.
            tx.rollback()
            raise self._sanitize_refusal(
                SignatureRefused(cs.SIGNATURE_STAGE_FAILED.format(error=error))
            ) from error
        changed = [
            staged.path
            for staged in tx.staged
            if staged.before != planned.raw_source(staged.path)
        ]
        if changed:
            tx.rollback()
            raise SignatureRefused(
                f"Cannot stage the signature change: {cs.SEPARATOR_COMMA_SPACE.join(changed)} changed on disk after the change was planned; retry once the tree is settled"
            )
        broken = [
            key
            for key, result in results.items()
            if result.parses is False or not _python_compiles(key, result.content)
        ]
        return tx, dict(results), broken

    def _tx_diff(self, tx: EditTransaction) -> str:
        if self.allow_sensitive_reads:
            return tx.diff()
        parts: list[str] = []
        for staged in tx.staged:
            if is_sensitive_path(self.repo_root / staged.path):
                parts.append(
                    cs.MCP_DIFF_SENSITIVE_REDACTED.format(path=staged.path) + "\n"
                )
            else:
                parts.append(unified_diff(staged))
        return "".join(parts)

    def preview(
        self,
        qn: str,
        new_params: Sequence[str],
        mapping: Mapping[str, str] | None,
        allow_heuristic: bool,
        body_replacements: Mapping[str, str] | None = None,
    ) -> SignatureReport:
        """Plan and stage, return the diff, and leave the tree untouched."""
        report, edits, planned, _renames, _strict = self._plan(
            qn, new_params, mapping, allow_heuristic, body_replacements
        )
        tx, results, broken = self._stage(edits, planned)
        try:
            diff = self._tx_diff(tx)
        finally:
            tx.rollback()
        message = (
            cs.SIGNATURE_PARSE_FAILED.format(
                files=cs.SEPARATOR_COMMA_SPACE.join(broken)
            )
            if broken
            else report.message
        )
        return report._replace(files=tuple(sorted(results)), diff=diff, message=message)

    def apply(
        self,
        qn: str,
        new_params: Sequence[str],
        mapping: Mapping[str, str] | None,
        allow_heuristic: bool,
        body_replacements: Mapping[str, str] | None = None,
    ) -> SignatureReport:
        """Plan, patch, verify and commit; the tree is untouched on failure."""
        report, edits, planned, expected_renames, strict = self._plan(
            qn, new_params, mapping, allow_heuristic, body_replacements
        )
        if strict and report.unmapped:
            return report._replace(
                message="Nothing applied: resolve all unmapped calls before this signature edit"
            )
        tx, results, broken = self._stage(edits, planned)
        if broken:
            tx.rollback()
            return report._replace(
                files=tuple(sorted(results)),
                message=cs.SIGNATURE_PARSE_FAILED.format(
                    files=cs.SEPARATOR_COMMA_SPACE.join(broken)
                ),
            )
        pre_unmapped = report.unmapped
        staged_after = {
            staged.path: self._after_view(staged.path, staged.after)
            for staged in tx.staged
        }
        diff = self._tx_diff(tx)
        outcome = tx.commit()
        post_unmapped = (
            _shift_unmapped(pre_unmapped, edits, planned, staged_after)
            if outcome.applied
            else pre_unmapped
        )
        report = report._replace(
            applied=outcome.applied,
            transaction_id=outcome.transaction_id,
            files=outcome.files,
            unmapped=post_unmapped,
            diff=diff if outcome.applied else "",
            message=outcome.message,
        )
        if outcome.applied and self.reingest is not None:
            report = enforce_contract(
                report,
                allow_heuristic,
                fetch_all=self.fetch_all,
                project=self.project,
                repo_root=self.repo_root,
                reingest=self.reingest,
                expected_renames=expected_renames,
                edited_spans=_post_edit_spans(edits, staged_after),
            )
            if not report.applied:
                report = report._replace(unmapped=pre_unmapped)
        return report

    def _after_view(self, path: str, after: bytes | None) -> bytes | None:
        if after is None:
            return None
        return grammar_bytes(
            after,
            get_language_for_extension(Path(path).suffix),
            self.repo_root / path,
        )


def _post_edit_spans(
    edits: Sequence[_Edit],
    staged_after: Mapping[str, bytes | None],
) -> tuple[tuple[str, int, int, int, int], ...]:
    """Post-edit `(path, start_line, start_col, end_line, end_col)` per applied edit."""
    by_path: dict[str, list[_Edit]] = {}
    for edit in edits:
        by_path.setdefault(edit.path, []).append(edit)
    spans: list[tuple[str, int, int, int, int]] = []
    for path, path_edits in sorted(by_path.items()):
        after = staged_after.get(path)
        if after is None:
            continue
        delta = 0
        for edit in sorted(path_edits, key=lambda e: e.span[0]):
            old_start, old_end = edit.span
            new_len = len(edit.text.encode(cs.ENCODING_UTF8))
            new_start = old_start + delta
            new_end = new_start + new_len
            start_line, start_col = _byte_to_line_col(after, new_start)
            end_line, end_col = _byte_to_line_col(after, new_end)
            spans.append((path, start_line, start_col, end_line, end_col))
            delta += new_len - (old_end - old_start)
    return tuple(spans)


def _line_col_to_byte(source: bytes, line: int, col: int) -> int | None:
    if line < 1 or col < 0:
        return None
    lines = source.splitlines(keepends=True)
    if line > len(lines):
        return None
    offset = sum(len(ln) for ln in lines[: line - 1]) + col
    return offset if offset <= len(source) else None


def _byte_to_line_col(source: bytes, offset: int) -> tuple[int, int]:
    clamped = max(0, min(offset, len(source)))
    prefix = source[:clamped]
    line = prefix.count(b"\n") + 1
    last_nl = prefix.rfind(b"\n")
    return line, clamped - (last_nl + 1)


def _shift_unmapped(
    unmapped: Sequence[UnmappedSite],
    edits: Sequence[_Edit],
    planned: Patcher,
    staged_after: Mapping[str, bytes | None],
) -> tuple[UnmappedSite, ...]:
    """Project each unmapped site's `(line, col)` past earlier edits in its file."""
    by_path: dict[str, list[tuple[int, int]]] = {}
    for edit in edits:
        delta = len(edit.text.encode(cs.ENCODING_UTF8)) - (edit.span[1] - edit.span[0])
        by_path.setdefault(edit.path, []).append((edit.span[1], delta))
    shifted: list[UnmappedSite] = []
    for site in unmapped:
        path_edits = by_path.get(site.path)
        after = staged_after.get(site.path)
        if not path_edits or after is None or site.line is None or site.col is None:
            shifted.append(site)
            continue
        offset = _line_col_to_byte(planned.source(site.path), site.line, site.col)
        if offset is None:
            shifted.append(site)
            continue
        new_offset = offset + sum(delta for end, delta in path_edits if end <= offset)
        new_line, new_col = _byte_to_line_col(after, new_offset)
        shifted.append(site._replace(line=new_line, col=new_col))
    return tuple(shifted)


def _python_site_arguments(header: _Header, call: Node, source: bytes) -> Node:
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != cs.TS_ARGUMENT_LIST:
        # `helper(x for x in xs)`: a generator, not a list of values.
        raise _Unmapped(
            cs.SIGNATURE_SITE_UNREADABLE.format(text=_text(args or call, source))
        )
    if _binds_its_receiver(header) and _passes_receiver(call, source, header.qn):
        # `Base.f(obj, a)` passes `self` as its first argument: binding
        # it to the first declared parameter would shift every value
        # one slot. Left as written rather than guessed at.
        raise _Unmapped(
            cs.SIGNATURE_SITE_EXPLICIT_RECEIVER.format(text=_text(call, source))
        )
    return args


def _binds_its_receiver(header: _Header) -> bool:
    """An instance method: called through an instance, `self` is implicit.

    A classmethod's `cls` binds through the class too (`Base.make(1)`), so
    only an instance method's sites can pass the receiver explicitly.
    """
    if header.receiver is None:
        return False
    # `self: Base` names its receiver before the annotation.
    name = header.receiver.partition(cs.CHAR_COLON)[0].strip()
    return name != cs.PY_KEYWORD_CLS


def _passes_receiver(call: Node, source: bytes, method_qn: str) -> bool:
    """Whether the call reaches the method through a class, not an instance.

    `Base.f(obj, a)`, `cls.f(obj, a)`, `type(obj).f(obj, a)` and
    `obj.__class__.f(obj, a)` all pass the receiver as the first argument.
    The tree cannot tell a class from an instance by name alone, so a name
    counts as a class when it is the method's own class or is spelled the
    way PEP 8 spells classes (`CapWords`, not `ALL_CAPS`). A name an import
    binds is read as the name it imports: `from m import Base as base` makes
    `base.f(obj, a)` a class call (Greptile, PR #2166). Erring towards a
    class leaves an instance call unmapped, which costs a hand edit; erring
    the other way shifts every argument one slot.
    """
    function = call.child_by_field_name(cs.FIELD_FUNCTION)
    target = (
        function.child_by_field_name(cs.FIELD_OBJECT)
        if function is not None and function.type == cs.TS_PY_ATTRIBUTE
        else None
    )
    if target is None:
        return False
    if target.type == cs.TS_PY_CALL:
        callee = target.child_by_field_name(cs.FIELD_FUNCTION)
        return callee is not None and _text(callee, source) == "type"
    if target.type == cs.TS_PY_ATTRIBUTE:
        attribute = target.child_by_field_name(cs.TS_PY_FIELD_ATTRIBUTE)
        name = _text(attribute, source) if attribute is not None else ""
    elif target.type == cs.TS_PY_IDENTIFIER:
        name = _text(target, source)
        name = _imported_as(target, source, name) or name
    else:
        return False
    owner = method_qn.rsplit(cs.SEPARATOR_DOT, 2)
    return (
        name in (cs.PY_KEYWORD_CLS, "__class__")
        or (len(owner) == 3 and name == owner[1])
        or (name[:1].isupper() and not name.isupper())
    )


def _imported_as(node: Node, source: bytes, alias: str) -> str | None:
    """The name `from m import name as alias` binds to `alias` in the file."""
    root = node
    while root.parent is not None:
        root = root.parent
    pending = [root]
    while pending:
        current = pending.pop()
        if (
            current.type == cs.TS_PY_ALIASED_IMPORT
            and current.parent is not None
            and current.parent.type == cs.TS_PY_IMPORT_FROM_STATEMENT
        ):
            bound = current.child_by_field_name(cs.FIELD_ALIAS)
            imported = current.child_by_field_name(cs.FIELD_NAME)
            if (
                bound is not None
                and imported is not None
                and _text(bound, source) == alias
            ):
                return _text(imported, source)
            continue
        pending.extend(current.named_children)
    return None


_TS_FAMILY = frozenset({cs.SupportedLanguage.TS, cs.SupportedLanguage.TSX})
_C_FAMILY = frozenset({cs.SupportedLanguage.C, cs.SupportedLanguage.CPP})


def _same_dialect_family(
    site_language: cs.SupportedLanguage | None,
    header_language: cs.SupportedLanguage,
) -> bool:
    if site_language is None:
        return False
    return (
        site_language == header_language
        or (site_language in _TS_FAMILY and header_language in _TS_FAMILY)
        or (site_language in _C_FAMILY and header_language in _C_FAMILY)
    )


_DIALECTS: dict[cs.SupportedLanguage, SignatureDialect] = {
    cs.SupportedLanguage.PYTHON: SignatureDialect(
        find_definition=_find_definition,
        params_of=_params_of,
        take_receiver=_take_receiver,
        parse_new_param=_parse_new_param,
        check_literal=_check_literal,
        refuse_body_conflicts=_refuse_body_conflicts,
        definition_edits=_definition_edits,
        site_arguments=_python_site_arguments,
        bind_arguments=_bind_arguments,
        render_arguments=_render_arguments,
    ),
    cs.SupportedLanguage.JS: JAVASCRIPT,
    cs.SupportedLanguage.TS: TYPESCRIPT,
    cs.SupportedLanguage.TSX: TSX,
    cs.SupportedLanguage.GO: GO,
    cs.SupportedLanguage.RUST: RUST,
    cs.SupportedLanguage.JAVA: JAVA,
    cs.SupportedLanguage.CSHARP: CSHARP,
    cs.SupportedLanguage.C: C,
    cs.SupportedLanguage.CPP: CPP,
}


def change_signature(
    repo_root: Path,
    fetch_all: QueryFn,
    project_name: str,
    qualified_name: str,
    new_params: Sequence[str],
    mapping: Mapping[str, str] | None = None,
    allow_heuristic: bool = False,
    dry_run: bool = False,
    reingest: Reingest | None = None,
    *,
    body_replacements: Mapping[str, str] | None = None,
    allow_sensitive: bool = True,
    allow_sensitive_reads: bool = True,
) -> SignatureReport:
    """The op: plan (and refuse what cannot be stated) or plan and apply.

    With `reingest` the applied change is measured through the structural
    delta and undone when its postcondition contract fails (issue #1531).
    """
    changer = SignatureChanger(
        repo_root,
        fetch_all,
        project_name,
        reingest=reingest,
        allow_sensitive=allow_sensitive,
        allow_sensitive_reads=allow_sensitive_reads,
    )
    if dry_run:
        return changer.preview(
            qualified_name, new_params, mapping, allow_heuristic, body_replacements
        )
    return changer.apply(
        qualified_name, new_params, mapping, allow_heuristic, body_replacements
    )
