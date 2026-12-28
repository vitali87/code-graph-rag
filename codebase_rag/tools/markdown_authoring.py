"""Review live Markdown files and apply only a previously previewed change."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from urllib.parse import quote

from ..constants import markdown as md
from ..constants.markdown import MarkdownAction
from ..editing.transaction import EditTransaction, repo_write_lock
from ..parsers.document_tier import _load_parser
from ..secure_files import ProjectFiles
from .markdown_documents import Document, Entry, corpus, parse, purpose_name

if TYPE_CHECKING:
    from tree_sitter import Parser

    from ..structural_delta import StructuralDelta

# The status of a review whose edit is on disk.
APPLIED = "applied"


class _Candidate(TypedDict):
    path: str
    purpose: str
    declared: bool
    scope: str
    title: str


class _Duplicate(TypedDict):
    text: str
    locations: list[str]


class Review(TypedDict, total=False):
    status: str
    target: str | None
    documents: list[_Candidate]
    total: int
    duplicates: list[_Duplicate]
    related_plans: list[str]
    files: list[str]
    diff: str
    preview_id: str
    transaction_id: str
    # Whether the graph follows an applied edit, what it changed there, and
    # why it does not follow. An `error` is a refused request instead.
    graph_synced: bool
    delta: StructuralDelta
    graph_error: str
    error: str


class AuthorOptions(TypedDict, total=False):
    action: str
    purpose: str
    scope: str
    topic: str
    target: str
    content: str
    previous: str
    paths: list[str] | None
    directory: str
    apply_preview: str


_OPTION_FIELDS = frozenset(AuthorOptions.__annotations__)


@dataclass(frozen=True)
class Request:
    action: str
    purpose: str
    scope: str
    topic: str
    target: str
    content: str
    previous: str
    paths: list[str]
    directory: str
    apply_preview: str


def build_request(options: AuthorOptions) -> Request:
    if unknown := set(options) - _OPTION_FIELDS:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"Unexpected keyword argument(s): {names}")
    return Request(
        action=options.get("action", "review"),
        purpose=options.get("purpose", "planning"),
        scope=options.get("scope", ""),
        topic=options.get("topic", ""),
        target=options.get("target", ""),
        content=options.get("content", ""),
        previous=options.get("previous", ""),
        paths=options.get("paths") or [],
        directory=options.get("directory", "."),
        apply_preview=options.get("apply_preview", ""),
    )


def _duplicates(docs: list[Document]) -> list[_Duplicate]:
    by_key: defaultdict[tuple[str, str], dict[str, Entry]] = defaultdict(dict)
    for doc in docs:
        for item in doc.entries:
            by_key[doc.group, item.key].setdefault(doc.path, item)
    findings: list[_Duplicate] = []
    for hits in by_key.values():
        if len(hits) < 2:
            continue
        findings.append(
            _Duplicate(
                text=next(iter(hits.values())).text,
                locations=[f"{path}:{item.line + 1}" for path, item in hits.items()][
                    : md.MAX_FINDINGS
                ],
            )
        )
        if len(findings) == md.MAX_FINDINGS:
            break
    return findings


def _review(
    docs: list[Document],
    request: Request,
) -> tuple[Review, Document | None, list[Document]]:
    kind = purpose_name(request.purpose)
    if request.scope:
        docs = [
            d for d in docs if d.scope.casefold() == request.scope.strip().casefold()
        ]
    ranked = sorted(
        docs,
        key=lambda d: (d.purpose == kind, d.relevance(request.topic), d.declared),
        reverse=True,
    )
    if request.target:
        target = next((d for d in docs if d.path == request.target), None)
        if not target:
            raise ValueError(md.UNKNOWN_TARGET)
    else:
        target = next((d for d in ranked if d.purpose == kind), None)
    peers = [d for d in docs if target and d is not target and d.group == target.group]
    review = Review(
        status="review",
        target=target.path if target else None,
        total=len(docs),
        documents=[
            _Candidate(
                path=d.path,
                purpose=d.purpose,
                declared=d.declared,
                scope=d.scope,
                title=d.title,
            )
            for d in ranked[: md.MAX_FINDINGS]
        ],
        duplicates=_duplicates(docs),
        related_plans=[
            d.path for d in peers if target and target.purpose == d.purpose == md.PLAN
        ][: md.MAX_FINDINGS],
    )
    return review, target, peers


def _one(parser: Parser, value: str) -> Entry:
    if (
        not value.strip()
        or len(value.splitlines()) != 1
        or "\n" in value
        or "\r" in value
    ):
        raise ValueError(md.INVALID_ENTRY)
    entries = parse(parser, "", value.encode()).entries
    if len(entries) != 1:
        raise ValueError(md.INVALID_ENTRY)
    return entries[0]


def _append(doc: Document, more: list[str]) -> str:
    text = "".join(doc.lines)
    end = doc.newline
    if text and not text.endswith("\n"):
        text += end
    if text and not text.endswith(end * 2):
        text += end
    return text + end.join(more) + end


def _sync_document(
    doc: Document, before: Entry, after: Entry, *, required: bool
) -> str | None:
    if before.key != after.key and doc.matching_entries(after):
        raise ValueError(md.CONFLICT.format(text=after.text))
    found = doc.matching_entries(before)
    if not found and not required:
        return None
    if len(found) != 1:
        raise ValueError(md.NO_MATCH.format(path=doc.path))
    item = found[0]
    if item.done != before.done:
        raise ValueError(md.CONFLICT.format(text=item.text))
    if bool(item.marker) != bool(after.marker):
        raise ValueError(md.INVALID_ENTRY)
    lines = doc.lines.copy()
    old = lines[item.line]
    ending = old[len(old.rstrip("\r\n")) :]
    lines[item.line] = after.render(item.marker) + ending
    return "".join(lines)


def _sync(
    parser: Parser, target: Document, peers: list[Document], request: Request
) -> dict[str, str]:
    before, after = _one(parser, request.previous), _one(parser, request.content)
    changes: dict[str, str] = {}
    for doc in (target, *peers):
        updated = _sync_document(doc, before, after, required=doc is target)
        if updated is not None:
            changes[doc.path] = updated
    return changes


def _link(source: Document, destination: Document) -> str:
    relative = os.path.relpath(destination.path, Path(source.path).parent)
    return quote(Path(relative).as_posix())


def _consolidate_plan(
    doc: Document,
    target: Document,
    seen: defaultdict[str, set[bool | None]],
) -> tuple[str, list[str]]:
    items = [e for e in doc.entries if e.portable]
    if not items:
        raise ValueError(md.NO_PORTABLE_ENTRIES.format(path=doc.path))
    new: list[str] = []
    lines = doc.lines.copy()
    for item in items:
        if states := seen.get(item.key):
            if states != {item.done}:
                raise ValueError(md.CONFLICT.format(text=item.text))
        else:
            new.append(item.render())
            seen[item.key].add(item.done)
        lines[item.line] = ""
    lines[items[0].line] = md.MOVED.format(link=_link(doc, target)) + doc.newline * 2
    return "".join(lines), new


def _consolidate(
    target: Document, peers: list[Document], paths: list[str]
) -> dict[str, str]:
    plans = {d.path: d for d in peers if d.purpose == md.PLAN}
    if (
        target.purpose != md.PLAN
        or not paths
        or len(set(paths)) != len(paths)
        or any(path not in plans for path in paths)
    ):
        raise ValueError(md.INVALID_PEERS)
    seen: defaultdict[str, set[bool | None]] = defaultdict(set)
    for entry in target.entries:
        seen[entry.key].add(entry.done)
    additions: list[str] = []
    changes: dict[str, str] = {}
    for path in paths:
        doc = plans[path]
        rewritten, new = _consolidate_plan(doc, target, seen)
        if new:
            if additions:
                additions.append("")
            additions.extend(
                [
                    md.ORIGIN.format(name=quote(path), link=_link(target, doc)),
                    "",
                    *new,
                ]
            )
        changes[path] = rewritten
    if additions:
        changes[target.path] = _append(target, additions)
    return changes


def _validate(request: Request) -> None:
    if request.action not in MarkdownAction:
        raise ValueError(md.INVALID_ACTION)
    if (
        (request.action != MarkdownAction.SYNC and request.previous)
        or (request.action != MarkdownAction.CONSOLIDATE and request.paths)
        or (
            request.action not in (MarkdownAction.SYNC, MarkdownAction.APPEND)
            and request.content
        )
        or (request.action == MarkdownAction.REVIEW and request.apply_preview)
    ):
        raise ValueError(md.INVALID_OPTIONS)
    if len(request.paths) > md.MAX_EDITS - 1:
        raise ValueError(md.EDIT_LIMIT)


def _check_changes(
    parser: Parser,
    changes: dict[str, str],
    original: dict[str, Document],
    target: Document,
    request: Request,
) -> None:
    # Even a valid standalone line can land in an unclosed code fence.
    # Reparse the proposed output before offering or applying it.
    updated = {p: parse(parser, p, text.encode()) for p, text in changes.items()}
    if request.action == MarkdownAction.CONSOLIDATE:
        combined = updated.get(target.path, target)
        entries = {(e.key, e.done) for e in combined.entries}
        for path in request.paths:
            if any(
                (entry.key, entry.done) not in entries
                for entry in original[path].entries
                if entry.portable
            ):
                raise ValueError(md.UNSAFE_EDIT.format(path=target.path))
    else:
        entry = _one(parser, request.content)
        for doc in updated.values():
            if not any(e.done == entry.done for e in doc.matching_entries(entry)):
                raise ValueError(md.UNSAFE_EDIT.format(path=doc.path))


def _plan_changes(
    parser: Parser,
    target: Document,
    peers: list[Document],
    request: Request,
) -> tuple[dict[str, str], list[str]]:
    if request.action == MarkdownAction.APPEND:
        entry = _one(parser, request.content)
        existing = [d.path for d in (target, *peers) if d.matching_entries(entry)]
        if existing:
            if request.apply_preview:
                raise ValueError(md.STALE)
            return {}, existing
        return {target.path: _append(target, [request.content])}, []
    if request.action == MarkdownAction.SYNC:
        return _sync(parser, target, peers, request), []
    return _consolidate(target, peers, request.paths), []


def _stage_changes(
    files: ProjectFiles,
    target: Document,
    changes: dict[str, str],
    by_path: dict[str, Document],
    project: str | None,
) -> tuple[EditTransaction, str]:
    tx = EditTransaction(files.root, project=project)
    digest = hashlib.sha256()
    digest.update(str(files.root).encode())
    digest.update(hashlib.sha256(target.raw).digest())
    if target.path not in changes:
        if files.resolve_path(target.path) != files.root / target.path:
            raise ValueError(md.STALE)
        checked = tx.require_unchanged(target.path, target.raw)
        if checked != target.path:
            raise ValueError(md.STALE)
    for path, text in sorted(changes.items()):
        before = by_path[path].raw
        if files.resolve_path(path) != files.root / path:
            raise ValueError(md.STALE)
        staged = tx.stage(path, text, expected_before=before)
        if staged.path != path:
            raise ValueError(md.STALE)
        for value in (path.encode(), before, text.encode()):
            digest.update(hashlib.sha256(value).digest())
    if not tx.staged:
        raise ValueError(md.NO_EDITS)
    return tx, digest.hexdigest()


def _propose(
    files: ProjectFiles,
    parser: Parser,
    request: Request,
    project: str | None,
) -> Review:
    docs = corpus(files, parser, request.directory)
    review, target, peers = _review(docs, request)
    if request.action == MarkdownAction.REVIEW:
        return review
    if target is None:
        raise ValueError(md.UNKNOWN_TARGET)
    changes, duplicates = _plan_changes(parser, target, peers, request)
    if duplicates:
        review.update(status="duplicate", files=duplicates)
        return review
    if len(changes) > md.MAX_EDITS:
        raise ValueError(md.EDIT_LIMIT)
    by_path = {d.path: d for d in docs}
    _check_changes(parser, changes, by_path, target, request)
    files.verify_root_unchanged()
    tx, preview_id = _stage_changes(files, target, changes, by_path, project)
    diff = tx.diff()
    if len(diff.encode()) > md.MAX_PREVIEW_BYTES:
        raise ValueError(md.EDIT_LIMIT)
    review.update(files=[s.path for s in tx.staged], diff=diff)
    if not request.apply_preview:
        review.update(status="preview", preview_id=preview_id)
        return review
    if request.apply_preview != preview_id:
        raise ValueError(md.STALE)
    files.verify_root_unchanged()
    outcome = tx.commit()
    if not outcome.applied:
        raise ValueError(md.NO_EDITS)
    review.update(status=APPLIED, transaction_id=outcome.transaction_id)
    return review


def author(files: ProjectFiles, request: Request, project: str | None = None) -> Review:
    """Review, preview or apply one edit, recorded for undo under `project`."""
    if (parser := _load_parser()) is None:
        return Review(error=md.NO_GRAMMAR)
    try:
        _validate(request)
        with repo_write_lock(files.root) if request.apply_preview else nullcontext():
            return _propose(files, parser, request, project)
    except OSError:
        return Review(error=md.READ_ERROR)
    except ValueError as error:
        return Review(error=str(error))
