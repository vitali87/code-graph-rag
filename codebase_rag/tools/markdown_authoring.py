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
    error: str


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


def _sync(
    parser: Parser, target: Document, peers: list[Document], request: Request
) -> dict[str, str]:
    before, after = _one(parser, request.previous), _one(parser, request.content)
    changes: dict[str, str] = {}
    for doc in (target, *peers):
        if before.key != after.key and doc.matches(after):
            raise ValueError(md.CONFLICT.format(text=after.text))
        matches = doc.matches(before)
        if not matches and doc is not target:
            continue
        if len(matches) != 1:
            raise ValueError(md.NO_MATCH.format(path=doc.path))
        item = matches[0]
        if item.done != before.done:
            raise ValueError(md.CONFLICT.format(text=item.text))
        if bool(item.marker) != bool(after.marker):
            raise ValueError(md.INVALID_ENTRY)
        lines = doc.lines.copy()
        old = lines[item.line]
        ending = old[len(old.rstrip("\r\n")) :]
        lines[item.line] = after.render(item.marker) + ending
        changes[doc.path] = "".join(lines)
    return changes


def _link(source: Document, destination: Document) -> str:
    relative = os.path.relpath(destination.path, Path(source.path).parent)
    return quote(Path(relative).as_posix())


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
        items = [e for e in doc.entries if e.portable]
        if not items:
            raise ValueError(md.NO_PORTABLE_ENTRIES.format(path=path))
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
        lines[items[0].line] = (
            md.MOVED.format(link=_link(doc, target)) + doc.newline * 2
        )
        changes[path] = "".join(lines)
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
            if not any(e.done == entry.done for e in doc.matches(entry)):
                raise ValueError(md.UNSAFE_EDIT.format(path=doc.path))


def _propose(
    files: ProjectFiles,
    parser: Parser,
    request: Request,
) -> Review:
    docs = corpus(files, parser, request.directory)
    review, target, peers = _review(docs, request)
    if request.action == MarkdownAction.REVIEW:
        return review
    if target is None:
        raise ValueError(md.UNKNOWN_TARGET)
    if request.action == MarkdownAction.APPEND:
        entry = _one(parser, request.content)
        existing = [d.path for d in (target, *peers) if d.matches(entry)]
        if existing:
            if request.apply_preview:
                raise ValueError(md.STALE)
            review.update(status="duplicate", files=existing)
            return review
        changes = {target.path: _append(target, [request.content])}
    elif request.action == MarkdownAction.SYNC:
        changes = _sync(parser, target, peers, request)
    else:
        changes = _consolidate(target, peers, request.paths)
    if len(changes) > md.MAX_EDITS:
        raise ValueError(md.EDIT_LIMIT)
    by_path = {d.path: d for d in docs}
    _check_changes(parser, changes, by_path, target, request)
    files.verify_root_unchanged()
    tx = EditTransaction(files.root)
    digest = hashlib.sha256()
    digest.update(str(files.root).encode())
    digest.update(hashlib.sha256(target.raw).digest())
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
    diff = tx.diff()
    if len(diff.encode()) > md.MAX_PREVIEW_BYTES:
        raise ValueError(md.EDIT_LIMIT)
    review.update(files=[s.path for s in tx.staged], diff=diff)
    if not request.apply_preview:
        review.update(status="preview", preview_id=digest.hexdigest())
        return review
    if request.apply_preview != digest.hexdigest():
        raise ValueError(md.STALE)
    files.verify_root_unchanged()
    outcome = tx.commit()
    if not outcome.applied:
        raise ValueError(md.NO_EDITS)
    review.update(status="applied", transaction_id=outcome.transaction_id)
    return review


def author(files: ProjectFiles, request: Request) -> Review:
    if (parser := _load_parser()) is None:
        return Review(error=md.NO_GRAMMAR)
    try:
        _validate(request)
        with repo_write_lock(files.root) if request.apply_preview else nullcontext():
            return _propose(files, parser, request)
    except OSError:
        return Review(error=md.READ_ERROR)
    except ValueError as error:
        return Review(error=str(error))
