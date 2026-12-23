"""Purpose and standalone entries in the visible Markdown corpus."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

from ..constants import markdown as md
from ..parsers import document_tier as tier
from ..secure_files import ProjectFiles
from ..sensitive_paths import is_vcs_internal
from .repo_search import _resolve_search_dir, _walk_repo_files

if TYPE_CHECKING:
    from tree_sitter import Node, Parser


_BULLET = re.compile(r"^([-*+] +)(?:\[([ xX])\] +)?([^ ].*)$")
_WORD = re.compile(r"[^\W_]+")


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def _infer(text: str) -> str:
    tokens = _words(text)
    return next((p for p, words in md.PURPOSE_WORDS.items() if words & tokens), "")


def purpose_name(name: str) -> str:
    key = name.strip().casefold()
    return next((p for p, words in md.PURPOSE_WORDS.items() if key in words), key)


@dataclass(frozen=True)
class Entry:
    line: int
    text: str
    marker: str = ""
    done: bool | None = None

    @property
    def key(self) -> str:
        return " ".join(self.text.casefold().split())

    @property
    def portable(self) -> bool:
        # Reference links and HTML can change meaning in another directory.
        return bool(self.marker) and not any(c in self.text for c in "[]<>")

    def render(self, marker: str = "") -> str:
        if self.done is None:
            box = ""
        elif self.done:
            box = "[x] "
        else:
            box = "[ ] "
        return (marker or self.marker) + box + self.text


@dataclass
class Document:
    path: str
    purpose: str
    declared: bool
    scope: str
    title: str
    lines: list[str]
    entries: list[Entry]

    @property
    def group(self) -> str:
        # The same generic task often appears under unrelated packages.
        if self.scope:
            return "scope:" + self.scope.casefold()
        return "folder:" + str(Path(self.path).parent)

    @property
    def raw(self) -> bytes:
        return "".join(self.lines).encode()

    @property
    def newline(self) -> str:
        return "\r\n" if any(line.endswith("\r\n") for line in self.lines) else "\n"

    def relevance(self, topic: str) -> int:
        if not topic:
            return 0
        terms = _words(topic)
        focus = _words(self.path + " " + self.title)
        body = _words(" ".join(entry.text for entry in self.entries))
        return 3 * len(terms & focus) + len(terms & body)

    def matching_entries(self, entry: Entry) -> list[Entry]:
        return [other for other in self.entries if other.key == entry.key]


def _blocks(root: Node) -> Iterator[Node]:
    # Only descend through sections. Examples in quotes, code fences and
    # nested lists are not independent instructions.
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in ("document", "section"):
            stack.extend(reversed(node.named_children))
        elif node.type == "list":
            yield from (
                item for item in node.named_children if item.type == "list_item"
            )
        elif node.type == "paragraph":
            yield node


def _entry(node: Node, lines: list[str]) -> Entry | None:
    row = node.start_point.row
    raw = lines[row].rstrip("\r\n")
    if not raw or len(raw) > md.MAX_ENTRY_LENGTH:
        return None
    if node.type == "paragraph":
        if node.end_point.row - (node.end_point.column == 0) != row:
            return None
        return Entry(row, raw)
    if not (match := _BULLET.fullmatch(raw)):
        return None
    # A list item can own continuation blocks, blank lines or child lists.
    paragraphs = [n for n in node.named_children if n.type == "paragraph"]
    if len(paragraphs) != 1 or any(
        n.type not in ("paragraph", "block_continuation")
        and not n.type.startswith(("list_marker_", "task_list_marker_"))
        for n in node.named_children
    ):
        return None
    end = paragraphs[0].end_point
    if end.row - (end.column == 0) != row:
        return None
    marker, check, text = match.groups()
    return Entry(row, text, marker, None if check is None else check != " ")


def parse(parser: Parser, path: str, raw: bytes) -> Document:
    if b"\0" in raw:
        raise ValueError(md.INVALID_DOCUMENT.format(path=path))
    try:
        source = raw.decode()
    except UnicodeDecodeError as error:
        raise ValueError(md.INVALID_DOCUMENT.format(path=path)) from error
    lines = StringIO(source).readlines()
    root = parser.parse(raw).root_node
    headings = tier._collect_headings(root)
    title = tier._heading_text(headings[0], raw) if headings else ""
    metadata = tier.parse_front_matter(source)
    purpose = metadata.get("purpose", "")
    scope = metadata.get("scope", "")
    if not isinstance(purpose, str) or not isinstance(scope, str):
        raise ValueError(md.INVALID_METADATA.format(path=path))
    entries = [entry for node in _blocks(root) if (entry := _entry(node, lines))]
    kind = purpose_name(purpose) or _infer(Path(path).stem) or _infer(title)
    if not kind and any(entry.done is not None for entry in entries):
        kind = "todo"
    return Document(path, kind, bool(purpose), scope, title, lines, entries)


def corpus(files: ProjectFiles, parser: Parser, directory: str) -> list[Document]:
    files.verify_root_unchanged()
    root, folder = _resolve_search_dir(files.root, directory)
    total = 0
    docs: list[Document] = []
    for path, absolute in _walk_repo_files(root, folder):
        if (
            absolute.suffix.casefold() not in tier.DOCUMENT_EXTENSIONS
            or is_vcs_internal(absolute, root)
        ):
            continue
        with files.open_bytes(absolute, resolve=False) as handle:
            raw = handle.read(md.MAX_DOCUMENT_BYTES + 1)
        total += len(raw)
        if (
            len(docs) >= md.MAX_DOCUMENTS
            or total > md.MAX_CORPUS_BYTES
            or len(raw) > md.MAX_DOCUMENT_BYTES
        ):
            raise ValueError(md.CORPUS_LIMIT)
        docs.append(parse(parser, path, raw))
    return docs
