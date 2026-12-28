"""Markdown authoring constraints and messages."""

from enum import StrEnum


class MarkdownAction(StrEnum):
    REVIEW = "review"
    APPEND = "append"
    SYNC = "sync"
    CONSOLIDATE = "consolidate"


PLAN = "planning"
PURPOSE_WORDS = {
    PLAN: frozenset({"plan", "plans", "planning", "roadmap"}),
    "summary": frozenset({"summary", "summaries", "recap", "overview"}),
    "todo": frozenset({"todo", "todos", "tasks", "checklist"}),
    "spec": frozenset({"spec", "specs", "specification", "requirements"}),
}
MAX_DOCUMENTS = 1000
MAX_CORPUS_BYTES = 16 * 1024 * 1024
MAX_DOCUMENT_BYTES = 1024 * 1024
MAX_ENTRY_LENGTH = 2048
MAX_EDITS = 24
MAX_PREVIEW_BYTES = 128 * 1024
MAX_FINDINGS = 20

NO_GRAMMAR = "Markdown authoring requires the treesitter-full extra."
INVALID_DOCUMENT = "Cannot review {path} as a UTF-8 Markdown document."
INVALID_METADATA = "Use a single purpose and scope in {path}."
CORPUS_LIMIT = "Review a smaller directory (1,000 documents, 1 MiB each, 16 MiB total)."
INVALID_ACTION = "Choose review, append, sync or consolidate."
UNKNOWN_TARGET = "Choose an existing visible Markdown file in the requested scope."
INVALID_ENTRY = "Use one standalone goal or unordered list item up to 2,048 characters."
UNSAFE_EDIT = "This change would alter the surrounding Markdown structure in {path}."
NO_MATCH = "Choose one unambiguous previous entry in {path}."
CONFLICT = "Resolve conflicting task states for {text} first."
INVALID_PEERS = "Choose other plans in the same scope by their listed paths."
NO_PORTABLE_ENTRIES = "No standalone plain list items to move from {path}."
EDIT_LIMIT = "Narrow the change to 24 files and a 128 KiB preview."
STALE = "The requested change differs from the preview. Review the diff again."
NO_EDITS = "This request produces no changes."
INVALID_OPTIONS = "Review the action's allowed parameters."
READ_ERROR = "Could not read or update the Markdown files."
MOVED = "[Consolidated plan]({link})"
ORIGIN = "## From [{name}]({link})"
