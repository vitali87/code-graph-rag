"""Concrete-syntax-preserving patchers (issue #1529).

A rewrite that re-emits a file from an AST loses comments, whitespace and
style, and turns every rename into a diff nobody wants to review. The
patcher never re-emits: it replaces exact byte spans of the original file
and leaves everything around them untouched.

Every edit is expressed against the ORIGINAL bytes of the file, so a batch
of edits to one file needs no offset bookkeeping by the caller: the batch
is applied in one pass from the end of the file backwards, which makes the
result independent of the order the edits were queued in. Overlapping spans
are refused rather than guessed.

After patching, the file is re-parsed with its tree-sitter grammar and the
result records whether it still parses; for Go and Rust a formatter check
(`gofmt -l`, `rustfmt --check`) runs when the tool is installed, so a patch
that broke the language's canonical formatting is reported (not rewritten:
the patcher's promise is to touch only what it was asked to touch).
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Protocol

from tree_sitter import Node, Parser

from .. import constants as cs
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from ..utils.component_source import component_source
from ..utils.path_utils import program_on_path
from ..utils.source_encoding import (
    SourceEncodingError,
    encode_source,
    strict_python_source_view,
)


class SpanEdit(NamedTuple):
    """Replace `source[start:end]` (byte offsets into the original) with `text`."""

    start: int
    end: int
    text: bytes


class PatchResult(NamedTuple):
    """One file after its batch of edits was applied in memory."""

    path: str
    content: bytes
    edits: int
    parses: bool | None
    formatter: str | None
    formatted: bool | None
    message: str


class PatcherError(ValueError):
    """An edit could not be queued or applied as asked."""


class _Stager(Protocol):
    def stage(self, rel_path: str | Path, content: str | bytes | None) -> object: ...


# --- offsets ------------------------------------------------------------------


def line_col_to_byte(source: bytes, line: int, col: int) -> int:
    """Byte offset of (1-based line, 0-based byte column), the graph's convention."""
    if line < 1:
        raise PatcherError(cs.PATCH_BAD_POSITION.format(line=line, col=col))
    offset = 0
    for _ in range(line - 1):
        newline = source.find(b"\n", offset)
        if newline == -1:
            raise PatcherError(cs.PATCH_BAD_POSITION.format(line=line, col=col))
        offset = newline + 1
    line_end = source.find(b"\n", offset)
    line_len = (len(source) if line_end == -1 else line_end) - offset
    if col < 0 or col > line_len:
        raise PatcherError(cs.PATCH_BAD_POSITION.format(line=line, col=col))
    return offset + col


def byte_to_line_col(source: bytes, offset: int) -> tuple[int, int]:
    """(1-based line, 0-based byte column) of a byte offset."""
    if offset < 0 or offset > len(source):
        raise PatcherError(f"Byte offset {offset} is outside the file")
    line = source.count(b"\n", 0, offset) + 1
    line_start = source.rfind(b"\n", 0, offset) + 1
    return line, offset - line_start


def apply_span_edits(source: bytes, edits: Iterable[SpanEdit]) -> bytes:
    """Apply a batch of original-offset edits in one pass, any queue order.

    Sorted by start descending so earlier spans are never shifted by later
    replacements; two edits touching the same byte are an overlap and refused
    (an insertion at a boundary shared with a deletion is the one exception
    worth allowing, so equal `start == end` inserts are kept, applied after
    the replacement that starts there).
    """
    ordered = sorted(edits, key=lambda e: (e.start, e.end))
    previous_end = -1
    for edit in ordered:
        if edit.start < 0 or edit.end > len(source) or edit.start > edit.end:
            raise PatcherError(cs.PATCH_BAD_SPAN.format(start=edit.start, end=edit.end))
        if edit.start < previous_end:
            raise PatcherError(
                f"Edit ({edit.start}, {edit.end}) overlaps an earlier edit in the same file"
            )
        previous_end = max(previous_end, edit.end)
    out = bytearray(source)
    for edit in reversed(ordered):
        out[edit.start : edit.end] = edit.text
    return bytes(out)


# --- validation ---------------------------------------------------------------

_IDENTIFIER_TYPES = frozenset(
    {
        cs.TS_IDENTIFIER,
        cs.TS_TYPE_IDENTIFIER,
        cs.TS_PROPERTY_IDENTIFIER,
        cs.TS_SHORTHAND_PROPERTY_IDENTIFIER,
        cs.TS_PRIVATE_PROPERTY_IDENTIFIER,
        cs.TS_GO_FIELD_IDENTIFIER,
        cs.TS_GO_PACKAGE_IDENTIFIER,
        "field_identifier",
        cs.TS_PY_IDENTIFIER,
        "namespace_identifier",
        "statement_identifier",
        # tree-sitter-php spells every function, method, class and call name
        # as a `name` node (issue #2768). No other loaded grammar has that
        # node type; the `name` inside a `$var` stays out (`_identifier_at`).
        cs.TS_PHP_NAME,
    }
)

# (binary, check flags, LIVENESS flag). The liveness flag differs per tool and
# must be one the tool actually accepts: `gofmt` has no `--version` and exits 2
# on it, so a universal `--version` probe declares a perfectly good gofmt
# unusable and silently drops the Go drift check (issue #1639).
_FORMATTERS: dict[cs.SupportedLanguage, tuple[str, tuple[str, ...], str]] = {
    # gofmt -l prints the file name when it would reformat it.
    cs.SupportedLanguage.GO: (
        cs.PATCH_GOFMT,
        ("-l",),
        cs.PATCH_GOFMT_PROBE_FLAG,
    ),
    cs.SupportedLanguage.RUST: (
        cs.PATCH_RUSTFMT,
        (
            "--check",
            "--edition",
            "2021",
        ),
        cs.PATCH_VERSION_FLAG,
    ),
}


def _language_for(path: Path) -> cs.SupportedLanguage | None:
    language = get_language_for_extension(path.suffix)
    return language if isinstance(language, cs.SupportedLanguage) else None


def _identifier_at(root: Node, start: int, end: int) -> Node | None:
    """The identifier node spanning exactly [start, end), or None.

    A wrapper with the same span (a scoped or dotted name around the token)
    is walked up so the identifier inside it is what gets checked; any other
    node at that span (a string's content, a keyword) is not an identifier.
    """
    # tree-sitter's range end is inclusive; `end` here is exclusive.
    node = root.named_descendant_for_byte_range(start, max(start, end - 1))
    while node is not None and (node.start_byte, node.end_byte) == (start, end):
        if node.type in _IDENTIFIER_TYPES and not _is_php_variable(node):
            return node
        node = node.parent
    return None


def _is_php_variable(node: Node) -> bool:
    # PHP's `$helper` is a `variable_name` holding a `name` node `helper`;
    # that names a variable, never the function `helper` (bot review on PR
    # #2895).
    parent = node.parent
    return (
        node.type == cs.TS_PHP_NAME
        and parent is not None
        and parent.type == cs.TS_PHP_VARIABLE_NAME
    )


# What passes its operand's value on unchanged: `({ pad })`, `{ pad } as T`.
_JS_VALUE_WRAPPERS = cs.TS_CAST_WRAPPER_TYPES | {cs.TS_PARENTHESIZED_EXPRESSION}
_JS_MODULE = cs.JS_MODULE_KEYWORD.encode()
_JS_EXPORTS = cs.JS_EXPORTS_KEYWORD.encode()
_JS_OBJECT = cs.JS_OBJECT_NAME.encode()
_JS_OBJECT_ASSIGN = cs.JS_OBJECT_ASSIGN_METHOD.encode()
_JS_OBJECT_FREEZE = cs.JS_OBJECT_FREEZE_METHOD.encode()
_JS_KEY_PASSING_METHODS = frozenset({_JS_OBJECT_ASSIGN, _JS_OBJECT_FREEZE})


def _unwrapped(node: Node | None) -> Node | None:
    while node is not None and node.type in _JS_VALUE_WRAPPERS:
        node = next(iter(node.named_children), None)
    return node


def _is_module_exports(node: Node | None) -> bool:
    """`module.exports`, read from its nodes however it is spaced."""
    node = _unwrapped(node)
    if node is None or node.type != cs.TS_MEMBER_EXPRESSION:
        return False
    owner = node.child_by_field_name(cs.FIELD_OBJECT)
    field = node.child_by_field_name(cs.FIELD_PROPERTY)
    return (
        owner is not None
        and owner.type == cs.TS_IDENTIFIER
        and owner.text == _JS_MODULE
        and field is not None
        and field.text == _JS_EXPORTS
    )


def _is_export_object(node: Node | None) -> bool:
    # `exports` is `module.exports` until it is reassigned.
    bare = _unwrapped(node)
    return _is_module_exports(bare) or (
        bare is not None and bare.type == cs.TS_IDENTIFIER and bare.text == _JS_EXPORTS
    )


def _object_method(call: Node) -> bytes | None:
    """`m` of a call to `Object.m(...)`; None for any other call."""
    function = _unwrapped(call.child_by_field_name(cs.FIELD_FUNCTION))
    if function is None or function.type != cs.TS_MEMBER_EXPRESSION:
        return None
    owner = function.child_by_field_name(cs.FIELD_OBJECT)
    field = function.child_by_field_name(cs.FIELD_PROPERTY)
    if owner is None or owner.text != _JS_OBJECT or field is None:
        return None
    return field.text


def _is_the_export_object(node: Node) -> bool:
    """Whether an object literal's keys become the CommonJS export object's.

    Followed through whatever passes the object or its keys on: a wrapper
    (`({ pad })`), an assignment chain (`module.exports = exports = {...}`),
    `Object.freeze`, and `Object.assign`, which copies the keys onto its
    target and returns it (`Object.assign(module.exports, {...})`).
    """
    while (parent := node.parent) is not None:
        if _puts_keys_on_exports(node, parent):
            return True
        passed_on = _passed_on_by(node, parent)
        if passed_on is None:
            return False
        node = passed_on
    return False


def _puts_keys_on_exports(node: Node, parent: Node) -> bool:
    """Whether `parent` makes `node`'s keys the export object's:
    `module.exports = node` or `Object.assign(module.exports, node)`."""
    if parent.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        return _assigns(parent, node) and _is_module_exports(
            parent.child_by_field_name(cs.FIELD_LEFT)
        )
    call = parent.parent if parent.type == cs.TS_ARGUMENTS else None
    if call is None or _object_method(call) != _JS_OBJECT_ASSIGN:
        return False
    target = next((arg for arg in parent.named_children if not arg.is_extra), None)
    return target is not None and target.id != node.id and _is_export_object(target)


def _passed_on_by(node: Node, parent: Node) -> Node | None:
    """The node `parent` passes `node`'s value or keys on through: itself
    when it wraps or assigns `node`, the `Object.assign` or `Object.freeze`
    call when `node` is one of its arguments, else None."""
    if parent.type in _JS_VALUE_WRAPPERS:
        return parent
    if parent.type == cs.TS_JS_ASSIGNMENT_EXPRESSION:
        return parent if _assigns(parent, node) else None
    call = parent.parent if parent.type == cs.TS_ARGUMENTS else None
    if call is not None and _object_method(call) in _JS_KEY_PASSING_METHODS:
        return call
    return None


def _assigns(assignment: Node, node: Node) -> bool:
    """Whether `node` is the value an assignment expression assigns."""
    right = assignment.child_by_field_name(cs.FIELD_RIGHT)
    return right is not None and right.id == node.id


def _keeps_its_key(node: Node) -> bool:
    """Whether a renamed shorthand property must keep its key (issue #3252).

    `{ pad }` is `{ pad: pad }`: a key and a value, and the rename is about
    the value. Renaming the token moves the key too, which breaks every
    consumer that reads `obj.pad`, so the edit spells both out. The one
    exception is the CommonJS export object (`module.exports = { pad }`):
    its readers (`require("./u").pad`) are linked to the function and
    renamed with it, so the key moves with them.
    """
    if node.type != cs.TS_SHORTHAND_PROPERTY_IDENTIFIER:
        return False
    holder = node.parent
    return holder is None or not _is_the_export_object(holder)


@lru_cache(maxsize=8)
def _tool_runs(executable: str, probe_flag: str) -> bool:
    """Whether the binary at this path can actually run (issue #1639).

    The flag is per-tool, never assumed: `gofmt` exits 2 on `--version`, so a
    universal probe would report a working gofmt as missing and suppress the
    Go drift check entirely -- the mirror image of the bug being fixed, and
    just as silent.

    Cached on (path, flag): the answer cannot change within a process, and
    `formatter_check` is called once per patched file.
    """
    try:
        probe = subprocess.run(
            [executable, probe_flag],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=cs.PATCH_FORMATTER_TIMEOUT_S,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return probe.returncode == 0


def formatter_check(
    language: cs.SupportedLanguage | None, content: bytes, suffix: str
) -> tuple[str | None, bool | None]:
    """(tool name, formatted?) for languages with a canonical formatter.

    `None, None` when the language has none or the tool is not installed;
    the check reports, it never rewrites.

    "Not installed" is decided by INVOKING the tool, not by finding a file on
    PATH (issue #1639). Every rustup-managed toolchain leaves a shim on PATH
    for components it does not have, and that shim exits non-zero with
    "'rustfmt' is not installed for the toolchain". Judged by presence, that
    non-zero exit is indistinguishable from a real "your code is misformatted"
    verdict, so the caller was told `formatted=False` and the user read
    "applied, but rustfmt would reformat it" -- a claim about their code that
    no formatter ever made.
    """
    if language is None or language not in _FORMATTERS:
        return None, None
    tool, flags, probe_flag = _FORMATTERS[language]
    executable = program_on_path(tool)
    if executable is None or not _tool_runs(executable, probe_flag):
        return tool, None
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(content)
        temp_path = Path(handle.name)
    try:
        completed = subprocess.run(
            [executable, *flags, str(temp_path)],
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
            timeout=cs.PATCH_FORMATTER_TIMEOUT_S,
        )
    except (subprocess.SubprocessError, OSError):
        return tool, None
    finally:
        temp_path.unlink(missing_ok=True)
    if language == cs.SupportedLanguage.GO:
        return tool, completed.returncode == 0 and not completed.stdout.strip()
    return tool, completed.returncode == 0


# --- the patcher --------------------------------------------------------------


class Patcher:
    """Queue span and identifier edits per file, then apply them in memory.

    Sources are read once per file (from `overlay` when given, so a batch
    can build on an `EditTransaction`'s staged content, else from disk).
    `apply()` returns the patched bytes per file together with the parse and
    formatter verdicts; `stage_into(tx)` hands them to a transaction.
    """

    def __init__(
        self,
        repo_root: Path,
        parsers: dict[cs.SupportedLanguage, Parser] | None = None,
        overlay: dict[str, bytes] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self._parsers = parsers
        self._overlay = overlay or {}
        self._sources: dict[str, bytes] = {}
        self._raw_disk: dict[str, bytes] = {}
        self._raw_sources: dict[str, bytes] = {}
        # A Python file declaring a non-UTF-8 encoding is patched in the
        # UTF-8 view its graph columns address and re-encoded on apply.
        self._codecs: dict[str, str] = {}
        self._edits: dict[str, list[SpanEdit]] = {}

    def _relative(self, file: str | Path) -> str:
        path = Path(file)
        if not path.is_absolute():
            path = self.repo_root / path
        try:
            return path.resolve().relative_to(self.repo_root).as_posix()
        except (OSError, ValueError) as error:
            raise PatcherError(f"Path is outside the repository: {file}") from error

    def source(self, file: str | Path) -> bytes:
        key = self._relative(file)
        if key not in self._sources:
            staged = self._overlay.get(key)
            if staged is not None:
                raw = staged
            else:
                path = self.repo_root / key
                if not path.is_file():
                    raise PatcherError(cs.PATCH_NO_FILE.format(path=key))
                try:
                    raw = path.read_bytes()
                except OSError as error:
                    # A file that vanished or became unreadable between the
                    # check and the read is the same refusal as a missing one.
                    raise PatcherError(cs.PATCH_NO_FILE.format(path=key)) from error
                self._raw_disk[key] = raw
            try:
                view, codec = strict_python_source_view(
                    raw,
                    _language_for(Path(key)),
                    self.repo_root / key,
                    display_path=key,
                )
            except SourceEncodingError as error:
                raise PatcherError(str(error)) from error
            if codec is not None:
                self._codecs[key] = codec
            self._raw_sources[key] = raw
            self._sources[key] = view
        return self._sources[key]

    def raw_source(self, file: str | Path) -> bytes:
        """The exact on-disk (or overlay) bytes read before UTF-8 decoding."""
        key = self._relative(file)
        if key not in self._raw_sources:
            self.source(file)
        return self._raw_sources[key]

    def _encoded(self, key: str, content: bytes) -> bytes:
        # Written back in the encoding the file declares: as UTF-8, a
        # latin-1 `é` would become `Ã©` under the latin-1 cookie (#2901).
        codec = self._codecs.get(key)
        if codec is None:
            return content
        try:
            return encode_source(content.decode(cs.ENCODING_UTF8), codec)
        except UnicodeError as error:
            raise PatcherError(
                cs.PATCH_UNENCODABLE.format(path=key, codec=codec)
            ) from error

    def _parser(self, key: str) -> tuple[cs.SupportedLanguage | None, Parser | None]:
        language = _language_for(Path(key))
        if language is None:
            return None, None
        if self._parsers is None:
            parsers, _queries = load_parsers()
            self._parsers = dict(parsers)
        return language, self._parsers.get(language)

    def replace_span(
        self, file: str | Path, span: tuple[int, int], text: str | bytes
    ) -> None:
        """Replace original bytes `span=(start, end)` of `file` with `text`."""
        key = self._relative(file)
        source = self.source(key)
        start, end = span
        if start < 0 or end > len(source) or start > end:
            raise PatcherError(cs.PATCH_BAD_SPAN.format(start=start, end=end))
        payload = text.encode(cs.ENCODING_UTF8) if isinstance(text, str) else text
        self._edits.setdefault(key, []).append(SpanEdit(start, end, payload))

    def replace_identifier_at(
        self, file: str | Path, line: int, col: int, old: str, new: str
    ) -> None:
        """Rename the identifier that starts at (line, col) from `old` to `new`.

        The position is checked against the source (and, when a grammar is
        available, against the syntax tree): the bytes there must be exactly
        `old` as a whole identifier, or the edit is refused. So a stale
        location from the graph can never rename the wrong token.
        """
        key = self._relative(file)
        source = self.source(key)
        start = line_col_to_byte(source, line, col)
        old_bytes = old.encode(cs.ENCODING_UTF8)
        end = start + len(old_bytes)
        if source[start:end] != old_bytes:
            raise PatcherError(
                cs.PATCH_IDENTIFIER_MISMATCH.format(
                    path=key,
                    line=line,
                    col=col,
                    expected=old,
                    found=source[start:end].decode(cs.ENCODING_UTF8, errors="replace"),
                )
            )
        replacement = new
        _language, parser = self._parser(key)
        if parser is not None:
            root = parser.parse(component_source(source, Path(key).suffix)).root_node
            node = _identifier_at(root, start, end)
            if node is None or (node.start_byte, node.end_byte) != (start, end):
                raise PatcherError(f"{key}:{line}:{col} is not a whole identifier")
            if _keeps_its_key(node):
                replacement = old + cs.PATCH_SHORTHAND_KEY_SEPARATOR + new
        self._edits.setdefault(key, []).append(
            SpanEdit(start, end, replacement.encode(cs.ENCODING_UTF8))
        )

    @property
    def pending(self) -> dict[str, int]:
        return {key: len(edits) for key, edits in self._edits.items()}

    def apply(self) -> dict[str, PatchResult]:
        """Every queued file patched in memory, with its parse and format verdicts."""
        results: dict[str, PatchResult] = {}
        for key in sorted(self._edits):
            edits = self._edits[key]
            content = apply_span_edits(self.source(key), edits)
            language, parser = self._parser(key)
            parses: bool | None = None
            if parser is not None:
                view = component_source(content, Path(key).suffix)
                parses = not parser.parse(view).root_node.has_error
            tool, formatted = formatter_check(language, content, Path(key).suffix)
            if parses is False:
                message = cs.PATCH_PARSE_FAILED.format(path=key)
            elif parses is None and formatted is False:
                # The two conditions are independent, so the message has to
                # carry both. Reporting drift alone here would say the file
                # merely needs reformatting while hiding that nothing checked
                # it -- and this pair is not exotic: a language with no
                # grammar loaded is precisely one whose formatter IS often
                # installed (Rust, Go on a base install).
                message = cs.PATCH_UNVERIFIED_DRIFT.format(
                    path=key, count=len(edits), tool=tool
                )
            elif formatted is False:
                message = cs.PATCH_FORMAT_DRIFT.format(path=key, tool=tool)
            elif parses is None:
                # Three states, three messages. `parses` is `bool | None`, and
                # folding None into the OK branch told the caller a file had
                # been checked when nothing had checked it (issue #1580).
                message = cs.PATCH_UNVERIFIED.format(path=key, count=len(edits))
            else:
                message = cs.PATCH_OK.format(path=key, count=len(edits))
            results[key] = PatchResult(
                key,
                self._encoded(key, content),
                len(edits),
                parses,
                tool,
                formatted,
                message,
            )
        return results

    def stage_into(
        self, transaction: _Stager, *, check_unchanged: bool = False
    ) -> dict[str, PatchResult]:
        """Apply, then stage every result that still parses into `transaction`.

        A file whose patch no longer parses is not staged: the batch's
        transaction then has nothing from it and the caller sees the
        result's message. Formatter drift is staged (it is the caller's
        rename that changed the alignment) and reported.

        `parses` is `bool | None` and this gate is two-valued, so the third
        state has to be assigned deliberately rather than by omission. It
        is assigned to STAGING, and the reason is that refusing would be
        worse: `None` means no grammar was loaded for the language, which
        on a base install is the ordinary case for Rust and Go, and a
        refusal there turns a working edit into a silent no-op.

        That is a decision about what to WRITE, and it is safe only because
        it is paired with a decision about what to SAY: `apply` reports
        those files as `PATCH_UNVERIFIED`, or `PATCH_UNVERIFIED_DRIFT` when
        a formatter also objects, never as `PATCH_OK`. Staging a file
        checked by nothing is defensible; telling the caller it was checked
        is not (issue #1580).
        """
        from .transaction import EditTransaction

        results = self.apply()
        for key, result in results.items():
            if result.parses is not False:
                if (
                    check_unchanged
                    and isinstance(transaction, EditTransaction)
                    and key in self._raw_disk
                ):
                    transaction.stage(
                        key, result.content, expected_before=self._raw_disk[key]
                    )
                else:
                    transaction.stage(key, result.content)
        return results
