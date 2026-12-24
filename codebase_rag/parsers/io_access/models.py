from __future__ import annotations

from dataclasses import dataclass

from tree_sitter import Node

from ... import constants as cs
from .constants import (
    MODE_READ_CHAR,
    MODE_UPDATE_CHAR,
    MODE_WRITE_CHARS,
    IODirection,
    ResourceKind,
    UrlSyntax,
)


@dataclass(frozen=True)
class IOSink:
    """A call whose invocation reads from or writes to an I/O resource."""

    callee: str
    kind: ResourceKind
    direction: IODirection
    target_arg: int | None = None
    mode_arg: int | None = None
    target_kw: str | None = None
    mode_kw: str | None = None
    # fetch-style calls carry the HTTP verb in an options object at this
    # positional index ({method: 'POST'}); the verb overrides `direction`.
    method_options_arg: int | None = None
    # A keyword naming the stream the call writes to (Python `print(file=)`):
    # absent or None keeps `kind`, a standard stream or a bound handle
    # replaces it.
    stream_kw: str | None = None
    # The call returns what the resource sent back (a command's output), so,
    # unlike other writes, its result carries its arguments' taint as any
    # unknown library call's does.
    returns_output: bool = False

    def effective_direction(self, mode_literal: str | None) -> IODirection:
        if self.mode_arg is None or mode_literal is None:
            return self.direction
        if MODE_UPDATE_CHAR in mode_literal:
            return IODirection.READ_WRITE
        if any(c in mode_literal for c in MODE_WRITE_CHARS):
            return IODirection.WRITE
        if MODE_READ_CHAR in mode_literal:
            return IODirection.READ
        return self.direction


@dataclass(frozen=True)
class HandleConstructor:
    """A call whose return value is a resource handle (file, connection, ...)."""

    callee: str
    kind: ResourceKind
    target_arg: int | None = None
    target_kw: str | None = None
    # Positional arg index of an ALREADY-BOUND handle that supplies this handle's
    # identity (C# `new SqlCommand(sql, conn)` inherits conn's DB identity from
    # arg1). None where the identity is a literal target_arg.
    handle_arg: int | None = None
    # Access capability of the constructed handle. The lean write-flow walk
    # (issue #1204) suppresses write emission for a READ-only handle: `os.Open` is
    # read-only, so `f.Write` on it is not a real sink. Defaults to READ_WRITE so
    # io_access -- which never inspects this field -- is unchanged, and a
    # flag-dependent ctor (`os.OpenFile`) stays a sound may-write.
    direction: IODirection = IODirection.READ_WRITE


@dataclass(frozen=True)
class ArgHandleSink:
    """A call-shaped handle sink: the resource handle arrives as an ARGUMENT
    (libc's `fprintf(f, ...)` / `fgets(buf, n, f)`), not as a receiver."""

    callee: str
    handle_arg: int
    direction: IODirection
    # Argument indices that carry the DATA payload written to / read from the
    # handle. None means "every non-handle argument" (fprintf's format + varargs are
    # all payload). An explicit tuple pins the payload position so control metadata is
    # not mistaken for data: `fwrite(buffer, size, count, stream)` writes only arg 0,
    # so a tainted `size`/`count` is not a leak (issue #1204, flow walk only; io_access
    # ignores this field). Used by the taint-tracking FLOWS_TO walk.
    data_args: tuple[int, ...] | None = None


@dataclass(frozen=True)
class HandleBinding:
    """A local variable bound to a resource handle within one function body."""

    kind: ResourceKind
    identity: str
    base_url: Node | None = None


@dataclass(frozen=True)
class RenderedText:
    """A string-shaped expression rendered as resource identity text.

    `literal` says whether any literal text was seen (placeholders alone
    carry no identity); `static` whether nothing was left as a placeholder.
    """

    text: str
    literal: bool
    static: bool


@dataclass(frozen=True)
class UrlGrammar:
    """The node types a request-URL expression is folded from (issue #2521)."""

    syntax: UrlSyntax
    string_type: str
    content_type: str
    # `+` between a literal prefix and the rest of the URL.
    concat_type: str
    template_type: str | None = None
    substitution_type: str | None = None


PYTHON_URL_GRAMMAR = UrlGrammar(
    syntax=UrlSyntax.PYTHON,
    string_type=cs.TS_PY_STRING,
    content_type=cs.TS_PY_STRING_CONTENT,
    concat_type=cs.TS_PY_BINARY_OPERATOR,
)
GO_URL_GRAMMAR = UrlGrammar(
    syntax=UrlSyntax.GO,
    string_type=cs.TS_GO_INTERPRETED_STRING,
    content_type=cs.TS_GO_INTERPRETED_STRING_CONTENT,
    concat_type=cs.TS_BINARY_EXPRESSION,
)
JAVA_URL_GRAMMAR = UrlGrammar(
    syntax=UrlSyntax.JAVA,
    string_type=cs.TS_STRING_LITERAL,
    content_type=cs.TS_STRING_FRAGMENT,
    concat_type=cs.TS_BINARY_EXPRESSION,
)
CSHARP_URL_GRAMMAR = UrlGrammar(
    syntax=UrlSyntax.CSHARP,
    string_type=cs.TS_STRING_LITERAL,
    content_type="string_literal_content",
    concat_type=cs.TS_BINARY_EXPRESSION,
)
JS_TS_URL_GRAMMAR = UrlGrammar(
    syntax=UrlSyntax.JS_TS,
    string_type=cs.TS_STRING,
    content_type=cs.TS_STRING_FRAGMENT,
    concat_type=cs.TS_BINARY_EXPRESSION,
    template_type=cs.TS_TEMPLATE_STRING,
    substitution_type=cs.TS_TEMPLATE_SUBSTITUTION,
)
