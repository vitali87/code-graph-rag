"""Extract-function planning and rewriting."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from .. import graph_query
from ..graph_query import QueryFn
from ..language_spec import get_language_for_extension
from ..parser_loader import load_parsers
from .contract import Expectation, Reingest
from .extract_scope import (
    _JS_DECLARATORS,
    _JS_LANGUAGES,
    _analyse,
    _binds,
    _body_statements,
    _dedent,
    _early_exit,
    _indent_of,
    _parameter_names,
    _reindent,
    _Span,
    _split_span,
    _string_lines,
    _targets,
)
from .extract_transaction import _commit, _enforce
from .extract_types import ExtractRefused, ExtractReport
from .move import _definition_at, _text
from .patcher import Patcher
from .rename import _name_token
from .transaction import StagedTree, VerificationResult

# Only a function or method body can become a call: a class or module body
# also has a `body` field, but its statements are declarations whose scope
# the extraction would change (Copilot, PR #2062).
_CALLABLE_LABELS = frozenset({cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value})
# Every function form starts its own async context, so an `await` inside a
# nested function (arrows included) does not make the span itself await.
_FUNCTION_SCOPES = frozenset(
    {
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_LAMBDA,
        cs.TS_PY_CLASS_DEFINITION,
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_FUNCTION_EXPRESSION,
        cs.TS_GENERATOR_FUNCTION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_METHOD_DEFINITION,
        cs.TS_ARROW_FUNCTION,
        cs.TS_CLASS_DECLARATION,
        cs.TS_CLASS_EXPRESSION,
    }
)
# An arrow function inherits `this` and `arguments` from its enclosing
# function, so only the other function forms hide them.
_JS_RECEIVER_SCOPES = _FUNCTION_SCOPES - {cs.TS_ARROW_FUNCTION}
# `await` (Python and JS), the `async` of `async for`/`async with`, and the
# `await (X)()` call the JS grammar spells with an identifier.
_AWAIT_TOKENS = frozenset({cs.JS_AWAIT_IDENTIFIER, "async"})
# A name inside a TypeScript type's text: a type parameter it may refer to.
_TS_NAME = re.compile(r"[A-Za-z_$][\w$]*")


class Extractor:
    def __init__(
        self,
        repo_root: Path,
        fetch_all: QueryFn,
        project_name: str,
        verify: Callable[[StagedTree], VerificationResult | bool | None] | None = None,
        reingest: Reingest | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.fetch_all = fetch_all
        self.project = project_name
        self.verify = verify
        self.reingest = reingest
        self._parsers = load_parsers()[0]

    def _parse(
        self, path: str, source: bytes
    ) -> tuple[cs.SupportedLanguage | None, Node]:
        language = get_language_for_extension(Path(path).suffix)
        parser = self._parsers.get(language) if language is not None else None
        if parser is None:
            raise ExtractRefused(f"No grammar for {path}; the span cannot be extracted")
        return language, parser.parse(source).root_node

    def _locate(
        self, qn: str, patcher: Patcher
    ) -> tuple[str, Node, cs.SupportedLanguage | None, bytes, str]:
        row = graph_query.definition(self.fetch_all, self.project, qn, self.repo_root)
        if not row["found"] or not row["path"]:
            raise ExtractRefused(cs.EXTRACT_UNKNOWN.format(qn=qn))
        if row["label"] not in _CALLABLE_LABELS:
            raise ExtractRefused(
                "{qn} is a {label}, not a function or method; only a function body can be extracted".format(
                    qn=qn, label=row["label"]
                )
            )
        path = row["path"]
        source = patcher.source(path)
        language, root = self._parse(path, source)
        name = (row["name"] or qn.rsplit(cs.SEPARATOR_DOT, 1)[-1]).split("(")[0]
        token = _name_token(
            source, language, row["start_line"] or 1, row["end_line"] or 1, name
        )
        node = _definition_at(root, *token) if token else None
        if node is None or node.child_by_field_name(cs.FIELD_BODY) is None:
            raise ExtractRefused(
                cs.EXTRACT_NO_DEFINITION_TOKEN.format(qn=qn, path=path)
            )
        return path, node, language, source, str(row["label"])

    def plan(
        self, qn: str, span: tuple[int, int], new_name: str
    ) -> tuple[ExtractReport, Patcher]:
        if not re.fullmatch(r"[A-Za-z_]\w*", new_name):
            raise ExtractRefused(cs.RENAME_BAD_NAME.format(name=new_name))
        patcher = Patcher(self.repo_root)
        path, node, language, source, label = self._locate(qn, patcher)
        start, end = span
        parts = _split_span(node, start, end)
        _refuse_early_exit(parts)
        _refuse_await(parts)
        inputs, outputs = _analyse(node, parts)
        is_method = label == cs.NodeLabel.METHOD.value
        py_method, js_method = _method_forms(qn, node, language, parts, is_method)
        if py_method is not None:
            inputs = [i for i in inputs if i != py_method.receiver]
        holder = _definition_holder(node)
        _refuse_destination_collision(
            holder, new_name, is_method=py_method is not None or js_method is not None
        )
        if py_method is None and js_method is None:
            _refuse_shadowed_helper(node, new_name)
        # Generated text follows the file's newline style, so a CRLF file does
        # not gain LF-only lines (Greptile, PRs #2060 and #2062).
        newline = "\r\n" if b"\r\n" in source else "\n"
        first, last = parts.statements[0], parts.statements[-1]
        _refuse_shared_lines(source, first, last)
        span_start = source.rfind(b"\n", 0, first.start_byte) + 1
        span_end = _line_end(source, last.end_byte)
        body_indent = _indent_of(source, first)
        literal_lines = _string_lines(parts.statements, first.start_point[0])
        body_text = _dedent(
            source[span_start:span_end]
            .decode(cs.ENCODING_UTF8, errors="replace")
            .replace("\r\n", "\n")
            .rstrip("\n"),
            body_indent,
            literal_lines,
        )
        # The new function goes right after the enclosing definition (or
        # its decorator/export wrapper), at the same indentation.
        def_indent = _indent_of(source, holder)
        if language in _JS_LANGUAGES:
            function_text, call_text = _js_helper_and_call(
                node,
                new_name,
                inputs,
                outputs,
                body_text,
                def_indent,
                body_indent,
                parts,
                js_method,
                language == cs.SupportedLanguage.TS,
                literal_lines,
            )
        else:
            function_text, call_text = _python_helper_and_call(
                new_name,
                inputs,
                outputs,
                body_text,
                def_indent,
                body_indent,
                py_method,
                literal_lines,
            )
        function_text = function_text.replace("\n", newline)
        call_text = call_text.replace("\n", newline)
        patcher.replace_span(path, (span_start, span_end), call_text)
        after_def = _line_end(source, holder.end_byte)
        patcher.replace_span(path, (after_def, after_def), function_text)
        owner = qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
        report = ExtractReport(
            qualified_name=qn,
            new_qualified_name=f"{owner}{cs.SEPARATOR_DOT}{new_name}",
            path=path,
            span=(start, end),
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            applied=False,
            transaction_id="",
            files=(path,),
            diff="",
            message=f"{len(inputs)} input(s) become parameters, {len(outputs)} output(s) are returned",
        )
        return report, patcher

    def apply(self, qn: str, span: tuple[int, int], new_name: str) -> ExtractReport:
        report, patcher = self.plan(qn, span, new_name)
        outcome, broken = _commit(patcher, self.repo_root, self.verify, self.project)
        if broken:
            return report._replace(
                message="Extract rolled back: {files} would no longer parse".format(
                    files=", ".join(broken)
                )
            )
        # `_commit` returns no outcome only alongside broken files.
        assert outcome is not None
        report = report._replace(
            applied=outcome.applied,
            transaction_id=outcome.transaction_id,
            files=outcome.files,
            diff=outcome.diff,
            message=outcome.message,
        )
        if outcome.applied and self.reingest is not None:
            expectation = Expectation(
                operation=cs.CONTRACT_OP_EXTRACT,
                added=(report.new_qualified_name,),
                caller_count_unchanged=False,
            )
            enforced = _enforce(
                report.files,
                report.transaction_id,
                report.message,
                expectation,
                self.fetch_all,
                self.project,
                self.repo_root,
                self.reingest,
                cs.EXTRACT_CONTRACT_FAILED,
            )
            report = report._replace(**enforced._asdict())
        return report


def _refuse_early_exit(parts: _Span) -> None:
    """Refuse a span with a statement that leaves it early."""
    exit_node = next(
        (e for e in (_early_exit(s) for s in parts.statements) if e is not None),
        None,
    )
    if exit_node is not None:
        raise ExtractRefused(
            cs.EXTRACT_EARLY_EXIT.format(
                kind=exit_node.type, line=exit_node.start_point[0] + 1
            )
        )


def _refuse_await(parts: _Span) -> None:
    """Refuse a span that awaits outside any nested function of its own."""
    awaited = _first_in_scope(
        parts.statements,
        lambda n: (
            n.type in _AWAIT_TOKENS
            or (n.type == cs.TS_IDENTIFIER and _text(n) == cs.JS_AWAIT_IDENTIFIER)
        ),
        _FUNCTION_SCOPES,
    )
    if awaited is not None:
        # The helper would be synchronous and its call un-awaited, which
        # neither parser accepts (Greptile, PR #2062).
        raise ExtractRefused(
            f"The span awaits (`{_text(awaited)}` at line {awaited.start_point[0] + 1}); a synchronous helper cannot hold it"
        )


def _method_forms(
    qn: str,
    definition: Node,
    language: cs.SupportedLanguage | None,
    parts: _Span,
    is_method: bool,
) -> tuple[_PyMethod | None, _JsMethod | None]:
    """How a helper extracted from a method is declared and called, once
    the language's own refusals pass; (None, None) for a plain function."""
    if language in _JS_LANGUAGES:
        js_method = (
            _js_method_form(qn, definition)
            if is_method or definition.type == cs.TS_METHOD_DEFINITION
            else None
        )
        _refuse_lost_js_context(parts, receiver_kept=js_method is not None)
        _refuse_outer_writes(definition, parts)
        return None, js_method
    if language == cs.SupportedLanguage.PYTHON:
        _refuse_shared_names(definition, parts)
        return (_py_method_form(qn, definition) if is_method else None), None
    return None, None


def _definition_holder(definition: Node) -> Node:
    """The definition, or the decorator/export wrapper that holds it."""
    parent = definition.parent
    if parent is not None and parent.type in (
        cs.TS_PY_DECORATED_DEFINITION,
        cs.TS_EXPORT_STATEMENT,
    ):
        return parent
    return definition


def _line_end(source: bytes, offset: int) -> int:
    """The offset just past the newline ending the line `offset` is on."""
    newline = source.find(b"\n", offset)
    return len(source) if newline < 0 else newline + 1


def _python_helper_and_call(
    new_name: str,
    inputs: list[str],
    outputs: list[str],
    body_text: str,
    def_indent: str,
    body_indent: str,
    method: _PyMethod | None,
    literal_lines: frozenset[int],
) -> tuple[str, str]:
    receiver = method.receiver if method else None
    params = ([receiver] if receiver else []) + inputs
    lines = [method.decorator] if method and method.decorator else []
    lines.append(f"def {new_name}({', '.join(params)}):")
    # The body's string continuation lines keep their exact text through
    # both indentations; `keep` follows them past the header lines.
    keep = frozenset(n + len(lines) for n in literal_lines)
    lines.append(_reindent(body_text, "    ", literal_lines))
    if outputs:
        lines.append(f"    return {', '.join(outputs)}")
    function_text = "\n\n" + _reindent("\n".join(lines), def_indent, keep) + "\n"
    callee = f"{method.caller}.{new_name}" if method else new_name
    call = f"{callee}({', '.join(inputs)})"
    if outputs:
        call = f"{', '.join(outputs)} = {call}"
    return function_text, f"{body_indent}{call}\n"


_JS_CLASS_MEMBERS = frozenset(
    {
        cs.TS_METHOD_DEFINITION,
        cs.TS_PUBLIC_FIELD_DEFINITION,
        cs.TS_JS_FIELD_DEFINITION,
        cs.TS_METHOD_SIGNATURE,
    }
)


def _js_import_binds(node: Node, out: list[str]) -> None:
    """Local names bound by a JS/TS `import` statement."""
    for child in node.named_children:
        if child.type != cs.TS_IMPORT_CLAUSE:
            continue
        _js_import_clause_binds(child, out)


def _js_import_clause_binds(clause: Node, out: list[str]) -> None:
    stack = [clause]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_IMPORT_SPECIFIER:
            target = current.child_by_field_name(
                cs.FIELD_ALIAS
            ) or current.child_by_field_name(cs.FIELD_NAME)
            if target is not None:
                _targets(target, out)
            continue
        if current.type == cs.TS_NAMESPACE_IMPORT:
            for part in current.named_children:
                _targets(part, out)
            continue
        if current.type == cs.TS_IDENTIFIER:
            _targets(current, out)
            continue
        stack.extend(reversed(current.named_children))


def _js_class_member_names(class_body: Node, out: list[str]) -> None:
    for member in class_body.named_children:
        if member.type not in _JS_CLASS_MEMBERS:
            continue
        name_node = member.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and (name := _text(name_node)) and name not in out:
            out.append(name)


_EXTRA_NAMED_DECLS = frozenset(
    {
        cs.TS_FUNCTION_SIGNATURE,
        cs.TS_TYPE_ALIAS_DECLARATION,
        cs.TS_INTERFACE_DECLARATION,
    }
)


def _extra_decl_binds(node: Node, out: list[str]) -> None:
    """Bindings from TS ambient/type/interface declarations and Python `type`
    aliases that `_binds` does not walk."""
    if node.type == cs.TS_AMBIENT_DECLARATION:
        for child in node.named_children:
            _extra_decl_binds(child, out)
        return
    if node.type in _EXTRA_NAMED_DECLS:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None and (name := _text(name_node)) and name not in out:
            out.append(name)
        return
    if node.type == cs.TS_PY_TYPE_ALIAS_STATEMENT:
        left = node.child_by_field_name(cs.TS_FIELD_LEFT)
        if left is not None:
            _targets(left, out)


def _scope_child_binds(child: Node, out: list[str]) -> None:
    # Python and JS/TS both name their import node `import_statement`: run the
    # JS clause walker (a no-op on Python) AND `_binds` (which handles Python
    # `import`/`from` statements as well as declarations and assignments).
    if child.type == cs.TS_IMPORT_STATEMENT:
        _js_import_binds(child, out)
    if child.type == cs.TS_EXPORT_STATEMENT:
        for part in child.named_children:
            _extra_decl_binds(part, out)
    else:
        _extra_decl_binds(child, out)
    _binds(child, out)


def _enclosing_scope_bindings(holder: Node, out: list[str]) -> None:
    """Every binding visible in the destination scope and its enclosing
    non-class scopes (covering arrow declarations, blocks, and nested
    functions without descending into sibling function/class bodies)."""
    current = holder.parent
    while current is not None:
        if current.type == cs.TS_CLASS_BODY:
            break
        owner = current.parent
        if owner is not None:
            if owner.type == cs.TS_PY_CLASS_DEFINITION:
                break
            out.extend(_parameter_names(owner))
            single = owner.child_by_field_name(cs.TS_FIELD_PARAMETER)
            if single is not None:
                _targets(single, out)
        for child in current.named_children:
            _scope_child_binds(child, out)
        current = current.parent


def _refuse_destination_collision(
    holder: Node, new_name: str, *, is_method: bool = False
) -> None:
    """Refuse when the destination scope (or an enclosing scope for a helper
    function) already defines `new_name` (Greptile, PR #2932)."""
    dest = holder.parent
    if dest is None:
        return
    bound: list[str] = []
    if is_method:
        if dest.type == cs.TS_CLASS_BODY:
            _js_class_member_names(dest, bound)
        else:
            for child in dest.named_children:
                _scope_child_binds(child, bound)
    else:
        _enclosing_scope_bindings(holder, bound)
    if new_name in bound:
        raise ExtractRefused(
            f"The enclosing scope already defines `{new_name}`; extracting a helper with that name would overwrite or collide with it"
        )


def _refuse_shadowed_helper(definition: Node, new_name: str) -> None:
    """The call names the helper bare, so a parameter or local of the same
    name in the edited function is what it would call (Greptile, PR #2932)."""
    bound = _parameter_names(definition)
    single = definition.child_by_field_name(cs.TS_FIELD_PARAMETER)
    if single is not None:
        _targets(single, bound)
    for statement in _body_statements(definition):
        _binds(statement, bound)
    if new_name in bound:
        raise ExtractRefused(
            f"The function already binds `{new_name}`; a call to the extracted function by that name would reach that binding instead"
        )


def _refuse_shared_lines(source: bytes, first: Node, last: Node) -> None:
    """The span is cut as whole lines, so code sharing a line with it, such
    as the header of `def emit(n): print(n)` or a one-line body's closing
    brace, would move into the helper with it (Greptile, PR #2932)."""
    line_start = source.rfind(b"\n", 0, first.start_byte) + 1
    if source[line_start : first.start_byte].strip():
        raise ExtractRefused(
            cs.EXTRACT_SHARED_LINE.format(line=first.start_point[0] + 1)
        )
    after = last.next_sibling
    while after is not None and after.start_point[0] == last.end_point[0]:
        if after.type not in (cs.TS_COMMENT, cs.CHAR_SEMICOLON):
            raise ExtractRefused(
                cs.EXTRACT_SHARED_LINE.format(line=last.end_point[0] + 1)
            )
        after = after.next_sibling


class _PyMethod(NamedTuple):
    """How a helper extracted from a Python method is declared and called."""

    decorator: str
    receiver: str | None
    caller: str


def _py_method_form(qn: str, definition: Node) -> _PyMethod:
    """A helper keeps its method's binding: a class method's helper is a
    class method called through its `cls`, and a static method's helper is
    a static method called through the class, since a bare name inside a
    method does not see the class body (Greptile, PR #2932)."""
    holder = definition.parent
    decorators = (
        [
            _text(d.named_children[0])
            for d in holder.children
            if d.type == cs.TS_PY_DECORATOR and d.named_children
        ]
        if holder is not None and holder.type == cs.TS_PY_DECORATED_DEFINITION
        else []
    )
    params = _parameter_names(definition)
    if static := next((d for d in decorators if d in cs.STATIC_DECORATORS), None):
        owner = _py_class_name(holder or definition)
        if owner is None:
            raise ExtractRefused(cs.EXTRACT_PY_UNSUPPORTED_METHOD.format(qn=qn))
        return _PyMethod(f"{cs.DECORATOR_AT}{static}", None, owner)
    if bound := next((d for d in decorators if d in cs.CLASSMETHOD_DECORATORS), None):
        if not params:
            raise ExtractRefused(cs.EXTRACT_PY_UNSUPPORTED_METHOD.format(qn=qn))
        return _PyMethod(f"{cs.DECORATOR_AT}{bound}", params[0], params[0])
    if not params or params[0] not in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS):
        raise ExtractRefused(cs.EXTRACT_PY_UNSUPPORTED_METHOD.format(qn=qn))
    return _PyMethod("", params[0], params[0])


def _py_class_name(member: Node) -> str | None:
    """The name a method body reaches its class by: the class's own name,
    unless the class is itself nested in a class body, which a method does
    not see."""
    body = member.parent
    owner = body.parent if body is not None else None
    if owner is None or owner.type != cs.TS_PY_CLASS_DEFINITION:
        return None
    outer = owner.parent
    if outer is not None and outer.type == cs.TS_PY_DECORATED_DEFINITION:
        outer = outer.parent
    enclosing = outer.parent if outer is not None else None
    if enclosing is not None and enclosing.type == cs.TS_PY_CLASS_DEFINITION:
        return None
    name = owner.child_by_field_name(cs.FIELD_NAME)
    return _text(name) if name is not None else None


_PY_SHARED = frozenset({cs.TS_PY_GLOBAL_STATEMENT, cs.TS_PY_NONLOCAL_STATEMENT})


def _refuse_shared_names(definition: Node, parts: _Span) -> None:
    """A `global` or `nonlocal` name belongs to the module or the outer
    function; written in the helper it would be the helper's own local, read
    before it is bound (Greptile, PR #2932). Carrying the declaration over
    is no fix for `nonlocal`: the helper is not nested where the original is."""
    moved = _first_in_scope(
        parts.statements, lambda n: n.type in _PY_SHARED, _FUNCTION_SCOPES
    )
    if moved is not None:
        raise ExtractRefused(
            f"The span holds the {moved.children[0].type} declaration at line {moved.start_point[0] + 1}, which the rest of the function would lose"
        )
    declared: dict[str, str] = {}
    stack = list(_body_statements(definition))
    while stack:
        current = stack.pop()
        if current.type in _FUNCTION_SCOPES:
            continue
        if current.type in _PY_SHARED:
            for name in current.named_children:
                declared.setdefault(_text(name), current.children[0].type)
            continue
        stack.extend(current.children)
    written: list[str] = []
    for statement in parts.statements:
        _binds(statement, written)
    if hit := next((name for name in written if name in declared), None):
        raise ExtractRefused(
            f"The span writes `{hit}`, which the function declares {declared[hit]}; the extracted function would bind a local of its own"
        )


class _JsMethod(NamedTuple):
    """How a helper extracted from a class method is declared and called."""

    modifier: str
    receiver: str


def _js_method_form(qn: str, definition: Node) -> _JsMethod:
    """A class method's helper must itself be a method: a class body cannot
    hold a `function` declaration (Greptile and Copilot, PRs #2060 and
    #2062). A static method calls through the class name, since `this` is
    unbound when the static is called detached."""
    body = definition.parent
    if (
        definition.type != cs.TS_METHOD_DEFINITION
        or body is None
        or body.type != cs.TS_CLASS_BODY
    ):
        raise ExtractRefused(cs.EXTRACT_JS_UNSUPPORTED_METHOD.format(qn=qn))
    if not any(child.type == cs.TS_STATIC for child in definition.children):
        return _JsMethod(modifier="", receiver=cs.TS_THIS)
    owner = body.parent.child_by_field_name(cs.FIELD_NAME) if body.parent else None
    if owner is None:
        raise ExtractRefused(cs.EXTRACT_JS_UNSUPPORTED_METHOD.format(qn=qn))
    return _JsMethod(modifier=f"{cs.TS_STATIC} ", receiver=_text(owner))


def _refuse_lost_js_context(parts: _Span, receiver_kept: bool) -> None:
    """`this` and `arguments` mean the enclosing function's receiver and
    argument list; a helper called on its own sees neither, so the result
    would change silently (Greptile, PR #2062). A helper method keeps
    `this`, never `arguments`."""
    used = _first_in_scope(
        parts.statements,
        lambda n: (
            (n.type == cs.TS_THIS and not receiver_kept)
            or (n.type == cs.TS_IDENTIFIER and _text(n) == "arguments")
        ),
        _JS_RECEIVER_SCOPES,
    )
    if used is not None:
        raise ExtractRefused(
            f"The span uses `{_text(used)}` at line {used.start_point[0] + 1}, which the extracted function would not see"
        )


def _refuse_outer_writes(definition: Node, parts: _Span) -> None:
    """A name the span writes that the function never declares is an outer
    binding, or an undeclared global. The helper would declare it as its
    own local, so the write would never reach the binding the rest of the
    program reads (Greptile, PR #2932)."""
    declared = _js_declarations(definition, parts)
    outer = next(
        (n for n in _assigned_names(parts.statements) if n not in declared), None
    )
    if outer is not None:
        raise ExtractRefused(
            f"The span writes `{outer}`, which the function does not declare; the extracted function would write a local of its own instead"
        )


_JS_NAMED_DECLARATIONS = frozenset(
    {
        cs.TS_FUNCTION_DECLARATION,
        cs.TS_GENERATOR_FUNCTION_DECLARATION,
        cs.TS_CLASS_DECLARATION,
    }
)


def _js_declarations(definition: Node, parts: _Span) -> set[str]:
    """Names the function declares where the span sees them: its parameters,
    its top-level declarations, every `var` in it (they hoist to the
    function), and the catch and loop bindings inside the span itself."""
    names = set(_parameter_names(definition))
    single = definition.child_by_field_name(cs.TS_FIELD_PARAMETER)
    if single is not None:
        names.add(_text(single))
    found: list[str] = []
    for statement in _body_statements(definition):
        if statement.type in _JS_NAMED_DECLARATIONS:
            named = statement.child_by_field_name(cs.FIELD_NAME)
            if named is not None:
                names.add(_text(named))
        elif statement.type in (cs.TS_LEXICAL_DECLARATION, cs.TS_VARIABLE_DECLARATION):
            _binds(statement, found)
    _js_inner_declarations(definition, parts, found)
    return names | set(found)


def _js_inner_declarations(definition: Node, parts: _Span, found: list[str]) -> None:
    """Add to `found` every `var` the function holds outside nested
    functions, and the catch and loop bindings inside the span."""
    span_ids = {statement.id for statement in parts.statements}
    stack = list(_body_statements(definition))
    while stack:
        current = stack.pop()
        if current.type in _FUNCTION_SCOPES:
            continue
        if current.type == cs.TS_VARIABLE_DECLARATION:
            _binds(current, found)
        elif (binding := _block_binding(current)) is not None and _within(
            current, span_ids
        ):
            _targets(binding, found)
        stack.extend(current.children)


def _block_binding(node: Node) -> Node | None:
    """The binding a `catch (e)` or a declaring `for (const k of ...)`
    introduces, or None for any other node."""
    if node.type == cs.TS_JS_CATCH_CLAUSE or (
        node.type == cs.TS_FOR_IN_STATEMENT
        and node.child_by_field_name(cs.FIELD_KIND) is not None
    ):
        return node.child_by_field_name(
            cs.TS_FIELD_PARAMETER
        ) or node.child_by_field_name(cs.FIELD_LEFT)
    return None


def _within(node: Node, ids: set[int]) -> bool:
    current: Node | None = node
    while current is not None:
        if current.id in ids:
            return True
        current = current.parent
    return False


def _first_in_scope(
    statements: list[Node], match: Callable[[Node], bool], scopes: frozenset[str]
) -> Node | None:
    """First node in the statements satisfying `match`, not descending into
    the nested `scopes`."""
    stack = list(reversed(statements))
    while stack:
        current = stack.pop()
        if current.type in scopes:
            continue
        if match(current):
            return current
        stack.extend(reversed(current.children))
    return None


def _js_helper_and_call(
    definition: Node,
    new_name: str,
    inputs: list[str],
    outputs: list[str],
    body_text: str,
    def_indent: str,
    body_indent: str,
    parts: _Span,
    method: _JsMethod | None,
    typed: bool,
    literal_lines: frozenset[int],
) -> tuple[str, str]:
    annotations = _js_param_annotations(definition)
    if typed:
        annotations = _ts_input_types(definition, parts, inputs, annotations)
    params = [f"{name}{annotations.get(name, '')}" for name in inputs]
    generics, type_args = (
        _carried_type_parameters(definition, params, parts) if typed else ("", "")
    )
    header = (
        f"{method.modifier}{new_name}{generics}"
        if method
        else f"function {new_name}{generics}"
    )
    lines = [f"{header}({', '.join(params)}) {{"]
    # A name the span assigns without declaring it is the enclosing
    # function's local; moved into the helper it would be an undeclared
    # global, which strict code rejects. Once overwrites stopped counting as
    # reads such a name is no longer a parameter either, so declare it here.
    if undeclared := [
        name for name in _assigned_names(parts.statements) if name not in inputs
    ]:
        lines.append(f"  let {', '.join(undeclared)};")
    keep = frozenset(n + len(lines) for n in literal_lines)
    lines.append(_reindent(body_text, "  ", literal_lines))
    if len(outputs) == 1:
        lines.append(f"  return {outputs[0]};")
    elif outputs:
        lines.append(f"  return {{ {', '.join(outputs)} }};")
    lines.append("}")
    function_text = "\n" + _reindent("\n".join(lines), def_indent, keep) + "\n"
    callee = f"{method.receiver}.{new_name}" if method else new_name
    call = f"{callee}{type_args}({', '.join(inputs)})"
    text = _js_call_statement(call, outputs, parts, body_indent)
    return function_text, f"{body_indent}{text}\n"


def _js_call_statement(
    call: str, outputs: list[str], parts: _Span, body_indent: str
) -> str:
    """The statement that calls the helper and takes back its outputs:
    declared again where the span declared them, assigned where not."""
    declared_in_span: list[str] = []
    for statement in parts.statements:
        _binds(statement, declared_in_span)
    fresh = [
        name
        for name in outputs
        if name in declared_in_span and _declared_here(parts.statements, name)
    ]
    keyword = _declaration_keyword(parts, fresh)
    if not outputs:
        return f"{call};"
    if len(outputs) == 1:
        return (
            f"{keyword} {outputs[0]} = {call};" if fresh else f"{outputs[0]} = {call};"
        )
    if len(fresh) == len(outputs):
        return f"{keyword} {{ {', '.join(outputs)} }} = {call};"
    # Some outputs are new and some reassign outer names: declare the new
    # ones first, or the destructuring assigns undeclared names and strict
    # code throws (Greptile, PR #2062).
    declare = f"let {', '.join(fresh)};\n{body_indent}" if fresh else ""
    return f"{declare}({{ {', '.join(outputs)} }} = {call});"


_JS_ASSIGNMENTS = frozenset(
    {
        cs.TS_JS_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_AUGMENTED_ASSIGNMENT_EXPRESSION,
        cs.TS_JS_UPDATE_EXPRESSION,
    }
)


def _assigned_names(statements: list[Node]) -> list[str]:
    """Plain names the span assigns but does not declare, in order.

    Nested functions are skipped: their assignments run in their own scope
    or, for a closure over an outer name, are not the helper's to declare.
    """
    found: list[str] = []
    stack = list(reversed(statements))
    while stack:
        current = stack.pop()
        if current.type in cs.JS_TS_FUNCTION_NODES:
            continue
        if current.type in _JS_ASSIGNMENTS:
            target = current.child_by_field_name(
                cs.FIELD_LEFT
            ) or current.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
            if target is not None and target.type == cs.TS_IDENTIFIER:
                name = _text(target)
                if name not in found and not _declared_here(statements, name):
                    found.append(name)
        stack.extend(reversed(current.children))
    return found


def _declared_here(statements: list[Node], name: str) -> bool:
    return _declarator(statements, name, _FUNCTION_SCOPES) is not None


def _declarator(
    statements: list[Node], name: str, skip: frozenset[str] = frozenset()
) -> Node | None:
    for statement in statements:
        stack = [statement]
        while stack:
            current = stack.pop()
            if current.type in skip:
                continue
            if current.type in _JS_DECLARATORS:
                named = current.child_by_field_name(cs.FIELD_NAME)
                if named is not None and _pattern_declares(named, name):
                    return current
            stack.extend(current.children)
    return None


def _pattern_declares(target: Node, name: str) -> bool:
    bound: list[str] = []
    _targets(target, bound)
    return name in bound


def _declaration_keyword(parts: _Span, fresh: list[str]) -> str:
    """How the call declares the outputs the span declared: `const` unless
    later code writes one, which a `const` rejects at runtime (Greptile,
    PR #2932); a `var` stays a `var`, so a later redeclaration still parses."""
    kinds: set[str | None] = set()
    for name in fresh:
        declarator = _declarator(parts.statements, name, _FUNCTION_SCOPES)
        holder = declarator.parent if declarator is not None else None
        kinds.add(holder.type if holder is not None else None)
    if kinds == {cs.TS_VARIABLE_DECLARATION}:
        return cs.TS_JS_VAR_KIND
    written = _written_names(parts.after)
    if cs.TS_VARIABLE_DECLARATION in kinds or any(n in written for n in fresh):
        return "let"
    return "const"


def _written_names(statements: list[Node]) -> set[str]:
    """Plain names any assignment or update in `statements` writes, nested
    functions included: a closure that writes the name runs later."""
    found: set[str] = set()
    stack = list(statements)
    while stack:
        current = stack.pop()
        if current.type in _JS_ASSIGNMENTS:
            target = current.child_by_field_name(
                cs.FIELD_LEFT
            ) or current.child_by_field_name(cs.TS_JS_FIELD_ARGUMENT)
            if target is not None and target.type == cs.TS_IDENTIFIER:
                found.add(_text(target))
        stack.extend(current.children)
    return found


def _ts_input_types(
    definition: Node, parts: _Span, inputs: list[str], annotations: dict[str, str]
) -> dict[str, str]:
    """Each input's declared type: its parameter's annotation, or the one on
    the local declaration before the span. An untyped parameter stays
    untyped, as implicit as in the original; any other input with no
    annotation refuses, since strict mode rejects an untyped parameter the
    original had inferred (Greptile, PR #2932)."""
    typed = dict(annotations)
    implicit = _implicit_parameters(definition)
    for name in inputs:
        if name in typed or name in implicit:
            continue
        declarator = _declarator(parts.before, name, _FUNCTION_SCOPES)
        named = (
            declarator.child_by_field_name(cs.FIELD_NAME)
            if declarator is not None
            else None
        )
        # Only a plain identifier declarator (`const x: T = ...`) annotates
        # `name` directly; a destructuring declarator (`const { x }: Obj = ...`)
        # annotates the whole pattern, not `x`.
        annotation = (
            declarator.child_by_field_name(cs.FIELD_TYPE)
            if declarator is not None
            and named is not None
            and named.type == cs.TS_IDENTIFIER
            and _text(named) == name
            else None
        )
        if annotation is None:
            raise ExtractRefused(
                f"The span reads `{name}`, whose type is not declared; the extracted function's parameter would be an implicit any"
            )
        typed[name] = _text(annotation)
    return typed


def _carried_type_parameters(
    definition: Node, params: list[str], parts: _Span
) -> tuple[str, str]:
    """The function's own type parameters the helper names, as the helper
    declares them and as its call passes them.

    The helper sits beside the function, outside its `<T>`, so a carried
    `x: T` named nothing there (TS2304). An enclosing
    class's or function's parameters stay in scope beside it. A parameter
    a kept one's constraint or default names is kept too, and the call
    passes them explicitly: one the body alone uses has nothing to infer
    it from.
    """
    holder = definition.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
    declared = [
        p
        for p in (holder.named_children if holder is not None else [])
        if p.type == cs.TS_TYPE_PARAMETER
    ]
    names = {_text(p.child_by_field_name(cs.FIELD_NAME)): p for p in declared}
    needed = set(_TS_NAME.findall(" ".join(params))) | {
        _text(n)
        for statement in parts.statements
        for n in _descendants(statement)
        if n.type == cs.TS_TYPE_IDENTIFIER
    }
    keep: set[str] = set()
    pending = [name for name in names if name in needed]
    while pending:
        name = pending.pop()
        if name in keep:
            continue
        keep.add(name)
        node = names[name]
        own = node.child_by_field_name(cs.FIELD_NAME)
        bounds = " ".join(_text(c) for c in node.named_children if c != own)
        pending.extend(n for n in _TS_NAME.findall(bounds) if n in names)
    kept = [name for name in names if name in keep]
    if not kept:
        return "", ""
    return (
        f"<{', '.join(_text(names[name]) for name in kept)}>",
        f"<{', '.join(kept)}>",
    )


def _descendants(node: Node) -> list[Node]:
    out: list[Node] = []
    stack = [node]
    while stack:
        current = stack.pop()
        out.append(current)
        stack.extend(current.children)
    return out


def _implicit_parameters(definition: Node) -> set[str]:
    """Plain parameters with neither a type nor a default: implicitly `any`."""
    params = definition.child_by_field_name(cs.FIELD_PARAMETERS)
    out: set[str] = set()
    for child in params.named_children if params is not None else []:
        pattern = child.child_by_field_name(cs.TS_FIELD_PATTERN)
        if (
            pattern is not None
            and pattern.type == cs.TS_IDENTIFIER
            and child.child_by_field_name(cs.FIELD_TYPE) is None
            and child.child_by_field_name(cs.FIELD_VALUE) is None
        ):
            out.add(_text(pattern))
    return out


def _js_param_annotations(definition: Node) -> dict[str, str]:
    params = definition.child_by_field_name(cs.FIELD_PARAMETERS)
    out: dict[str, str] = {}
    if params is None:
        return out
    for child in params.named_children:
        pattern = child.child_by_field_name(cs.TS_FIELD_PATTERN)
        annotation = child.child_by_field_name(cs.FIELD_TYPE)
        if pattern is not None and annotation is not None:
            out[_text(pattern)] = _text(annotation)
    return out


# --- inline ------------------------------------------------------------------------
