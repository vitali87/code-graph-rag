from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from loguru import logger

from ... import constants as cs
from ... import logs as ls
from ...decorators import depth_exhausted, depth_guard, recursion_guard
from ...types_defs import ASTNode, SpanBinding
from ...utils.path_utils import cached_relative_path
from ..type_guards import java_pattern
from ..utils import conflicting_declaration_spans, local_write_spans, safe_decode_text
from .utils import (
    extract_class_info,
    extract_field_info,
    extract_method_call_info,
    find_package_start_index,
    formal_parameter_type,
    get_root_node_from_module_qn,
    spread_element_type_node,
)
from .variable_types import enhanced_for_type

if TYPE_CHECKING:
    from pathlib import Path

    from ...types_defs import ASTCacheProtocol


# Classes whose declared fields stay cached. Methods are analysed class by
# class, so the classes in use at once are one file's nesting chain (anonymous
# and inner classes included). Small, because every entry keeps its parse tree
# alive.
_CLASS_FIELDS_CACHE_SIZE = 16


@lru_cache(maxsize=_CLASS_FIELDS_CACHE_SIZE)
def _body_declared_fields(body_node: ASTNode) -> tuple[tuple[str, str], ...]:
    """(name, declared type) of each field declared directly in a class body."""
    fields: list[tuple[str, str]] = []
    for child in body_node.children:
        if child.type != cs.TS_FIELD_DECLARATION:
            continue
        field_info = extract_field_info(child)
        field_name = field_info.get(cs.FIELD_NAME)
        field_type = field_info.get(cs.FIELD_TYPE)
        if field_name and field_type:
            fields.append((str(field_name), str(field_type)))
    return tuple(fields)


def _declared_fields(class_node: ASTNode) -> tuple[tuple[str, str], ...]:
    """(name, declared type) of each field the class body declares, in order.

    Every method's variable-type map reads its class's fields, and walking
    the class body for them once per method made a class of N methods cost
    O(N^2) (issue #2453). Read once per class instead, keyed on the body
    node, which tree-sitter compares by tree, so a re-parsed file reads its
    own.
    """
    if not (body_node := class_node.child_by_field_name(cs.FIELD_BODY)):
        return ()
    return _body_declared_fields(body_node)


def _is_anonymous_class_body(node: ASTNode) -> bool:
    return (
        node.type == cs.TS_CLASS_BODY
        and node.parent is not None
        and node.parent.type == cs.TS_OBJECT_CREATION_EXPRESSION
    )


class _ScopedEvent(NamedTuple):
    start_byte: int
    is_assignment: bool
    name: str
    span_start: int
    span_end: int
    node: ASTNode


class _ScopedCollection(NamedTuple):
    found: dict[str, list[tuple[int, int, ASTNode]]]
    assigned: dict[str, list[tuple[ASTNode, int]]]
    enclosing: dict[str, tuple[int, int, str]]


def _narrowest_span_type(
    spans: Sequence[tuple[int, int, str | None]], offset: int
) -> tuple[bool, str | None]:
    covering = [
        (start, end, type_name)
        for start, end, type_name in spans
        if start <= offset < end
    ]
    if not covering:
        return False, None
    _start, _end, chosen = min(covering, key=lambda span: (span[1] - span[0], -span[0]))
    return True, chosen


def _active_types_at(
    spans_by_name: Mapping[str, Sequence[tuple[int, int, str | None]]],
    offset: int,
    exclude: str,
    fallback: Mapping[str, str],
) -> dict[str, str]:
    scratch = {key: value for key, value in fallback.items() if key != exclude}
    for other, spans in spans_by_name.items():
        if other == exclude:
            continue
        matched, chosen = _narrowest_span_type(spans, offset)
        if not matched:
            continue
        if chosen:
            scratch[other] = chosen
        else:
            scratch.pop(other, None)
    return scratch


def _java_literal_type(expr_node: ASTNode) -> str | None:
    # A literal's type is fixed by its node type, and for the numeric ones by
    # its suffix: `1L` is a long, `1.5f` a float.
    node_type = expr_node.type
    if node_type == cs.TS_STRING_LITERAL:
        return "String"
    if node_type == "character_literal":
        return "char"
    if node_type in (cs.TS_TRUE, cs.TS_FALSE):
        return cs.JAVA_TYPE_BOOLEAN
    text = safe_decode_text(expr_node) or ""
    if node_type in cs.TS_JAVA_FLOATING_POINT_LITERALS:
        return "float" if text.endswith(cs.JAVA_FLOAT_SUFFIXES) else "double"
    if node_type in cs.TS_JAVA_INTEGER_LITERALS:
        return "long" if text.endswith(cs.JAVA_LONG_SUFFIXES) else cs.JAVA_TYPE_INT
    return None


def _java_type_field_text(expr_node: ASTNode) -> str | None:
    # The type an object creation or a cast names, as written.
    if type_node := expr_node.child_by_field_name(cs.FIELD_TYPE):
        return safe_decode_text(type_node)
    return None


# The initializers whose inferred type is the one they write out.
_JAVA_TYPE_NAMING_INITIALIZERS = frozenset(
    {
        cs.TS_OBJECT_CREATION_EXPRESSION,
        cs.TS_JAVA_CAST_EXPRESSION,
        cs.TS_ARRAY_CREATION_EXPRESSION,
    }
)


def _initializer_names_its_type(value_node: ASTNode) -> bool:
    node: ASTNode | None = value_node
    while node is not None and node.type == cs.TS_PARENTHESIZED_EXPRESSION:
        node = next(
            (c for c in node.children if c.type not in cs.DELIMITER_TOKENS), None
        )
    return node is not None and node.type in _JAVA_TYPE_NAMING_INITIALIZERS


def _is_unknown_type(resolved: str) -> bool:
    """Whether a type name stayed bare: a type variable of the method called,
    or a class that is neither in the project nor imported."""
    return cs.SEPARATOR_DOT not in resolved and (
        resolved.removesuffix(cs.JAVA_ARRAY_SUFFIX) not in cs.JAVA_PRIMITIVE_TYPES
    )


def _java_array_creation_type(expr_node: ASTNode) -> str | None:
    if base_type := _java_type_field_text(expr_node):
        return f"{base_type}{cs.JAVA_ARRAY_SUFFIX}"
    return None


# Methods and constructors, of the method itself or of a class nested in it.
_JAVA_PATTERN_TYPES = frozenset(
    {cs.TS_JAVA_INSTANCEOF, "type_pattern", "record_pattern_component"}
)
_JAVA_CALLABLE_TYPES = frozenset(
    {cs.TS_METHOD_DECLARATION, cs.TS_CONSTRUCTOR_DECLARATION}
)


def _local_scope(declaration: ASTNode, scope_node: ASTNode) -> ASTNode:
    # The innermost block, switch block or for statement around a local
    # variable declaration, else the method itself.
    current = declaration.parent
    while current is not None and current.id != scope_node.id:
        if current.type in cs.JAVA_LOCAL_SCOPE_TYPES:
            return current
        current = current.parent
    return scope_node


def _assigned_local(assignment: ASTNode) -> str | None:
    # `s = ...` assigns a local (or a field, which no local span holds);
    # `this.s = ...` is the field's.
    left = assignment.child_by_field_name(cs.FIELD_LEFT)
    if left is None or left.type != cs.TS_IDENTIFIER:
        return None
    return safe_decode_text(left)


def _try_body_end(resource: ASTNode) -> int:
    # resource -> resource_specification -> try_with_resources_statement.
    statement = resource.parent.parent if resource.parent is not None else None
    if statement is None:
        return resource.end_byte
    body = statement.child_by_field_name(cs.FIELD_BODY)
    return (body or statement).end_byte


# The nodes that give a name its type, besides parameters and class fields.
_NAME_SITE_TYPES = frozenset(
    {
        cs.TS_LOCAL_VARIABLE_DECLARATION,
        cs.TS_ASSIGNMENT_EXPRESSION,
        cs.TS_ENHANCED_FOR_STATEMENT,
        cs.TS_JAVA_RESOURCE,
        cs.TS_CATCH_FORMAL_PARAMETER,
    }
)
# The scope being typed and the files its names are looked up in. Small, because
# every entry keeps its parse tree alive.
_NAME_SITES_CACHE_SIZE = 8


@lru_cache(maxsize=_NAME_SITES_CACHE_SIZE)
def _name_sites(scope_node: ASTNode) -> Mapping[str, Sequence[ASTNode]]:
    """The nodes of each of `_NAME_SITE_TYPES` under a scope, in source order.

    A name looked up in a file types every declaration of the file, so walking
    the tree for each kind and each name cost a file of N names O(N^2). Keyed
    on the node, which tree-sitter compares by tree, so a re-parsed file is
    walked anew.
    """
    found: dict[str, list[ASTNode]] = {kind: [] for kind in _NAME_SITE_TYPES}
    pending = [scope_node]
    while pending:
        current = pending.pop()
        if (sites := found.get(current.type)) is not None:
            sites.append(current)
        pending.extend(reversed(current.children))
    return found


def _first_type_identifier_text(parent: ASTNode) -> str | None:
    for sibling in parent.children:
        if sibling.type == cs.TS_TYPE_IDENTIFIER and (
            text := safe_decode_text(sibling)
        ):
            return text
    return None


def _pattern_bindings(node: ASTNode) -> Iterator[SpanBinding]:
    if node.type in _JAVA_PATTERN_TYPES:
        yield from java_pattern(node)


class JavaVariableAnalyzerMixin:
    __slots__ = ()
    ast_cache: ASTCacheProtocol
    repo_path: Path
    module_qn_to_file_path: dict[str, Path]
    class_inheritance: dict[str, list[str]]
    class_owner_module: dict[str, str]
    rehydrated_definition_paths: dict[str, str]
    _lookup_cache: dict[str, str | None]
    _lookup_in_progress: set[str]
    # Annotation only, never a def: this mixin precedes JavaMethodResolverMixin
    # in the MRO, so even an @abstractmethod stub here would SHADOW the real
    # implementation and silently resolve every call to None. `...` because a
    # Callable's parameters are positional-only, and ty rejects that as an
    # override of the resolver's methods, whose parameters have names.
    _do_resolve_java_method_call: Callable[..., tuple[str, str] | None]
    _declared_return_type_of: Callable[..., str | None]
    _resolve_java_method_return_type: Callable[..., str | None]
    _declared_java_fqn: Callable[..., str | None]

    @abstractmethod
    def _resolve_java_type_name(
        self, type_name: str, module_qn: str, scope: ASTNode | None = None
    ) -> str: ...

    @abstractmethod
    def _is_library_type(self, written: ASTNode, module_qn: str) -> bool: ...

    @abstractmethod
    def _find_containing_java_class(self, node: ASTNode) -> ASTNode | None: ...

    @abstractmethod
    def _seed_captures(
        self, scope_node: ASTNode, types: dict[str, str], module_qn: str
    ) -> bool: ...

    @abstractmethod
    def build_variable_type_map(
        self, scope_node: ASTNode, module_qn: str
    ) -> dict[str, str]: ...

    def _collect_all_variable_types(
        self, scope_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        self._analyze_java_parameters(scope_node, local_var_types, module_qn)
        sites = _name_sites(scope_node)
        for declaration in sites[cs.TS_LOCAL_VARIABLE_DECLARATION]:
            self._process_java_variable_declaration(
                declaration, local_var_types, module_qn
            )
        self._analyze_java_class_fields(scope_node, local_var_types, module_qn)
        for node_type, process in (
            (cs.TS_ASSIGNMENT_EXPRESSION, self._process_java_assignment),
            (cs.TS_ENHANCED_FOR_STATEMENT, self._process_enhanced_for_statement),
            (cs.TS_JAVA_RESOURCE, self._process_java_resource),
            (cs.TS_CATCH_FORMAL_PARAMETER, self._process_catch_formal_parameter),
        ):
            for site in sites[node_type]:
                process(site, local_var_types, module_qn)

    def collect_scoped_declarations(
        self, scope_node: ASTNode, module_qn: str, local_var_types: Mapping[str, str]
    ) -> list[SpanBinding]:
        """Each declaration of a name the method declares more than once, or
        that shadows a class field, as a binding over the part of the body
        where the name reads it (issues #3332, #3646).

        The flat map keeps one type per name, so `Circle s` in an `if` and
        `Square s` in its `else` typed both `s.area()` calls as Square, and
        an enhanced-for variable, collected after the locals, retyped a
        same-named local in another block or a field read in its own header
        (`for (Item s : s.items())`). Java forbids a local hiding another, so
        local spans never nest, and any class field of the same name spans the
        enclosing class so every local span is strictly narrower and shadows
        it only where the local is in scope: a parameter holds over the
        method, a local from its declarator to the end of its block, a loop,
        catch or resource variable over its statement. Each is typed by the
        pass that types it in the flat map, and an assignment the flat map
        reads (`s = new Square()`) retypes its variable from there on, within
        the anonymous class or lambda it is written in, if any; a name
        declared once with no shadowing field, or always with one type, keeps
        the flat map's type everywhere.
        """
        found: dict[str, list[tuple[int, int, ASTNode]]] = {}
        assigned: dict[str, list[tuple[ASTNode, int]]] = {}
        # Each node with the end of the body a write in it can affect: the
        # method's, or that of the class body or lambda nested in it, whose
        # code runs when it is called, if ever.
        patterns: list[SpanBinding] = []
        pending = [(scope_node, scope_node.end_byte)]
        while pending:
            current, limit = pending.pop()
            if current.id == scope_node.id or current.type in _JAVA_CALLABLE_TYPES:
                # A nested class's method has parameters of its own: a write
                # to one is not a write to the enclosing method's local.
                self._scoped_parameters(current, found)
            self._scoped_local(current, scope_node, found)
            for start, end, name, written in _pattern_bindings(current):
                # Treat the pattern as a local for the write pass too.
                # Its scope ends at the edge of the matching arm.
                found.setdefault(name, []).append((start, end, current))
                bound = self._resolve_java_type_name(written, module_qn, current)
                patterns.append((start, end, name, bound))
            if current.type == cs.TS_ASSIGNMENT_EXPRESSION and (
                name := _assigned_local(current)
            ):
                assigned.setdefault(name, []).append((current, limit))
            if current.id != scope_node.id and current.type in (
                cs.TS_JAVA_CLASS_BODY,
                cs.TS_JAVA_LAMBDA_EXPRESSION,
            ):
                limit = current.end_byte
            pending.extend((child, limit) for child in reversed(current.children))
        enclosing_bindings = self._scoped_enclosing_bindings(
            scope_node, found.keys() | assigned.keys(), module_qn
        )
        conflicting = [
            name
            for name, declarations in found.items()
            if len(declarations) > 1 or name in enclosing_bindings or name in assigned
        ]
        if not conflicting:
            return patterns
        collected = _ScopedCollection(found, assigned, enclosing_bindings)
        return patterns + self._resolve_scoped_bindings(
            collected, conflicting, module_qn, local_var_types
        )

    def _scoped_enclosing_bindings(
        self,
        scope_node: ASTNode,
        names: Collection[str],
        module_qn: str,
    ) -> dict[str, tuple[int, int, str]]:
        # An enclosing binding (the class's own field, or a variable captured
        # by an anonymous/local class) spans the enclosing body, strictly wider
        # than every parameter, local or loop span inside the method, so a
        # shadowing local wins inside its own span and the enclosing binding
        # wins outside (issue #3646).
        enclosing = scope_node.parent
        if not names or enclosing is None:
            return {}
        span = (enclosing.start_byte, enclosing.end_byte)
        bindings: dict[str, tuple[int, int, str]] = {}
        is_anon = _is_anonymous_class_body(enclosing)
        containing = self._find_containing_java_class(scope_node)
        if is_anon:
            own_fields = _body_declared_fields(enclosing)
        elif containing:
            own_fields = _declared_fields(containing)
        else:
            own_fields = ()
        class_body = containing and containing.child_by_field_name(cs.FIELD_BODY)
        self._add_declared_field_spans(
            own_fields, names, span, module_qn, bindings, class_body
        )
        if len(bindings) == len(names):
            return bindings
        captures: dict[str, str] = {}
        if self._seed_captures(scope_node, captures, module_qn):
            self._add_captured_spans(captures, names, span, bindings)
            return bindings
        if is_anon and containing:
            self._add_declared_field_spans(
                _declared_fields(containing),
                names,
                span,
                module_qn,
                bindings,
                class_body,
            )
        return bindings

    def _add_declared_field_spans(
        self,
        fields: tuple[tuple[str, str], ...],
        names: Collection[str],
        span: tuple[int, int],
        module_qn: str,
        bindings: dict[str, tuple[int, int, str]],
        class_body: ASTNode | None,
    ) -> None:
        start, end = span
        for field_name, field_type in fields:
            if field_name in names and field_name not in bindings:
                bindings[field_name] = (
                    start,
                    end,
                    self._resolve_java_type_name(field_type, module_qn, class_body),
                )

    @staticmethod
    def _add_captured_spans(
        captures: Mapping[str, str],
        names: Collection[str],
        span: tuple[int, int],
        bindings: dict[str, tuple[int, int, str]],
    ) -> None:
        start, end = span
        for name in names:
            if name not in bindings and (captured := captures.get(name)):
                bindings[name] = (start, end, captured)

    def _resolve_scoped_bindings(
        self,
        collected: _ScopedCollection,
        conflicting: Sequence[str],
        module_qn: str,
        local_var_types: Mapping[str, str],
    ) -> list[SpanBinding]:
        # Type all declarations and assignments in source order against the
        # narrowest active binding of every other name at each node's position:
        # a shadowing `var s = x` sees `x`'s loop/local type in scope there,
        # not a captured outer `x` or a later `x = new Other()` reassignment.
        decl_spans: dict[str, list[tuple[int, int, str | None]]] = {
            name: [span] for name, span in collected.enclosing.items()
        }
        active_spans: dict[str, list[tuple[int, int, str | None]]] = {
            name: [span] for name, span in collected.enclosing.items()
        }
        events: list[_ScopedEvent] = [
            _ScopedEvent(node.start_byte, False, name, start, end, node)
            for name, declarations in collected.found.items()
            for start, end, node in declarations
        ]
        events.extend(
            _ScopedEvent(
                assignment.start_byte,
                True,
                name,
                assignment.end_byte,
                limit,
                assignment,
            )
            for name, assignments in collected.assigned.items()
            for assignment, limit in assignments
        )
        events.sort(key=lambda ev: (ev.start_byte, ev.is_assignment))
        for ev in events:
            scratch = _active_types_at(
                active_spans, ev.start_byte, ev.name, local_var_types
            )
            inferred = self._scoped_declaration_type(
                ev.node, ev.name, module_qn, scratch
            )
            if ev.is_assignment:
                active_spans.setdefault(ev.name, []).extend(
                    local_write_spans(
                        decl_spans.get(ev.name, ()), ev.node, ev.span_end, inferred
                    )
                )
            else:
                span = (ev.span_start, ev.span_end, inferred)
                decl_spans.setdefault(ev.name, []).append(span)
                active_spans.setdefault(ev.name, []).append(span)
        bindings: list[SpanBinding] = []
        for name in conflicting:
            bindings.extend(
                conflicting_declaration_spans(name, active_spans.get(name, ()))
            )
        return bindings

    def _scoped_parameters(
        self,
        callable_node: ASTNode,
        found: dict[str, list[tuple[int, int, ASTNode]]],
    ) -> None:
        if params := callable_node.child_by_field_name(cs.FIELD_PARAMETERS):
            for param in params.children:
                if param.type in (cs.TS_FORMAL_PARAMETER, cs.TS_SPREAD_PARAMETER):
                    self._scoped_parameter(param, callable_node, found)

    @staticmethod
    def _scoped_parameter(
        param: ASTNode,
        scope_node: ASTNode,
        found: dict[str, list[tuple[int, int, ASTNode]]],
    ) -> None:
        # A varargs parameter carries its name on a declarator child.
        name_node = param.child_by_field_name(cs.FIELD_NAME) or next(
            (
                child.child_by_field_name(cs.FIELD_NAME)
                for child in param.children
                if child.type == cs.TS_VARIABLE_DECLARATOR
            ),
            None,
        )
        if name_node is not None and (name := safe_decode_text(name_node)):
            found.setdefault(name, []).append(
                (scope_node.start_byte, scope_node.end_byte, param)
            )

    @staticmethod
    def _scoped_local(
        node: ASTNode,
        scope_node: ASTNode,
        found: dict[str, list[tuple[int, int, ASTNode]]],
    ) -> None:
        # (the node the flat map's pass types, its name, its scope). A local
        # is in scope from its own declarator on, an enhanced-for variable
        # only in the loop body: `for (Item s : s.items())` iterates another
        # `s`.
        bound: list[tuple[ASTNode, ASTNode | None, int | None, int]] = []
        match node.type:
            case cs.TS_LOCAL_VARIABLE_DECLARATION:
                scope_end = _local_scope(node, scope_node).end_byte
                bound = [
                    (
                        declarator,
                        declarator.child_by_field_name(cs.FIELD_NAME),
                        None,
                        scope_end,
                    )
                    for declarator in node.children_by_field_name(cs.FIELD_DECLARATOR)
                ]
            case cs.TS_ENHANCED_FOR_STATEMENT:
                body = node.child_by_field_name(cs.FIELD_BODY)
                bound = [
                    (
                        node,
                        node.child_by_field_name(cs.FIELD_NAME),
                        (body or node).start_byte,
                        node.end_byte,
                    )
                ]
            case cs.TS_CATCH_FORMAL_PARAMETER if (clause := node.parent) is not None:
                bound = [
                    (
                        node,
                        node.child_by_field_name(cs.FIELD_NAME),
                        None,
                        clause.end_byte,
                    )
                ]
            case cs.TS_JAVA_RESOURCE if node.child_by_field_name(cs.FIELD_TYPE):
                # In scope over the later resources and the try block, not the
                # catch or finally clauses after it.
                bound = [
                    (
                        node,
                        node.child_by_field_name(cs.FIELD_NAME),
                        None,
                        _try_body_end(node),
                    )
                ]
        for typed, name_node, scope_start, scope_end in bound:
            if name_node is not None and (name := safe_decode_text(name_node)):
                start = name_node.end_byte if scope_start is None else scope_start
                found.setdefault(name, []).append((start, scope_end, typed))

    def _scoped_declaration_type(
        self,
        node: ASTNode,
        name: str,
        module_qn: str,
        scratch: dict[str, str],
    ) -> str | None:
        # The declaration or assignment typed alone, by the pass that types
        # it in the flat map, against the active types in scope at its site
        # (with `name` excluded so no other write of `name` answers for it).
        match node.type:
            case cs.TS_JAVA_INSTANCEOF | "type_pattern" | "record_pattern_component":
                for _, _, variable, written in java_pattern(node):
                    if variable == name:
                        return self._resolve_java_type_name(written, module_qn, node)
            case cs.TS_FORMAL_PARAMETER:
                self._process_formal_parameter(node, scratch, module_qn)
            case cs.TS_SPREAD_PARAMETER:
                self._process_spread_parameter(node, scratch, module_qn)
            case cs.TS_VARIABLE_DECLARATOR if (declaration := node.parent) and (
                declared := safe_decode_text(
                    declaration.child_by_field_name(cs.FIELD_TYPE)
                )
            ):
                self._process_variable_declarator(node, declared, scratch, module_qn)
            case cs.TS_ENHANCED_FOR_STATEMENT:
                self._process_enhanced_for_statement(node, scratch, module_qn)
            case cs.TS_CATCH_FORMAL_PARAMETER:
                self._process_catch_formal_parameter(node, scratch, module_qn)
            case cs.TS_JAVA_RESOURCE:
                self._process_java_resource(node, scratch, module_qn)
            case cs.TS_ASSIGNMENT_EXPRESSION:
                self._process_java_assignment(node, scratch, module_qn)
        return scratch.get(name)

    def _analyze_java_parameters(
        self, scope_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        params_node = scope_node.child_by_field_name(cs.FIELD_PARAMETERS)
        if not params_node:
            return

        for child in params_node.children:
            match child.type:
                case cs.TS_FORMAL_PARAMETER:
                    self._process_formal_parameter(child, local_var_types, module_qn)
                case cs.TS_SPREAD_PARAMETER:
                    self._process_spread_parameter(child, local_var_types, module_qn)

    def _process_formal_parameter(
        self, param_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        param_name = safe_decode_text(param_node.child_by_field_name(cs.FIELD_NAME))
        param_type, scope = formal_parameter_type(param_node)
        if param_name and param_type:
            resolved_type = self._resolve_java_type_name(param_type, module_qn, scope)
            local_var_types[param_name] = resolved_type
            logger.debug(
                "Parameter: {name} -> {type}", name=param_name, type=resolved_type
            )

    def _process_spread_parameter(
        self, param_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        param_name = None
        param_type = None

        # The element type by shape, not by `type_identifier` alone: a
        # generic, array or primitive varargs bound no local before
        # (issue #1974).
        element = spread_element_type_node(param_node)
        if element is not None and (decoded_text := safe_decode_text(element)):
            param_type = f"{decoded_text}{cs.JAVA_ARRAY_SUFFIX}"
        for subchild in param_node.children:
            if subchild.type == cs.TS_VARIABLE_DECLARATOR:
                if name_node := subchild.child_by_field_name(cs.FIELD_NAME):
                    param_name = safe_decode_text(name_node)

        if param_name and param_type:
            resolved_type = self._resolve_java_type_name(
                param_type, module_qn, param_node
            )
            local_var_types[param_name] = resolved_type
            logger.debug(
                "Varargs parameter: {name} -> {type}",
                name=param_name,
                type=resolved_type,
            )

    def _process_java_variable_declaration(
        self, decl_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        if not (type_node := decl_node.child_by_field_name(cs.FIELD_TYPE)):
            return

        if not (declared_type := safe_decode_text(type_node)):
            return

        if not (declarator_node := decl_node.child_by_field_name(cs.FIELD_DECLARATOR)):
            return

        if declarator_node.type == cs.TS_VARIABLE_DECLARATOR:
            self._process_variable_declarator(
                declarator_node, declared_type, local_var_types, module_qn
            )
        else:
            for child in declarator_node.children:
                if child.type == cs.TS_VARIABLE_DECLARATOR:
                    self._process_variable_declarator(
                        child, declared_type, local_var_types, module_qn
                    )

    def _process_variable_declarator(
        self,
        declarator_node: ASTNode,
        declared_type: str,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        if not (name_node := declarator_node.child_by_field_name(cs.FIELD_NAME)):
            return

        if not (var_name := safe_decode_text(name_node)):
            return

        inferred = self._initializer_type(declarator_node, local_var_types, module_qn)
        if inferred is not None and not _is_unknown_type(inferred):
            local_var_types[var_name] = inferred
            logger.debug(
                "Local variable (inferred): {name} -> {type}",
                name=var_name,
                type=inferred,
            )
            return

        declared = self._resolve_java_type_name(
            declared_type, module_qn, declarator_node
        )
        # `Box b = copyOf(a)` calls a `<T> T copyOf(T a)`: the `T` it returns
        # says nothing here that the declaration does not say better.
        resolved_type = (
            inferred
            if inferred is not None and _is_unknown_type(declared)
            else declared
        )
        local_var_types[var_name] = resolved_type
        logger.debug(
            "Local variable (declared): {name} -> {type}",
            name=var_name,
            type=resolved_type,
        )

    def _initializer_type(
        self,
        declarator_node: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> str | None:
        value_node = declarator_node.child_by_field_name(cs.FIELD_VALUE)
        if value_node is None or not (
            inferred_type := self._infer_java_type_from_expression(
                value_node, module_qn, local_var_types
            )
        ):
            return None
        # Only a type the initializer writes (`new Box()`, a cast) is read in
        # this scope. One inferred from a call or a field was named where it
        # is declared, so a type the caller nests must not take it over
        # (Greptile, PR #2973).
        return self._resolve_java_type_name(
            inferred_type,
            module_qn,
            declarator_node if _initializer_names_its_type(value_node) else None,
        )

    def _analyze_java_class_fields(
        self, scope_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        if not (containing_class := self._find_containing_java_class(scope_node)):
            return

        for field_name, field_type in _declared_fields(containing_class):
            this_field_ref = f"{cs.JAVA_KEYWORD_THIS}{cs.SEPARATOR_DOT}{field_name}"
            resolved_type = self._resolve_java_type_name(
                field_type,
                module_qn,
                containing_class.child_by_field_name(cs.FIELD_BODY),
            )
            local_var_types[this_field_ref] = resolved_type

            if field_name not in local_var_types:
                local_var_types[field_name] = resolved_type
            logger.debug(
                "Class field: {name} -> {type}", name=field_name, type=resolved_type
            )

    def _process_java_assignment(
        self, assignment_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        left_node = assignment_node.child_by_field_name(cs.FIELD_LEFT)
        right_node = assignment_node.child_by_field_name(cs.FIELD_RIGHT)

        if not left_node or not right_node:
            return

        if not (var_name := self._extract_java_variable_reference(left_node)):
            return

        if inferred_type := self._infer_java_type_from_expression(
            right_node, module_qn, local_var_types
        ):
            resolved_type = self._resolve_java_type_name(inferred_type, module_qn)
            if _is_unknown_type(resolved_type) and not _initializer_names_its_type(
                right_node
            ):
                # A type variable of the method called: the declaration of the
                # variable keeps its say.
                return
            local_var_types[var_name] = resolved_type
            logger.debug(
                "Assignment: {name} -> {type}", name=var_name, type=resolved_type
            )

    def _extract_java_variable_reference(self, node: ASTNode) -> str | None:
        match node.type:
            case cs.TS_IDENTIFIER:
                return safe_decode_text(node)
            case cs.TS_FIELD_ACCESS:
                object_node = node.child_by_field_name(cs.FIELD_OBJECT)
                field_node = node.child_by_field_name(cs.FIELD_FIELD)

                if object_node and field_node:
                    object_name = safe_decode_text(object_node)
                    field_name = safe_decode_text(field_node)

                    if object_name and field_name:
                        return f"{object_name}{cs.SEPARATOR_DOT}{field_name}"

        return None

    def _process_enhanced_for_statement(
        self, for_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        type_node = for_node.child_by_field_name(cs.FIELD_TYPE)
        name_node = for_node.child_by_field_name(cs.FIELD_NAME)

        if type_node and name_node:
            self._register_for_loop_variable(
                type_node, name_node, local_var_types, module_qn
            )
        else:
            self._extract_for_loop_variable_from_children(
                for_node, local_var_types, module_qn
            )

    def _register_for_loop_variable(
        self,
        type_node: ASTNode,
        name_node: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        if (var_type := safe_decode_text(type_node)) and (
            var_name := safe_decode_text(name_node)
        ):
            scope = type_node
            if var_type == cs.JAVA_INFERRED_LOCAL_TYPE and type_node.parent is not None:
                element = enhanced_for_type(
                    type_node.parent,
                    lambda written: self._is_library_type(written, module_qn),
                )
                if element:
                    var_type, scope = element
            resolved_type = self._resolve_java_type_name(var_type, module_qn, scope)
            local_var_types[var_name] = resolved_type
            logger.debug(
                "Enhanced for loop variable: {name} -> {type}",
                name=var_name,
                type=resolved_type,
            )

    def _extract_for_loop_variable_from_children(
        self, for_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        for child in for_node.children:
            if child.type != cs.TS_VARIABLE_DECLARATOR:
                continue

            if not (name_node := child.child_by_field_name(cs.FIELD_NAME)):
                continue

            if not (var_name := safe_decode_text(name_node)):
                continue

            if not (parent := child.parent):
                continue

            if var_type := _first_type_identifier_text(parent):
                resolved_type = self._resolve_java_type_name(var_type, module_qn)
                local_var_types[var_name] = resolved_type
                logger.debug(
                    "Enhanced for loop variable (alt): {name} -> {type}",
                    name=var_name,
                    type=resolved_type,
                )

    def _process_java_resource(
        self, resource_node: ASTNode, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        # A `resource` binds via the same `name`/`type`/`value` fields as a
        # variable declarator, so it is typed exactly like a local: the
        # constructed type for `var r = new Res()`, else the declared type
        # (issue #3341). A bare Java 9 resource `try (r)` has no `type`
        # field: it declares nothing, so it must not touch the outer
        # variable's type either.
        if not (type_node := resource_node.child_by_field_name(cs.FIELD_TYPE)):
            return
        if not (declared_type := safe_decode_text(type_node)):
            return
        self._process_variable_declarator(
            resource_node, declared_type, local_var_types, module_qn
        )

    def _process_catch_formal_parameter(
        self,
        param_node: ASTNode,
        local_var_types: dict[str, str],
        module_qn: str,
    ) -> None:
        if not (name_node := param_node.child_by_field_name(cs.FIELD_NAME)):
            return
        if not (var_name := safe_decode_text(name_node)):
            return
        alternatives = self._catch_type_alternatives(param_node)
        if not alternatives:
            return
        if len(alternatives) == 1:
            resolved_type = self._resolve_java_type_name(
                alternatives[0], module_qn, param_node
            )
            local_var_types[var_name] = resolved_type
            logger.debug(ls.JAVA_CATCH_PARAMETER, name=var_name, type=resolved_type)
            return
        # A multi-catch parameter is typed by the nearest common first-party
        # supertype, if there is one. With none, it stays untyped: writing
        # nothing leaves any outer variable of the same name untouched.
        if common := self._common_first_party_supertype(alternatives, module_qn):
            local_var_types[var_name] = common
            logger.debug(ls.JAVA_CATCH_PARAMETER, name=var_name, type=common)

    def _catch_type_alternatives(self, param_node: ASTNode) -> list[str]:
        # The `catch_type` child holds the parameter's type(s): one type node,
        # or one per `|`-separated alternative of a multi-catch. An ERROR
        # child means the type list did not parse (e.g. annotations on a
        # union alternative, which this grammar rejects): bind nothing
        # rather than read a fragment of it as a type.
        for child in param_node.children:
            if child.type != "catch_type":
                continue
            alternatives: list[str] = []
            for type_child in child.named_children:
                if type_child.type in (
                    cs.TS_ANNOTATION,
                    cs.TS_MARKER_ANNOTATION,
                    cs.TS_ERROR,
                ):
                    return []
                if text := safe_decode_text(type_child):
                    alternatives.append(text)
            return list(dict.fromkeys(alternatives))
        return []

    def _common_first_party_supertype(
        self, alternatives: list[str], module_qn: str
    ) -> str | None:
        # Lowest common ancestor over the superclass chains `class_inheritance`
        # records, restricted to first-party types: a supertype only counts
        # if it is itself a parsed class in the repo. A chain that runs into
        # a JDK type (Exception, Throwable, ...) therefore ends there with
        # no match, instead of guessing that type for the parameter.
        chains = []
        for alternative in alternatives:
            resolved = self._resolve_java_type_name(alternative, module_qn)
            key = self._inheritance_key_for(resolved)
            chains.append(self._java_superclass_chain(key or resolved))
        best: str | None = None
        best_key: tuple[int, int] | None = None
        for candidate in chains[0]:
            if candidate not in self.class_inheritance:
                continue
            positions = []
            for chain in chains:
                if candidate not in chain:
                    break
                positions.append(chain.index(candidate))
            else:
                key = (max(positions), sum(positions))
                if best_key is None or key < best_key:
                    best, best_key = candidate, key
        return best

    def _inheritance_key_for(self, resolved_type: str) -> str | None:
        # The qn a type name resolves to and the qn `class_inheritance` keys
        # its classes by are not always the same string: a resolved
        # same-package name can stay a simple name while the registry keys
        # the class under its doubled file-module form
        # (`<module>.AppError.AppError`). An UNQUALIFIED name may therefore
        # match on its simple name, and only when exactly one parsed class
        # carries it (the same uniqueness rule `_resolve_java_type_name`
        # applies to a nested type). A QUALIFIED name that starts with a
        # class is a relative name (such as `Outer.Inner`) and keeps
        # matching on its suffix, in plain or doubled form. A QUALIFIED
        # name that starts lowercase carries its package, so it must prove
        # its identity from that package instead: the key must hold exactly
        # the written package after the source root (project names never
        # hold the separator, issue #2412), and the rest must be the class
        # path in plain form, with the simple name doubled, or prefixed by
        # the file stem — the stem form also covers the doubled outermost
        # class, since the stem sits where the doubled segment is, and it
        # is only accepted when the stem names a real module in the
        # declaring package. Splits are tried at every segment boundary, so
        # an uppercase package segment (`com.Example.Outer.A`) does not
        # misplace the package/class boundary, and a nested class in a
        # file whose stem is not the outer class still matches through
        # its stem. A same-named class in another package never stands in
        # for a qualified name — in particular, `java.io.IOException`
        # never resolves to a first-party `IOException`, and a written
        # `example.Outer.A` never resolves to first-party
        # `com.example.Outer.A`. As before, an ambiguous match resolves
        # to nothing.
        if resolved_type in self.class_inheritance:
            return resolved_type
        if cs.SEPARATOR_DOT not in resolved_type:
            matches = [
                qn
                for qn in self.class_inheritance
                if qn.rpartition(cs.SEPARATOR_DOT)[2] == resolved_type
            ]
            return matches[0] if len(matches) == 1 else None
        parts = resolved_type.split(cs.SEPARATOR_DOT)
        if not parts[0][:1].isupper():
            return self._package_anchored_inheritance_key(parts)
        simple_name = resolved_type.rpartition(cs.SEPARATOR_DOT)[2]
        doubled_nested: str | None = None
        for index, part in enumerate(parts):
            if part[:1].isupper():
                doubled_nested = cs.SEPARATOR_DOT.join(
                    [*parts[: index + 1], part, *parts[index + 1 :]]
                )
                break
        matches = [
            qn
            for qn in self.class_inheritance
            if qn.endswith(f"{cs.SEPARATOR_DOT}{resolved_type}")
            or qn.endswith(
                f"{cs.SEPARATOR_DOT}{resolved_type}{cs.SEPARATOR_DOT}{simple_name}"
            )
            or (
                doubled_nested is not None
                and qn.endswith(f"{cs.SEPARATOR_DOT}{doubled_nested}")
            )
        ]
        return matches[0] if len(matches) == 1 else None

    def _package_anchored_inheritance_key(self, parts: list[str]) -> str | None:
        # Match a package-carrying qualified name against registry keys by
        # structure, not by suffix: the key must hold exactly the written
        # package, then the class path in plain form, with the simple name
        # doubled, or prefixed by one file-stem segment. Every package/class
        # split is tried, so the boundary is not guessed from casing alone.
        # A multi-segment class path must start with a class (an uppercase
        # segment); a single-segment class path is a top-level class of any
        # case. The package is matched after the source root
        # (`find_package_start_index`, the same helper the rest of the Java
        # frontend uses): a Maven key keeps `src.main.java` between the
        # project segment and the package, so matching right after the
        # project segment alone would reject every qualified type in that
        # layout. But a package segment named like a source root (`java`,
        # `src`, ...) makes the helper skip past the real package, so the
        # position right after the project segment is tried as well; a key
        # only ever matches when its package and class path line up exactly
        # at one of the two.
        # The file-stem form is only accepted when the stem names the
        # candidate's actual declaring module: the longest module qn
        # prefixing the key (`_is_declaring_module`). The segment before
        # the class path may be a package segment of a longer package
        # instead (a top-level class in `com/example/sub/Outer.java` is
        # keyed `<project>.com.example.sub.Outer.A`), and a same-named
        # file beside that package's directory (`com/example/sub.java`)
        # must not stand in for the declaring file, so a written
        # `com.example.Outer.A` never binds to it.
        matches: set[str] = set()
        for split in range(1, len(parts)):
            package, class_path = parts[:split], parts[split:]
            if len(class_path) > 1 and not class_path[0][:1].isupper():
                continue
            for qn in self.class_inheritance:
                segments = qn.split(cs.SEPARATOR_DOT)
                # Both candidate package starts: the helper's answer and
                # the position right after the project segment (see above).
                package_starts = {find_package_start_index(segments) or 1, 1}
                for package_start in package_starts:
                    if (
                        segments[package_start : package_start + len(package)]
                        != package
                    ):
                        continue
                    rest = segments[package_start + len(package) :]
                    if rest == class_path or rest == [*class_path, class_path[-1]]:
                        matches.add(qn)
                    elif len(rest) == len(class_path) + 1 and rest[1:] == class_path:
                        stem_module_qn = cs.SEPARATOR_DOT.join(
                            segments[: package_start + len(package) + 1]
                        )
                        if self._is_declaring_module(qn, stem_module_qn):
                            matches.add(qn)
        return matches.pop() if len(matches) == 1 else None

    def _is_declaring_module(self, class_qn: str, module_qn: str) -> bool:
        # True when `module_qn` is the file that declares the top-level
        # class of `class_qn`. The owner record written at class ingest
        # names that file (issue #1772): a class qn embeds its package
        # path, so the longest module qn prefixing the key need not be
        # the declaring file — `com/example/Helpers.java` declares
        # `Outer.A` while `com/example/Helpers/Outer.java` is a separate
        # package's file whose module qn is the longer prefix (Greptile
        # P1 on #3525). Trust the record when it exists; a class carried
        # over by a rehydrate has none, so the rehydrate record is
        # consulted next (the same record `_prune_class_keyed_maps`
        # reads): without either, fall back to the longest module
        # prefix there, as the prune does (graph_updater
        # `_prune_class_keyed_maps`). Without a record, the first module
        # found walking the key's prefixes from longest to shortest is
        # the declaring one, so a same-named file beside the real file's
        # directory never stands in for it.
        if (owner := self.class_owner_module.get(class_qn)) is not None:
            return owner == module_qn
        if (rehydrated := self.rehydrated_definition_paths.get(class_qn)) is not None:
            declaring = self.module_qn_to_file_path.get(module_qn)
            if declaring is None:
                return False
            try:
                return (
                    cached_relative_path(declaring, self.repo_path).as_posix()
                    == rehydrated
                )
            except ValueError:
                return False
        segments = class_qn.split(cs.SEPARATOR_DOT)
        for end in range(len(segments) - 1, 0, -1):
            candidate = cs.SEPARATOR_DOT.join(segments[:end])
            if candidate in self.module_qn_to_file_path:
                return candidate == module_qn
        return False

    def _java_superclass_chain(self, class_qn: str) -> list[str]:
        chain: list[str] = []
        seen: set[str] = set()
        current: str | None = class_qn
        while current and current not in seen:
            seen.add(current)
            chain.append(current)
            parents = self.class_inheritance.get(current)
            current = parents[0] if parents else None
        return chain

    @depth_guard(
        max_depth=cs.JAVA_MAX_INFERENCE_DEPTH,
        guard_name=cs.GUARD_JAVA_INFERENCE_DEPTH,
    )
    def _infer_java_type_from_expression(
        self,
        expr_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        # Literals carry their type in the node itself, with no lookup and no
        # scope: keeping them out of this switch keeps it readable.
        if (literal := _java_literal_type(expr_node)) is not None:
            return literal

        match expr_node.type:
            case cs.TS_OBJECT_CREATION_EXPRESSION:
                return _java_type_field_text(expr_node)

            case cs.TS_METHOD_INVOCATION:
                return self._infer_java_method_return_type(
                    expr_node, module_qn, local_var_types
                )

            case cs.TS_IDENTIFIER:
                return self._infer_java_identifier_type(
                    expr_node, module_qn, local_var_types
                )

            case cs.TS_FIELD_ACCESS:
                return self._infer_java_field_access_type(
                    expr_node, module_qn, local_var_types
                )

            case cs.TS_ARRAY_CREATION_EXPRESSION:
                return _java_array_creation_type(expr_node)

            case cs.TS_JAVA_CAST_EXPRESSION:
                # The cast names the static type the value has from here on,
                # which is the type overload resolution goes by (issue #2548).
                return _java_type_field_text(expr_node)

            case cs.TS_PARENTHESIZED_EXPRESSION:
                return self._infer_java_parenthesized_type(
                    expr_node, module_qn, local_var_types
                )

        return None

    def _infer_java_identifier_type(
        self,
        expr_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> str | None:
        if not (var_name := safe_decode_text(expr_node)):
            return None
        # The caller's own locals first: the module-wide lookup is name-keyed
        # across every method, so a same-named local in another method would
        # answer for this one (issue #1348).
        if local_var_types and var_name in local_var_types:
            return local_var_types[var_name]
        return self._lookup_variable_type(var_name, module_qn)

    def _infer_java_parenthesized_type(
        self,
        expr_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str] | None,
    ) -> str | None:
        if inner := next(
            (c for c in expr_node.children if c.type not in cs.DELIMITER_TOKENS),
            None,
        ):
            return self._infer_java_type_from_expression(
                inner, module_qn, local_var_types
            )
        return None

    def _infer_java_method_return_type(
        self,
        method_call_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        call_info = extract_method_call_info(method_call_node)
        if not call_info:
            return None

        method_name = call_info[cs.FIELD_NAME]
        if not method_name:
            return None

        # Resolve the nested call properly first: it is overload-sensitive, and
        # the name-only lookup below takes the FIRST declaration's return type,
        # so `take(make("x"))` could be typed from `make(int)`. The resolved qn
        # carries the SELECTED signature, which reads back the right return
        # type. Needs the caller's variable types, or the receiver of an
        # instance call cannot be typed (issue #1348).
        if (
            resolved := self._resolve_nested_java_call(
                method_call_node, module_qn, local_var_types or {}
            )
        ) and (declared := self._declared_return_type_of(resolved[1])):
            return declared

        object_ref = call_info[cs.FIELD_OBJECT]
        call_string = (
            f"{object_ref}{cs.SEPARATOR_DOT}{method_name}"
            if object_ref
            else str(method_name)
        )
        # A call refused for depth stays untyped: the name-based fallback walks
        # the class AST recursively, which the depth limit exists to prevent.
        if depth_exhausted(cs.GUARD_JAVA_INFERENCE_DEPTH, cs.JAVA_MAX_INFERENCE_DEPTH):
            return None
        return self._resolve_java_method_return_type(call_string, module_qn)

    @recursion_guard(
        key_func=lambda self, call_node, *_, **__: call_node.id,
        guard_name="_nested_java_call_guard",
    )
    def _resolve_nested_java_call(
        self,
        call_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str],
    ) -> tuple[str, str] | None:
        # Guarded: resolution infers its ARGUMENT types, and typing an argument
        # comes back here, so a call nested in its own argument list would
        # recurse without a brake.
        return self._do_resolve_java_method_call(call_node, local_var_types, module_qn)

    @depth_guard(
        max_depth=cs.JAVA_MAX_INFERENCE_DEPTH,
        guard_name=cs.GUARD_JAVA_INFERENCE_DEPTH,
    )
    def _infer_java_field_access_type(
        self,
        field_access_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        object_node = field_access_node.child_by_field_name(cs.FIELD_OBJECT)
        field_node = field_access_node.child_by_field_name(cs.FIELD_FIELD)

        if not object_node or not field_node:
            return None

        field_name = safe_decode_text(field_node)
        if not field_name:
            return None

        # A nested receiver (`obj.address.zipCode`) has a field_access as its object;
        # recurse to infer that inner type before the outer field, so multi-level
        # access resolves instead of failing on a non-variable name.
        if object_node.type == cs.TS_FIELD_ACCESS:
            object_type = self._infer_java_field_access_type(
                object_node, module_qn, local_var_types
            )
        elif object_name := safe_decode_text(object_node):
            object_type = self._resolve_field_access_base_type(
                object_name, field_access_node, module_qn, local_var_types
            )
        else:
            object_type = None

        if object_type:
            return self._lookup_java_field_type(object_type, field_name, module_qn)
        return None

    def _resolve_field_access_base_type(
        self,
        object_name: str,
        field_access_node: ASTNode,
        module_qn: str,
        local_var_types: dict[str, str] | None = None,
    ) -> str | None:
        # The caller's own locals win over the module-wide, name-keyed map,
        # which cannot tell two methods' same-named variables apart.
        if local_var_types and object_name in local_var_types:
            return local_var_types[object_name]
        # `this`/`super` are receiver keywords, not variables: resolve them to the
        # containing class or its superclass so nested chains rooted at them
        # (e.g. `var c = this.address.city`) infer a type.
        if object_name in (cs.JAVA_KEYWORD_THIS, cs.JAVA_KEYWORD_SUPER):
            if not (class_node := self._find_containing_java_class(field_access_node)):
                return None
            class_info = extract_class_info(class_node)
            class_name = class_info.get(cs.FIELD_NAME)
            if object_name == cs.JAVA_KEYWORD_THIS:
                return class_name
            # `super`: return the fully-qualified parent from class_inheritance so a
            # nested superclass (`Outer.Base`) resolves; the AST's relative name
            # would be treated as an absolute class key by the field lookup.
            if class_name:
                own_qn = self._resolve_java_type_name(class_name, module_qn)
                if cs.SEPARATOR_DOT not in own_qn:
                    own_qn = f"{module_qn}{cs.SEPARATOR_DOT}{own_qn}"
                if parents := self.class_inheritance.get(own_qn):
                    return parents[0]
            return class_info.get(cs.FIELD_SUPERCLASS)
        return self._lookup_variable_type(object_name, module_qn)

    def _lookup_variable_type(self, var_name: str, module_qn: str) -> str | None:
        if not var_name or not module_qn:
            return None

        cache_key = f"{module_qn}{cs.CHAR_COLON}{var_name}"
        if cache_key in self._lookup_cache:
            return self._lookup_cache[cache_key]

        if cache_key in self._lookup_in_progress:
            return None

        self._lookup_in_progress.add(cache_key)

        try:
            result = self._do_variable_type_lookup(var_name, module_qn)
            self._lookup_cache[cache_key] = result
            return result

        finally:
            self._lookup_in_progress.discard(cache_key)

    def _do_variable_type_lookup(self, var_name: str, module_qn: str) -> str | None:
        root_node = get_root_node_from_module_qn(
            module_qn, self.module_qn_to_file_path, self.ast_cache
        )
        if not root_node:
            return None

        variable_types = self.build_variable_type_map(root_node, module_qn)

        this_var = f"{cs.JAVA_KEYWORD_THIS}{cs.SEPARATOR_DOT}{var_name}"
        return variable_types.get(var_name) or variable_types.get(this_var)

    def _lookup_java_field_type(
        self,
        class_type: str,
        field_name: str,
        module_qn: str,
        inherited_only: bool = False,
    ) -> str | None:
        # `inherited_only`: the field a SUBCLASS of `class_type` in
        # `module_qn` inherits as `field_name`. The first declaration up the
        # chain decides, and a private one, or a package-private one in
        # another package, is not inherited and hides any farther one (JLS
        # 8.2, 8.3).
        if not class_type or not field_name:
            return None

        resolved = self._resolve_java_type_name(class_type, module_qn)
        class_qn: str | None = (
            resolved
            if cs.SEPARATOR_DOT in resolved
            else f"{module_qn}{cs.SEPARATOR_DOT}{resolved}"
        )

        # Walk the inheritance chain via qualified parents from class_inheritance:
        # a field accessed on a subclass may be declared on a superclass, including
        # a nested one like `Outer.Base`. Seen-guarded.
        seen: set[str] = set()
        while class_qn and class_qn not in seen:
            seen.add(class_qn)
            found, field_type = self._java_field_declared_by(
                class_qn, field_name, module_qn, inherited_only
            )
            if found:
                return field_type
            parents = self.class_inheritance.get(class_qn)
            class_qn = parents[0] if parents else None

        return None

    def _java_field_declared_by(
        self, class_qn: str, field_name: str, module_qn: str, inherited_only: bool
    ) -> tuple[bool, str | None]:
        # Whether `class_qn` itself decides `field_name`, and the type it
        # gives: a declaration the subclass does not inherit decides too, as
        # no type, since it hides any farther one.
        if (located := self._locate_class(class_qn)) is None:
            return False, None
        root_node, class_path, target_module_qn = located
        if inherited_only and self._java_field_not_inherited(
            root_node,
            class_path,
            field_name,
            self._declared_java_package(target_module_qn)
            == self._declared_java_package(module_qn),
        ):
            return True, None
        field_type = self._find_field_type_in_nested_class(
            root_node, class_path, field_name, target_module_qn
        )
        return bool(field_type), field_type

    def _locate_class(self, class_qn: str) -> tuple[ASTNode, list[str], str] | None:
        # The file module is the longest registered prefix of the class qn; the rest
        # are the (possibly nested) class path within it, so `proj.pkg.Outer.Base`
        # resolves to file `proj.pkg` + path [Outer, Base].
        parts = class_qn.split(cs.SEPARATOR_DOT)
        for split in range(len(parts) - 1, 0, -1):
            module_candidate = cs.SEPARATOR_DOT.join(parts[:split])
            file_path = self.module_qn_to_file_path.get(module_candidate)
            if file_path is not None and (entry := self.ast_cache.load(file_path)):
                root_node, _ = entry
                return root_node, parts[split:], module_candidate
        return None

    @staticmethod
    def _nested_class_body(root_node: ASTNode, class_path: list[str]) -> ASTNode | None:
        children = root_node.children
        body: ASTNode | None = None
        for class_name in class_path:
            class_node = next(
                (
                    child
                    for child in children
                    if child.type == cs.TS_CLASS_DECLARATION
                    and extract_class_info(child).get(cs.FIELD_NAME) == class_name
                ),
                None,
            )
            if class_node is None or not (
                body := class_node.child_by_field_name(cs.FIELD_BODY)
            ):
                return None
            children = body.children
        return body

    def _declared_java_package(self, module_qn: str) -> str:
        # The package a file declares, not its folder: src/main/java and
        # src/test/java hold one package (Greptile, PR #2991). The module
        # path stands in only when neither the file nor its layout names one.
        fqn = self._declared_java_fqn(module_qn) or module_qn
        return fqn.rpartition(cs.SEPARATOR_DOT)[0]

    def _java_field_not_inherited(
        self,
        root_node: ASTNode,
        class_path: list[str],
        field_name: str,
        same_package: bool,
    ) -> bool:
        if (body := self._nested_class_body(root_node, class_path)) is None:
            return False
        for field_child in body.children:
            if field_child.type != cs.TS_FIELD_DECLARATION:
                continue
            info = extract_field_info(field_child)
            if info.get(cs.FIELD_NAME) != field_name:
                continue
            modifiers = info["modifiers"]
            if cs.JAVA_MODIFIER_PRIVATE in modifiers:
                return True
            return not same_package and not (
                cs.JAVA_MODIFIER_PUBLIC in modifiers
                or cs.JAVA_MODIFIER_PROTECTED in modifiers
            )
        return False

    def _find_field_type_in_nested_class(
        self,
        root_node: ASTNode,
        class_path: list[str],
        field_name: str,
        module_qn: str,
    ) -> str | None:
        if (body := self._nested_class_body(root_node, class_path)) is None:
            return None

        for field_child in body.children:
            if field_child.type != cs.TS_FIELD_DECLARATION:
                continue
            field_info = extract_field_info(field_child)
            if field_info.get(cs.FIELD_NAME) == field_name and (
                field_type := field_info.get(cs.FIELD_TYPE)
            ):
                # Named where the field is declared, member types it inherits
                # included, so a local copying it reads the same type
                # (Greptile, PR #2973).
                return self._resolve_java_type_name(
                    str(field_type), module_qn, field_child
                )
        return None
