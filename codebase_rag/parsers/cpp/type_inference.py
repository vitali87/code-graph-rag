from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import CppFunctionTemplate, CppParameterType
from ..cpp.receiver_types import ReceiverLookup, expression_type
from ..cpp.utils import (
    extract_namespace_path,
    held_type,
    iterated_type,
    method_class_path,
    std_receiver_type,
)
from ..utils import NameBinding, NameBindings, safe_decode_text
from . import local_types
from .utils import cpp_enclosing_function_value_names

# Declarations whose `type` field names the type of the names they declare.
_QUALIFIABLE_DECLARATION_TYPES = frozenset(
    {
        cs.CppNodeType.PARAMETER_DECLARATION,
        cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
        cs.CppNodeType.DECLARATION,
        cs.CppNodeType.FIELD_DECLARATION,
    }
)


# What a name declared through one of these stands for is no object.
_INDIRECT_DECLARATORS = frozenset(
    {
        cs.CppNodeType.POINTER_DECLARATOR,
        cs.CppNodeType.ABSTRACT_POINTER_DECLARATOR,
        cs.CppNodeType.REFERENCE_DECLARATOR,
        "abstract_reference_declarator",
        cs.CppNodeType.FUNCTION_DECLARATOR,
        cs.TS_CPP_ABSTRACT_FUNCTION_DECLARATOR,
    }
)

_TYPE_ALIAS_DECLARATIONS = frozenset(
    {cs.CppNodeType.ALIAS_DECLARATION, cs.CppNodeType.TYPE_DEFINITION}
)


# Each kind of declaration is read by a walk of its own over one function.
@lru_cache(maxsize=2)
def _scope_declarations(scope: Node | None) -> tuple[tuple[Node, int], ...]:
    # Every node under `scope` outside the nested scopes (lambdas, local
    # classes, nested functions) it holds, with the end byte of the innermost
    # block it sits in: a local is visible from its declaration to there.
    found: list[tuple[Node, int]] = []
    pending = [(scope, scope.end_byte)] if scope is not None else []
    while pending:
        node, block_end = pending.pop()
        # A `for`/`if`/`while`/`switch` header's declaration, and a `catch`
        # parameter, end with their statement (CodeRabbit, Greptile, PR #2948).
        if (
            node.type == cs.CppNodeType.COMPOUND_STATEMENT
            or node.type in cs.CPP_HEADER_SCOPED_STATEMENTS
        ):
            block_end = node.end_byte
        for child in node.named_children:
            if child.type not in cs.CPP_NESTED_SCOPE_NODE_TYPES:
                found.append((child, block_end))
                pending.append((child, block_end))
    return tuple(found)


class _VisibleTypes:
    """The types in force at `point`, which only ever moves forward."""

    def __init__(self, declared: dict[str, str]) -> None:
        self.point = 0
        self.bindings: list[tuple[int, int, str, str]] = []
        self._declared = declared
        # Each name's inferred bindings, the innermost scope last.
        self._scopes: dict[str, list[tuple[int, str]]] = {}

    def bind(self, start: int, end: int, name: str, type_name: str) -> None:
        self.bindings.append((start, end, name, type_name))
        self._scopes.setdefault(name, []).append((end, type_name))

    def inferred(self, name: str) -> bool:
        scopes = self._scopes.get(name)
        while scopes and scopes[-1][0] <= self.point:
            scopes.pop()
        return bool(scopes)

    def __contains__(self, name: object, /) -> bool:
        return name in self._declared or (isinstance(name, str) and self.inferred(name))

    def get(self, name: str, /) -> str | None:
        if self.inferred(name):
            return self._scopes[name][-1][1]
        return self._declared.get(name)


class _Declared(NamedTuple):
    """One name a declaration, parameter or range loop declares."""

    node: Node
    typ: Node
    declarator: Node
    name: str


def _auto_type(
    node: Node, decl: Node, visible: _VisibleTypes, lookup: ReceiverLookup
) -> str | None:
    if node.type != cs.TS_CPP_FOR_RANGE_LOOP:
        # `if (auto x = f())` holds the value beside the declarator.
        value = decl.child_by_field_name(cs.FIELD_VALUE) or node.child_by_field_name(
            cs.FIELD_VALUE
        )
        return expression_type(value, visible, lookup)
    ranged = expression_type(node.child_by_field_name(cs.FIELD_RIGHT), visible, lookup)
    return lookup.unaliased(iterated_type(ranged))


def pointer_declaration(statement: Node) -> tuple[int, str] | None:
    # tree-sitter-cpp reads a local `void (*f)() = cb;` as a call of a
    # call, optionally on the left of an assignment. Require a built-in
    # type so a real `factory(*f)()` does not declare a local.
    call = next((c for c in statement.named_children if not c.is_extra), None)
    if call is not None and call.type == cs.TS_ASSIGNMENT_EXPRESSION:
        call = call.child_by_field_name(cs.FIELD_LEFT)
    if call is None or call.type != cs.TS_CPP_CALL_EXPRESSION:
        return None
    inner = call.child_by_field_name(cs.FIELD_FUNCTION)
    if inner is None or inner.type != cs.TS_CPP_CALL_EXPRESSION:
        return None
    result = inner.child_by_field_name(cs.FIELD_FUNCTION)
    arguments = inner.child_by_field_name(cs.FIELD_ARGUMENTS)
    if (
        result is None
        or result.type != cs.CppNodeType.PRIMITIVE_TYPE
        or arguments is None
    ):
        return None
    args = [c for c in arguments.named_children if not c.is_extra]
    if len(args) != 1 or args[0].type != cs.TS_CPP_POINTER_EXPRESSION:
        return None
    if safe_decode_text(args[0].child_by_field_name(cs.FIELD_OPERATOR)) != "*":
        return None
    ident = args[0].child_by_field_name(cs.CPP_FIELD_ARGUMENT)
    if (
        ident is not None
        and ident.type == cs.CppNodeType.IDENTIFIER
        and (name := safe_decode_text(ident))
    ):
        return call.end_byte, name
    return None


def _lambda_values(declarations: Sequence[tuple[Node, int]]) -> dict[int, Node]:
    """Each lambda a declarator is initialized with, by where its name ends."""
    lambdas: dict[int, Node] = {}
    for node, _ in declarations:
        if node.type != cs.CppNodeType.INIT_DECLARATOR:
            continue
        value = node.child_by_field_name(cs.FIELD_VALUE)
        bound = node.child_by_field_name(cs.FIELD_DECLARATOR)
        if value is not None and value.type == cs.TS_CPP_LAMBDA_EXPRESSION and bound:
            lambdas[bound.end_byte] = value
    return lambdas


class _OwnerNames(NamedTuple):
    types: dict[str, str]
    # Where each name is visible: first and last byte, name, if it is qualified.
    scopes: list[tuple[int, int, str, bool]]
    # Names with a declaration whose type cannot be read.
    untyped: frozenset[str]


@lru_cache(maxsize=2)
def _owner_names(owner: Node) -> _OwnerNames:
    # Each lambda of a function asks for the names declared around it.
    return CppTypeInferenceEngine().owner_names(owner)


class CppTypeInferenceEngine:
    # Maps local variable / parameter names to their C++ type name in a
    # function body, so the resolver binds a member-dispatch call
    # (`obj->method()` / `obj.method()`) to the method on the receiver's class
    # instead of guessing by bare method name. The resolver
    # turns a name into a class qn via _resolve_class_name, so
    # pointer/reference/const/template wrappers are stripped to the underlying
    # type identifier.
    __slots__ = ()

    def build_local_variable_type_map(self, caller_node: Node) -> dict[str, str]:
        decls: list[tuple[str, str]] = []
        for declaration in self._local_declarations(caller_node):
            self._record_declaration(declaration, decls)
        # The map is keyed by name only, with no knowledge of a call's lexical
        # position, so it cannot tell an outer `Zeta z` from an inner-block
        # `Alpha z` that shadows it. Rather than pick a write order wrong for
        # one scope, decline to infer any name declared with more than one type:
        # such a call falls back to name-only resolution instead of a
        # confidently wrong typed edge. (Same flat-map limitation the Go engine
        # carries; true scoping would need positional call resolution.)
        var_types: dict[str, str] = {}
        conflicting: set[str] = set()
        for name, type_name in decls:
            if name in conflicting:
                continue
            existing = var_types.get(name)
            if existing is not None and existing != type_name:
                del var_types[name]
                conflicting.add(name)
                continue
            var_types[name] = type_name
        return var_types

    def _lambda_captures(self, node: Node) -> tuple[set[str], set[str], bool]:
        """The names a lambda captures, those it initializes itself, and
        whether it captures the others by default."""
        names: set[str] = set()
        initialized: set[str] = set()
        default = False
        for group in node.named_children:
            if group.type != cs.TS_CPP_LAMBDA_CAPTURE_SPECIFIER:
                continue
            for item in group.named_children:
                if item.type == cs.TS_CPP_LAMBDA_DEFAULT_CAPTURE:
                    default = True
                elif item.type == cs.CppNodeType.IDENTIFIER:
                    names.add(safe_decode_text(item) or "")
                elif item.type == "lambda_capture_initializer":
                    initialized.add(safe_decode_text(item.named_child(0)) or "")
        return names - {""}, initialized - {""}, default

    def captured_object_types(self, node: Node) -> dict[str, str]:
        """The enclosing callable's visible typed locals captured by a lambda."""
        names, initialized, default = self._lambda_captures(node)
        if not names and not default:
            return {}
        owner = node.parent
        while owner is not None and owner.type not in (
            cs.TS_CPP_LAMBDA_EXPRESSION,
            cs.CppNodeType.FUNCTION_DEFINITION,
        ):
            owner = owner.parent
        if owner is None:
            return {}
        return {
            name: type_name
            for name, type_name in self._types_at(owner, node.start_byte).items()
            if name not in initialized and (default or name in names)
        }

    def _types_at(self, owner: Node, point: int) -> dict[str, str]:
        """The typed names a lambda written at `point` in `owner` can see."""
        # What an enclosing lambda captured is visible here too, unless one of
        # its own declarations hides the name.
        visible = (
            self.captured_object_types(owner)
            if owner.type == cs.TS_CPP_LAMBDA_EXPRESSION
            else {}
        )
        declared, scopes, untyped = _owner_names(owner)
        for start, end, name, _ in scopes:
            if start <= point < end:
                visible.pop(name, None)
                if name in declared and name not in untyped:
                    visible[name] = declared[name]
        return visible

    def owner_names(self, owner: Node) -> _OwnerNames:
        """What `owner` declares, as the lambdas inside it see it."""
        scopes = self.declaration_scopes(owner, fields=False)
        typed: list[tuple[str, str]] = []
        for declaration in self._local_declarations(owner):
            self._record_declaration(declaration, typed)
        # The map has one type per name. Another declaration of the name
        # whose type cannot be read (`auto obj = B{}`) may be the visible one.
        untyped = Counter(scope[2] for scope in scopes) - Counter(
            name for name, _ in typed
        )
        return _OwnerNames(
            self.build_local_variable_type_map(owner), scopes, frozenset(untyped)
        )

    def build_indirection_map(self, caller_node: Node) -> dict[str, int]:
        # The type map strips `*` and `[]` so `p->m()` dispatches on the
        # pointee, but an operator applied to `p` itself (`p == nullptr`,
        # `++p`, `arr + 1`) is built-in pointer arithmetic that no class
        # overload can serve (issue #2554). Maps each local declared through
        # pointers or arrays to that depth; a name declared at several depths
        # keeps the deepest, so its value form is never assumed.
        depths: dict[str, int] = {}
        for declaration in self._local_declarations(caller_node):
            for declarator in declaration.children_by_field_name(cs.FIELD_DECLARATOR):
                if (depth := self._indirection_depth(declarator)) and (
                    name := self._declarator_name(declarator)
                ):
                    depths[name] = max(depth, depths.get(name, 0))
        return depths

    def collect_type_aliases(
        self, root_node: Node, aliases: dict[str, str], conflicts: set[str]
    ) -> None:
        # Map each C++ `typedef X Y;` / `using Y = X;` alias to its underlying
        # bare type name, so a field/local declared with the alias resolves to
        # the aliased class. Collected across all files into one map (a header
        # alias is used in a .cc), keyed by bare name. Aliases to a
        # primitive/template-arg-only type reduce to no bare name and are
        # skipped (never a first-party method-call receiver).
        for child in root_node.children:
            # An alias inside a function/method/lambda body is local to it and
            # can never type a cross-file field/local, so skip the body (this
            # also avoids traversing the bulk of the AST).
            if child.type in cs.CPP_CLASS_TYPES:
                self._collect_member_aliases(child, aliases, conflicts)
            if child.type in cs.CPP_NESTED_SCOPE_NODE_TYPES:
                continue
            match child.type:
                case cs.CppNodeType.TYPE_DEFINITION:
                    pair = self._typedef_pair(child)
                case cs.CppNodeType.ALIAS_DECLARATION:
                    pair = self._using_pair(child)
                case _:
                    # typedef/using appear at file scope and inside namespaces
                    # (and extern "C" blocks), so recurse to reach nested ones.
                    self.collect_type_aliases(child, aliases, conflicts)
                    continue
            self._record_alias(pair, aliases, conflicts)
            if pair and (namespaces := extract_namespace_path(child)):
                # Named with its namespace, an alias stays apart from one of
                # its name elsewhere.
                qualified = cs.SEPARATOR_DOT.join((*namespaces, pair[0]))
                self._record_alias((qualified, pair[1]), aliases, conflicts)

    def _collect_member_aliases(
        self, node: Node, aliases: dict[str, str], conflicts: set[str]
    ) -> None:
        # A typedef inside a class qualifies nested types (Table::Iterator)
        # without binding its bare name outside the class.
        owner = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
        body = node.child_by_field_name(cs.FIELD_BODY)
        if not owner or not body:
            return
        for child in body.named_children:
            if child.type == cs.CppNodeType.TYPE_DEFINITION:
                pair = self._typedef_pair(child)
            elif child.type == cs.CppNodeType.ALIAS_DECLARATION:
                pair = self._using_pair(child)
            else:
                continue
            if pair:
                alias, target = pair
                self._record_alias(
                    (f"{owner}{cs.SEPARATOR_DOT}{alias}", target), aliases, conflicts
                )

    def collect_local_type_aliases(
        self, caller_node: Node
    ) -> dict[str, list[tuple[str, int, int]]]:
        # Aliases declared INSIDE a caller's body (`void f() { using w =
        # basic_writer; w(1); }`) are exactly what collect_type_aliases
        # skips, so construction-site resolution collects them per caller.
        # Each entry carries the declaration's end byte and the enclosing
        # block's end byte: C++ name lookup is declaration-ordered AND
        # lexically scoped, so a call before the alias or after its block
        # closes must not bind to it. Same-name entries from different blocks
        # all survive; disjoint windows never compete for one call, and among
        # overlapping windows the binder picks the latest declaration, which is
        # exactly C++ shadowing.
        aliases: dict[str, list[tuple[str, int, int]]] = {}
        stack = [(child, caller_node.end_byte) for child in caller_node.children]
        while stack:
            node, scope_end = stack.pop()
            match node.type:
                case cs.CppNodeType.TYPE_DEFINITION:
                    pair = self._typedef_pair(node)
                case cs.CppNodeType.ALIAS_DECLARATION:
                    pair = self._using_pair(node)
                case _:
                    # blocks and lambdas narrow visibility to their span, as
                    # does a local class/struct body, whose member aliases
                    # never escape it (only its member functions, in the same
                    # span, can use them).
                    if (
                        node.type == cs.CppNodeType.COMPOUND_STATEMENT
                        or node.type in cs.CPP_COMPOUND_TYPES
                    ):
                        scope_end = node.end_byte
                    stack.extend((child, scope_end) for child in node.children)
                    continue
            if pair is None:
                continue
            alias_name, underlying = pair
            aliases.setdefault(alias_name, []).append(
                (underlying, node.end_byte, scope_end)
            )
        return aliases

    def _record_alias(
        self,
        pair: tuple[str, str] | None,
        aliases: dict[str, str],
        conflicts: set[str],
    ) -> None:
        # Bare alias names can collide across scopes/files (two namespaces each
        # `using It = ...;` for a different type). Rather than keep whichever
        # was seen first, drop a name seen with conflicting underlying types so
        # its receivers fall back to name-only resolution. Mirrors
        # build_local_variable_type_map's drop-on-conflict.
        if pair is None:
            return
        alias, underlying = pair
        if alias in conflicts:
            return
        existing = aliases.get(alias)
        if existing is not None and existing != underlying:
            del aliases[alias]
            conflicts.add(alias)
            return
        aliases[alias] = underlying

    def _typedef_pair(self, node: Node) -> tuple[str, str] | None:
        type_node = node.child_by_field_name(cs.FIELD_TYPE)
        declarator = node.child_by_field_name(cs.FIELD_DECLARATOR)
        if type_node is None or declarator is None:
            return None
        alias = self._alias_name(declarator)
        if declarator.type == cs.CppNodeType.TYPE_IDENTIFIER and (
            wrapper := std_receiver_type(type_node)
        ):
            # `typedef std::vector<Item> Items;`, as `using` spells it.
            return (f"{cs.CPP_WRAPPER_ALIAS_PREFIX}{alias}", wrapper)
        underlying = self._bare_type_name(type_node)
        if underlying and alias and alias != underlying:
            return (alias, underlying + self._alias_indirection(declarator))
        return None

    @staticmethod
    def _alias_indirection(declarator: Node | None) -> str:
        # `using LogPtr = Log*;`: a LogPtr reaches a Log's members, but
        # declaring one builds no Log. Marked as an indirect field's type is.
        # An array of Logs does build them.
        while declarator is not None:
            if declarator.type in _INDIRECT_DECLARATORS:
                return cs.CPP_POINTER_DECLARATOR
            declarator = declarator.child_by_field_name(cs.FIELD_DECLARATOR) or next(
                (c for c in declarator.named_children if "declarator" in c.type), None
            )
        return ""

    def _alias_name(self, declarator: Node) -> str | None:
        # A plain `typedef X Y;` declarator is a bare type_identifier (the new
        # type name); pointer/array/function typedefs wrap it, so fall back to
        # the variable declarator-unwrap. Only the bare-name form types a class
        # receiver, so the unwrap returning None for the rest is fine.
        if declarator.type == cs.CppNodeType.TYPE_IDENTIFIER:
            return safe_decode_text(declarator)
        return self._declarator_name(declarator)

    def _using_pair(self, node: Node) -> tuple[str, str] | None:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        type_node = node.child_by_field_name(cs.FIELD_TYPE)
        if name_node is None or type_node is None:
            return None
        indirection = ""
        # `using Y = X;` wraps X in a type_descriptor whose `type` child is the type.
        if type_node.type == cs.CppNodeType.TYPE_DESCRIPTOR:
            indirection = self._alias_indirection(
                type_node.child_by_field_name(cs.FIELD_DECLARATOR)
            )
            inner = type_node.child_by_field_name(cs.FIELD_TYPE)
            type_node = inner if inner is not None else type_node
        alias = safe_decode_text(name_node)
        if alias and (wrapper := std_receiver_type(type_node)):
            generic = (
                node.parent is not None
                and node.parent.type == cs.CppNodeType.TEMPLATE_DECLARATION
            )
            held = wrapper.partition(cs.CHAR_ANGLE_OPEN)[0] if generic else wrapper
            return (f"{cs.CPP_WRAPPER_ALIAS_PREFIX}{alias}", held)
        underlying = self._bare_type_name(type_node)
        if underlying and alias and alias != underlying:
            return (alias, underlying + indirection)
        return None

    def collect_template_param_names(self, caller_node: Node) -> frozenset[str]:
        # Names of the template type parameters in scope at a function
        # (`template<typename SAX>` -> {"SAX"}), from the function's own
        # template_declaration wrapper and every enclosing class/struct
        # template. A receiver typed to one of these has NO concrete type here
        # (`SAX* sax`), so the resolver fans it out to all implementers.
        # Concrete external types (`std::string`) are NOT in this set, so they
        # still suppress the fan-out.
        names: set[str] = set()
        node: Node | None = caller_node
        while node is not None:
            if node.type == cs.TS_CPP_TEMPLATE_DECLARATION:
                for param_list in node.children:
                    if param_list.type == cs.TS_CPP_TEMPLATE_PARAMETER_LIST:
                        self._collect_type_param_names(param_list, names)
            node = node.parent
        return frozenset(names)

    def _collect_type_param_names(self, param_list: Node, names: set[str]) -> None:
        # One name per parameter declaration. An optional param (`typename SAX =
        # Real`) carries its DEFAULT type as a sibling child, so collecting every
        # descendant type_identifier would wrongly pull the default `Real` into
        # the set and fan a real `Real r; r.work()` out. Take the `name` field
        # when present, else the declaration's own type_identifier (`typename T`,
        # `typename... Ts`). Only genuine TYPE-param declarations are read: a
        # value param (`int N`) or template-template param names a concrete type,
        # not a stand-in a receiver could be instantiated as, so it never enters
        # the set.
        for decl in param_list.named_children:
            if name := self._type_param_name(decl):
                names.add(name)

    @staticmethod
    def _type_param_name(decl: Node) -> str | None:
        if decl.type not in cs.CPP_TYPE_PARAMETER_DECL_TYPES:
            return None
        if (name_node := decl.child_by_field_name(cs.FIELD_NAME)) is not None:
            return safe_decode_text(name_node)
        return safe_decode_text(
            next((c for c in decl.children if c.type == cs.TS_TYPE_IDENTIFIER), None)
        )

    @staticmethod
    def _is_template_pack(decl: Node) -> bool:
        # `template <class> class... C` holds its pack one level down.
        return any(
            node.type in cs.CPP_TEMPLATE_PACK_DECL_TYPES
            for node in (decl, *decl.named_children)
        )

    def function_template(self, node: Node) -> CppFunctionTemplate | None:
        """The type parameters of the function a template declaration holds."""
        params = node.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is None:
            return None
        # A pack takes every argument left, so neither it nor a parameter after
        # it has a place in the call's `<...>` (CodeRabbit on PR #4475).
        own: dict[str, int | None] = {}
        packed = False
        for position, decl in enumerate(
            child for child in params.named_children if child.type != cs.TS_COMMENT
        ):
            packed = packed or self._is_template_pack(decl)
            if name := self._type_param_name(decl):
                own[name] = None if packed else position
        return CppFunctionTemplate(
            own, self.collect_template_param_names(node), method_class_path(node)
        )

    def build_field_type_map(self, class_node: Node) -> dict[str, str]:
        # Map each data member of a C++ class to its bare type name, so a member
        # call `field_.method()` in the class's methods resolves via the field's
        # type. Fields live in the class body (often a header) separate from
        # out-of-line method bodies, so this is captured once at ingestion and
        # looked up by enclosing class qn at call resolution.
        field_types: dict[str, str] = {}
        if body := class_node.child_by_field_name(cs.FIELD_BODY):
            self._collect_fields(body, field_types)
        return field_types

    def _collect_fields(self, node: Node, field_types: dict[str, str]) -> None:
        for child in node.children:
            # A nested type / function / lambda opens its own member scope; its
            # declarations are not this class's fields. Preprocessor blocks
            # (`#ifdef ... #endif`) are transparent, so recurse to reach fields
            # declared conditionally.
            if child.type in cs.CPP_NESTED_SCOPE_NODE_TYPES:
                continue
            if child.type == cs.CppNodeType.FIELD_DECLARATION:
                self._record_field(child, field_types)
                continue
            self._collect_fields(child, field_types)

    def _record_field(self, node: Node, field_types: dict[str, str]) -> None:
        type_node = node.child_by_field_name(cs.FIELD_TYPE)
        if type_node is None or not (
            type_name := std_receiver_type(type_node)
            or self._receiver_type_name(type_node)
            or self._local_defined_type_name(type_node)
        ):
            return
        for declarator in node.children_by_field_name(cs.FIELD_DECLARATOR):
            # A member function declaration (`void Lock();`, `Log* log();`) is
            # also a field_declaration, but it declares a function; only data
            # members are fields.
            if self._declares_function(declarator):
                continue
            if (name := self._declarator_name(declarator)) is not None:
                # Keep indirection in the persisted field type. Initializing a
                # pointer or reference does not construct the pointee (#3135).
                field_type = type_name
                if declarator.type == cs.CppNodeType.POINTER_DECLARATOR:
                    field_type += cs.CPP_POINTER_DECLARATOR
                elif declarator.type == cs.CppNodeType.REFERENCE_DECLARATOR:
                    field_type += cs.CPP_ADDRESS_OF
                field_types.setdefault(name, field_type)

    def _declares_function(self, declarator: Node) -> bool:
        # A function, or a pointer to one: neither is an object of its type.
        current: Node | None = declarator
        while current is not None:
            if current.type == cs.CppNodeType.FUNCTION_DECLARATOR:
                return True
            current = current.child_by_field_name(
                cs.FIELD_DECLARATOR
            ) or self._first_declarator_child(current)
        return False

    def _function_declarator(self, caller_node: Node) -> Node | None:
        # The parameter_list hangs off the (possibly pointer/reference-wrapped)
        # function_declarator in the definition's declarator chain. A lambda,
        # which declares no name, has an abstract one.
        declarator = caller_node.child_by_field_name(cs.FIELD_DECLARATOR)
        while declarator is not None:
            if declarator.type in (
                cs.CppNodeType.FUNCTION_DECLARATOR,
                cs.TS_CPP_ABSTRACT_FUNCTION_DECLARATOR,
            ):
                return declarator
            declarator = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
        return None

    def _local_declarations(self, caller_node: Node) -> Iterator[Node]:
        if (declarator := self._function_declarator(caller_node)) and (
            params := declarator.child_by_field_name(cs.KEY_PARAMETERS)
        ):
            for param in params.children:
                if param.type in (
                    cs.CppNodeType.PARAMETER_DECLARATION,
                    cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION,
                ):
                    yield param
        if body := caller_node.child_by_field_name(cs.FIELD_BODY):
            yield from self._body_declarations(body)

    def _body_declarations(self, node: Node) -> Iterator[Node]:
        # An explicit stack, not recursion: a generated `else if` chain or a
        # long `||` condition nests ~1,000 levels deep (issue #3173).
        stack = list(reversed(node.children))
        while stack:
            child = stack.pop()
            # A lambda / nested function / local class body opens its own scope;
            # its declarations are not locals of the enclosing function, so stop
            # here or an inner `x` would be attributed to the outer `x`.
            if child.type in cs.CPP_NESTED_SCOPE_NODE_TYPES:
                continue
            if child.type == cs.CppNodeType.DECLARATION:
                yield child
            # Descend into ordinary nested blocks (if/for/while/try bodies) so a
            # variable declared only in an inner block still resolves; conflicting
            # redecls across scopes are reconciled by the caller (drop-on-conflict).
            stack.extend(reversed(child.children))

    def receiver_bindings(
        self, caller: Node, types: dict[str, str], lookup: ReceiverLookup
    ) -> list[tuple[int, int, str, str]]:
        """Point-sensitive types for auto, smart pointers and range variables."""
        body = caller.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return []
        decls = [
            (node, end)
            for node, end in _scope_declarations(body)
            if node.type in (cs.TS_CPP_FOR_RANGE_LOOP, cs.CppNodeType.DECLARATION)
        ]
        func = self._function_declarator(caller)
        params = func.child_by_field_name(cs.KEY_PARAMETERS) if func else None
        if params is not None:
            decls.extend((p, body.end_byte) for p in params.named_children)
        visible = _VisibleTypes(types)
        for node, end in sorted(decls, key=lambda item: item[0].start_byte):
            typ = node.child_by_field_name(cs.FIELD_TYPE)
            if typ is None:
                continue
            visible.point = node.start_byte
            for decl in node.children_by_field_name(cs.FIELD_DECLARATOR):
                if name := self._declarator_name(decl):
                    self._bind_receiver(
                        _Declared(node, typ, decl, name), end, visible, lookup
                    )
        return visible.bindings

    def _bind_receiver(
        self,
        declared: _Declared,
        end: int,
        visible: _VisibleTypes,
        lookup: ReceiverLookup,
    ) -> None:
        node, typ, decl, name = declared
        # A type that is no standard wrapper is one by the project's own name
        # for it, or is left to the declared types.
        written = lookup.unaliased(held_type(typ))
        if written and not written.startswith(cs.CPP_STD_NAMESPACE + cs.SEPARATOR_DOT):
            written = None
        loop = node.type == cs.TS_CPP_FOR_RANGE_LOOP
        auto = typ.type == cs.TS_CPP_PLACEHOLDER_TYPE
        hides = visible.inferred(name)
        if not (written or loop or auto or hides):
            return
        start = decl.end_byte
        if loop:
            block = node.child_by_field_name(cs.FIELD_BODY)
            if block is None:
                return
            start, end = block.start_byte, block.end_byte
        if auto:
            result = _auto_type(node, decl, visible, lookup)
        else:
            result = written or self._receiver_type_name(typ)
        # A declaration of unknown type still hides the outer one.
        if result or hides or (auto and name in visible):
            visible.bind(start, end, name, result or "")

    def declaration_scopes(
        self, caller_node: Node, *, fields: bool = True
    ) -> list[tuple[int, int, str, bool]]:
        """Each parameter, local and (for a member function written in its
        class, unless `fields` is False) field the caller can see, as
        (start, end, name, qualified):
        the byte window in which a use of `name` finds that declaration, and
        whether its declared type is spelled qualified (`::B`, `ns::B`). The
        type map keeps only the bare `B`, but such a name means the class the
        qualifier names, never a local type the bare name would find (#2631
        re-review). A parameter or field spans the whole caller, and a
        parameter hides a field of its name; a local runs from the end of its
        declarator to the end of its block, so it hides a field only there,
        as C++ name lookup does."""
        whole = (caller_node.start_byte, caller_node.end_byte)
        params: list[tuple[Node, int]] = []
        if (declarator := self._function_declarator(caller_node)) is not None and (
            param_list := declarator.child_by_field_name(cs.KEY_PARAMETERS)
        ) is not None:
            params = [(param, whole[1]) for param in param_list.children]
        members = caller_node.parent
        field_declarations = (
            _scope_declarations(members)
            if fields
            and members is not None
            and members.type == cs.TS_CPP_FIELD_DECLARATION_LIST
            else ()
        )
        scopes = [(*whole, name, q) for _, _, name, q in self._declared_names(params)]
        hidden = {scope[2] for scope in scopes}
        scopes.extend(
            (*whole, name, q)
            for _, _, name, q in self._declared_names(field_declarations)
            if name not in hidden
        )
        scopes.extend(
            self._declared_names(
                _scope_declarations(caller_node.child_by_field_name(cs.FIELD_BODY))
            )
        )
        return scopes

    def local_lambda_bindings(
        self, caller: Node
    ) -> dict[str, list[tuple[int, int, Node | None]]]:
        """Declaration windows of names that hold a lambda in this body.

        Include ordinary declarations of the same name so a nested local
        can hide the lambda, and the lambda can hide an outer function.
        """
        declarations = _scope_declarations(caller.child_by_field_name(cs.FIELD_BODY))
        lambdas = _lambda_values(declarations)
        if not lambdas:
            return {}
        windows = [
            (start, end, name)
            for start, end, name, _ in self._declared_names(declarations)
        ]
        for node, end in declarations:
            if node.type == cs.TS_CPP_FOR_RANGE_LOOP:
                windows.extend(self._loop_variable(node))
            else:
                windows.extend(
                    (node.end_byte, end, name) for name in self._other_names(node)
                )
        result: dict[str, list[tuple[int, int, Node | None]]] = {
            name: [] for start, _, name in windows if start in lambdas
        }
        for start, end, name in windows:
            if name in result:
                result[name].append((start, end, lambdas.get(start)))
        self._end_at_writes(declarations, result)
        return result

    def _loop_variable(self, loop: Node) -> Iterator[tuple[int, int, str]]:
        declarator = loop.child_by_field_name(cs.FIELD_DECLARATOR)
        body = loop.child_by_field_name(cs.FIELD_BODY)
        if declarator and body and (name := self._declarator_name(declarator)):
            yield body.start_byte, body.end_byte, name

    def _other_names(self, node: Node) -> Iterator[str]:
        """The names a structured binding, a `using` or an alias declares."""
        if node.type == cs.CppNodeType.STRUCTURED_BINDING_DECLARATOR:
            names = [
                safe_decode_text(part)
                for part in node.named_children
                if part.type == cs.CppNodeType.IDENTIFIER
            ]
        elif node.type == cs.TS_CPP_USING_DECLARATION:
            names = [
                safe_decode_text(part.child_by_field_name(cs.FIELD_NAME))
                for part in node.named_children
            ]
        elif node.type in _TYPE_ALIAS_DECLARATIONS:
            named = node.child_by_field_name(cs.FIELD_NAME)
            parts = node.children_by_field_name(cs.FIELD_DECLARATOR)
            names = [
                self._alias_name(part) for part in ([named] if named else []) + parts
            ]
        else:
            return
        yield from filter(None, names)

    @staticmethod
    def _end_at_writes(
        declarations: Sequence[tuple[Node, int]],
        bindings: dict[str, list[tuple[int, int, Node | None]]],
    ) -> None:
        # `cb = [] { ... };` replaces what `cb` holds to the end of the block
        # it stands in. After that block, or after any other write, the
        # variable holds no one known lambda.
        writes: list[tuple[str, tuple[int, int, Node | None]]] = []
        for node, block_end in declarations:
            if node.type != cs.TS_ASSIGNMENT_EXPRESSION:
                continue
            target = node.child_by_field_name(cs.FIELD_LEFT)
            if target is None or target.type != cs.CppNodeType.IDENTIFIER:
                continue
            name = safe_decode_text(target)
            holding = [
                (start, end)
                for start, end, _ in bindings.get(name or "", ())
                if start <= node.start_byte < end
            ]
            if not name or not holding:
                continue
            _, scope_end = max(holding)
            value = node.child_by_field_name(cs.FIELD_RIGHT)
            if value is not None and value.type == cs.TS_CPP_LAMBDA_EXPRESSION:
                writes.append((name, (node.end_byte, block_end, value)))
                writes.append((name, (block_end, scope_end, None)))
            else:
                writes.append((name, (node.end_byte, scope_end, None)))
        for name, window in writes:
            bindings[name].append(window)

    def _declared_names(
        self, declarations: Sequence[tuple[Node, int]]
    ) -> Iterator[tuple[int, int, str, bool]]:
        # (declarator end, block end, name, whether its declared type is
        # spelled qualified) for each name the declarations introduce.
        for declaration, block_end in declarations:
            if declaration.type == cs.TS_EXPRESSION_STATEMENT:
                if pointer := pointer_declaration(declaration):
                    yield pointer[0], block_end, pointer[1], False
                continue
            if declaration.type in _QUALIFIABLE_DECLARATION_TYPES:
                yield from self._declaration_names(declaration, block_end)

    def _declaration_names(
        self, declaration: Node, block_end: int
    ) -> Iterator[tuple[int, int, str, bool]]:
        type_node = declaration.child_by_field_name(cs.FIELD_TYPE)
        qualified = type_node is not None and local_types.is_qualified_type(type_node)
        for declarator in declaration.children_by_field_name(cs.FIELD_DECLARATOR):
            if (name := self._declarator_name(declarator)) is None:
                continue
            # A name is visible in its initializer and those of
            # later declarators in the same statement (#3684).
            bound = (
                declarator.child_by_field_name(cs.FIELD_DECLARATOR) or declarator
                if declarator.type == cs.CppNodeType.INIT_DECLARATOR
                else declarator
            )
            yield bound.end_byte, block_end, name, qualified

    def callback_bindings(self, caller: Node) -> NameBindings:
        """What each local declaration in `caller` makes of the names it calls."""
        body = caller.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return {}
        result = {
            name: [NameBinding(body.start_byte, body.end_byte)]
            for name in cpp_enclosing_function_value_names(body)
        }
        for node, end in _scope_declarations(body):
            for name, start, is_value in self._declared_callables(node):
                result.setdefault(name, []).append(NameBinding(start, end, is_value))
        return result

    def _declared_callables(self, node: Node) -> Iterator[tuple[str, int, bool]]:
        """(name, start, whether it is a value) of each name `node` declares.

        A block-scope prototype (`int each(int);`) and `using ns::each;`
        name a real function, also where an outer value has that name. A
        pointer declarator and a lambda initializer both bind values.
        """
        if node.type == cs.TS_CPP_USING_DECLARATION:
            for name in self._used_names(node):
                yield name, node.end_byte, False
        if node.type != cs.CppNodeType.DECLARATION:
            return
        for decl in node.children_by_field_name(cs.FIELD_DECLARATOR):
            if name := self._declarator_name(decl):
                inner = decl.child_by_field_name(cs.FIELD_DECLARATOR)
                is_prototype = (
                    decl.type == cs.CppNodeType.FUNCTION_DECLARATOR
                    and inner is not None
                    and inner.type == cs.TS_IDENTIFIER
                )
                yield name, (inner or decl).end_byte, not is_prototype

    @staticmethod
    def _used_names(using: Node) -> Iterator[str]:
        for part in using.named_children:
            if name := safe_decode_text(part.child_by_field_name(cs.FIELD_NAME)):
                yield name

    def _record_declaration(self, node: Node, decls: list[tuple[str, str]]) -> None:
        type_node = node.child_by_field_name(cs.FIELD_TYPE)
        if type_node is None or not (
            type_name := self._receiver_type_name(type_node)
            or self._defined_type_name(type_node)
        ):
            return
        # One statement may declare several variables sharing the leading type
        # (`Zeta a, b;`), each its own `declarator` field child; record them all.
        for declarator in node.children_by_field_name(cs.FIELD_DECLARATOR):
            if (name := self._declarator_name(declarator)) is not None:
                decls.append((name, type_name))

    def _receiver_type_name(self, type_node: Node) -> str | None:
        # Keep a written class scope for nested types. A file can see
        # both Iterator and Table::Iterator.
        if type_node.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
            spelling = safe_decode_text(type_node)
            if spelling and cs.CHAR_ANGLE_OPEN not in spelling:
                return spelling.removeprefix(cs.SEPARATOR_DOUBLE_COLON)
        return self._bare_type_name(type_node)

    def _bare_type_name(self, type_node: Node) -> str | None:
        match type_node.type:
            case cs.CppNodeType.TYPE_IDENTIFIER:
                return safe_decode_text(type_node)
            case cs.CppNodeType.QUALIFIED_IDENTIFIER:
                # `ns::Foo` -> `Foo`: the resolver maps the bare class name to its
                # namespaced node qn via find_ending_with.
                return self._rightmost_name(type_node)
            case cs.CppNodeType.TEMPLATE_TYPE:
                inner = type_node.child_by_field_name(cs.KEY_NAME)
                return self._bare_type_name(inner) if inner is not None else None
            case _:
                return None

    @staticmethod
    def _defined_type_name(type_node: Node) -> str | None:
        # `struct Checker {...} checker;` / `struct {...} enter_state;`: a
        # local typed by the type defined right there. An unnamed one is
        # named by position, as its node is; the call pass binds either
        # name to the local type's qn (issue #2555).
        if (
            type_node.type not in cs.CPP_TYPE_SPECIFIER_NODE_TYPES
            or type_node.child_by_field_name(cs.FIELD_BODY) is None
        ):
            return None
        name_node = type_node.child_by_field_name(cs.FIELD_NAME)
        if name_node is not None:
            return safe_decode_text(name_node)
        return local_types.positional_name(type_node)

    def _local_defined_type_name(self, type_node: Node) -> str | None:
        # `struct B {...} b;` as a member of a type written in a function
        # body: the field is typed by that nested local type, which the call
        # pass binds through the enclosing local type's scope (#2631
        # review). A member of a namespace-level class keeps its fields as
        # they were.
        if not local_types.is_local_type(type_node):
            return None
        return self._defined_type_name(type_node)

    def _rightmost_name(self, node: Node) -> str | None:
        name_node = node.child_by_field_name(cs.KEY_NAME)
        if name_node is not None and name_node.type in (
            cs.CppNodeType.TYPE_IDENTIFIER,
            cs.CppNodeType.IDENTIFIER,
        ):
            return safe_decode_text(name_node)
        text = safe_decode_text(node)
        if not text:
            return None
        return text.rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1] or None

    def range_for_bindings(self, caller_node: Node) -> list[tuple[int, int, str]]:
        """Each range-`for` variable in the caller's body, as (start, end,
        name) of the loop body it is visible in: `for (auto f : fs)` binds
        `f` on the loop node itself, where no declaration holds it (Greptile
        and CodeRabbit, PR #2948). The range expression is outside that
        span: `for (auto f : f())` calls the outer `f`."""
        found: list[tuple[int, int, str]] = []
        for node, _block_end in _scope_declarations(
            caller_node.child_by_field_name(cs.FIELD_BODY)
        ):
            if (
                node.type == cs.TS_CPP_FOR_RANGE_LOOP
                and (body := node.child_by_field_name(cs.FIELD_BODY)) is not None
            ):
                found.extend(
                    (body.start_byte, body.end_byte, name)
                    for name in self._bound_names(
                        node.child_by_field_name(cs.FIELD_DECLARATOR)
                    )
                )
        return found

    def structured_bindings(self, caller_node: Node) -> list[tuple[int, int, str]]:
        """Each name a structured binding in the caller's body declares, as
        (start, end, name) of the window it is visible in: `auto [tag,
        dispatch] = callbacks;` binds both names from the end of the
        declaration to the end of its block, where `declaration_scopes`
        holds only the first (Greptile, PR #2948)."""
        found: list[tuple[int, int, str]] = []
        for node, block_end in _scope_declarations(
            caller_node.child_by_field_name(cs.FIELD_BODY)
        ):
            if node.type != cs.CppNodeType.DECLARATION:
                continue
            for declarator in node.children_by_field_name(cs.FIELD_DECLARATOR):
                if self._structured_binding(declarator) is not None:
                    found.extend(
                        (node.end_byte, block_end, name)
                        for name in self._bound_names(declarator)
                    )
        return found

    def using_declarations(self, caller_node: Node) -> list[tuple[int, int, str]]:
        """Each name a using-declaration in the caller's body brings into its
        block, as (start, end, name) of the window it is visible in: after
        `using N::ping;`, `ping()` calls `N::ping`, found in the block before
        the class and its bases are searched (Greptile, PR #2948). A
        using-directive (`using namespace N;`) declares nothing in the
        block, so a member still wins over the namespace's names."""
        found: list[tuple[int, int, str]] = []
        for node, block_end in _scope_declarations(
            caller_node.child_by_field_name(cs.FIELD_BODY)
        ):
            if (
                node.type == cs.TS_CPP_USING_DECLARATION
                and node.named_child_count
                and not any(
                    child.type == cs.CPP_KEYWORD_NAMESPACE for child in node.children
                )
                and (name := self._rightmost_name(node.named_children[-1]))
            ):
                found.append((node.end_byte, block_end, name))
        return found

    def _bound_names(self, declarator: Node | None) -> list[str]:
        # Every name a declarator binds: each one in a structured binding's
        # brackets, else the one `_declarator_name` finds.
        if (binding := self._structured_binding(declarator)) is not None:
            return [
                name
                for child in binding.named_children
                if child.type == cs.CppNodeType.IDENTIFIER
                and (name := safe_decode_text(child))
            ]
        name = self._declarator_name(declarator)
        return [name] if name else []

    def _structured_binding(self, declarator: Node | None) -> Node | None:
        # `[a, b]` under `= value` (init_declarator) and `&`/`&&`
        # (reference_declarator), which hold it as their first named child.
        current = declarator
        while current is not None:
            match current.type:
                case cs.CppNodeType.STRUCTURED_BINDING_DECLARATOR:
                    return current
                case cs.CppNodeType.INIT_DECLARATOR:
                    current = current.child_by_field_name(cs.FIELD_DECLARATOR)
                case cs.CppNodeType.REFERENCE_DECLARATOR:
                    current = next(iter(current.named_children), None)
                case _:
                    return None
        return None

    def _declarator_name(self, declarator: Node | None) -> str | None:
        # Unwrap pointer/reference/init declarators down to the bound identifier.
        current = declarator
        while current is not None:
            if current.type in (
                cs.CppNodeType.IDENTIFIER,
                cs.CppNodeType.FIELD_IDENTIFIER,
            ):
                return safe_decode_text(current)
            if inner := current.child_by_field_name(cs.FIELD_DECLARATOR):
                current = inner
                continue
            # `reference_declarator` (`T& x`) holds its identifier as a positional
            # child, not under the `declarator` field pointer/init declarators
            # expose, so the field unwrap stalls; descend into the first named
            # declarator-bearing child instead.
            current = self._first_declarator_child(current)
        return None

    def parameter_types(self, params: Node) -> tuple[CppParameterType, ...]:
        # Overload viability needs each parameter's class and whether it is
        # taken through a pointer, named or not (`W operator+(W, W);`).
        return tuple(
            CppParameterType(
                self._bare_type_name(type_node)
                if (type_node := param.child_by_field_name(cs.FIELD_TYPE))
                else None,
                self._indirection_depth(param.child_by_field_name(cs.FIELD_DECLARATOR)),
            )
            for param in params.named_children
            if param.type in cs.CPP_PARAMETER_DECLARATION_TYPES
        )

    def _indirection_depth(self, declarator: Node | None) -> int:
        # Pointer and array layers between a declarator and its identifier:
        # `T* p` and `T a[2]` are 1, `T** pp` is 2, `T& r` and `T x` are 0.
        # An unnamed slot (`T*`) nests abstract declarators the same way.
        depth = 0
        current = declarator
        while current is not None and current.type not in (
            cs.CppNodeType.IDENTIFIER,
            cs.CppNodeType.FIELD_IDENTIFIER,
        ):
            if current.type in cs.CPP_INDIRECT_DECLARATOR_TYPES:
                depth += 1
            current = current.child_by_field_name(cs.FIELD_DECLARATOR) or next(
                (
                    child
                    for child in current.named_children
                    if child.type.endswith(cs.CPP_DECLARATOR_SUFFIX)
                ),
                None,
            )
        return depth

    def _first_declarator_child(self, node: Node) -> Node | None:
        for child in node.children:
            if child.type in (
                cs.CppNodeType.IDENTIFIER,
                cs.CppNodeType.FIELD_IDENTIFIER,
                cs.CppNodeType.REFERENCE_DECLARATOR,
                cs.CppNodeType.POINTER_DECLARATOR,
                cs.CppNodeType.INIT_DECLARATOR,
            ):
                return child
        return None
