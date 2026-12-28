from __future__ import annotations

from collections.abc import Callable, Iterator

from tree_sitter import Node

from ... import constants as cs
from ..type_bounds import extends_bound
from ..utils import safe_decode_text
from .utils import _selector_member_name, dart_body_node

_MODULE_VARIABLE_LISTS = (
    cs.TS_DART_INITIALIZED_IDENTIFIER_LIST,
    cs.TS_DART_STATIC_FINAL_DECLARATION_LIST,
)

type _ResolvedType = Callable[[Node], str | None]


class DartTypeInferenceEngine:
    # Dart receiver typing (analog of the C#/Java engines): type function
    # parameters and body locals so the generic local-type resolution can
    # bind `g.greet()` to the receiver's class method instead of leaving
    # it to the suffix trie's arbitrary pick among same-named candidates.

    def build_local_variable_type_map(
        self, caller_node: Node, resolve: _ResolvedType | None = None
    ) -> dict[str, str]:
        # caller_node is the SIGNATURE (the grammar splits the body off as
        # a sibling): parameters come from the signature's parameter list,
        # locals from the sibling body. Conflicting redefinitions of one
        # name (sibling blocks reusing a binding) drop, mirroring the C#
        # engine's conservative rule.
        types: dict[str, str] = {}
        conflicts: set[str] = set()
        self._collect_parameters(caller_node, types, conflicts)
        for name, declared in tuple(types.items()):
            if bound := extends_bound(caller_node, declared):
                types[name] = bound
            else:
                del types[name]
        body = dart_body_node(caller_node)
        if body is not None:
            self._collect_locals(body, types, conflicts, resolve)
        return types

    def collect_static_call_bindings(
        self, caller_node: Node
    ) -> dict[str, tuple[str, str]]:
        # Locals bound from a class-qualified call (`var s =
        # Base.member(args)`, an UpperCamelCase base): the construction
        # heuristic types them as Base, but a registered member's RECORDED
        # return type should win (a `static String describe()` local is a
        # String, not the class). The hub enrichment consumes this map.
        # OWN-scope only (PR #807 review): a nested function's same-named
        # binding must never retype the outer local, and since the
        # enrichment cannot tell which scope produced a var_types entry, a
        # nested binding is never collected at all -- nested locals simply
        # keep the construction heuristic. A definition with an EXPLICIT
        # declared type is skipped entirely: the declaration statically
        # fixes the type and the initializer's return must not override
        # or untype it.
        bindings: dict[str, tuple[str, str]] = {}
        body = dart_body_node(caller_node)
        if body is None:
            return bindings
        stack = list(body.named_children)
        while stack:
            node = stack.pop()
            if node.type in cs.DART_NESTED_SCOPE_NODE_TYPES:
                continue
            if node.type == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION:
                self._record_definition_calls(node, bindings)
                continue
            stack.extend(node.named_children)
        return bindings

    @staticmethod
    def _record_definition_calls(
        node: Node, bindings: dict[str, tuple[str, str]]
    ) -> None:
        if _declared_type_name(node) is not None:
            return
        _record_static_call(node.named_children, bindings)
        for part in node.named_children:
            if part.type == cs.TS_DART_INITIALIZED_IDENTIFIER:
                _record_static_call(part.named_children, bindings)

    def build_field_type_map(self, class_node: Node) -> dict[str, str]:
        # `String name;` in a class_body is declaration(type_identifier,
        # initialized_identifier_list); record {name: String} so a
        # field-typed receiver (`buddy.greet()`, `this.buddy.hail()`)
        # resolves through the field's declared type.
        fields: dict[str, str] = {}
        for child in class_node.named_children:
            if child.type != cs.TS_DART_CLASS_BODY:
                continue
            for member in child.named_children:
                if member.type != cs.TS_DART_DECLARATION:
                    continue
                self._record_field(member, fields)
        return fields

    def module_variable_types(self, root: Node) -> dict[str, str]:
        # Unlike a local declaration, the annotation and declarator list
        # are siblings in the program, separated from the next declaration
        # by an unnamed semicolon.
        types: dict[str, str] = {}
        conflicts: set[str] = set()
        returns = {
            name: type_name
            for node in root.named_children
            if node.type == cs.TS_DART_FUNCTION_SIGNATURE
            for name, type_name in _declared_types(node)
        }
        annotation: str | None = None
        for node in root.children:
            if node.type == cs.CHAR_SEMICOLON:
                annotation = None
            elif node.type == cs.TS_DART_TYPE_IDENTIFIER:
                annotation = safe_decode_text(node)
            elif node.type in _MODULE_VARIABLE_LISTS:
                _record_module_list(node, annotation, returns, types, conflicts)
            elif node.type == cs.TS_DART_GETTER_SIGNATURE:
                for name, type_name in _declared_types(node):
                    _record(name, type_name, types, conflicts)
        return types

    @staticmethod
    def _record_field(member: Node, fields: dict[str, str]) -> None:
        type_name = _declared_type_name(member)
        if type_name is None:
            return
        for part in member.named_children:
            if part.type == cs.TS_DART_INITIALIZED_IDENTIFIER_LIST:
                _record_field_names(part, type_name, fields)

    def _collect_parameters(
        self, caller_node: Node, types: dict[str, str], conflicts: set[str]
    ) -> None:
        stack = [caller_node]
        while stack:
            node = stack.pop()
            if node.type == cs.TS_DART_FORMAL_PARAMETER:
                self._record_parameter(node, types, conflicts)
                continue
            stack.extend(node.named_children)

    @staticmethod
    def _record_parameter(
        node: Node, types: dict[str, str], conflicts: set[str]
    ) -> None:
        type_name = _declared_type_name(node)
        for part in node.named_children:
            if part.type == cs.TS_DART_IDENTIFIER and part.text and type_name:
                _record(part.text.decode(cs.ENCODING_UTF8), type_name, types, conflicts)

    def _collect_locals(
        self,
        body: Node,
        types: dict[str, str],
        conflicts: set[str],
        resolve: _ResolvedType | None,
    ) -> None:
        # Two passes with precedence (PR #806 review): the caller's OWN
        # scope first, with full conflict semantics; then nested
        # function/lambda scopes, fill-in only. Nested locals must still
        # be collected -- a Dart test body is a lambda argument
        # (`test('x', () { var p = ArgParser(); p.addFlag(...); })`) whose
        # calls flat-attribute to the enclosing caller -- but an inner
        # same-named local must never conflict-drop or overwrite the
        # outer binding.
        nested: list[Node] = []
        stack = list(body.named_children)
        while stack:
            node = stack.pop()
            if node.type in cs.DART_NESTED_SCOPE_NODE_TYPES:
                nested.append(node)
                continue
            if node.type == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION:
                self._record_local(node, types, conflicts, resolve)
                continue
            stack.extend(node.named_children)
        fill_in: dict[str, str] = {}
        fill_conflicts: set[str] = set(conflicts)
        stack = nested
        while stack:
            node = stack.pop()
            if node.type == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION:
                self._record_local(node, fill_in, fill_conflicts, resolve)
                continue
            stack.extend(node.named_children)
        for name, type_name in fill_in.items():
            if name not in types and name not in conflicts:
                types[name] = type_name

    @staticmethod
    def _record_local(
        node: Node,
        types: dict[str, str],
        conflicts: set[str],
        resolve: _ResolvedType | None,
    ) -> None:
        # Use a declared type first. Otherwise a literal gives its SDK
        # type, and a CONSTRUCTION initializer gives the constructed type
        # (`var b = Greeter('x')` / `final n = Greeter.named('y')`: the
        # initializer's UpperCamelCase base identifier names the constructed
        # class; a lowercase base is an ordinary call of unknown return type,
        # so the local stays untyped). The FIRST variable's name and
        # initializer are direct children; each ADDITIONAL variable of a
        # multi-declaration (`var a = X(), b = Y();`) nests as an
        # initialized_identifier of the same shape, with any declared type
        # shared by every binding.
        declared_type = _declared_type_name(node)
        _record_binding(node.named_children, declared_type, types, conflicts, resolve)
        for part in node.named_children:
            if part.type == cs.TS_DART_INITIALIZED_IDENTIFIER:
                _record_binding(
                    part.named_children, declared_type, types, conflicts, resolve
                )


def _declared_type_name(node: Node) -> str | None:
    segments: list[str] = []
    for part in node.named_children:
        if part.type == cs.TS_DART_IDENTIFIER:
            break
        if part.type == cs.TS_DART_TYPE_IDENTIFIER and part.text:
            segments.append(part.text.decode(cs.ENCODING_UTF8))
    return cs.SEPARATOR_DOT.join(segments) or None


def _record_field_names(id_list: Node, type_name: str, fields: dict[str, str]) -> None:
    # only an entry's FIRST identifier is the field name; later
    # identifiers belong to its initializer
    for entry in id_list.named_children:
        if entry.type != cs.TS_DART_INITIALIZED_IDENTIFIER:
            continue
        for ident in entry.named_children:
            if ident.type == cs.TS_DART_IDENTIFIER and ident.text:
                fields[ident.text.decode(cs.ENCODING_UTF8)] = type_name
            break


def _record_binding(
    parts: list[Node],
    declared_type: str | None,
    types: dict[str, str],
    conflicts: set[str],
    resolve: _ResolvedType | None = None,
) -> None:
    # One name-plus-initializer run: the first identifier is the variable,
    # a second identifier followed by an argument selector is a
    # construction base typing the variable when no declared type applies.
    names = [
        i
        for i, part in enumerate(parts)
        if part.type == cs.TS_DART_IDENTIFIER and part.text
    ]
    if not names:
        return
    var_name = safe_decode_text(parts[names[0]]) or ""
    if resolve and (target := resolve(parts[names[0]])):
        _record(var_name, target, types, conflicts)
    elif declared_type is not None:
        _record(var_name, declared_type, types, conflicts)
    # Only a literal that ends its initializer. A selector after the
    # literal can change the type, as in `var i = "abc".length`.
    elif literal := cs.DART_LITERAL_TYPES.get(parts[-1].type):
        # Its type is the SDK's, never a project class of that name.
        _record(var_name, f"{cs.DART_LITERAL_PREFIX}{literal}", types, conflicts)
    elif len(names) > 1 and (built := _constructed_class(parts[names[1] :])):
        _record(var_name, built, types, conflicts)


def _constructed_class(parts: list[Node]) -> str | None:
    """`Box(1)` and `p.Box(1)`: the class an initializer constructs."""
    base = safe_decode_text(parts[0]) or ""
    for part in parts[1:]:
        if part.type != cs.TS_DART_SELECTOR:
            continue
        if any(i.type == cs.TS_DART_ARGUMENT_PART for i in part.named_children):
            named_like_a_class = base.rpartition(cs.SEPARATOR_DOT)[2][:1].isupper()
            return base if named_like_a_class else None
        member = _selector_member_name(part) or ""
        if cs.SEPARATOR_DOT not in base and member[:1].isupper():
            base = f"{base}{cs.SEPARATOR_DOT}{member}"
    return None


def _declared_types(signature: Node) -> Iterator[tuple[str, str]]:
    """The name and written type of a function or a getter that has both."""
    name = safe_decode_text(signature.child_by_field_name(cs.FIELD_NAME))
    type_name = _declared_type_name(signature)
    if name and type_name:
        yield name, type_name


def _record_module_list(
    variables: Node,
    annotation: str | None,
    returns: dict[str, str],
    types: dict[str, str],
    conflicts: set[str],
) -> None:
    for binding in variables.named_children:
        found = _module_binding(binding, annotation, returns)
        if found is not None:
            name, type_name = found
            _record(name, type_name, types, conflicts)


def _module_binding(
    binding: Node, annotation: str | None, returns: dict[str, str]
) -> tuple[str, str] | None:
    parts = binding.named_children
    name = safe_decode_text(parts[0])
    held = annotation or _module_initializer(parts[1:], returns)
    return (name, held) if name and held else None


def _module_initializer(parts: list[Node], returns: dict[str, str]) -> str | None:
    """What a top-level variable starts as: the type `Logic()` or a function of
    the file (`make()`) gives, or `Factory.create` for a call of a member,
    which only the member's own declaration can type. None for anything else,
    a longer chain (`Logic().next()`) included."""
    parts = [part for part in parts if part.type != cs.TS_DART_CASCADE_SECTION]
    if len(parts) == 1 and parts[0].type in (
        cs.TS_DART_NEW_EXPRESSION,
        cs.TS_DART_CONST_OBJECT_EXPRESSION,
    ):
        return next(
            (
                safe_decode_text(child)
                for child in parts[0].named_children
                if child.type == cs.TS_DART_TYPE_IDENTIFIER
            ),
            None,
        )
    if (
        len(parts) not in (2, 3)
        or parts[0].type != cs.TS_DART_IDENTIFIER
        or parts[-1].type != cs.TS_DART_SELECTOR
        or not any(c.type == cs.TS_DART_ARGUMENT_PART for c in parts[-1].named_children)
    ):
        return None
    base = safe_decode_text(parts[0]) or ""
    if len(parts) == 2:
        return returns.get(base) or (base if base[:1].isupper() else None)
    member = _selector_member_name(parts[1])
    return f"{base}{cs.SEPARATOR_DOT}{member}" if member else None


def _record_static_call(
    parts: list[Node], bindings: dict[str, tuple[str, str]]
) -> None:
    # shape: identifier var, identifier Base, selector(.member),
    # selector(argument_part); anything else is not a class-qualified call
    var_name: str | None = None
    base: str | None = None
    member: str | None = None
    has_argument_selector = False
    for part in parts:
        if part.type == cs.TS_DART_IDENTIFIER and part.text:
            if var_name is None:
                var_name = part.text.decode(cs.ENCODING_UTF8)
            elif base is None:
                base = part.text.decode(cs.ENCODING_UTF8)
        elif part.type == cs.TS_DART_SELECTOR:
            if any(
                inner.type == cs.TS_DART_ARGUMENT_PART for inner in part.named_children
            ):
                has_argument_selector = True
            elif member is None:
                member = _selector_member_name(part)
    if (
        var_name is not None
        and base is not None
        and member is not None
        and has_argument_selector
        and base[:1].isupper()
    ):
        bindings[var_name] = (base, member)


def _record(
    name: str, type_name: str, types: dict[str, str], conflicts: set[str]
) -> None:
    if name in conflicts:
        return
    known = types.get(name)
    if known is not None and known != type_name:
        written = type_name.removeprefix(cs.DART_LITERAL_PREFIX)
        if known.removeprefix(cs.DART_LITERAL_PREFIX) == written:
            # `var s = 'a'` beside a `String s` is one type, as written.
            types[name] = written
            return
        conflicts.add(name)
        del types[name]
        return
    types[name] = type_name
