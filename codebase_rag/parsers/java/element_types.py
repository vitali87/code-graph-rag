"""Read what a Java collection holds from the declaration a receiver names."""

from collections.abc import Callable, Iterator

from ... import constants as cs
from ...types_defs import ASTNode
from ..type_guards import java_pattern
from ..utils import safe_decode_text
from .utils import java_signature_nodes_accept

# Whether a written type is no type the project declares: a class of the
# project's own named `List` has its own `forEach`.
type LibraryType = Callable[[ASTNode], bool]
# A name with the type written for it; None where nothing writes one.
type _Binding = tuple[str | None, ASTNode | None]


def collection_declaration(receiver: ASTNode) -> ASTNode | None:
    """The un-erased type of the nearest declaration a receiver names."""
    obj = receiver.child_by_field_name(cs.FIELD_OBJECT)
    if receiver.type == cs.TS_FIELD_ACCESS and obj and obj.type == cs.TS_THIS:
        name = safe_decode_text(receiver.child_by_field_name(cs.FIELD_FIELD))
        return _own_field_type(receiver, name) if name else None
    if receiver.type == cs.TS_METHOD_INVOCATION and not obj:
        return _own_method_type(receiver)
    if receiver.type == cs.TS_IDENTIFIER and (name := safe_decode_text(receiver)):
        return _nearest_binding(receiver, name)
    return None


def _own_field_type(receiver: ASTNode, name: str) -> ASTNode | None:
    scope = receiver.parent
    while scope is not None and scope.type != cs.TS_CLASS_BODY:
        scope = scope.parent
    if scope is None:
        return None
    return next((t for n, t in _declared_in(scope, receiver) if n == name), None)


def _own_method_type(call: ASTNode) -> ASTNode | None:
    """The type a method of the classes around a call returns, when every
    overload the arguments fit returns the same."""
    name = safe_decode_text(call.child_by_field_name(cs.FIELD_NAME))
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    count = args.named_child_count if args else 0
    scope = call.parent
    while scope is not None:
        if scope.type == cs.TS_CLASS_BODY:
            named = [
                member
                for member in scope.named_children
                if member.type == cs.TS_METHOD_DECLARATION
                and safe_decode_text(member.child_by_field_name(cs.FIELD_NAME)) == name
            ]
            if named:
                returned = [
                    m.child_by_field_name(cs.FIELD_TYPE)
                    for m in named
                    if java_signature_nodes_accept(m, count)
                ]
                same = len({safe_decode_text(t) for t in returned}) == 1
                return returned[0] if same else None
        scope = scope.parent
    return None


def _nearest_binding(receiver: ASTNode, name: str) -> ASTNode | None:
    child, scope = receiver, receiver.parent
    while scope is not None:
        for bound, written in _bindings_at(scope, child):
            if bound != name:
                continue
            # Only a field can be hidden by a pattern's variable.
            hidden = scope.type == cs.TS_CLASS_BODY and _pattern_binds(
                child, receiver, name
            )
            return None if hidden else written
        child, scope = scope, scope.parent
    return None


def _pattern_binds(member: ASTNode, site: ASTNode, name: str) -> bool:
    stack = [member]
    while stack:
        node = stack.pop()
        if node.type in cs.JAVA_PATTERN_NODES and any(
            variable == name and start <= site.start_byte < end
            for start, end, variable, _ in java_pattern(node)
        ):
            return True
        stack.extend(node.named_children)
    return False


def _bindings_at(scope: ASTNode, child: ASTNode) -> Iterator[_Binding]:
    """What `scope` itself binds where its part `child` is read."""
    in_body = child == scope.child_by_field_name(cs.FIELD_BODY)
    if scope.type == cs.TS_ENHANCED_FOR_STATEMENT:
        if in_body:
            yield _name_and_type(scope)
    elif scope.type == cs.TS_JAVA_TRY_WITH_RESOURCES:
        if in_body and (
            resources := scope.child_by_field_name(cs.FIELD_JAVA_RESOURCES)
        ):
            yield from map(_name_and_type, resources.named_children)
    elif scope.type == cs.TS_CATCH_CLAUSE:
        for param in scope.named_children:
            if param.type == cs.TS_CATCH_FORMAL_PARAMETER:
                yield safe_decode_text(param.child_by_field_name(cs.FIELD_NAME)), None
    elif params := scope.child_by_field_name(cs.FIELD_PARAMETERS):
        yield from _parameters(params)
    else:
        yield from _declared_in(scope, child)


def _name_and_type(node: ASTNode) -> _Binding:
    return _variable(node, node.child_by_field_name(cs.FIELD_TYPE))


def _variable(node: ASTNode, written: ASTNode | None) -> _Binding:
    # `List<User> users[]` is an array, which the type before it does not say.
    array = node.child_by_field_name(cs.TS_JAVA_FIELD_DIMENSIONS)
    name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
    return name, None if array else written


def _parameters(params: ASTNode) -> Iterator[_Binding]:
    if params.type == cs.TS_IDENTIFIER:
        yield safe_decode_text(params), None
        return
    for param in params.named_children:
        if param.type == cs.TS_IDENTIFIER:
            yield safe_decode_text(param), None
        elif param.type == cs.TS_SPREAD_PARAMETER:
            # `List<User>... users` is an array of lists.
            for part in param.named_children:
                if part.type == cs.TS_VARIABLE_DECLARATOR:
                    yield (
                        safe_decode_text(part.child_by_field_name(cs.FIELD_NAME)),
                        None,
                    )
        else:
            yield _name_and_type(param)


def _declared_in(scope: ASTNode, child: ASTNode) -> Iterator[_Binding]:
    """The variables a block, a `for` header or a class body declares; a
    local one only where it comes before `child`."""
    for decl in reversed(scope.named_children):
        if decl.type == cs.TS_JAVA_SWITCH_BLOCK_STATEMENT_GROUP:
            # The colon groups of a switch share one scope.
            if decl.start_byte < child.start_byte:
                yield from _declared_in(decl, child)
        elif decl.type == cs.TS_FIELD_DECLARATION or (
            decl.type == cs.TS_LOCAL_VARIABLE_DECLARATION
            and decl.start_byte < child.start_byte
        ):
            written = decl.child_by_field_name(cs.FIELD_TYPE)
            for var in decl.children_by_field_name(cs.FIELD_DECLARATOR):
                yield _variable(var, written)


def collection_arguments(
    declared: ASTNode, containers: frozenset[str], is_library: LibraryType
) -> list[ASTNode]:
    if declared.type != cs.TS_GENERIC_TYPE or not declared.named_children:
        return []
    outer = safe_decode_text(declared.named_children[0])
    if (
        not outer
        or outer.rpartition(cs.SEPARATOR_DOT)[2] not in containers
        or not is_library(declared.named_children[0])
    ):
        return []
    for child in declared.named_children:
        if child.type == cs.TS_TYPE_ARGUMENTS:
            return child.named_children
    return []


def indexed_element(call: ASTNode, is_library: LibraryType) -> ASTNode | None:
    """The result of List.get(i), Map.get(key) or Optional.get()."""
    if (
        safe_decode_text(call.child_by_field_name(cs.FIELD_NAME))
        != cs.JAVA_GETTER_PATTERN
    ):
        return None
    obj = call.child_by_field_name(cs.FIELD_OBJECT)
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if not obj or not args or args.named_child_count > 1:
        return None
    declared = collection_declaration(obj)
    if not declared:
        return None
    if args.named_child_count:
        mapping = collection_arguments(declared, cs.JAVA_MAP_TYPES, is_library)
        if len(mapping) == 2:
            return mapping[1]
    owners = cs.JAVA_LISTS if args.named_child_count else cs.JAVA_OPTIONAL_TYPES
    parts = collection_arguments(declared, owners, is_library)
    return parts[0] if len(parts) == 1 else None
