from __future__ import annotations

from collections.abc import Container, Iterator
from itertools import pairwise

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import scala_scope_name
from ...types_defs import (
    ScalaBinding,
    ScalaClassBases,
    ScalaImportTarget,
    ScalaPackageBlock,
    ScalaPackageIndex,
    ScalaPackageScan,
)
from ..utils import safe_decode_text

# Subtrees whose identifiers name packages or import paths rather than use
# anything, so they are no evidence that a file uses an imported member. The
# package NAME only: a `package a { ... }` clause holds its whole body.
_NOT_MENTIONS = frozenset({cs.TS_SCALA_IMPORT_DECLARATION, "package_identifier"})
# What holds a package's members in a body of its own. A package object's body
# sees the members of its package, as a `package p { ... }` block does.
_PACKAGE_SCOPES = frozenset({cs.TS_SCALA_PACKAGE_CLAUSE, cs.TS_SCALA_PACKAGE_OBJECT})
_MENTION_TYPES = frozenset({cs.TS_SCALA_IDENTIFIER, cs.TS_SCALA_TYPE_IDENTIFIER})
# The children of a def, a lambda and a `for` that name what they bind.
_BINDER_LISTS = frozenset({cs.FIELD_PARAMETERS, "bindings", "enumerators"})
_DEF_TYPES = frozenset(
    {cs.TS_SCALA_FUNCTION_DEFINITION, cs.TS_SCALA_FUNCTION_DECLARATION}
)
# The definitions that can give another name to a class or an object, and the
# nodes holding members, as against the locals of a method.
_ALIAS_TYPES = frozenset({cs.TS_SCALA_TYPE_DEFINITION, cs.TS_SCALA_VAL_DEFINITION})
_MEMBER_BODIES = frozenset({"compilation_unit", "template_body"})


def _dotted_name(node: Node | None) -> str | None:
    # A package_identifier is loose identifiers and dots; joining the
    # identifiers drops whatever whitespace or comments sit between them.
    if node is None:
        return None
    parts = [
        text
        for child in node.children
        if child.type == cs.TS_SCALA_IDENTIFIER and (text := safe_decode_text(child))
    ]
    return cs.SEPARATOR_DOT.join(parts) if parts else None


def _package_name(node: Node) -> str | None:
    # The name a package clause (`a.b`) or a package object (`b`) opens.
    name = node.child_by_field_name(cs.FIELD_NAME)
    if node.type == cs.TS_SCALA_PACKAGE_OBJECT:
        return safe_decode_text(name)
    return _dotted_name(name)


def _joined(prefix: str, name: str) -> str:
    return f"{prefix}{cs.SEPARATOR_DOT}{name}" if prefix else name


def _identifier_pattern(node: Node) -> str | None:
    # The name a `val x`, `case x` or `x: T` pattern binds; a tuple or
    # wildcard pattern binds no single name.
    pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
    if pattern is None or pattern.type != cs.TS_SCALA_IDENTIFIER:
        return None
    return safe_decode_text(pattern)


def _member_name(node: Node) -> str | None:
    if node.type in cs.SCALA_NAMED_PACKAGE_MEMBERS:
        return safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
    if node.type in cs.SCALA_BINDING_DEFINITIONS:
        return _identifier_pattern(node)
    return None


def _collect_packages(
    container: Node, package: str, found: dict[str, set[str]]
) -> None:
    for child in container.named_children:
        if child.type == cs.TS_SCALA_PACKAGE_CLAUSE:
            package = _collect_package_clause(child, package, found)
        elif child.type == cs.TS_SCALA_PACKAGE_OBJECT:
            _collect_package_object(child, package, found)
        elif member := _member_name(child):
            found.setdefault(package, set()).add(member)


def _collect_package_clause(
    clause: Node, package: str, found: dict[str, set[str]]
) -> str:
    # Returns the package the clause's later siblings are declared in.
    name = _dotted_name(clause.child_by_field_name(cs.FIELD_NAME))
    if name is None:
        return package
    opened = _joined(package, name)
    found.setdefault(opened, set())
    body = clause.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        # A bodiless clause opens its package for the REST of the
        # enclosing scope: every later sibling is declared in it.
        return opened
    _collect_packages(body, opened, found)
    return package


def _collect_package_object(
    package_object: Node, package: str, found: dict[str, set[str]]
) -> None:
    name = safe_decode_text(package_object.child_by_field_name(cs.FIELD_NAME))
    body = package_object.child_by_field_name(cs.FIELD_BODY)
    if not name or body is None:
        return
    members = found.setdefault(_joined(package, name), set())
    members.update(
        member
        for grandchild in body.named_children
        if (member := _member_name(grandchild))
    )


def _enclosing_packages(root: Node) -> tuple[str, ...]:
    # Each bodiless top-level clause opens the members of the package it
    # completes; `package com.acme.app` opens com.acme.app alone, while
    # `package com.acme` then `package app` opens com.acme.app and com.acme.
    opened: list[str] = []
    package = ""
    for child in root.named_children:
        if child.type != cs.TS_SCALA_PACKAGE_CLAUSE:
            continue
        if child.child_by_field_name(cs.FIELD_BODY) is not None:
            continue
        if name := _dotted_name(child.child_by_field_name(cs.FIELD_NAME)):
            package = _joined(package, name)
            opened.append(package)
    return tuple(reversed(opened))


def scala_enclosing_packages_at(node: Node) -> tuple[str, ...]:
    """The packages whose members an import at `node` names relatively,
    innermost first.

    A bodiless clause opens its package for the later siblings in its scope,
    while `package p { ... }` opens `p` inside its own body only. So two
    sibling blocks of one file each resolve against their own package, which
    the file-level clauses alone cannot say.
    """
    path: list[Node] = []
    current: Node | None = node
    while current is not None:
        path.append(current)
        current = current.parent
    path.reverse()
    opened: list[str] = []
    package = ""
    for container, step in pairwise(path):
        for sibling in container.named_children:
            if sibling.id == step.id:
                break
            if (
                sibling.type == cs.TS_SCALA_PACKAGE_CLAUSE
                and sibling.child_by_field_name(cs.FIELD_BODY) is None
                and (name := _dotted_name(sibling.child_by_field_name(cs.FIELD_NAME)))
            ):
                package = _joined(package, name)
                opened.append(package)
        if step.type in _PACKAGE_SCOPES and (name := _package_name(step)):
            package = _joined(package, name)
            opened.append(package)
    return tuple(reversed(opened))


def _mentions(root: Node) -> frozenset[str]:
    names: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in _NOT_MENTIONS:
            continue
        if node.type in _MENTION_TYPES:
            if text := safe_decode_text(node):
                names.add(text)
            continue
        stack.extend(node.children)
    return frozenset(names)


def _package_block(clause: Node) -> ScalaPackageBlock | None:
    body = clause.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return None
    return ScalaPackageBlock(
        start=body.start_byte,
        end=body.end_byte,
        enclosing=scala_enclosing_packages_at(body),
    )


def _package_blocks(root: Node) -> tuple[ScalaPackageBlock, ...]:
    blocks: list[ScalaPackageBlock] = []
    stack = [root]
    while stack:
        node = stack.pop()
        # Package clauses sit only at the top level and in package bodies.
        for child in node.named_children:
            if child.type in _PACKAGE_SCOPES and (block := _package_block(child)):
                blocks.append(block)
                body = child.child_by_field_name(cs.FIELD_BODY)
                if body is not None:
                    stack.append(body)
    return tuple(blocks)


def scala_import_block(import_node: Node) -> ScalaPackageBlock | None:
    """The package block an import is visible in; None for the whole file."""
    current = import_node.parent
    while current is not None:
        if current.type in _PACKAGE_SCOPES and (block := _package_block(current)):
            return block
        current = current.parent
    return None


def _written_base(node: Node) -> str | None:
    # The base as written, qualifier kept and type arguments dropped: the
    # spelling the class-ingest pass binds (`foo.Service[Int]` -> foo.Service).
    match node.type:
        case cs.TS_SCALA_TYPE_IDENTIFIER | cs.TS_SCALA_STABLE_TYPE_IDENTIFIER:
            return safe_decode_text(node)
        case cs.TS_SCALA_GENERIC_TYPE:
            return _written_base(node.child_by_field_name(cs.FIELD_TYPE) or node)
    return None


def _class_members(
    root: Node,
) -> tuple[
    dict[str, ScalaClassBases], dict[str, tuple[int, str]], dict[str, tuple[int, str]]
]:
    # Keyed the way the definition pass names a class under its module: the
    # enclosing classes, objects, traits and defs; package blocks add nothing.
    found: dict[str, ScalaClassBases] = {}
    results: dict[str, tuple[int, str]] = {}
    aliases: dict[str, tuple[int, str]] = {}
    ambiguous: set[str] = set()
    for node, path in _named_scopes(root):
        if node.type in _ALIAS_TYPES:
            if alias := _alias(node):
                name, target = alias
                key = cs.SEPARATOR_DOT.join((*path, name))
                aliases[key] = (node.start_byte, target)
            continue
        key = cs.SEPARATOR_DOT.join(path)
        if node.type in _DEF_TYPES and not _in_anonymous_class(node):
            _add_result(node, key, results, ambiguous)
        if bases := _written_bases(node):
            found.setdefault(key, ScalaClassBases(node.start_byte, bases))
    return found, results, aliases


def _in_anonymous_class(node: Node) -> bool:
    # `new Show[A] { def show(x: A) = "" }` adds no name of its own, so what it
    # defines looks like a member of the scope around it.
    current = node.parent
    while current is not None and current.type not in cs.SCALA_QN_SCOPE_TYPES:
        if current.type == cs.TS_SCALA_INSTANCE_EXPRESSION:
            return True
        current = current.parent
    return False


def _add_result(
    node: Node, key: str, results: dict[str, tuple[int, str]], ambiguous: set[str]
) -> None:
    # Overloads written with different result types leave the name none.
    result = _type_name(node.child_by_field_name(cs.FIELD_RETURN_TYPE))
    if not result or (key in results and results[key][1] != result):
        results.pop(key, None)
        ambiguous.add(key)
    elif key not in ambiguous:
        results[key] = (node.start_byte, result)


def _named_scopes(root: Node) -> Iterator[tuple[Node, tuple[str, ...]]]:
    """Every class, object, trait and def, with the names down to it, and
    every other member of a body, with the names around it."""
    stack: list[tuple[Node, tuple[str, ...]]] = [(root, ())]
    while stack:
        node, path = stack.pop()
        for child in node.named_children:
            child_path = path
            if child.type in cs.SCALA_QN_SCOPE_TYPES and (
                name := scala_scope_name(child)
            ):
                child_path = (*path, name)
                yield child, child_path
            elif child.type in _ALIAS_TYPES and node.type in _MEMBER_BODIES:
                yield child, path
            stack.append((child, child_path))


def stable_path(node: Node | None) -> str | None:
    """The dotted name an expression is, `CartImpl` or `shop.impl.Cart`; any
    other expression names nothing."""
    if node is None:
        return None
    if node.type == cs.TS_SCALA_IDENTIFIER:
        return safe_decode_text(node)
    if node.type != cs.TS_SCALA_FIELD_EXPRESSION:
        return None
    owner = stable_path(node.child_by_field_name(cs.FIELD_VALUE))
    member = safe_decode_text(node.child_by_field_name(cs.FIELD_FIELD))
    return _joined(owner, member) if owner and member else None


def _alias(node: Node) -> tuple[str, str] | None:
    # `type Cart = impl.Cart` and `val Cart = CartImpl`: the name bound, as
    # ScalaPackageScan.aliases keys it, and the one it stands for.
    if node.type == cs.TS_SCALA_TYPE_DEFINITION:
        name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
        target = _type_name(node.child_by_field_name(cs.FIELD_TYPE))
        return (name, target) if name and target else None
    if node.child_by_field_name(cs.FIELD_TYPE) is not None:
        return None
    name = _identifier_pattern(node)
    target = stable_path(node.child_by_field_name(cs.FIELD_VALUE))
    return (f"{name}{cs.SCALA_COMPANION_SUFFIX}", target) if name and target else None


def _written_bases(node: Node) -> tuple[str, ...]:
    clause = next((c for c in node.children if c.type == cs.TS_EXTENDS_CLAUSE), None)
    if clause is None:
        return ()
    return tuple(base for c in clause.children if (base := _written_base(c)))


def scan_scala_packages(root: Node) -> ScalaPackageScan:
    """The packages a Scala file declares, opens and the names it mentions."""
    found: dict[str, set[str]] = {}
    _collect_packages(root, "", found)
    bases, results, aliases = _class_members(root)
    return ScalaPackageScan(
        packages={package: frozenset(names) for package, names in found.items()},
        enclosing=_enclosing_packages(root),
        mentions=_mentions(root),
        blocks=_package_blocks(root),
        class_bases=bases,
        method_results=results,
        aliases=aliases,
    )


def scala_blocks_at(
    blocks: tuple[ScalaPackageBlock, ...], position: int
) -> list[ScalaPackageBlock]:
    """The package blocks holding byte `position`, innermost first."""
    return sorted(
        (block for block in blocks if block.start <= position < block.end),
        key=lambda block: block.end - block.start,
    )


def scala_import_candidates(path: str, enclosing: tuple[str, ...]) -> list[str]:
    """The absolute paths a written import path may mean, in lookup order.

    Scala resolves an import's first segment against the enclosing packages
    before the root, which is why `_root_` exists to force the root.
    """
    root_prefix = f"{'_root_'}{cs.SEPARATOR_DOT}"
    if path.startswith(root_prefix):
        return [path[len(root_prefix) :]]
    return [*(_joined(package, path) for package in enclosing), path]


def _type_name(type_node: Node | None) -> str | None:
    if type_node is None:
        return None
    match type_node.type:
        case cs.TS_SCALA_TYPE_IDENTIFIER | cs.TS_SCALA_STABLE_TYPE_IDENTIFIER:
            return safe_decode_text(type_node)
        case cs.TS_SCALA_GENERIC_TYPE:
            # `Box[Int]` is a Box; the argument is not the type.
            return _type_name(type_node.child_by_field_name(cs.FIELD_TYPE))
        case "lazy_parameter_type":
            # A by-name `=> Cart` parameter evaluates to a Cart.
            return _type_name(type_node.child_by_field_name(cs.FIELD_TYPE))
        case "compound_type":
            # `new A with B` builds an A first; its mixins come after.
            return _type_name(type_node.child_by_field_name("base"))
    return None


def scala_instance_type_name(instance_node: Node) -> str | None:
    """The class `new C(...)` constructs, or None for `new { ... }`."""
    for child in instance_node.named_children:
        if (name := _type_name(child)) is not None:
            return name
    return None


def scala_value_type_name(value: Node | None) -> str | None:
    # `new Cart()` and a case-class apply `Item("x")` name the type they
    # build; any other initializer's type is unknown without inference.
    if value is None:
        return None
    if value.type == cs.TS_SCALA_INSTANCE_EXPRESSION:
        return scala_instance_type_name(value)
    if value.type == cs.TS_SCALA_CALL_EXPRESSION:
        callee = value.child_by_field_name(cs.TS_FIELD_FUNCTION)
        if callee is not None and callee.type == cs.TS_SCALA_IDENTIFIER:
            name = safe_decode_text(callee)
            if name and name[:1].isupper():
                return name
    return None


def _scoped(
    name: str | None, type_name: str | None, scope: Node | None
) -> ScalaBinding | None:
    if not name or scope is None:
        return None
    return ScalaBinding(name, type_name, scope.start_byte, scope.end_byte)


def _ancestor(node: Node, node_type: str) -> Node | None:
    current = node.parent
    while current is not None and current.type != node_type:
        current = current.parent
    return current


def _parameter_binding(node: Node) -> ScalaBinding | None:
    # A def's parameters are visible in its whole definition, a
    # lambda's typed ones in the lambda: the owner of the list.
    owner = node.parent.parent if node.parent is not None else None
    return _scoped(
        safe_decode_text(node.child_by_field_name(cs.FIELD_NAME)),
        _type_name(node.child_by_field_name(cs.FIELD_TYPE)),
        owner,
    )


def _lambda_binding(node: Node) -> ScalaBinding | None:
    params = node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None or params.type != cs.TS_SCALA_IDENTIFIER:
        return None
    return _scoped(safe_decode_text(params), None, node)


def _value_binding(node: Node) -> ScalaBinding | None:
    name = _identifier_pattern(node)
    if name is None:
        return None
    declared = _type_name(node.child_by_field_name(cs.FIELD_TYPE))
    return _scoped(
        name,
        declared or scala_value_type_name(node.child_by_field_name(cs.FIELD_VALUE)),
        node.parent,
    )


def _typed_pattern_binding(node: Node) -> ScalaBinding | None:
    name = _identifier_pattern(node)
    if name is None:
        return None
    return _scoped(
        name,
        _type_name(node.child_by_field_name(cs.FIELD_TYPE)),
        _ancestor(node, cs.TS_SCALA_CASE_CLAUSE),
    )


def _enumerator_binding(node: Node) -> ScalaBinding | None:
    first = node.named_children[0] if node.named_children else None
    if first is None or first.type != cs.TS_SCALA_IDENTIFIER:
        return None
    return _scoped(
        safe_decode_text(first), None, _ancestor(node, cs.TS_SCALA_FOR_EXPRESSION)
    )


def _binding(node: Node) -> ScalaBinding | None:
    match node.type:
        case cs.TS_SCALA_PARAMETER | "binding" | cs.TS_SCALA_CLASS_PARAMETER:
            return _parameter_binding(node)
        case cs.TS_SCALA_LAMBDA_EXPRESSION:
            return _lambda_binding(node)
        case cs.TS_SCALA_VAL_DEFINITION | cs.TS_SCALA_VAR_DEFINITION:
            return _value_binding(node)
        case "typed_pattern":
            return _typed_pattern_binding(node)
        case cs.TS_SCALA_CASE_CLAUSE:
            return _scoped(_identifier_pattern(node), None, node)
        case cs.TS_SCALA_ENUMERATOR:
            return _enumerator_binding(node)
    return None


def scala_bindings(caller_node: Node) -> dict[str, list[ScalaBinding]]:
    """Every name a caller binds, by name, with its type and scope.

    Types come from parameters (`c: Cart`), annotated vals (`val c: Cart =
    ...`), constructions (`val c = new Cart()`, `val i = Item("x")`) and typed
    patterns. Untyped binders (`c => ...`, `for (c <- xs)`) are kept too: they
    still hide an outer `c`, and are never mistaken for an object of that name.
    """
    bindings: dict[str, list[ScalaBinding]] = {}
    # The method walk never visits constructor parameters or sibling
    # fields. Keep the qualified binding too, so a method parameter can
    # hide repo without hiding this.repo (#3030).
    body = _ancestor(caller_node, cs.TS_SCALA_TEMPLATE_BODY)
    if body is not None and body.parent is not None:
        fields = [
            n for n in body.named_children if n.type in cs.SCALA_BINDING_DEFINITIONS
        ]
        for group in body.parent.named_children:
            if group.type == cs.TS_SCALA_CLASS_PARAMETERS:
                fields.extend(group.named_children)
        for field in fields:
            if (binding := _binding(field)) is not None:
                bindings.setdefault(binding.name, []).append(binding)
                qualified = f"{cs.SCALA_THIS}{cs.SEPARATOR_DOT}{binding.name}"
                bindings.setdefault(qualified, []).append(binding)
    for binding in (*_captured_bindings(caller_node), *_bindings_in(caller_node)):
        bindings.setdefault(binding.name, []).append(binding)
    return bindings


def _bindings_in(root: Node) -> Iterator[ScalaBinding]:
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if (binding := _binding(node)) is not None:
            yield binding


def _captured_bindings(caller_node: Node) -> Iterator[ScalaBinding]:
    # What a nested def sees of the code around it, up to the class body: the
    # parameters, patterns and vals of each enclosing def, lambda, `case` and
    # `for`. Each hides a field of its name. Sibling bodies are not read.
    inner, outer = caller_node, caller_node.parent
    while outer is not None and outer.type != cs.TS_SCALA_TEMPLATE_BODY:
        if (binding := _binding(outer)) is not None:
            yield binding
        pattern = outer.child_by_field_name(cs.TS_FIELD_PATTERN)
        for child in outer.named_children:
            if child.id != inner.id:
                yield from _child_bindings(child, child == pattern)
        inner, outer = outer, outer.parent


def _child_bindings(child: Node, is_pattern: bool) -> Iterator[ScalaBinding]:
    if child.type in cs.SCALA_BINDING_DEFINITIONS:
        if (binding := _binding(child)) is not None:
            yield binding
    elif is_pattern or child.type in _BINDER_LISTS:
        yield from _bindings_in(child)


def scala_local_def(node: Node, name: str) -> bool:
    # The registry gives a local def the enclosing class's prefix. Only
    # a call in the block declaring it can see it.
    parent = node.parent
    while parent is not None and parent.type != cs.TS_SCALA_TEMPLATE_BODY:
        if parent.type in (cs.TS_SCALA_BLOCK, cs.TS_SCALA_INDENTED_BLOCK) and any(
            child.type == cs.TS_SCALA_FUNCTION_DEFINITION
            and safe_decode_text(child.child_by_field_name(cs.FIELD_NAME)) == name
            for child in parent.named_children
        ):
            return True
        parent = parent.parent
    return False


def bind_infix_result(
    node: Node, bindings: dict[str, list[ScalaBinding]], result: str
) -> None:
    """Type `val c = a + b` from the resolved method without widening its scope."""
    declaration = node.parent
    if (
        declaration is None
        or declaration.type not in cs.SCALA_BINDING_DEFINITIONS
        or declaration.child_by_field_name(cs.FIELD_VALUE) != node
    ):
        return
    binding = _value_binding(declaration)
    if binding is None or binding.type_name is not None:
        return
    same_name = bindings.get(binding.name, [])
    if same_name.count(binding) == 1:
        same_name[same_name.index(binding)] = binding._replace(type_name=result)


def scala_binding_at(
    bindings: dict[str, list[ScalaBinding]], name: str, position: int
) -> ScalaBinding | None:
    """The binding of `name` in effect at byte `position`, if any.

    The innermost scope holding the position wins. Two bindings of the name
    in that one scope with different types leave it untyped: a guess would
    let the wrong class's member answer.
    """
    visible = [
        binding
        for binding in bindings.get(name, ())
        if binding.scope_start <= position < binding.scope_end
    ]
    if not visible:
        return None
    width = min(binding.scope_end - binding.scope_start for binding in visible)
    innermost = [
        binding
        for binding in visible
        if binding.scope_end - binding.scope_start == width
    ]
    types = {binding.type_name for binding in innermost}
    return innermost[0]._replace(type_name=types.pop() if len(types) == 1 else None)


def _is_callee_or_assigned(node: Node) -> bool:
    # The call node names its callee; an assignment writes its target.
    parent = node.parent
    if parent is None:
        return False
    if parent.type in (cs.TS_SCALA_CALL_EXPRESSION, cs.TS_SCALA_GENERIC_FUNCTION):
        slot = parent.child_by_field_name(cs.TS_FIELD_FUNCTION)
    elif parent.type == "assignment_expression":
        slot = parent.child_by_field_name(cs.FIELD_LEFT)
    else:
        return False
    return slot is not None and slot.id == node.id


def scala_selection(node: Node) -> tuple[str, str] | None:
    """`(receiver, member)` of a parameterless selection like `c.size`.

    None when the selection is the callee of a call (the call node names it),
    an assignment target, or has a receiver that is not a plain name.
    """
    if _is_callee_or_assigned(node):
        return None
    return named_receiver(node)


def named_receiver(node: Node) -> tuple[str, str] | None:
    """The two names selected in a simple field expression, with or without arguments."""
    receiver = node.child_by_field_name(cs.FIELD_VALUE)
    member = safe_decode_text(node.child_by_field_name(cs.FIELD_FIELD))
    if receiver is None or receiver.type != cs.TS_SCALA_IDENTIFIER or not member:
        return None
    receiver_name = safe_decode_text(receiver)
    return (receiver_name, member) if receiver_name else None


def scala_super_receiver(receiver: Node) -> tuple[bool, str | None]:
    """Whether the receiver is super, and the parent in super[Parent]."""
    if receiver.type == cs.TS_SCALA_IDENTIFIER:
        return safe_decode_text(receiver) == cs.KEYWORD_SUPER, None
    if receiver.type != cs.TS_SCALA_GENERIC_FUNCTION or (
        safe_decode_text(receiver.child_by_field_name(cs.TS_FIELD_FUNCTION))
        != cs.KEYWORD_SUPER
    ):
        return False, None
    args = receiver.child_by_field_name(cs.TS_FIELD_TYPE_ARGUMENTS)
    return True, _type_name(args.named_child(0)) if args else None


def scala_package_index(
    scans: dict[str, ScalaPackageScan], known_module_qns: Container[str]
) -> ScalaPackageIndex:
    """The packages the known modules declare, and who declares each name."""
    modules: dict[str, dict[str, frozenset[str]]] = {}
    owners: dict[str, dict[str, list[str]]] = {}
    for module_qn, scan in scans.items():
        if module_qn not in known_module_qns:
            continue
        for package, names in scan.packages.items():
            modules.setdefault(package, {})[module_qn] = names
            package_owners = owners.setdefault(package, {})
            for name in names:
                package_owners.setdefault(name, []).append(module_qn)
    return ScalaPackageIndex(
        modules=modules,
        owners={
            package: {name: tuple(qns) for name, qns in names.items()}
            for package, names in owners.items()
        },
    )


def scala_package_owner(
    package: str, name: str, index: ScalaPackageIndex
) -> str | None:
    """The module declaring `name` in `package`, when exactly one does.

    None when no module declares it (a library may share the package: split
    packages are legal) or several do (no single target to pick).
    """
    owners = index.owners.get(package, {}).get(name, ())
    return owners[0] if len(owners) == 1 else None


def _resolve_absolute(path: str, index: ScalaPackageIndex) -> ScalaImportTarget | None:
    segments = path.split(cs.SEPARATOR_DOT)
    # The longest declared package prefix owns the rest of the path: in
    # `a.b.C.m` with package `a.b` declared, C is its member and m is C's.
    for end in range(len(segments), 0, -1):
        package = cs.SEPARATOR_DOT.join(segments[:end])
        declaring = index.modules.get(package)
        if declaring is None:
            continue
        if end == len(segments):
            return ScalaImportTarget(member_qn=None, declaring=declaring)
        member = segments[end]
        owner = scala_package_owner(package, member, index)
        if owner is None:
            return None
        return ScalaImportTarget(
            member_qn=cs.SEPARATOR_DOT.join([owner, *segments[end:]]),
            declaring={owner: frozenset({member})},
        )
    return None


def resolve_scala_import(
    path: str, enclosing: tuple[str, ...], index: ScalaPackageIndex
) -> ScalaImportTarget | None:
    """The project member or package an import path names, if any."""
    for candidate in scala_import_candidates(path, enclosing):
        if (target := _resolve_absolute(candidate, index)) is not None:
            return target
    return None


def bind_scala_import(
    mapping: dict[str, str],
    local_name: str,
    path: str,
    target: ScalaImportTarget | None,
) -> None:
    """Bind one written import into an import map, resolved when it can be."""
    is_wildcard = local_name.startswith(cs.SCALA_WILDCARD_PREFIX)
    if target is None or (target.member_qn is None and not is_wildcard):
        # Not the project's, or `import a.b` binding the package itself,
        # which names no single qn.
        mapping[local_name] = path
    elif target.member_qn is None:
        # A package's members are spread over the files declaring it; each
        # one's own wildcard lets the resolver find them.
        for module_qn in sorted(target.declaring):
            mapping[f"{cs.SCALA_WILDCARD_PREFIX}{module_qn}"] = module_qn
    elif is_wildcard:
        mapping[f"{cs.SCALA_WILDCARD_PREFIX}{target.member_qn}"] = target.member_qn
    else:
        mapping[local_name] = target.member_qn
