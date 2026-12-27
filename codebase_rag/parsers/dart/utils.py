from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import decode_node_text


class DartConstructorDelegation(NamedTuple):
    """A Dart constructor's `: this(...)` or `: super(...)` clause: the clause
    node (the edge site), whether it runs a SUPERCLASS constructor, and the
    named constructor it targets (None for the unnamed one)."""

    site: Node
    to_super: bool
    name: str | None


class DartCombinator(NamedTuple):
    """One `show A, B` (`shows`) or `hide C` clause of a Dart directive."""

    shows: bool
    names: frozenset[str]


class DartDirective(NamedTuple):
    """A directive naming a library with the `show` / `hide` clauses it
    applies: an unprefixed `import` or a `part`, which bring the library's
    names in, or an `export`, which hands them on to importers."""

    library: str
    combinators: tuple[DartCombinator, ...]

    def admits(self, name: str) -> bool:
        # The clauses apply in turn, so `show A, B hide B` lets in `A` only.
        return all((name in c.names) == c.shows for c in self.combinators)


def _identifier_texts(node: Node) -> list[bytes]:
    return [
        text
        for child in node.named_children
        if child.type == cs.TS_IDENTIFIER and (text := child.text)
    ]


def _operator_name(signature: Node) -> str | None:
    # The symbol after `operator` may be an unnamed token (`[]`, `[]=`,
    # `~`) or a binary_operator. Minus is unary only with no parameters.
    keyword = next(
        (c for c in signature.children if c.type == cs.OPERATOR_PREFIX), None
    )
    symbol = keyword.next_sibling if keyword is not None else None
    while symbol and symbol.type == cs.TS_COMMENT:
        symbol = symbol.next_sibling
    if symbol is None or not symbol.text:
        return None
    written = decode_node_text(symbol.text)
    if written == cs.DART_MINUS and not any(
        param.type == cs.TS_DART_FORMAL_PARAMETER
        for child in signature.named_children
        if child.type == cs.TS_DART_FORMAL_PARAMETER_LIST
        for param in child.named_children
    ):
        return cs.DART_OPERATOR_NEGATE
    return cs.DART_OPERATOR_NAMES.get(written) or cs.CPP_OPERATOR_SYMBOL_MAP.get(
        written
    )


def dart_get_name(node: Node) -> str | None:
    # The single source of truth for Dart declaration names; language_spec's
    # DART_FQN_SPEC delegates here. Most Dart declarations expose a `name`
    # field (functions, getters, setters, classes, enums, extensions).
    # Constructors/factories and mixins do not: their LAST bare `identifier`
    # child is the declared name (`C.named` -> `named`, `mixin Swimmer` ->
    # `Swimmer`, a default constructor `C(...)` -> `C`). The constructor check
    # comes FIRST: the grammar's `name` field on constructor_signature is the
    # CLASS identifier, which would collapse every named constructor into a
    # duplicate of the default one.
    if node.type == cs.TS_DART_OPERATOR_SIGNATURE:
        return _operator_name(node)
    if node.type in cs.DART_CONSTRUCTOR_SIGNATURE_TYPES:
        texts = _identifier_texts(node)
        if texts:
            return decode_node_text(texts[-1])
        return None
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    if name_node and name_node.text:
        return decode_node_text(name_node.text)
    texts = _identifier_texts(node)
    if texts:
        return decode_node_text(texts[-1])
    return None


def dart_is_top_level_main(node: Node) -> bool:
    """Whether `node` declares the program's entry: `main` at library level.

    A local function registers under its module too, so a `main` declared
    inside another function would otherwise read as the entry (issue #2527).
    """
    return (
        node.type == cs.TS_DART_FUNCTION_SIGNATURE
        and node.parent is not None
        and node.parent.type == cs.TS_DART_PROGRAM
        and dart_get_name(node) == cs.PROGRAM_MAIN_NAME
    )


def dart_definition_end_point(node: Node) -> tuple[int, int]:
    """End point of a captured Dart function/method, including its body.

    The grammar splits a definition into a `*_signature` node and a sibling
    `function_body`, so the signature's own end excludes the body. A signature
    under a `method_signature`/`declaration` wrapper takes the wrapper's
    following `function_body` sibling; a top-level signature takes its own.
    Any non-signature node returns its end point unchanged.
    """
    if node.type not in cs.DART_SIGNATURE_TYPES:
        return node.end_point
    base = node
    if node.parent is not None and node.parent.type in cs.DART_SIGNATURE_WRAPPERS:
        base = node.parent
    following = base.next_named_sibling
    if following is not None and following.type == cs.TS_DART_FUNCTION_BODY:
        return following.end_point
    return base.end_point


def dart_body_node(node: Node) -> Node | None:
    """The sibling `function_body` completing a captured signature, or None."""
    if node.type not in cs.DART_SIGNATURE_TYPES:
        return None
    base = node
    if node.parent is not None and node.parent.type in cs.DART_SIGNATURE_WRAPPERS:
        base = node.parent
    following = base.next_named_sibling
    if following is not None and following.type == cs.TS_DART_FUNCTION_BODY:
        return following
    return None


def dart_definition_end_byte(node: Node) -> int:
    """End byte of a captured Dart definition, including its sibling body.

    A body-less constructor still runs its `: this(...)` / `: super(...)` /
    field-initializer clauses, so it ends with the last of them; the calls in
    their arguments belong to it, not to the enclosing module (issue #2482).
    """
    body = dart_body_node(node)
    if body is not None:
        return body.end_byte
    if clauses := dart_constructor_clauses(node):
        return clauses[-1].end_byte
    return node.end_byte


def dart_constructor_clauses(node: Node) -> list[Node]:
    """The `redirection` / `initializers` clauses of a constructor signature.

    They are siblings of the signature inside its `method_signature` (bodied)
    or `declaration` (body-less) wrapper; any other node has none.
    """
    if node.type not in cs.DART_CONSTRUCTOR_SIGNATURE_TYPES:
        return []
    wrapper = node.parent
    if wrapper is None or wrapper.type not in cs.DART_SIGNATURE_WRAPPERS:
        return []
    return [
        child
        for child in wrapper.named_children
        if child.type in cs.DART_CONSTRUCTOR_CLAUSE_TYPES
    ]


def dart_constructor_delegations(node: Node) -> list[DartConstructorDelegation]:
    """The other constructors a constructor signature delegates to.

    `: this(...)` / `: this.named(...)` redirect to a constructor of the same
    class; a `: super(...)` / `: super.named(...)` initializer entry runs one
    of the superclass. Field initializers and asserts delegate nothing.
    """
    delegations: list[DartConstructorDelegation] = []
    for clause in dart_constructor_clauses(node):
        if clause.type == cs.TS_DART_REDIRECTION:
            entries = [(clause, cs.TS_DART_THIS)]
        else:
            entries = [
                (entry, cs.TS_DART_SUPER)
                for entry in clause.named_children
                if entry.type == cs.TS_DART_INITIALIZER_LIST_ENTRY
            ]
        for entry, keyword in entries:
            head = entry.named_children[0] if entry.named_children else None
            if head is None or head.type != keyword:
                continue
            delegations.append(
                DartConstructorDelegation(
                    site=entry,
                    to_super=keyword == cs.TS_DART_SUPER,
                    name=_first_identifier_text(entry),
                )
            )
    return delegations


def _written_type_after(node: Node, keyword: str) -> str | None:
    """The type named right after the `keyword` token among `node`'s children.

    An import prefix is a flat sibling run (`p` `.` `Point`), so the run is
    glued back to `p.Point` for the resolver to fold against the declaring
    library's own `as` imports; type arguments (`List<T>`) end the run.
    """
    names: list[str] = []
    after_keyword = False
    for child in node.children:
        if not after_keyword:
            after_keyword = child.type == keyword
            continue
        if child.type == cs.TS_DART_TYPE_IDENTIFIER and child.text:
            names.append(decode_node_text(child.text))
        elif child.type != cs.SEPARATOR_DOT:
            break
    return cs.SEPARATOR_DOT.join(names) or None


def dart_extension_on_type(node: Node) -> str | None:
    """The type an `extension ... on T` declaration extends, as written
    (`on p.Point` -> `p.Point`, `on List<T>` -> `List`)."""
    if node.type != cs.TS_DART_EXTENSION_DECLARATION:
        return None
    return _written_type_after(node, "on")


def dart_superclass_type(node: Node) -> str | None:
    """The `extends` type, as written, of the class enclosing `node`.

    Only that class declares the constructors a `: super(...)` initializer
    can run: a `with` mixin declares none, an `implements` interface's are
    never inherited, and a class with no `extends` delegates to Object.
    """
    current = node.parent
    while current is not None and current.type != cs.TS_DART_CLASS_DEFINITION:
        current = current.parent
    if current is None:
        return None
    superclass = next(
        (c for c in current.named_children if c.type == cs.TS_DART_SUPERCLASS),
        None,
    )
    if superclass is None:
        return None
    return _written_type_after(superclass, "extends")


def dart_exposes_library(directive: Node) -> bool:
    """Does this directive hand its target's names to the library's importers?

    `export 'x.dart';` re-exports x, and `part 'x.dart';` makes x part of the
    library itself; a plain `import` only brings x into this file's scope.
    """
    return directive.type == cs.TS_DART_PART_DIRECTIVE or dart_is_export(directive)


def dart_is_export(directive: Node) -> bool:
    """Is this an `export` directive? It hands its target's names to the
    library's importers but brings none into the library's own scope."""
    return any(child.type == "library_export" for child in directive.named_children)


def dart_combinators(directive: Node) -> tuple[DartCombinator, ...]:
    """The `show` / `hide` clauses of an import or export, in source order."""
    return tuple(
        DartCombinator(
            shows=node.children[0].type == "show",
            names=frozenset(decode_node_text(text) for text in _identifier_texts(node)),
        )
        for node in _walk_named(directive)
        if node.type == "combinator" and node.children
    )


def _selector_member_name(selector: Node) -> str | None:
    # `.m` / `?.m` -> "m"; an index selector (`[i]`) or a nested
    # argument_part has no static member name.
    for child in selector.named_children:
        if child.type in (
            cs.TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR,
            cs.TS_DART_CONDITIONAL_ASSIGNABLE_SELECTOR,
        ):
            for inner in child.named_children:
                if inner.type == cs.TS_IDENTIFIER and inner.text:
                    return decode_node_text(inner.text)
            return None
    return None


def _first_identifier_text(node: Node) -> str | None:
    for inner in node.named_children:
        if inner.type == cs.TS_IDENTIFIER and inner.text:
            return decode_node_text(inner.text)
    return None


_CALL_HOP = "()"


def _selector_has_argument_part(node: Node) -> bool:
    return node.type == cs.TS_DART_SELECTOR and any(
        child.type == cs.TS_DART_ARGUMENT_PART for child in node.named_children
    )


def _holds_only_type_arguments(selector: Node) -> bool:
    return bool(selector.named_children) and all(
        child.type == cs.TS_DART_TYPE_ARGUMENTS for child in selector.named_children
    )


def _skip_transparent_selectors(node: Node | None) -> Node | None:
    # `Box<int>.of(1);` in statement position is `Box` + selector(<int>) +
    # selector(.of) + selector((1)): a selector holding only type arguments
    # is not a hop. Nor is the postfix ! in a!.b!.m() (#3092).
    while (
        node is not None
        and node.type == cs.TS_DART_SELECTOR
        and (
            _holds_only_type_arguments(node)
            or (
                node.child_count == 1
                and node.children[0].type == cs.TS_DART_NULL_ASSERTION
            )
        )
    ):
        node = node.prev_named_sibling
    return node


def _relational_operator_text(node: Node) -> str | None:
    # The relational operator joining a relational_expression's operands.
    for child in node.children:
        if child.type == cs.TS_DART_RELATIONAL_OPERATOR and child.text:
            return decode_node_text(child.text)
    return None


def _construction_class_name(node: Node) -> str | None:
    # The class a construction-expression receiver builds, for the two shapes
    # that are NOT an identifier + argument_part selector (issue #2015):
    #
    #   `new X(1).m`   -> new_expression, and `const X(1).m` ->
    #      const_object_expression: distinct node types, both carrying the
    #      class as their first type_identifier (a `type_arguments` child
    #      may follow).
    #   `X<int>(1).m`                 -> relational_expression: the grammar
    #      reads `<`/`>` as comparisons, so the class is the identifier
    #      leading the `X < int` left operand, and the call's parens are a
    #      sibling parenthesized_expression.
    #
    # Returning the bare class name lets the caller emit it as a normal
    # `C` + `()` chain, so the receiver types through the same resolver path
    # the bare `X(1).m` form already uses.
    if node.type in (
        cs.TS_DART_NEW_EXPRESSION,
        cs.TS_DART_CONST_OBJECT_EXPRESSION,
    ):
        return _explicit_construction_name(node)
    return _mis_parsed_generic_name(node)


def _construction_name_parts(node: Node) -> tuple[list[str], str | None]:
    """The leading `type_identifier`s of a construction expression, and the
    trailing `identifier` if one follows them."""
    type_names: list[str] = []
    trailing: str | None = None
    for child in node.named_children:
        if not child.text:
            continue
        if child.type == cs.TS_DART_TYPE_IDENTIFIER:
            type_names.append(decode_node_text(child.text))
        elif child.type == cs.TS_DART_IDENTIFIER:
            trailing = decode_node_text(child.text)
            break
        elif type_names:
            break
    return type_names, trailing


def _explicit_construction_name(node: Node) -> str | None:
    """`new X(1)` / `const X(1)`: the class, keeping an import prefix and
    dropping a named constructor."""
    # Node type alone cannot split these, because the trailing
    # `identifier` means different things:
    #   `new X(1)`           -> type_identifier(X)
    #   `new p.X(1)`         -> type_identifier(p) + identifier(X)
    #   `new X.named(1)`     -> type_identifier(X) + identifier(named)
    #   `new p.X.named(1)`   -> type_identifier(p, X) + identifier(named)
    # The rule is POSITIONAL: every type_identifier belongs to the type
    # (an import prefix is kept so the resolver can fold it against the
    # import map, issue #2033), and a trailing identifier is the CLASS
    # only when no type_identifier has named it yet -- otherwise it is a
    # named constructor, which is not part of the receiver's type and
    # made the read resolve against `X.named` rather than `X`.
    # Keep every type_identifier, then the trailing identifier, and let
    # the CALLER drop a named constructor. The node types cannot settle
    # it here: after one type_identifier the trailing identifier is the
    # CLASS in `new p.X(1)` (prefix + class) and the CONSTRUCTOR in
    # `new X.named(1)` (class + constructor), identically shaped. The
    # resolver holds the import map and the registry, so it can tell a
    # prefix from a class; this function cannot (issue #2033).
    #
    # A dotted name must therefore resolve as a whole OR fall back to its
    # head: `X.named` is not a definition while `X` is, which is exactly
    # how the caller recognises a named constructor.
    type_names, trailing = _construction_name_parts(node)
    if not type_names:
        return trailing
    # Two type_identifiers already name prefix AND class (`new p.X.named`),
    # so a trailing identifier is the named constructor and is dropped.
    # With exactly one, the trailing identifier is the CLASS and the
    # type_identifier was the prefix (`new p.X(1)`); with none it is a
    # named constructor on a bare class (`new X.named(1)`), which main
    # dropped by returning the first type_identifier and which must keep
    # being dropped or the read resolves against `X.named`.
    if len(type_names) == 1 and trailing is not None:
        return f"{type_names[0]}{cs.SEPARATOR_DOT}{trailing}"
    return cs.SEPARATOR_DOT.join(type_names)


def _mis_parsed_generic_name(node: Node) -> str | None:
    """`X<int>(1)`: the grammar reads the angle brackets as comparisons, so
    the class leads the left operand of a `<` ... `>` relational pair."""
    if node.type != cs.TS_DART_RELATIONAL_EXPRESSION:
        return None
    # Match the mis-parsed-generic shape: exactly
    # [relational_expression, relational_operator, parenthesized_expression],
    # the parens standing in for the call's arguments. `(a < b).hashCode >
    # lo.height` carries extra selector/identifier children and is excluded.
    children = node.named_children
    if [child.type for child in children[:3]] != [
        cs.TS_DART_RELATIONAL_EXPRESSION,
        cs.TS_DART_RELATIONAL_OPERATOR,
        cs.TS_DART_PARENTHESIZED_EXPRESSION,
    ]:
        return None
    # The operators must read `<` then `>`, the order type arguments impose.
    # This rules out `a > b < (1).x`, but NOT `a < b > (1).x`, which the
    # grammar makes token-for-token identical to `X<int>(1).x`. That residual
    # ambiguity is left to the resolver: the name is only emitted as a
    # receiver, and a leading identifier that is not a known class resolves
    # to nothing, so a comparison yields no edge rather than a wrong one.
    if _relational_operator_text(children[0]) != cs.DART_ANGLE_OPEN:
        return None
    if _relational_operator_text(node) != cs.DART_ANGLE_CLOSE:
        return None
    # The left spine is `X < int`, or `p.X < int` under an import prefix, so
    # the class is the leading identifier plus any member selectors before
    # the operator (issue #2033). Any other shape (a parenthesized or call
    # left operand) is not a construction.
    spine = children[0].named_children
    if not spine or spine[0].type != cs.TS_DART_IDENTIFIER or not spine[0].text:
        return None
    names = [decode_node_text(spine[0].text)]
    for child in spine[1:]:
        if child.type != cs.TS_DART_SELECTOR:
            break
        if (member := _selector_member_name(child)) is None:
            return None
        names.append(member)
    return cs.SEPARATOR_DOT.join(names)


def _construction_receiver_class(
    node: Node, allow_ambiguous: bool = False
) -> str | None:
    # The class constructed by the receiver hop AT this chain position.
    # `new X(1).m` / `const X(1).m` reach the construction node itself and are
    # unambiguous. In the mis-parsed generic (`X<int>(1).m`) the chain instead
    # bottoms out at the call's `(1)`, whose PARENT relational_expression
    # carries the class; that shape is token-for-token identical to the
    # comparison `a < b > (1).m`, so it is only read as a construction when
    # the caller can reject a shadowing local (allow_ambiguous). The CALL path
    # cannot, and does not need it: `X<int>(1).m()` already binds through the
    # pre-existing argument_part hop.
    if node.type == cs.TS_DART_PARENTHESIZED_EXPRESSION:
        if not allow_ambiguous:
            return None
        parent = node.parent
        return _construction_class_name(parent) if parent is not None else None
    return _construction_class_name(node)


def _walk_chain(
    node: Node | None, allow_calls: bool = False, allow_ambiguous: bool = False
) -> list[str] | None:
    # Backward walk over a selector chain, shared by plain and cascade calls:
    # None means the chain is broken (index selector, arbitrary expression)
    # and has no static name; an empty list means it bottomed out at
    # `this`. With allow_calls, a call hop in the receiver
    # (`Base(args).m()`, `factory().m()`) contributes a `()` marker so the
    # resolver's chained path can type the receiver from the callee's return
    # type or constructor class, including the shared base of a cascade.
    parts_rev: list[str] = []
    node = _skip_transparent_selectors(node)
    while node is not None:
        if allow_calls:
            if base := _typed_chain_base(node, allow_ambiguous):
                parts_rev.extend(base)
                break
            if _selector_has_argument_part(node):
                parts_rev.append(_CALL_HOP)
                node = _skip_transparent_selectors(node.prev_named_sibling)
                continue
        part = _chain_part(node)
        if part is None:
            return None
        if part == _CHAIN_STOP:
            break
        parts_rev.append(part)
        if node.type in (cs.TS_DART_IDENTIFIER, cs.TS_DART_SUPER):
            break
        node = _skip_transparent_selectors(node.prev_named_sibling)
    return list(reversed(parts_rev))


def _typed_chain_base(node: Node, allow_ambiguous: bool) -> tuple[str, ...]:
    """The parts, last first, of a receiver that says its own type: a
    literal, a construction or a cast. Nothing further to walk is behind it."""
    if literal := cs.DART_LITERAL_TYPES.get(node.type):
        return (f"{cs.DART_LITERAL_PREFIX}{literal}",)
    if _selector_has_argument_part(node):
        return ()
    if class_name := _construction_receiver_class(node, allow_ambiguous):
        return (_CALL_HOP, class_name)
    if cast := _cast_type(node):
        return (cast,)
    return ()


def _cast_type(node: Node) -> str | None:
    if node.type != cs.TS_DART_PARENTHESIZED_EXPRESSION or node.named_child_count != 1:
        return None
    inner = node.named_children[0]
    if inner.type != "type_cast_expression":
        return None
    cast = inner.named_children[-1]
    if cast.named_child_count < 2 or not (text := cast.named_children[1].text):
        return None
    return decode_node_text(text)


def _assemble_chain(tokens: list[str]) -> str:
    # A `()` marker attaches to the preceding hop with no separator
    # (`Base` + `()` -> `Base()`); every other hop is dot-joined.
    out = ""
    for token in tokens:
        if token == _CALL_HOP:
            out += _CALL_HOP
        elif out:
            out += cs.SEPARATOR_DOT + token
        else:
            out = token
    return out


def _cascade_call_name(call_node: Node) -> str | None:
    # `obj..m()` holds the argument_part inside the cascade_section; every
    # section shares the ONE base receiver, so skip earlier sibling sections,
    # then walk the receiver chain exactly like a plain call; an
    # `obj.field..m()` cascade must keep its full receiver, or the bare member
    # name could bind an unrelated same-name function.
    parts = [
        name
        for child in call_node.named_children
        if child.type == cs.TS_DART_CASCADE_SELECTOR
        and (name := _first_identifier_text(child)) is not None
    ]
    if not parts:
        return None
    base = call_node.prev_named_sibling
    while base is not None and base.type == cs.TS_DART_CASCADE_SECTION:
        base = base.prev_named_sibling
    receiver = _walk_chain(base, allow_calls=True)
    if receiver is None:
        return None
    return _assemble_chain(receiver + parts)


_CHAIN_STOP = ""


def _chain_part(node: Node) -> str | None:
    # One backward step over the selector chain: a member selector or the
    # base identifier contributes a name segment. Only `this` resolves
    # against the caller's class. Keep `super` to skip its overrides.
    match node.type:
        case cs.TS_DART_SELECTOR:
            return _selector_member_name(node)
        case cs.TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR:
            # a super call attaches the member selector directly, without
            # the `selector` wrapper
            return _first_identifier_text(node)
        case cs.TS_DART_IDENTIFIER:
            if node.text is None:
                return None
            return decode_node_text(node.text)
        case cs.TS_DART_SUPER:
            return cs.KEYWORD_SUPER
        case cs.TS_DART_THIS:
            return _CHAIN_STOP
        case _:
            return None


def dart_call_name(call_node: Node) -> str | None:
    """The dotted name a Dart invocation targets, reassembled from siblings.

    The grammar has no call-expression node: `f(x)` is `identifier` +
    `selector(argument_part)`, `a.b(x)` is `identifier` + `selector(.b)` +
    `selector(argument_part)`, and `obj..m()` holds the `argument_part`
    inside its `cascade_section`. Walk the preceding sibling chain and
    rebuild the target; a call hop in the receiver (`Base(args).m()`,
    `factory().m()`) is preserved as `()` so the resolver's chained path can
    type it, while a chain broken by an index (`xs[0].f()`) still has no
    static name and returns None. A `this` base is dropped so the
    bare member name resolves against the caller's class.
    """
    if call_node.type == cs.TS_DART_CASCADE_SECTION:
        return _cascade_call_name(call_node)
    if call_node.type in cs.DART_CONSTRUCTION_NODE_TYPES:
        return _construction_name(call_node)
    if call_node.type == cs.TS_DART_RELATIONAL_EXPRESSION:
        return _generic_call_name(call_node)
    tokens = _walk_chain(call_node.prev_named_sibling, allow_calls=True)
    if not tokens or all(token == _CALL_HOP for token in tokens):
        return None
    return _assemble_chain(tokens)


def dart_call_site_start(call_node: Node) -> Node:
    """Where the site of a Dart call selector starts: its callee's name.

    `dhelper(1)` is `identifier` + `selector(argument_part)`, and `a.b(1)`
    adds a `.b` selector between them: the call node is only the argument
    list, so a site that should cover the callee, as every other language's
    does, starts earlier (issue #2769). At the callee's own name token, not
    the chain's first node: the two calls of `a.grow().grow()` then keep
    sites of their own instead of merging into one (bot review on PR
    #2782). Any other callee (`(f)(1)`) starts at the chain's first node.
    """
    prev = _skip_transparent_selectors(call_node.prev_named_sibling)
    if prev is not None and prev.type == cs.TS_DART_IDENTIFIER:
        return prev
    if prev is not None and prev.type == cs.TS_DART_SELECTOR:
        accessor = next(iter(prev.named_children), None)
        if accessor is not None and accessor.type in (
            cs.TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR,
            cs.TS_DART_CONDITIONAL_ASSIGNABLE_SELECTOR,
        ):
            name = next(
                (
                    c
                    for c in reversed(accessor.named_children)
                    if c.type == cs.TS_DART_IDENTIFIER
                ),
                None,
            )
            if name is not None:
                return name
    start = call_node
    prev = call_node.prev_named_sibling
    while prev is not None and prev.type == cs.TS_DART_SELECTOR:
        start = prev
        prev = prev.prev_named_sibling
    return prev if prev is not None else start


def _construction_name(node: Node) -> str | None:
    # `new X(...)`, `const X(...)`, `X<T>.named(...)`: the type_identifier,
    # then the named-constructor identifier when there is one; type and
    # value arguments are skipped. `new p.X(...)` on an import prefix parses
    # the same way (type_identifier `p`, identifier `X`) and reads back as
    # `p.X`, the name the bare `p.X(...)` chain yields.
    parts = [
        decode_node_text(child.text)
        for child in node.named_children
        if child.type in (cs.TS_DART_TYPE_IDENTIFIER, cs.TS_DART_IDENTIFIER)
        and child.text is not None
    ]
    return cs.SEPARATOR_DOT.join(parts) or None


def _generic_call_name(node: Node) -> str | None:
    # `Box<int>(1)` parsed as relational_expression(relational_expression(
    # chain < T), >, parenthesized_expression): the callee is the chain
    # before the inner `<`. Any other operator pair is a real comparison.
    inner = node.named_children[0] if node.named_children else None
    if inner is None or inner.type != cs.TS_DART_RELATIONAL_EXPRESSION:
        return None
    if (
        _relational_operator_text(node) != cs.DART_ANGLE_CLOSE
        or _relational_operator_text(inner) != cs.DART_ANGLE_OPEN
        or generic_call_argument(node) is None
    ):
        return None
    opener = next(
        (
            child
            for child in inner.named_children
            if child.type == cs.TS_DART_RELATIONAL_OPERATOR
        ),
        None,
    )
    if opener is None:
        return None
    tokens = _walk_chain(opener.prev_named_sibling)
    if not tokens:
        return None
    return _assemble_chain(tokens)


def generic_call_argument(node: Node) -> Node | None:
    # The one argument of `X<T>(arg)` parsed as a chained comparison: the
    # parenthesised operand right after the outer `>`. A member read on the
    # result (`Box<int>(1).width`) nests its selector INSIDE the same node,
    # after the operand, so the last child is not the anchor (local review).
    ops = [
        child
        for child in node.named_children
        if child.type == cs.TS_DART_RELATIONAL_OPERATOR
    ]
    if len(ops) != 1:
        return None
    arg = ops[0].next_named_sibling
    if arg is None or arg.type != cs.TS_DART_PARENTHESIZED_EXPRESSION:
        return None
    return arg


def dart_ambiguous_construction_base(selector_node: Node) -> str | None:
    """The identifier a read's receiver would construct, when ambiguous.

    `X<int>(1).m` and the chained comparison `a < b > (1).m` parse
    identically, so the generic-construction reading of a receiver is only a
    guess (issue #2015). Returns the name that reading would construct when
    THIS read took it, for the caller to reject when a local or parameter
    shadows it (then it is a comparison, not a construction). Returns None
    for every unambiguous shape, including `new X(1).m`.

    The name is DOTTED under an import prefix (`p.Box`, issue #2033), so a
    caller matching it against bare binders must take the leading segment.
    """
    receiver = selector_node.prev_named_sibling
    if receiver is None or receiver.type != cs.TS_DART_PARENTHESIZED_EXPRESSION:
        return None
    parent = receiver.parent
    if parent is None or parent.type != cs.TS_DART_RELATIONAL_EXPRESSION:
        return None
    return _construction_class_name(parent)


def dart_member_read_name(selector_node: Node) -> str | None:
    """The dotted name a member-selector READ targets, or None.

    `marker.startYr` is `identifier` + `selector(.startYr)`: reassemble the
    receiver chain plus the member. A selector followed by an argument_part
    selector is an invocation the call pass owns; a chain broken by an index
    or arbitrary expression has no static name. A `this` base is dropped so
    the bare member resolves against the caller's class.
    """
    following = selector_node.next_named_sibling
    if following is not None and _selector_has_argument_part(following):
        return None
    member = _selector_member_name(selector_node)
    if member is None:
        return None
    receiver = _walk_chain(
        selector_node.prev_named_sibling, allow_calls=True, allow_ambiguous=True
    )
    if receiver is None:
        return None
    return _assemble_chain([*receiver, member])


_VALUE_CONTAINERS = frozenset(
    {
        cs.TS_DART_FUNCTION_BODY,
        cs.TS_DART_FUNCTION_EXPRESSION_BODY,
        cs.TS_DART_ARGUMENT,
        cs.TS_DART_NAMED_ARGUMENT,
        cs.TS_RETURN_STATEMENT,
        cs.TS_DART_OPTIONAL_FORMAL_PARAMETERS,
        cs.TS_DART_IF_NULL_EXPRESSION,
        cs.TS_DART_LIST_LITERAL,
        cs.TS_DART_SET_OR_MAP_LITERAL,
    }
)


def _tearoff_operands(node: Node) -> list[Node]:
    if node.type in _VALUE_CONTAINERS:
        return node.named_children
    if node.type == cs.TS_DART_ASSIGNMENT_EXPRESSION:
        return node.children_by_field_name(cs.FIELD_RIGHT)
    if node.type == cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION:
        return node.children_by_field_name(cs.FIELD_VALUE)
    if node.type == cs.TS_DART_PAIR:
        return node.children_by_field_name(cs.FIELD_VALUE)
    if node.type == cs.TS_DART_FOR_ELEMENT:
        return node.children_by_field_name(cs.FIELD_BODY)
    if node.type == cs.TS_DART_FIELD_INITIALIZER:
        # `handler = value` or `this.handler = value`, without fields.
        return [c for c in node.named_children if c.type != cs.TS_THIS][1:]
    if node.type in (cs.TS_PY_CONDITIONAL_EXPRESSION, cs.TS_DART_IF_ELEMENT):
        return node.children_by_field_name(
            cs.FIELD_CONSEQUENCE
        ) + node.children_by_field_name(cs.FIELD_ALTERNATIVE)
    if node.type in (
        cs.TS_DART_STATIC_FINAL_DECLARATION,
        cs.TS_DART_INITIALIZED_IDENTIFIER,
    ):
        return dart_binding_name_and_rhs(node)[1]
    return []


# What a member's own walk reads, so the walk of the scope around it does not.
_MEMBER_CODE = (
    cs.DART_SIGNATURE_TYPES
    | cs.DART_CONSTRUCTOR_CLAUSE_TYPES
    | {cs.TS_DART_FUNCTION_BODY}
)


def dart_own_field_names(node: Node) -> frozenset[str]:
    """The fields of the type around `node`, with or without a written type."""
    owner: Node | None = node
    while owner is not None and owner.type not in cs.DART_TYPE_DECLARATION_NODE_TYPES:
        owner = owner.parent
    entries = (
        entry
        for body in (owner.named_children if owner is not None else ())
        for member in body.named_children
        if member.type == cs.TS_DART_DECLARATION
        for names in member.named_children
        if names.type in cs.DART_FIELD_LIST_TYPES
        for entry in names.named_children
    )
    return frozenset(filter(None, map(_first_identifier_text, entries)))


def dart_super_parameter_names(signature: Node) -> Iterator[str]:
    """The `super.name` parameters, in scope in the initializers alone."""
    for node in _walk_named(signature):
        if node.type == cs.TS_DART_SUPER_FORMAL_PARAMETER and (
            name := _first_identifier_text(node)
        ):
            yield name


def dart_tearoff_values(scope: Node, body: Node | None) -> Iterator[tuple[Node, str]]:
    """Yield the terminal name of a value chain, excluding invocations."""
    # A default lives in the signature, a return in its sibling body, and a
    # constructor's `: super(value)` between the two.
    initializer = (
        scope.type == cs.TS_DART_PROGRAM
        or scope.type in cs.DART_TYPE_DECLARATION_NODE_TYPES
    )
    stack = [scope, *dart_constructor_clauses(scope)]
    if body is not None:
        stack.append(body)
    while stack:
        node = stack.pop()
        if node is not scope and node.type in cs.DART_TYPE_DECLARATION_NODE_TYPES:
            continue
        if initializer and node.type in _MEMBER_CODE:
            continue
        stack.extend(node.named_children)
        yield from _operand_names(_tearoff_operands(node))


def _operand_names(values: list[Node]) -> Iterator[tuple[Node, str]]:
    while values:
        value = values.pop()
        # In tree-sitter-dart the base, each .member and the final
        # argument list are siblings, even in a single conditional arm.
        following = value.next_named_sibling
        if following is not None and following.type == cs.TS_DART_SELECTOR:
            continue
        if value.type == cs.TS_DART_PARENTHESIZED_EXPRESSION:
            values.extend(value.named_children)
        elif value.type == cs.TS_DART_IDENTIFIER and value.text:
            yield value, decode_node_text(value.text)
        elif value.type == cs.TS_DART_SELECTOR and (
            name := dart_member_read_name(value)
        ):
            yield value, name


class DartAccess(NamedTuple):
    name: str
    reads: bool = True
    writes: bool = False


def dart_write(node: Node) -> DartAccess | None:
    """The assignment target, excluding indices and members inside the RHS."""
    parent = node.parent
    if not parent or not node.named_children:
        return None
    if parent.type == cs.TS_DART_ASSIGNMENT_EXPRESSION:
        if parent.child_by_field_name(cs.FIELD_LEFT) != node:
            return None
        operator = parent.child_by_field_name(cs.FIELD_OPERATOR)
        reads = operator is not None and operator.type != cs.CHAR_EQUALS
    elif parent.type in (cs.TS_DART_POSTFIX_EXPRESSION, cs.TS_DART_UNARY_EXPRESSION):
        reads = True
    else:
        return None
    name = _written_name(node.named_children[-1])
    return DartAccess(name, reads, True) if name else None


def _written_name(last: Node) -> str | None:
    if last.type == cs.TS_DART_IDENTIFIER:
        return decode_node_text(last.text) if last.text else None
    if last.type not in (
        cs.TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR,
        cs.TS_DART_CONDITIONAL_ASSIGNABLE_SELECTOR,
    ):
        return None
    member = _first_identifier_text(last)
    base = last.prev_named_sibling
    receiver = (
        [cs.KEYWORD_SUPER]
        if base is not None and base.type == cs.TS_DART_SUPER
        else _walk_chain(base, allow_calls=True, allow_ambiguous=True)
    )
    if receiver is None or not member:
        return None
    return _assemble_chain([*receiver, member])


def dart_cascade_access(section: Node) -> DartAccess | None:
    """A direct cascade read or write, using the base shared by its sections."""
    parts: list[str] = []
    operator = None
    for child in section.children:
        if not child.is_named:
            if child.type.endswith(cs.CHAR_EQUALS):
                operator = child.type
                break
            continue
        if child.type not in (
            cs.TS_DART_CASCADE_SELECTOR,
            cs.TS_DART_UNCONDITIONAL_ASSIGNABLE_SELECTOR,
            cs.TS_DART_CONDITIONAL_ASSIGNABLE_SELECTOR,
        ) or not (name := _first_identifier_text(child)):
            return None
        parts.append(name)
    if not parts:
        return None
    base = section.prev_named_sibling
    while base is not None and base.type == cs.TS_DART_CASCADE_SECTION:
        base = base.prev_named_sibling
    receiver = _walk_chain(base, allow_calls=True, allow_ambiguous=True)
    if receiver is None:
        return None
    return DartAccess(
        _assemble_chain([*receiver, *parts]),
        reads=operator != cs.CHAR_EQUALS,
        writes=operator is not None,
    )


def dart_return_type_node(node: Node) -> Node | None:
    """The type a Dart signature declares it returns, or None.

    A constructor "returns" its class (its FIRST identifier); a method or
    function signature's leading type_identifier before the name is its
    return type; void, inferred, and getter-less shapes record nothing.
    """
    if node.type in cs.DART_CONSTRUCTOR_SIGNATURE_TYPES:
        identifiers = (
            c for c in node.named_children if c.type == cs.TS_DART_IDENTIFIER
        )
        return next(identifiers, None)
    for child in node.named_children:
        if child.type == cs.TS_DART_TYPE_IDENTIFIER:
            return child
        if child.type == cs.TS_DART_IDENTIFIER:
            return None
    return None


def _in_scope_type_parameters(node: Node) -> Iterator[str]:
    scope: Node | None = node
    while scope is not None:
        for params in scope.named_children:
            if params.type == cs.TS_DART_TYPE_PARAMETERS:
                yield from filter(None, map(_first_type_name, params.named_children))
        scope = scope.parent


def _first_type_name(node: Node) -> str | None:
    names = (c for c in node.named_children if c.type == cs.TS_DART_TYPE_IDENTIFIER)
    name = next(names, None)
    return decode_node_text(name.text) if name is not None and name.text else None


def dart_return_type_name(node: Node) -> str | None:
    """The class a call of this signature gives, for typing what is called on it.

    A type parameter stands for the call's own type argument: a class that
    shares its name is not what the call returns.
    """
    returned = dart_return_type_node(node)
    if returned is None or not returned.text:
        return None
    name = decode_node_text(returned.text)
    if returned.type == cs.TS_DART_TYPE_IDENTIFIER:
        return None if name in _in_scope_type_parameters(node) else name
    return name


def dart_member_signature(root: Node, owner: str, member: str) -> Node | None:
    """The signature that declares `member` in the type `owner` of one file."""
    wrappers = (
        wrapper
        for declaration in root.named_children
        if declaration.type in cs.DART_TYPE_DECLARATION_NODE_TYPES
        and dart_get_name(declaration) == owner
        for body in declaration.named_children
        for wrapper in body.named_children
        if wrapper.type in cs.DART_SIGNATURE_WRAPPERS
    )
    return next(
        (
            signature
            for wrapper in wrappers
            for signature in wrapper.named_children
            if signature.type in cs.DART_SIGNATURE_TYPES
            and dart_get_name(signature) == member
        ),
        None,
    )


def dart_extract_uri(node: Node) -> str | None:
    """The unquoted URI of an import/export/part directive, or None."""
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == "uri" and current.text:
            return decode_node_text(current.text).strip(cs.DART_QUOTE_CHARS)
        stack.extend(current.children)
    return None


def dart_local_name(uri: str) -> str:
    """A short local key for an import URI (its last path segment, no `.dart`)."""
    segment = uri.rstrip(cs.SEPARATOR_SLASH).split(cs.SEPARATOR_SLASH)[-1]
    if segment.endswith(cs.DART_EXT):
        segment = segment[: -len(cs.DART_EXT)]
    return segment or uri


def _walk_named(node: Node) -> Iterator[Node]:
    # Depth-first over named descendants, the node itself first.
    yield node
    for child in node.named_children:
        yield from _walk_named(child)


def dart_import_prefix(import_node: Node) -> str | None:
    """The `as` prefix of a Dart import, or None when it has none.

    `import 'lib.dart' as p;` binds every name from that library under `p`,
    so a member reached through it (`p.Box`) resolves only if the PREFIX is
    registered as an import key; the file-derived key `lib` never appears in
    the source. The prefix is the `import_specification`'s own `identifier`
    child, which is where the grammar puts it for `as` and `deferred as`
    alike; a `show`/`hide` name is nested inside a `combinator` node instead,
    so scanning only DIRECT children cannot mistake one for a prefix
    (issue #2033).
    """
    # The capture is the whole `import_or_export`, so the specification sits
    # a level or two down (import_or_export > library_import >
    # import_specification); walk to it rather than assuming a direct child.
    spec = next(
        (
            node
            for node in _walk_named(import_node)
            if node.type == "import_specification"
        ),
        None,
    )
    if spec is None:
        return None
    # The prefix is the specification's own identifier child. Any identifier
    # deeper down belongs to a `show`/`hide` combinator, not to `as`.
    for child in spec.named_children:
        if child.type == cs.TS_DART_IDENTIFIER and child.text:
            return decode_node_text(child.text)
    return None


def dart_resolve_import(
    uri: str, module_qn: str, packages: Mapping[str, str] | None = None
) -> str:
    """Full import target: external URIs kept verbatim, relative paths resolved.

    `dart:` targets are external and returned unchanged, and so is a
    `package:` target unless `packages` maps its package name to that
    package's `lib/` qn: then it names a project module, as a relative path
    does (issue #3278). A relative path is resolved against the importing
    module's package to a project-internal module qn
    (`../utils/helper.dart` -> `project.lib.utils.helper`).
    """
    if uri.startswith(cs.DART_SCHEME_PACKAGE) and packages:
        name, sep, rest = uri[len(cs.DART_SCHEME_PACKAGE) :].partition(
            cs.SEPARATOR_SLASH
        )
        if sep and rest and (lib_qn := packages.get(name)):
            return _dart_path_qn(lib_qn.split(cs.SEPARATOR_DOT), rest)
    if uri.startswith("dart:") or uri.startswith(cs.DART_SCHEME_PACKAGE):
        return uri
    return _dart_path_qn(module_qn.split(cs.SEPARATOR_DOT)[:-1], uri)


def _dart_path_qn(base: list[str], uri: str) -> str:
    # `base` (a directory's qn parts) walked along a `/`-separated path.
    parts = list(base)
    for segment in uri.replace("\\", cs.SEPARATOR_SLASH).split(cs.SEPARATOR_SLASH):
        if segment in ("", cs.PATH_CURRENT_DIR):
            continue
        if segment == cs.PATH_PARENT_DIR:
            if parts:
                parts.pop()
        else:
            parts.append(segment)
    if parts and parts[-1].endswith(cs.DART_EXT):
        parts[-1] = parts[-1][: -len(cs.DART_EXT)]
    return cs.SEPARATOR_DOT.join(parts)


# Node types that scope a Dart binding, and the subset whose binder is live
# only AFTER its own declaration (a for-in iterable and a try body precede
# their binder). Mirrors the call processor's shadow walk; kept here so the
# import processor can record spans without importing that module.
_SHADOW_SCOPE_TYPES = frozenset(
    {
        cs.TS_DART_BLOCK,
        cs.TS_DART_FUNCTION_EXPRESSION,
        cs.TS_DART_LOCAL_FUNCTION_DECLARATION,
        cs.TS_DART_FOR_STATEMENT,
        cs.TS_DART_TRY_STATEMENT,
    }
)
_STATEMENT_SCOPE_TYPES = frozenset({cs.TS_DART_FOR_STATEMENT, cs.TS_DART_TRY_STATEMENT})
_SIGNATURE_TYPES = frozenset(
    {
        cs.TS_DART_FUNCTION_SIGNATURE,
        cs.TS_DART_METHOD_SIGNATURE,
        cs.TS_DART_FORMAL_PARAMETER_LIST,
    }
)
_BODY_TYPES = frozenset({cs.TS_DART_FUNCTION_BODY, cs.TS_DART_BLOCK})
_LOCAL_DECLARATION_TYPES = frozenset(
    {
        cs.TS_DART_INITIALIZED_VARIABLE_DEFINITION,
        cs.TS_DART_INITIALIZED_IDENTIFIER,
        cs.TS_DART_STATIC_FINAL_DECLARATION,
        cs.TS_DART_ENUM_CONSTANT,
    }
)
# The bodies whose own fields every member in them reads by bare name. A
# field a parent declares does not hide a top-level name: Dart looks for the
# name in the scopes around the read before it looks in `this`.
_TYPE_BODY_TYPES = frozenset(
    {cs.TS_DART_CLASS_BODY, cs.TS_DART_ENUM_BODY, cs.TS_DART_EXTENSION_BODY}
)


def _following_body_span(signature: Node) -> tuple[int, int] | None:
    """The span of the body a signature introduces, if it has one.

    A `formal_parameter_list` has no sibling after it -- the signature ABOVE
    it is the node the body follows -- so a caller walks up and asks again
    rather than treating the first miss as "no scope".
    """
    body = signature.next_named_sibling
    while body is not None and body.type not in _BODY_TYPES:
        body = body.next_named_sibling
    return (body.start_byte, body.end_byte) if body is not None else None


def _binding_scope_span(decl: Node, root: Node) -> tuple[int, int] | None:
    """The byte span a binding shadows, or None when it scopes nothing here.

    A PARAMETER lives in the signature, which is a SIBLING of the body in
    this grammar, so walking up finds no block: its scope is the body that
    follows its signature. Falling through to the whole root instead would
    make one function's parameter shadow the entire file -- measured, it
    swallowed an unrelated read 45 bytes later.
    """
    anc = decl.parent
    while anc is not None and anc is not root:
        if anc.type in _SHADOW_SCOPE_TYPES:
            if anc.type in _STATEMENT_SCOPE_TYPES:
                return (decl.end_byte, anc.end_byte)
            return (anc.start_byte, anc.end_byte)
        if anc.type in _SIGNATURE_TYPES and (span := _following_body_span(anc)):
            return span
        if anc.type in _TYPE_BODY_TYPES:
            is_field = decl.type in _LOCAL_DECLARATION_TYPES
            return (anc.start_byte, anc.end_byte) if is_field else None
        anc = anc.parent
    return None


def _pattern_bound_names(node: Node) -> list[str]:
    """`var (alpha, beta) = rhs` binds every identifier inside the *_pattern
    subtree; the RHS expression binds nothing.

    Mirrors `call_processor._dart_pattern_bound_names`. Omitting it left a
    pattern binding invisible to the shadow check while the older
    `local_var_types` guard could not see it either (it has no inferable
    type), so `var (p, q) = (1, 2)` reproduced the very defect the span
    guard exists to stop.
    """
    names: list[str] = []
    stack = [
        child
        for child in node.named_children
        if child.type.endswith(cs.DART_PATTERN_NODE_SUFFIX)
    ]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_DART_IDENTIFIER and current.text:
            names.append(decode_node_text(current.text))
        stack.extend(current.named_children)
    return names


def _bound_names(node: Node) -> list[str]:
    """The name(s) a parameter or local declaration binds.

    Deliberately syntactic: `var p = 1` binds `p` whether or not any type can
    be inferred for it, which is the whole point -- an untyped local never
    reaches `local_var_types` (issue #2033).
    """
    if node.type in (cs.TS_DART_FORMAL_PARAMETER, cs.TS_DART_CATCH_PARAMETERS):
        return [
            name
            for child in node.named_children
            if child.type == cs.TS_DART_IDENTIFIER
            and child.text
            and (name := decode_node_text(child.text))
        ]
    if node.type == cs.TS_DART_PATTERN_VARIABLE_DECLARATION:
        return _pattern_bound_names(node)
    if node.type in _LOCAL_DECLARATION_TYPES or node.type == cs.TS_DART_FOR_LOOP_PARTS:
        declared = next(
            (c for c in node.named_children if c.type == cs.TS_DART_IDENTIFIER),
            None,
        )
        if declared is not None and declared.text:
            return [decode_node_text(declared.text)]
    return []


def dart_binding_spans(
    root: Node, names: frozenset[str] | None = None
) -> dict[str, list[tuple[int, int]]]:
    """`{name: [byte span it is bound in]}` for all names or the requested subset.

    Used to tell a local or parameter that SHADOWS an import prefix from the
    prefix itself: inside one of these spans the bare name is that binding,
    so a chain rooted at it must not fold through the import map.
    """
    if names is not None and not names:
        return {}
    spans: dict[str, list[tuple[int, int]]] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        for name in _bound_names(node):
            if (names is None or name in names) and (
                span := _binding_scope_span(node, root)
            ):
                spans.setdefault(name, []).append(span)
        stack.extend(node.children)
    return spans


# Dart has no call-expression node: a call is a `selector` holding an
# `argument_part`, and a binding's value is a flat sibling chain. These read
# both shapes for the I/O and flow walks alike (issues #1173, #2761).
_DART_ASSIGN_OP = "="


def dart_binding_name_and_rhs(node: Node) -> tuple[str | None, list[Node]]:
    """The bound name and the value chain of `var k = <rhs...>` / `k = <rhs...>`.

    The name is the last identifier before `=` (unwrapping an
    `assignable_expression` LHS); the value is the named children after `=`.
    """
    eq_index = next(
        (i for i, c in enumerate(node.children) if c.type == _DART_ASSIGN_OP),
        None,
    )
    if eq_index is None:
        return None, []
    name: str | None = None
    for child in node.children[:eq_index]:
        target = child
        if target.type == cs.TS_DART_ASSIGNABLE_EXPRESSION:
            target = next(
                (c for c in target.named_children if c.type == cs.TS_DART_IDENTIFIER),
                target,
            )
        if target.type == cs.TS_DART_IDENTIFIER and target.text is not None:
            name = target.text.decode(cs.ENCODING_UTF8)
    rhs = [c for c in node.children[eq_index + 1 :] if c.is_named]
    return name, rhs


def dart_arguments(selector: Node) -> Node | None:
    """The `arguments` node inside a call selector's `argument_part`."""
    argpart = next(
        (c for c in selector.named_children if c.type == cs.TS_DART_ARGUMENT_PART),
        None,
    )
    if argpart is None:
        return None
    return next(
        (c for c in argpart.named_children if c.type == cs.TS_DART_ARGUMENTS), None
    )


def dart_named_arg(arg: Node) -> tuple[str | None, list[Node]]:
    """A `named_argument`'s label and its value chain.

    The value may be a selector chain such as
    `message: Platform.environment['K']`.
    """
    name: str | None = None
    value: list[Node] = []
    for child in arg.named_children:
        if child.type == cs.TS_DART_LABEL:
            ident = next(
                (c for c in child.named_children if c.type == cs.TS_DART_IDENTIFIER),
                None,
            )
            if ident is not None and ident.text is not None:
                name = ident.text.decode(cs.ENCODING_UTF8)
        elif child.type != cs.TS_COMMENT:
            value.append(child)
    return name, value


def dart_string_literal(node: Node, dynamic: str) -> str:
    """A Dart string literal's text, or `dynamic` when it is interpolated.

    The literal has no content child: its text, quotes included, is inline.
    """
    if node.text is None:
        return dynamic
    if any(c.type == cs.TS_DART_TEMPLATE_SUBSTITUTION for c in node.named_children):
        return dynamic
    return node.text.decode(cs.ENCODING_UTF8).strip(cs.DART_QUOTE_CHARS)


def dart_first_string_arg(selector: Node, dynamic: str) -> str:
    """A call selector's first argument when it is a string literal, else
    `dynamic`.

    Only the first argument names the target: in `http.post(Uri.parse(url),
    body: 'payload')` the literal is the body, not the URL (#2761 review).
    """
    arguments = dart_arguments(selector)
    if arguments is None:
        return dynamic
    for arg in arguments.named_children:
        if arg.type == cs.TS_DART_ARGUMENT:
            chain = [c for c in arg.named_children if c.type != cs.TS_COMMENT]
        elif arg.type == cs.TS_DART_NAMED_ARGUMENT:
            _, chain = dart_named_arg(arg)
        else:
            continue
        first = chain[0] if chain else None
        if first is not None and first.type == cs.TS_DART_STRING_LITERAL:
            return dart_string_literal(first, dynamic)
        return dynamic
    return dynamic


def dart_parameter_names(signature: Node) -> list[str]:
    """The names a Dart signature's parameters bind, optional ones included.

    The `formal_parameter_list` is a plain child, not a field; each
    parameter's name is its `name` field, or its last identifier.
    """
    params = next(
        (
            c
            for c in signature.named_children
            if c.type == cs.TS_DART_FORMAL_PARAMETER_LIST
        ),
        None,
    )
    names: list[str] = []
    stack = [params] if params is not None else []
    while stack:
        node = stack.pop()
        if node.type != cs.TS_DART_FORMAL_PARAMETER:
            stack.extend(reversed(node.named_children))
            continue
        name = node.child_by_field_name(cs.FIELD_NAME) or next(
            (
                c
                for c in reversed(node.named_children)
                if c.type == cs.TS_DART_IDENTIFIER
            ),
            None,
        )
        if name is not None and name.text is not None:
            names.append(name.text.decode(cs.ENCODING_UTF8))
    return names
