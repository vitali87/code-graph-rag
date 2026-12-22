"""Align rust-analyzer occurrences with real Rust declaration and call syntax."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

from tree_sitter import Node

from codec import scip_pb2 as pb

from ... import constants as cs
from ..frontends.protocol import ResolvedCallSite, SemanticFacts
from ..rs.utils import is_macro_call
from ..scip.adapter import SourceMap, to_facts
from ..scip.index import Symbols, read_index
from ..scip.schema import Declaration, GeneratedItem, Point
from ..utils import safe_decode_text, unparenthesized

_TYPES = {
    cs.TS_RS_STRUCT_ITEM: cs.NodeLabel.CLASS,
    cs.TS_RS_ENUM_ITEM: cs.NodeLabel.ENUM,
    cs.TS_RS_TRAIT_ITEM: cs.NodeLabel.INTERFACE,
    cs.TS_RS_TYPE_ITEM: cs.NodeLabel.TYPE,
}
_GENERATED_TYPES = {
    pb.SymbolInformation.Struct: cs.NodeLabel.CLASS,
    pb.SymbolInformation.Enum: cs.NodeLabel.ENUM,
    pb.SymbolInformation.Trait: cs.NodeLabel.INTERFACE,
}
_PUBLIC = "pub "
_DERIVE = "derive"
_SCOPE = "impl#["
_METHOD_SUFFIX = "()."


def _point(file: str, node: Node) -> Point:
    row, col = node.start_point
    return Point(file, row + 1, col)


def _ident(node: Node | None) -> Node | None:
    while node and node.type in (cs.TS_GENERIC_TYPE, cs.TS_GENERIC_FUNCTION):
        field = cs.FIELD_TYPE if node.type == cs.TS_GENERIC_TYPE else cs.FIELD_FUNCTION
        node = node.child_by_field_name(field)
    if node and node.type in cs.RS_SCOPED_TYPES:
        return node.child_by_field_name(cs.FIELD_NAME)
    if node and node.type == cs.TS_RS_FIELD_EXPRESSION:
        return node.child_by_field_name(cs.RS_FIELD_FIELD)
    return node if node and node.type in cs.RS_IDENTIFIER_TYPES else None


def call_name(node: Node) -> Node | None:
    # A macro's arguments are loose tokens, so the call processor hands over
    # the callee itself there.
    return node if node.type == cs.TS_IDENTIFIER else _callee(node)


def _callee(node: Node) -> Node | None:
    if node.type != cs.TS_RS_CALL_EXPRESSION:
        return None
    func = node.child_by_field_name(cs.FIELD_FUNCTION)
    return _ident(unparenthesized(func)) if func else None


def _children(root: Node) -> Iterator[Node]:
    stack = [root]
    while stack:
        current = stack.pop()
        yield current
        if current.type not in (cs.TS_RS_MACRO_DEFINITION, cs.TS_RS_MACRO_INVOCATION):
            stack.extend(reversed(current.named_children))


def _macro_calls(invocation: Node) -> Iterator[Node]:
    """The callees among the tokens passed to a macro (`assert!(a.b())`).

    rust-analyzer maps each token of the arguments into the expansion, so a
    callee written there has the same occurrence as one outside a macro.
    """
    stack = [n for n in invocation.named_children if n.type == cs.TS_RS_TOKEN_TREE]
    while stack:
        current = stack.pop()
        if current.type == cs.TS_IDENTIFIER and is_macro_call(current):
            yield current
        elif current.type == cs.TS_RS_TOKEN_TREE:
            stack.extend(reversed(current.named_children))


def _methods(file: str, item: Node) -> dict[str, Point]:
    body = item.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return {}
    return {
        name: _point(file, child)
        for child in body.named_children
        if child.type in cs.RS_VISIBILITY_FN_TYPES
        and (name := safe_decode_text(child.child_by_field_name(cs.FIELD_NAME)))
    }


def _modules(item: Node) -> tuple[str, ...]:
    names = []
    parent = item.parent
    while parent:
        if parent.type == cs.TS_RS_MOD_ITEM and (
            name := safe_decode_text(parent.child_by_field_name(cs.FIELD_NAME))
        ):
            names.append(name)
        parent = parent.parent
    return tuple(reversed(names))


class _Impl(NamedTuple):
    instance: Point
    trait: Point
    site: Point
    methods: dict[str, Point]


class _Anchor(NamedTuple):
    site: Point
    generator: str
    modules: tuple[str, ...]
    owner: Point | None


@dataclass
class _Syntax:
    source: SourceMap = field(default_factory=SourceMap)
    traits: dict[Point, dict[str, Point]] = field(default_factory=dict)
    impls: list[_Impl] = field(default_factory=list)
    anchors: dict[Point, _Anchor] = field(default_factory=dict)
    derives: dict[str, _Anchor] = field(default_factory=dict)
    invocations: list[tuple[str, _Anchor]] = field(default_factory=list)
    owners: dict[Point, str] = field(default_factory=dict)
    fixed: dict[str, set[str]] = field(default_factory=dict)


def _record_impl(file: str, item: Node, syntax: _Syntax) -> None:
    trait_path = item.child_by_field_name(cs.FIELD_TRAIT)
    instance = _ident(item.child_by_field_name(cs.FIELD_TYPE))
    if trait_path and instance and (trait := _ident(trait_path)):
        syntax.impls.append(
            _Impl(
                _point(file, instance),
                _point(file, trait),
                _point(file, trait_path),
                _methods(file, item),
            )
        )


def _record_derive(
    file: str, item: Node, symbol: str, owner: Declaration, syntax: _Syntax
) -> None:
    # For out-of-file uses rust-analyzer can omit a generated definition
    # range. Its moniker still includes the exact module, type and trait.
    suffix = owner.name + "#"
    if not symbol.endswith(suffix):
        return
    scope = symbol.removesuffix(suffix)
    previous = item.prev_named_sibling
    while previous and previous.type in (cs.TS_RS_ATTRIBUTE_ITEM, *cs.RS_COMMENT_TYPES):
        attr = next(iter(previous.named_children), None)
        if (
            attr
            and attr.type == "attribute"
            and safe_decode_text(next(iter(attr.named_children), None)) == _DERIVE
        ):
            args = attr.child_by_field_name(cs.FIELD_ARGUMENTS)
            if args:
                for name in args.named_children:
                    if name.type != cs.TS_IDENTIFIER or not (
                        trait := safe_decode_text(name)
                    ):
                        continue
                    site = _point(file, name)
                    anchor = _Anchor(site, trait, _modules(item), owner.start)
                    syntax.anchors[site] = anchor
                    syntax.derives[f"{scope}{_SCOPE}{owner.name}][{trait}]"] = anchor
        previous = previous.prev_named_sibling


def _record_declaration(file: str, item: Node, index: Symbols, syntax: _Syntax) -> None:
    ident = item.child_by_field_name(cs.FIELD_NAME)
    if not ident or not (name := safe_decode_text(ident)):
        return
    key = _point(file, ident)
    start = _point(file, item)
    label = _TYPES.get(item.type)
    if not label:
        parent = item.parent.parent if item.parent else None
        method = parent and parent.type in (cs.TS_RS_IMPL_ITEM, cs.TS_RS_TRAIT_ITEM)
        label = cs.NodeLabel.METHOD if method else cs.NodeLabel.FUNCTION
    declaration = Declaration(name, start, label)
    syntax.source.declarations[key] = declaration
    if item.type == cs.TS_RS_TRAIT_ITEM:
        syntax.traits[start] = _methods(file, item)
    if item.type in _TYPES and (symbol := index.unique(key)):
        _record_derive(file, item, symbol, declaration, syntax)


def _record_macro(file: str, item: Node, index: Symbols, syntax: _Syntax) -> None:
    if item.type == cs.TS_RS_MACRO_DEFINITION:
        name = item.child_by_field_name(cs.FIELD_NAME)
        if not name or not (symbol := index.unique(_point(file, name))):
            return
        rules = [n for n in item.named_children if n.type == cs.TS_RS_MACRO_RULE]
        if len(rules) == 1 and (body := rules[0].child_by_field_name(cs.FIELD_RIGHT)):
            # Match only literal, outermost names from a single expansion.
            # A metavariable has its own definition occurrence at the call.
            tokens = body.children
            syntax.fixed[symbol] = {
                text
                for previous, node in zip(tokens, tokens[1:], strict=False)
                if previous.type == cs.TS_RS_KEYWORD_FN
                and node.type == cs.TS_IDENTIFIER
                and (text := safe_decode_text(node))
            }
        return
    name_node = _ident(item.child_by_field_name(cs.TS_RS_FIELD_MACRO))
    if not name_node or not (name := safe_decode_text(name_node)):
        return
    container = item.parent
    if container and container.type == cs.TS_EXPRESSION_STATEMENT:
        container = container.parent
    if not container or container.type not in (
        cs.TS_RS_SOURCE_FILE,
        cs.TS_RS_DECLARATION_LIST,
    ):
        return
    site = _point(file, item)
    anchor = _Anchor(site, name + "!", _modules(item), None)
    syntax.anchors[site] = anchor
    parent = container.parent
    if parent and parent.type == cs.TS_RS_IMPL_ITEM:
        if (ty := _ident(parent.child_by_field_name(cs.FIELD_TYPE))) and (
            owner := index.unique(_point(file, ty))
        ):
            syntax.owners[site] = owner
    if symbol := index.unique(_point(file, name_node)):
        syntax.invocations.append((symbol, anchor))
    for child in item.named_children:
        if child.type == cs.TS_RS_TOKEN_TREE:
            for token in child.named_children:
                if token.type == cs.TS_IDENTIFIER:
                    syntax.anchors[_point(file, token)] = anchor


def _generated(index: Symbols, syntax: _Syntax) -> None:
    declared = syntax.source.by_symbol(index)
    candidates: dict[str, set[_Anchor]] = {}
    for macro, anchor in syntax.invocations:
        if not macro.endswith(anchor.generator):
            continue
        for name in syntax.fixed.get(macro, ()):
            key = macro.removesuffix(anchor.generator) + name + _METHOD_SUFFIX
            candidates.setdefault(key, set()).add(anchor)
    symbols = {key for keys in index.at.values() for key in keys}
    # Types come first so a single invocation can supply both a type
    # and methods whose monikers refer to that type.
    for key in sorted(
        symbols - declared.keys(), key=lambda s: (not s.endswith("#"), s)
    ):
        info = index.information.get(key)
        kind = info.kind if info else pb.SymbolInformation.Unknown
        if kind not in _GENERATED_TYPES and not key.endswith(_METHOD_SUFFIX):
            continue
        places = {
            syntax.anchors[pos]
            for pos in index.definitions.get(key, set())
            | index.enclosing.get(key, set())
            if pos in syntax.anchors
        }
        prefix, _, member = key.removesuffix(_METHOD_SUFFIX).rpartition("]")
        if not places:
            if derive := syntax.derives.get(prefix + "]"):
                places = {derive}
            else:
                places = candidates.get(key, set())
        if len(places) != 1:
            continue
        place = next(iter(places))
        name = info.display_name if info else ""
        owner = place.owner
        site = place.site
        if kind in _GENERATED_TYPES:
            label = _GENERATED_TYPES[kind]
            # Repetitions can introduce several owners in one expansion.
            # Keep the argument token when it names the generated type.
            definitions = index.definitions.get(key)
            if definitions and len(definitions) == 1:
                argument = next(iter(definitions))
                if syntax.anchors.get(argument) == place:
                    site = argument
        elif owner or kind in (
            pb.SymbolInformation.Method,
            pb.SymbolInformation.StaticMethod,
        ):
            if not owner:
                scope, _, ty = prefix.partition(_SCOPE)
                parent = syntax.owners.get(place.site, scope + ty + "#")
                if not (target := declared.get(parent)):
                    continue
                owner = target.start
                if syntax.anchors.get(owner) == place:
                    site = owner
            name = name or member
            label = cs.NodeLabel.METHOD
        elif kind in (pb.SymbolInformation.Function, pb.SymbolInformation.Unknown):
            name = (
                name
                or key.removesuffix(_METHOD_SUFFIX)
                .rsplit("/", 1)[-1]
                .rsplit(" ", 1)[-1]
            )
            label = cs.NodeLabel.FUNCTION
        else:
            continue
        if not name.isidentifier():
            continue
        declaration = Declaration(name, site, label)
        syntax.source.generated[key] = GeneratedItem(
            declaration,
            place.modules,
            owner,
            place.generator,
            exported=bool(
                info and info.signature_documentation.text.startswith(_PUBLIC)
            ),
        )
        declared[key] = declaration


def _link_impls(index: Symbols, syntax: _Syntax, facts: SemanticFacts) -> None:
    from ..scip.adapter import add_implementation

    targets = syntax.source.by_symbol(index)
    seen = set(facts.implements_pairs)
    for block in syntax.impls:
        trait = targets.get(index.unique(block.trait) or "")
        if not trait or trait.label != cs.NodeLabel.INTERFACE:
            continue
        facts.base_targets[tuple(block.site)] = (
            ResolvedCallSite(trait.name, *trait.start),
        )
        instance = targets.get(index.unique(block.instance) or "")
        if instance:
            add_implementation(facts, instance, trait, seen)
        methods = syntax.traits.get(trait.start, {})
        for name, point in block.methods.items():
            if target := methods.get(name):
                facts.override_pairs.add((point, target))


def rust_facts(
    data: bytes, sources: Mapping[str, bytes], prefix: str = ""
) -> SemanticFacts:
    from ...parser_loader import load_parsers

    index = read_index(data, sources, prefix)
    parser = load_parsers()[0].get(cs.SupportedLanguage.RUST)
    if parser is None:
        return SemanticFacts()
    syntax = _Syntax()
    for file in sorted(index.files):
        root = parser.parse(sources[file]).root_node
        for item in _children(root):
            if item.type in _TYPES or item.type in cs.RS_VISIBILITY_FN_TYPES:
                _record_declaration(file, item, index, syntax)
            elif item.type == cs.TS_RS_IMPL_ITEM:
                _record_impl(file, item, syntax)
            elif item.type in (cs.TS_RS_MACRO_INVOCATION, cs.TS_RS_MACRO_DEFINITION):
                _record_macro(file, item, index, syntax)
                if item.type == cs.TS_RS_MACRO_INVOCATION:
                    for token in _macro_calls(item):
                        if name := safe_decode_text(token):
                            syntax.source.calls[_point(file, token)] = name
            elif (token := _callee(item)) and (name := safe_decode_text(token)):
                syntax.source.calls[_point(file, token)] = name
    _generated(index, syntax)
    facts = to_facts(index, syntax.source)
    _link_impls(index, syntax, facts)
    return facts
