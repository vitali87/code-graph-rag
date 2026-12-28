"""Project SemanticDB symbols onto the declarations tree-sitter actually indexes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from tree_sitter import Node

from codec import semanticdb_pb2 as pb

from ... import constants as cs
from ...types_defs import SiteSpan
from ..frontends.protocol import QueryCall, ResolvedCallSite, SemanticFacts
from ..scip.index import Positions
from ..scip.schema import Point
from ..utils import safe_decode_text
from .bindings import selector

type _Key = tuple[str, str]
_LOCAL = "local"
_CALLABLES = frozenset(
    {cs.TS_SCALA_FUNCTION_DEFINITION, cs.TS_SCALA_FUNCTION_DECLARATION}
)
_TYPES = frozenset(
    {
        cs.TS_SCALA_CLASS_DEFINITION,
        cs.TS_SCALA_TRAIT_DEFINITION,
        cs.TS_SCALA_GIVEN_DEFINITION,
        cs.TS_SCALA_OBJECT_DEFINITION,
        cs.TS_SCALA_ENUM_DEFINITION,
    }
)
_PLATFORM = ("scala/", "java/", "javax/")
_METHOD_END = ")."


def _key(file: str, symbol: str) -> _Key:
    return (
        file if symbol.startswith(_LOCAL) and symbol[len(_LOCAL) :].isdecimal() else "",
        symbol,
    )


def _point(file: str, node: Node) -> Point:
    line, col = node.start_point
    return Point(file, line + 1, col)


def _type_symbol(value: pb.Type) -> str:
    return value.type_ref.symbol or value.single_type.symbol or value.this_type.symbol


def _result_type(info: pb.SymbolInformation) -> str:
    signature = info.signature
    if signature.HasField("value_signature"):
        return _type_symbol(signature.value_signature.tpe)
    if signature.HasField("extended_method_signature"):
        return _type_symbol(signature.extended_method_signature.return_type)
    return _type_symbol(signature.method_signature.return_type)


@dataclass(frozen=True)
class _Unit:
    file: str
    doc: pb.TextDocument
    root: Node
    positions: Positions

    def occurrence(self, occ: pb.SymbolOccurrence) -> Node | None:
        if not (located := self.locate(occ.range)):
            return None
        node, site = located
        if node.start_point != (site[0] - 1, site[1]) or node.end_point != (
            site[2] - 1,
            site[3],
        ):
            return None
        return node

    def locate(self, span: pb.Range) -> tuple[Node, SiteSpan] | None:
        start = self.positions.point(span.start_line, span.start_character)
        end = self.positions.point(span.end_line, span.end_character)
        if start is None or end is None or start >= end:
            return None
        node = self.root.descendant_for_point_range(
            (start.line - 1, start.col), (end.line - 1, end.col)
        )
        if node is None:
            return None
        return node, (start.line, start.col, end.line, end.col)


@dataclass(frozen=True)
class _Definition:
    site: ResolvedCallSite
    kind: str


@dataclass
class _Index:
    definitions: dict[_Key, _Definition] = field(default_factory=dict)
    conflicts: set[_Key] = field(default_factory=set)
    types: dict[_Key, _Key] = field(default_factory=dict)
    declared: set[_Key] = field(default_factory=set)
    methods: dict[tuple[_Key, str], list[_Key]] = field(default_factory=dict)

    def collect(self, unit: _Unit) -> None:
        methods = {
            i.symbol: i.display_name
            for i in unit.doc.symbols
            if i.kind == pb.SymbolInformation.METHOD
        }
        for info in unit.doc.symbols:
            key = _key(unit.file, info.symbol)
            self.declared.add(key)
            # Empty for anything but a class.
            for member in info.signature.class_signature.declarations.symlinks:
                if name := methods.get(member):
                    self.methods.setdefault((key, name), []).append(
                        _key(unit.file, member)
                    )
            if symbol := _result_type(info):
                self.types[key] = _key(unit.file, symbol)
        for occ in unit.doc.occurrences:
            if occ.role == pb.SymbolOccurrence.DEFINITION and occ.symbol:
                self._define(unit, occ)

    def _define(self, unit: _Unit, occ: pb.SymbolOccurrence) -> None:
        key = _key(unit.file, occ.symbol)
        self.declared.add(key)
        if key in self.conflicts or not (token := unit.occurrence(occ)):
            return
        node = token.parent
        name = safe_decode_text(token)
        if (
            not node
            or not name
            or node.type not in _CALLABLES | _TYPES
            or node.child_by_field_name(cs.FIELD_NAME) != token
        ):
            return
        item = _Definition(ResolvedCallSite(name, *_point(unit.file, node)), node.type)
        if self.definitions.setdefault(key, item) != item:
            self.conflicts.add(key)
            del self.definitions[key]


def _applied(tree: pb.Tree) -> Iterator[str]:
    # Only functions of applications are calls. IdTree also represents
    # values, implicit arguments and parameters of desugared lambdas.
    stack = [tree]
    while stack:
        node = stack.pop()
        if node.HasField("apply_tree"):
            apply = node.apply_tree
            fn = apply.function
            while fn.HasField("type_apply_tree"):
                fn = fn.type_apply_tree.function
            if symbol := fn.id_tree.symbol or fn.select_tree.id.symbol:
                yield symbol
            stack.extend(reversed(apply.arguments))
            stack.append(fn)
        elif node.HasField("function_tree"):
            stack.append(node.function_tree.body)
        elif node.HasField("select_tree"):
            stack.append(node.select_tree.qualifier)
        elif node.HasField("type_apply_tree"):
            stack.append(node.type_apply_tree.function)


def _caller(file: str, node: Node) -> Point | None:
    while node.type not in _CALLABLES and node.parent:
        node = node.parent
    return _point(file, node) if node.type in _CALLABLES else None


def _implicit_calls(
    unit: _Unit, index: _Index, observed: set[SiteSpan]
) -> Iterator[QueryCall]:
    for synth in unit.doc.synthetics:
        if not (located := unit.locate(synth.range)):
            continue
        node, site = located
        observed.add(site)
        if not (caller := _caller(unit.file, node)):
            continue
        for symbol in _applied(synth.tree):
            target = index.definitions.get(_key(unit.file, symbol))
            if not target or target.kind not in _CALLABLES:
                continue
            if target.site.name == cs.SCALA_APPLY:
                # The normal call pass already handles companion apply.
                continue
            yield QueryCall(
                *caller,
                target.site.target_file,
                target.site.target_line,
                target.site.target_col,
                site,
            )


def _yielding_loop(generator: Node | None) -> tuple[Node, list[Node]] | None:
    """The `for ... yield` a generator belongs to, with all its generators.
    None for guards and patterns, which introduce extra operations that can
    change the receiver type."""
    group = generator.parent if generator else None
    if not group or group.type != "enumerators":
        return None
    loop = group.parent
    if (
        not loop
        or loop.type != cs.TS_SCALA_FOR_EXPRESSION
        or not any(c.type == "yield" for c in loop.children)
    ):
        return None
    items = group.named_children
    plain = [cs.TS_SCALA_IDENTIFIER, "<-", cs.TS_SCALA_IDENTIFIER]
    if any(
        item.type != cs.TS_SCALA_ENUMERATOR or [c.type for c in item.children] != plain
        for item in items
    ):
        return None
    return loop, items


def _for_call(
    unit: _Unit, index: _Index, token: Node, owner: _Key, observed: set[SiteSpan]
) -> QueryCall | None:
    # Some compilers omit the synthetic tree of a for-comprehension.
    # Restrict inference to plain generator chains.
    generator = token.parent
    found = _yielding_loop(generator)
    if generator is None or found is None or generator.named_children[-1] != token:
        return None
    loop, items = found
    start, end = loop.start_point, loop.end_point
    site = (start.row + 1, start.column, end.row + 1, end.column)
    if site in observed:
        return None
    name = "flatMap"
    if generator == items[-1]:
        body = loop.child_by_field_name(cs.FIELD_BODY)
        if body is None or body.text == generator.named_children[0].text:
            # A trailing identity map can be eliminated by the compiler.
            return None
        name = "map"
    methods = index.methods.get((owner, name), ())
    target = index.definitions.get(methods[0]) if len(methods) == 1 else None
    caller = _caller(unit.file, loop)
    if target is None or target.kind not in _CALLABLES or caller is None:
        return None
    return QueryCall(
        *caller,
        target.site.target_file,
        target.site.target_line,
        target.site.target_col,
        site,
        cs.EdgeResolution.HEURISTIC,
    )


def _base(
    unit: _Unit,
    token: Node,
    target: _Definition | None,
    external: bool,
    facts: SemanticFacts,
) -> None:
    base = token
    if base.parent and base.parent.type == cs.TS_SCALA_STABLE_TYPE_IDENTIFIER:
        base = base.parent
    clause = base.parent
    if clause and clause.type == cs.TS_SCALA_GENERIC_TYPE:
        clause = clause.parent
    if not clause or clause.type != cs.TS_EXTENDS_CLAUSE or not clause.parent:
        return
    point = _point(unit.file, base)
    if target and target.kind in _TYPES:
        facts.base_targets[point] = (target.site,)
        kind = "trait" if target.kind == cs.TS_SCALA_TRAIT_DEFINITION else "class"
        facts.base_kinds.setdefault((unit.file, clause.parent.start_point.row + 1), {})[
            target.site.name
        ] = kind
    elif external:
        facts.base_targets[point] = ()


def _call_site(unit: _Unit, token: Node) -> tuple[str, int, int, str] | None:
    """The site of the call `token` names, None when it names none."""
    name = safe_decode_text(token)
    if not name or token.parent is None or selector(token.parent) != token:
        return None
    return *_point(unit.file, token), name


def _add_type(
    unit: _Unit,
    index: _Index,
    token: Node,
    result: _Key,
    facts: SemanticFacts,
    observed: set[SiteSpan],
) -> None:
    """The project's type a value has, and the call its `for` makes on it."""
    declared = index.definitions.get(result)
    if declared is None or declared.kind not in _TYPES:
        return
    facts.expression_types[_point(unit.file, token)] = declared.site
    if call := _for_call(unit, index, token, result, observed):
        facts.query_calls.append(call)


def _references(
    unit: _Unit,
    index: _Index,
    complete: bool,
    facts: SemanticFacts,
    observed: set[SiteSpan],
) -> None:
    named = (
        (occ, token)
        for occ in unit.doc.occurrences
        if occ.role == pb.SymbolOccurrence.REFERENCE and occ.symbol
        if (token := unit.occurrence(occ)) is not None
    )
    for occ, token in named:
        key = _key(unit.file, occ.symbol)
        target = index.definitions.get(key)
        external = (
            key not in index.declared
            and not key[0]
            and (complete or occ.symbol.startswith(_PLATFORM))
        )
        if key in index.types:
            _add_type(unit, index, token, index.types[key], facts, observed)
        if token.type == cs.TS_TYPE_IDENTIFIER:
            _base(unit, token, target, external, facts)
        site = _call_site(unit, token)
        if site and target and target.kind in _CALLABLES:
            facts.resolved_call_sites[site] = target.site
        elif site and external and occ.symbol.endswith(_METHOD_END):
            facts.external_sites.add(site)


def facts_for(
    documents: Mapping[str, tuple[pb.TextDocument, bytes]], selected: frozenset[str]
) -> SemanticFacts:
    from ...parser_loader import load_parsers

    if (
        not documents
        or (parser := load_parsers()[0].get(cs.SupportedLanguage.SCALA)) is None
    ):
        return SemanticFacts()
    units: list[_Unit] = []
    index = _Index()
    for file, (doc, source) in sorted(documents.items()):
        unit = _Unit(
            file, doc, parser.parse(source).root_node, Positions.utf16(file, source)
        )
        index.collect(unit)
        units.append(unit)
    facts = SemanticFacts(checked_files=frozenset(documents))
    for unit in units:
        observed: set[SiteSpan] = set()
        facts.query_calls.extend(_implicit_calls(unit, index, observed))
        _references(unit, index, selected == facts.checked_files, facts, observed)
    facts.query_calls = list(dict.fromkeys(facts.query_calls))
    return facts
