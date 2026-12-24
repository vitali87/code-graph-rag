"""The class an out-of-line C++ member definition names (issue #3137).

`int Writer::AddRecord() {}` written inside `namespace ns { namespace log {`
names the `Writer` C++ finds from `ns::log`: `ns::log::Writer`, else the same
name in each enclosing namespace out to `::Writer`. A same-leaf class nested
in another class (`ns::Impl::Writer`) is not what a bare `Writer::` names,
while `SkipList<K, C>::Iterator::Valid` names `SkipList`'s nested `Iterator`
and no top-level one. A type alias or using-declaration in scope (`using
Inner = Outer::Inner;`) stands for the name it introduces, looked up from
where it is declared.

Read included headers from disk at the point of inclusion, so a full run
and one that only re-parses the definition see the same names (#3648).
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import CppClassLookup
from ...utils.source_encoding import grammar_bytes
from ..utils import safe_decode_text
from . import utils as cpp_utils
from .preproc_recovery import parse_with_preproc_recovery

if TYPE_CHECKING:
    from ..import_processor import ImportProcessor


# What holds declarations at namespace scope: the file, a namespace and its
# body, an `extern "C++"` block, a preprocessor branch, a template, and a
# stretch the parser could not read.
_NAMESPACE_SCOPE_CONTAINER_TYPES = (
    cs.CPP_NAMESPACE_SCOPE_TYPES
    | cs.CPP_DECLARATION_CONTAINER_TYPES
    | {cs.TS_NAMESPACE_DEFINITION, cs.TS_ERROR}
)
# What can hold a class, struct, union or enum specifier as its type.
_SPECIFIER_HOLDER_TYPES = frozenset(
    {cs.CppNodeType.DECLARATION, cs.CppNodeType.TYPE_DEFINITION}
)
_NAMESPACE_DECLARATION_TYPES = frozenset(
    {cs.TS_NAMESPACE_DEFINITION, cs.TS_CPP_NAMESPACE_ALIAS_DEFINITION}
)
# What an alias can stand for and still name a class.
_TYPE_NAME_TYPES = frozenset(
    {
        cs.CppNodeType.QUALIFIED_IDENTIFIER,
        cs.CppNodeType.TYPE_IDENTIFIER,
        cs.CppNodeType.TEMPLATE_TYPE,
    }
)


class _WrittenName(NamedTuple):
    # A name's `::` parts, template arguments dropped, and whether a leading
    # `::` starts it at the global namespace.
    parts: tuple[str, ...]
    anchored: bool


class _Declaration(NamedTuple):
    scope: str
    name: str
    end_byte: int
    conditional: bool
    target: _WrittenName | None
    namespace: bool


class _Include(NamedTuple):
    scope: str
    path: str
    end_byte: int
    conditional: bool


# The root file's byte offset followed by expansion order within an include.
# The second coordinate lets an alias see earlier declarations of its header
# without seeing declarations after the alias or after the include.
type _Position = tuple[int, int]
type _FileDeclarations = dict[tuple[str, str], list[tuple[_Position, _Declaration]]]
type _Items = tuple[_Declaration | _Include, ...]

_last_file_declarations: tuple[Node, _FileDeclarations] | None = None


def class_lookup(
    func_node: Node, class_name: str, module_qn: str, imports: ImportProcessor
) -> CppClassLookup | None:
    """Look up a qualifier in its translation unit. None means conflicting aliases."""
    written = _qualifier(func_node)
    if written is None:
        return CppClassLookup(
            class_name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT),
            _namespace_scope(func_node),
        )
    return _follow_aliases(
        _file_declarations(func_node, module_qn, imports),
        written.parts,
        cs.CPP_GLOBAL_NAMESPACE_PATH
        if written.anchored
        else _namespace_scope(func_node),
        (func_node.start_byte, sys.maxsize),
    )


def scope_candidates(lookup: CppClassLookup) -> list[str]:
    """The dotted paths `lookup` may name, innermost namespace first."""
    if lookup.declared_in is not None:
        return [_join(lookup.declared_in, lookup.name)]
    scope = lookup.scope.split(cs.SEPARATOR_DOT) if lookup.scope else []
    return [
        cs.SEPARATOR_DOT.join([*scope[:depth], lookup.name])
        for depth in range(len(scope), -1, -1)
    ]


def _namespace_scope(node: Node) -> str:
    return cs.SEPARATOR_DOT.join(cpp_utils.extract_namespace_path(node))


def _join(scope: str, name: str) -> str:
    return cs.SEPARATOR_DOT.join(filter(None, (scope, name)))


def _qualifier(func_node: Node) -> _WrittenName | None:
    # Read part by part, so `SkipList<K, C>::Iterator::Valid` is qualified by
    # `("SkipList", "Iterator")` and `Reader::Reporter::~Reporter` by
    # `("Reader", "Reporter")`: the definition names the nested class.
    qualified = cpp_utils.out_of_class_qualified_name(func_node)
    if qualified is None:
        return None
    written = _written_name(qualified)
    if written is None or len(written.parts) < 2:
        return None
    return written._replace(parts=written.parts[:-1])


def _written_name(node: Node) -> _WrittenName | None:
    anchored = (
        node.type == cs.CppNodeType.QUALIFIED_IDENTIFIER
        and node.child_by_field_name(cs.FIELD_SCOPE) is None
    )
    parts: list[str] = []
    current: Node | None = node
    while current is not None and current.type == cs.CppNodeType.QUALIFIED_IDENTIFIER:
        if (scope := current.child_by_field_name(cs.FIELD_SCOPE)) is not None:
            parts.append(_plain_name(scope))
        current = current.child_by_field_name(cs.FIELD_NAME)
    if current is None:
        return None
    parts.append(_plain_name(current))
    if not all(parts):
        return None
    return _WrittenName(tuple(parts), anchored)


def _plain_name(node: Node) -> str:
    if node.type == cs.CppNodeType.TEMPLATE_TYPE and (
        name := node.child_by_field_name(cs.FIELD_NAME)
    ):
        node = name
    return "".join((safe_decode_text(node) or "").split())


def _follow_aliases(
    declarations: _FileDeclarations,
    parts: tuple[str, ...],
    scope: str,
    position: _Position,
) -> CppClassLookup | None:
    # Only the first part of a qualified name searches enclosing namespaces.
    # An alias resets the search to its declaration site.
    qualified = False
    hops = 0
    while hops < cs.CPP_MAX_ALIAS_HOPS:
        found = _nearest_declarations(
            declarations, position, scope, parts[0], qualified
        )
        if not found:
            return CppClassLookup(
                cs.SEPARATOR_DOT.join(parts), scope, scope if qualified else None
            )
        declared_at, declaration = found[0]
        if len({_named(alternative) for _, alternative in found}) > 1:
            return None
        if declaration.namespace and len(parts) > 1:
            scope = _join(declaration.scope, parts[0])
            parts = parts[1:]
            qualified = True
            continue
        if declaration.target is None:
            return CppClassLookup(
                cs.SEPARATOR_DOT.join(parts), scope, declaration.scope
            )
        position = declared_at
        parts = declaration.target.parts + parts[1:]
        scope = (
            cs.CPP_GLOBAL_NAMESPACE_PATH
            if declaration.target.anchored
            else declaration.scope
        )
        qualified = False
        hops += 1
    return None


def _named(declaration: _Declaration) -> tuple[_WrittenName | None, str]:
    # What a declaration stands for: the same words in two scopes may name
    # two things, unless they start at the global one.
    target = declaration.target
    return target, "" if target is not None and target.anchored else declaration.scope


def _nearest_declarations(
    declarations: _FileDeclarations,
    position: _Position,
    scope: str,
    name: str,
    qualified: bool,
) -> list[tuple[_Position, _Declaration]]:
    # An unknown preprocessor branch cannot by itself hide a different
    # declaration in another possible build, one of an enclosing scope included.
    visible = []
    while True:
        for at, declaration in reversed(declarations.get((scope, name), ())):
            if at >= position:
                continue
            visible.append((at, declaration))
            if not declaration.conditional:
                return visible
        if not scope or qualified:
            return visible
        scope = scope.rpartition(cs.SEPARATOR_DOT)[0]


def _file_declarations(
    node: Node, module_qn: str, imports: ImportProcessor
) -> _FileDeclarations:
    global _last_file_declarations
    root = node
    while root.parent is not None:
        root = root.parent
    if _last_file_declarations is not None and _last_file_declarations[0] == root:
        return _last_file_declarations[1]
    found: _FileDeclarations = {}
    for ordinal, declaration in enumerate(
        _expand(_collect_declarations(root), module_qn, imports)
    ):
        at = (declaration.end_byte, ordinal)
        found.setdefault((declaration.scope, declaration.name), []).append(
            (at, declaration)
        )
    _last_file_declarations = (root, found)
    return found


def _expand(
    items: _Items, module_qn: str, imports: ImportProcessor
) -> Iterator[_Declaration]:
    # A stack keeps deep or cyclic include graphs off the Python call stack.
    seen = {module_qn}
    pending = [(module_qn, item) for item in reversed(items)]
    while pending:
        owner, item = pending.pop()
        if isinstance(item, _Declaration):
            yield item
            continue
        included = imports.cpp_included_file(item.path, owner)
        if included is None or included[0] in seen:
            continue
        target, path = included
        seen.add(target)
        try:
            source = path.read_bytes()
        except OSError:
            continue
        for child in reversed(_header_declarations(source, path)):
            pending.append(
                (
                    target,
                    child._replace(
                        end_byte=item.end_byte,
                        scope=_join(item.scope, child.scope),
                        conditional=item.conditional or child.conditional,
                    ),
                )
            )


# Keyed by the header's content, so an edited header is parsed again by a
# long-lived process whatever its timestamps say.
@functools.lru_cache(maxsize=64)
def _header_declarations(source: bytes, path: Path) -> _Items:
    # Imported here: the loader imports the parsers package this module is in.
    from ...parser_loader import load_parsers

    parsers, _queries = load_parsers()
    if cs.SupportedLanguage.CPP not in parsers:
        return ()
    language = cs.SupportedLanguage.CPP
    tree = parse_with_preproc_recovery(
        parsers[language], grammar_bytes(source, language, path), language
    )
    return _collect_declarations(tree.root_node)


def _include_item(current: Node, conditional: bool) -> _Include | None:
    spec = cpp_utils.cpp_include_spec(current)
    if spec is None or spec[1]:
        return None
    return _Include(
        _namespace_scope(current),
        spec[0],
        current.end_byte,
        conditional,
    )


def _declaration_items(current: Node, conditional: bool) -> list[_Declaration]:
    items: list[_Declaration] = []
    namespace = current.type == cs.TS_NAMESPACE_DEFINITION
    end_byte = current.start_byte if namespace else current.end_byte
    base_scope = _namespace_scope(current)
    for name, target in _declared_names(current):
        scope = base_scope
        # The C++17 spelling `namespace a::b` introduces both names.
        for part in name.split(cs.SEPARATOR_DOUBLE_COLON):
            items.append(
                _Declaration(scope, part, end_byte, conditional, target, namespace)
            )
            scope = _join(scope, part)
    return items


def _collect_declarations(root: Node) -> _Items:
    found: list[_Declaration | _Include] = []
    # Skip class and function bodies. Process the remaining nodes in source
    # order so an include acts at its own position in the translation unit.
    pending = [(root, False)]
    while pending:
        current, conditional = pending.pop()
        if current.type in cs.CPP_PREPROC_IF_TYPES:
            pending.extend(reversed(list(_possible_children(current, conditional))))
            continue
        if current.type == cs.TS_PREPROC_INCLUDE:
            if (include := _include_item(current, conditional)) is not None:
                found.append(include)
            continue
        found.extend(_declaration_items(current, conditional))
        if current.type in _NAMESPACE_SCOPE_CONTAINER_TYPES:
            pending.extend(
                (child, conditional) for child in reversed(current.named_children)
            )
    return tuple(found)


def _possible_children(head: Node, conditional: bool) -> Iterator[tuple[Node, bool]]:
    branch: Node | None = head
    while branch is not None:
        alternative = branch.child_by_field_name(cs.FIELD_ALTERNATIVE)
        taken = _branch_value(branch)
        if taken is not False:
            conditional |= taken is None
            for child in branch.named_children:
                if child != alternative:
                    yield child, conditional
        if taken:
            break
        branch = alternative


def _branch_value(branch: Node) -> bool | None:
    if branch.type == cs.TS_CPP_PREPROC_ELSE or _is_include_guard(branch):
        return True
    condition = branch.child_by_field_name(cs.TS_FIELD_CONDITION)
    while condition is not None and condition.type == cs.TS_PARENTHESIZED_EXPRESSION:
        condition = next(iter(condition.named_children), None)
    if condition is None:
        return None
    try:
        return bool(int(safe_decode_text(condition) or "", 0))
    except ValueError:
        return None


def _is_include_guard(branch: Node) -> bool:
    # `#ifndef NAME` that starts by defining NAME: false only when the file
    # was read before, and each is read once.
    if branch.children[0].type not in cs.CPP_PREPROC_NEGATED_DIRECTIVES:
        return False
    name = branch.child_by_field_name(cs.FIELD_NAME)
    body = [child for child in branch.named_children if child != name]
    first = next((child for child in body if child.type != cs.TS_COMMENT), None)
    if name is None or first is None or first.type not in cs.CPP_PREPROC_DEFINE_TYPES:
        return False
    defined = first.child_by_field_name(cs.FIELD_NAME)
    return defined is not None and defined.text == name.text


def _declared_names(node: Node) -> list[tuple[str, _WrittenName | None]]:
    # The names `node` declares at namespace scope, each with what it aliases
    # (None when it is no alias of a nameable class). A using-directive
    # brings in a whole namespace and declares no name.
    match node.type:
        case cs.CppNodeType.ALIAS_DECLARATION:
            named = node.child_by_field_name(cs.FIELD_NAME)
            target = node.child_by_field_name(cs.FIELD_TYPE)
            if target is not None and target.type == cs.CppNodeType.TYPE_DESCRIPTOR:
                target = target.child_by_field_name(cs.FIELD_TYPE)
            return [(_plain_name(named), _type_name(target))] if named else []
        case cs.CppNodeType.TYPE_DEFINITION:
            target = _type_name(node.child_by_field_name(cs.FIELD_TYPE))
            return _specifier_names(node) + [
                (_plain_name(declarator), target)
                for declarator in node.children_by_field_name(cs.FIELD_DECLARATOR)
                if declarator.type == cs.CppNodeType.TYPE_IDENTIFIER
            ]
        case cs.TS_CPP_USING_DECLARATION:
            if not node.named_child_count or any(
                child.type == cs.CPP_KEYWORD_NAMESPACE for child in node.children
            ):
                return []
            written = _written_name(node.named_children[-1])
            return [(written.parts[-1], written)] if written else []
        case _ if node.type in _NAMESPACE_DECLARATION_TYPES:
            named = node.child_by_field_name(cs.FIELD_NAME)
            if named is None:
                return []
            name = _plain_name(named)
            return [(name, None)] if name else []
        case _:
            return _specifier_names(node)


def _specifier_names(node: Node) -> list[tuple[str, _WrittenName | None]]:
    # The class, struct, union or enum `node` declares, alone or as the type
    # of a declaration: `class X {};`, `class X;`, `struct X {} x;`.
    specifier: Node | None = node
    if node.type in _SPECIFIER_HOLDER_TYPES:
        specifier = node.child_by_field_name(cs.FIELD_TYPE)
    if specifier is None or specifier.type not in cs.CPP_COMPOUND_TYPES:
        return []
    named = specifier.child_by_field_name(cs.FIELD_NAME)
    # `class Outer::Inner {}` declares nothing in the namespace it sits in.
    if named is None or named.type != cs.CppNodeType.TYPE_IDENTIFIER:
        return []
    return [(_plain_name(named), None)]


def _type_name(node: Node | None) -> _WrittenName | None:
    if node is None or node.type not in _TYPE_NAME_TYPES:
        return None
    return _written_name(node)
