"""Arity of a C++ or Scala overload and of a call to it (#3048)."""

from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from .. import constants as cs
from ..types_defs import ASTCacheProtocol, FunctionSpanKey, OverloadSignature
from ..utils.qn_markers import natural_qn
from .cpp import utils as cpp_utils
from .cpp.overloads import cpp_overload_signature, cpp_parameter_list
from .utils import safe_decode_text

_CALLS = {
    cs.SupportedLanguage.CPP: (cs.TS_CPP_CALL_EXPRESSION, cs.TS_ARGUMENT_LIST),
    cs.SupportedLanguage.SCALA: (cs.TS_SCALA_CALL_EXPRESSION, cs.TS_ARGUMENTS),
}
_SPREAD = frozenset({"parameter_pack_expansion", "vararg"})
_CPP_DEFS = frozenset(
    {
        cs.CppNodeType.FUNCTION_DEFINITION,
        cs.CppNodeType.FIELD_DECLARATION,
        cs.CppNodeType.DECLARATION,
        cs.CppNodeType.TEMPLATE_DECLARATION,
    }
)
# A declaration under one of these is a member or a local.
_NO_FREE_FUNCTIONS = frozenset(
    {
        cs.CppNodeType.FIELD_DECLARATION_LIST,
        cs.CppNodeType.COMPOUND_STATEMENT,
    }
)


class Arity(NamedTuple):
    required: int
    maximum: int | None
    # False for a C++ function that `f<int>()` cannot call.
    template: bool = True

    def accepts(self, count: int) -> bool:
        return self.required <= count and (
            self.maximum is None or count <= self.maximum
        )


def call_arity(node: Node, language: cs.SupportedLanguage) -> int | None:
    shape = _CALLS.get(language)
    if not shape or node.type != shape[0]:
        return None
    function = node.child_by_field_name(cs.TS_FIELD_FUNCTION)
    if function is not None and function.type == shape[0]:
        return None
    args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.type != shape[1] or args.has_error:
        return None
    count = 0
    for child in args.named_children:
        if child.type in _SPREAD:
            return None
        if cs.AST_FP_COMMENT_SUBSTRING not in child.type:
            count += 1
    return count


def _cpp_arity(params: Node) -> Arity | None:
    required = total = 0
    variadic = False
    for param in params.children:
        if param.type in (
            cs.LANG_ELLIPSIS,
            cs.CppNodeType.VARIADIC_PARAMETER_DECLARATION,
        ):
            variadic = True
        elif param.type == cs.CppNodeType.PARAMETER_DECLARATION:
            if safe_decode_text(param) == "void":
                continue
            total += 1
            required += 1
        elif param.type == cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION:
            total += 1
        elif param.is_named and cs.AST_FP_COMMENT_SUBSTRING not in param.type:
            return None
    return Arity(required, None if variadic else total)


def _scala_arity(params: Node) -> Arity | None:
    required = total = 0
    variadic = False
    for param in params.named_children:
        if cs.AST_FP_COMMENT_SUBSTRING in param.type:
            continue
        if param.type != cs.TS_SCALA_PARAMETER:
            return None
        annotation = param.child_by_field_name(cs.FIELD_TYPE)
        if annotation and annotation.type == cs.TS_SCALA_REPEATED_PARAMETER_TYPE:
            variadic = True
            continue
        total += 1
        if param.child_by_field_name("default_value") is None:
            required += 1
    return Arity(required, None if variadic else total)


def _at(
    root: Node,
    language: cs.SupportedLanguage,
    line: int,
    col: int,
    signature: OverloadSignature | None,
) -> Arity | None:
    # At the start of a Scala definition, a zero-width range can return
    # the enclosing template body. Read the first byte of the declaration.
    point = (line - 1, col)
    node: Node | None = root.descendant_for_point_range(point, (line - 1, col + 1))
    while node is not None and node.start_point == point:
        if language == cs.SupportedLanguage.CPP and node.type in _CPP_DEFS:
            if signature and signature != cpp_overload_signature(node):
                return None
            return _declared_cpp_arity(node)
        if (
            language == cs.SupportedLanguage.SCALA
            and node.type in cs.SPEC_SCALA_FUNCTION_TYPES
        ):
            # The inner call f(a) of f(a)(b) supplies the first list.
            return _read_arity(
                node.child_by_field_name(cs.FIELD_PARAMETERS), _scala_arity
            )
        node = node.parent
    return None


def _declared_cpp_arity(node: Node) -> Arity | None:
    params = cpp_parameter_list(node)
    arity = _read_arity(params, _cpp_arity)
    template = cs.CppNodeType.TEMPLATE_DECLARATION in (
        node.type,
        node.parent and node.parent.type,
    )
    return arity and arity._replace(template=template or _takes_auto(params))


def _takes_auto(params: Node | None) -> bool:
    """Whether a parameter's own type is `auto`, which makes a template of its
    function without a `template<...>` in front."""
    return any(
        (written := param.child_by_field_name(cs.FIELD_TYPE))
        and written.type == cs.TS_CPP_PLACEHOLDER_TYPE
        for param in (params.named_children if params else ())
    )


def _read_arity(
    params: Node | None, read: Callable[[Node], Arity | None]
) -> Arity | None:
    return read(params) if params and not params.has_error else None


def _header_arity(
    root: Node, module: str, qn: str, signature: OverloadSignature
) -> Arity | None:
    # A stored C++ member can have its out-of-line definition's line
    # under its header's module. Recover the in-class declaration by
    # owner and signature when that point no longer names the member.
    owner, _, name = natural_qn(qn).rpartition(cs.SEPARATOR_DOT)
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == cs.CppNodeType.FIELD_DECLARATION_LIST:
            if arity := _member_arity(node, name, signature):
                return arity
        elif node.type not in _CPP_DEFS and _may_hold(node, module, owner):
            stack.extend(node.named_children)
    return None


def _member_arity(
    class_body: Node, name: str, signature: OverloadSignature
) -> Arity | None:
    for child in class_body.named_children:
        if (
            child.type in _CPP_DEFS
            and cpp_utils.extract_function_name(child) == name
            and cpp_overload_signature(child) == signature
            and (arity := _declared_cpp_arity(child))
        ):
            return arity
    return None


def _may_hold(node: Node, module: str, owner: str) -> bool:
    # Any node but a class other than `owner`.
    if node.type not in cs.CPP_CLASS_TYPES:
        return True
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    leaf = cpp_utils.type_name_text(name_node) if name_node else None
    return bool(leaf) and cpp_utils.build_qualified_name(node, module, leaf) == owner


def default_minimums(root: Node) -> dict[tuple[str, int | None], int]:
    """The fewest arguments each C++ free function with a default needs.

    A default is written on the declaration, which has no node of its own once
    the function is defined. Keyed by the function's path inside the file and
    the most arguments it takes.
    """
    found: dict[tuple[str, int | None], int] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type != cs.CppNodeType.DECLARATION:
            if node.type not in _NO_FREE_FUNCTIONS:
                stack.extend(node.named_children)
            continue
        params = cpp_parameter_list(node)
        if params is None or all(
            param.type != cs.CppNodeType.OPTIONAL_PARAMETER_DECLARATION
            for param in params.named_children
        ):
            continue
        name = cpp_utils.extract_function_name(node)
        if name and (arity := _cpp_arity(params)):
            path = (*cpp_utils.extract_namespace_path(node), name)
            key = cs.SEPARATOR_DOT.join(path), arity.maximum
            found[key] = min(arity.required, found.get(key, arity.required))
    return found


def declared_arity(
    qn: str,
    signature: OverloadSignature | None,
    spans: Collection[FunctionSpanKey],
    paths: Mapping[str, Path],
    cache: ASTCacheProtocol,
) -> Arity | None:
    # A C++ out-of-line body and the header's declaration share a qn.
    # Only the declaration may spell a default, so use the lowest minimum.
    found: Arity | None = None
    for module, line, col in spans:
        path = paths.get(module)
        if not path or not (entry := cache.load(path)):
            continue
        arity = _at(*entry, line, col, signature)
        if arity is None and signature and entry[1] == cs.SupportedLanguage.CPP:
            arity = _header_arity(entry[0], module, qn, signature)
        if arity is None:
            continue
        if found is not None and found.maximum != arity.maximum:
            return None
        if found is None or arity.required < found.required:
            found = arity
    return found
