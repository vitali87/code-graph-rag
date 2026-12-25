from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from functools import cache, lru_cache
from typing import TYPE_CHECKING

from tree_sitter import QueryCursor

from ... import constants as cs
from ...constants import (
    CHAR_COMMA,
    SEPARATOR_DOT,
    TS_FIELD_FUNCTION,
    TS_FIELD_OBJECT,
    TS_PY_ATTRIBUTE,
    TS_PY_CALL,
    TS_PY_IDENTIFIER,
)
from ...types_defs import FunctionRegistryTrieProtocol, NodeType
from ..utils import (
    PythonStarRules,
    follow_reexports,
    get_cached_query,
    safe_decode_text,
    sorted_captures,
)

if TYPE_CHECKING:
    from tree_sitter import Language, Node

    from ..import_processor import ImportProcessor
    from ..python_runtime_exports import PythonRuntimeExports, RuntimeBindingValue

_LITERAL_RECEIVER_START = re.compile("(?:[rRbBuUfF]{1,2})?[\"']|[\\[{(0-9]")


def python_literal_type(
    node: Node, types: Mapping[str, str] = cs.PY_LITERAL_BUILTIN_TYPES
) -> str | None:
    """The builtin a literal node evaluates to, or None for any other node.

    A string is `bytes` when its prefix says so (`b"x"`, `rb'x'`); a
    concatenation takes its first part's. Parentheses and a sign on a number
    keep its type (`(1)`, `-1`, `(-1)`; bot review on PR #2912).
    """
    if node.type == cs.TS_PY_PARENTHESIZED_EXPRESSION:
        inner = node.named_children
        return python_literal_type(inner[0], types) if len(inner) == 1 else None
    if node.type == cs.TS_PY_UNARY_OPERATOR:
        operand = node.child_by_field_name(cs.TS_FIELD_ARGUMENT)
        builtin = None if operand is None else python_literal_type(operand, types)
        return builtin if builtin in (cs.PY_TYPE_INT, cs.PY_TYPE_FLOAT) else None
    builtin = types.get(node.type)
    if builtin != cs.PY_TYPE_STR:
        return builtin
    return _string_literal_type(node)


def _string_literal_type(node: Node) -> str:
    """`bytes` when the string's prefix (a concatenation's first part's) says
    so, else `str`."""
    first = (
        node.named_children[0]
        if node.type == cs.TS_PY_CONCATENATED_STRING and node.named_children
        else node
    )
    start = first.children[0] if first.children else None
    prefix = (
        start.text.decode(cs.ENCODING_UTF8, errors="replace")
        if start is not None and start.type == "string_start" and start.text
        else ""
    )
    return cs.PY_TYPE_BYTES if "b" in prefix.lower() else cs.PY_TYPE_STR


def module_binds_name(
    module_qn: str,
    name: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
) -> bool:
    """Whether a module binds `name` itself, by an import or a definition, so
    the name there is that binding and not a builtin it shadows
    (`from lib import Bag as dict`; Greptile, PR #2912)."""
    return (
        name in import_processor.import_mapping.get(module_qn, {})
        or f"{module_qn}{SEPARATOR_DOT}{name}" in function_registry
    )


def unshadowed_literal_type(
    node: Node,
    module_qn: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
) -> str | None:
    """The builtin a literal node evaluates to, unless the module binds that
    builtin's name itself.

    The type map holds a name, and a name the module binds is read as the
    binding: under `from lib import Bag as dict`, typing `d = {}` as `dict`
    made `d.get` an exact `Bag.get`. Such a literal types nothing, as before
    literals were typed (CodeRabbit, PR #2912).
    """
    builtin = python_literal_type(node)
    if builtin is None or module_binds_name(
        module_qn, builtin, import_processor, function_registry
    ):
        return None
    return builtin


@lru_cache(maxsize=4096)
def python_literal_text_type(text: str) -> str | None:
    """The builtin a receiver written as a literal evaluates to.

    A call reaches resolution as text (`"-".join`, `{}.get`), so the
    receiver is parsed back; only text that can open a literal is.
    """
    if not _LITERAL_RECEIVER_START.match(text):
        return None
    # Local import: parser_loader pulls in the language grammars.
    from ...parser_loader import load_parsers

    parsers, _ = load_parsers()
    parser = parsers.get(cs.SupportedLanguage.PYTHON)
    if parser is None:
        return None
    root = parser.parse(text.encode(cs.ENCODING_UTF8)).root_node
    if root.has_error or len(root.named_children) != 1:
        return None
    statement = root.named_children[0]
    if (
        statement.type != cs.TS_PY_EXPRESSION_STATEMENT
        or len(statement.named_children) != 1
    ):
        return None
    return python_literal_type(
        statement.named_children[0], cs.PY_RECEIVER_LITERAL_TYPES
    )


def call_head(node: Node) -> Node | None:
    """The identifier a call's callee starts with: `Thing` for `Thing()`,
    `pkg` for `pkg.make()`, None for anything else. A scope that binds
    that name itself calls its own binding, not the module's."""
    if node.type != TS_PY_CALL:
        return None
    head = node.child_by_field_name(TS_FIELD_FUNCTION)
    while head is not None and head.type == TS_PY_ATTRIBUTE:
        head = head.child_by_field_name(TS_FIELD_OBJECT)
    return head if head is not None and head.type == TS_PY_IDENTIFIER else None


def split_top_level(inner: str, separator: str = CHAR_COMMA) -> list[str]:
    """Split `A, dict[str, B], C` on the separators outside any brackets --
    the commas between positions, or the `|` between union members, which a
    plain `str.split` would also find INSIDE `tuple[Widget | None, Banner]`."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in inner:
        if char in "[(":
            depth += 1
        elif char in "])":
            depth = max(0, depth - 1)
        if char == separator and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def resolve_dotted_class(
    path: str,
    module_qn: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    own_class_rebinds: bool = False,
) -> str | None:
    """The indexed class a dotted path names from `module_qn`, else None.

    `pkg.Client`, `pkg._client.Client` and `Outer.Inner` start with a name
    the module binds (an import, or a class of its own); the rest is looked
    up under what that name refers to, following the package's re-exports
    (`pkg/__init__.py`'s `from ._client import Client`). A path into a module
    outside the project (`pd.DataFrame`) names no indexed class.
    `own_class_rebinds`: the module's own class of that name is defined
    after the import and rebinds it, so only the class is looked in.
    """
    head, _, rest = path.partition(SEPARATOR_DOT)
    if not rest:
        return None
    import_mapping = import_processor.import_mapping
    own_class = f"{module_qn}{SEPARATOR_DOT}{head}"
    pkg_roots = import_processor.python_dotted_package_roots.get(module_qn)
    bases = (
        [own_class]
        if own_class_rebinds
        else dotted_head_bases(
            head, module_qn, import_mapping.get(module_qn, {}), pkg_roots
        )
    )
    for base in bases:
        qn = follow_reexports(
            f"{base}{SEPARATOR_DOT}{rest}",
            import_mapping,
            function_registry,
            import_processor.python_star_rules,
        )
        if function_registry.get(qn) == NodeType.CLASS:
            return qn
    return None


def dotted_head_bases(
    head: str,
    module_qn: str,
    import_map: dict[str, str],
    pkg_roots: Mapping[str, str] | None = None,
) -> Iterator[str]:
    """What the first name of a dotted path can refer to, most specific first.

    `import pkg._client` binds `pkg` to the package root even though the
    import map records `pkg -> <project>.pkg._client`, so when `pkg_roots`
    knows the package root for an unaliased dotted import it is used directly
    rather than the child submodule (CodeRabbit, PR #4032).
    """
    if target := import_map.get(head):
        if pkg_roots and (root := pkg_roots.get(head)):
            yield root
        else:
            yield target
            parts = target.split(SEPARATOR_DOT)
            for end in range(len(parts) - 1, 0, -1):
                if parts[end - 1] == head:
                    yield SEPARATOR_DOT.join(parts[:end])
    yield f"{module_qn}{SEPARATOR_DOT}{head}"


def resolve_class_name(
    class_name: str,
    module_qn: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    require_registered: bool = False,
    kinds: frozenset[NodeType] | None = None,
    lexical_scope_qn: str | None = None,
) -> str | None:
    """The class qn `class_name` names from `module_qn`: import map first, then
    the module and its enclosing packages, then the registry's name search.

    `kinds` limits the two registry tiers to those node kinds. The name
    search matches any registered node whose last segment is the name, so
    without it a same-named method or property answers for a type.
    `lexical_scope_qn` is the enclosing class scope of a Python nested class
    definition, checked before imports, module bindings and wildcard imports.
    """
    if lexical_scope_qn is not None:
        lexical_qn = f"{lexical_scope_qn}{SEPARATOR_DOT}{class_name}"
        if _is_wanted_kind(lexical_qn, function_registry, kinds):
            return lexical_qn
    # `is not None`, not truthiness: an import-map entry can be the empty
    # string (a relative JS specifier that climbs to the root), and the
    # original returned it as the answer rather than falling through.
    mapped = _import_mapped_class(
        class_name, module_qn, import_processor, function_registry, require_registered
    )
    if mapped is not None:
        return mapped
    local = _class_in_module_or_enclosing_package(
        class_name, module_qn, function_registry, kinds
    )
    if local is not None:
        return local
    star_handled, star_class = _star_imported_class(
        class_name, module_qn, import_processor, function_registry, kinds
    )
    if star_handled:
        if star_class is not None:
            return star_class
        return _class_by_simple_name(
            class_name, module_qn, function_registry, kinds, same_module_only=True
        )
    return _class_by_simple_name(class_name, module_qn, function_registry, kinds)


def _is_wanted_kind(
    qualified_name: str,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None,
) -> bool:
    if kinds is None:
        return qualified_name in function_registry
    return function_registry.get(qualified_name) in kinds


def _import_mapped_class(
    class_name: str,
    module_qn: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    require_registered: bool,
) -> str | None:
    import_map = import_processor.import_mapping.get(module_qn)
    if not import_map or class_name not in import_map:
        return None
    mapped = import_map[class_name]
    # C++ include entries map header STEMS to MODULE qns; when the
    # stem coincides with a class name (Directive.h defining class
    # Directive, the dominant C++ layout) the map answer is a module,
    # not a class. Callers that need a real registered node (call
    # attribution in Pass 3) must fall through to the registry-backed
    # steps below (issue #652: 11k phantom callers on souffle).
    if require_registered and function_registry.get(mapped) is None:
        return None
    return mapped


def _star_imported_class(
    class_name: str,
    module_qn: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None = None,
) -> tuple[bool, str | None]:
    """Resolve a class a Python `from mod import *` binds in `module_qn`.

    The import map records a star import under a `*` key, so the explicit
    name lookup above never sees it and the project-wide name fallback picked
    a same-named class from an unrelated module (issue #4292). Returns
    `(handled, class_qn)`: once `module_qn` has a wildcard import, its star
    bindings decide the answer, so a name that no star binds (excluded by
    `__all__`, private, or outside the registry) cannot fall through to the
    project-wide guess.
    """
    if SEPARATOR_DOT in class_name:
        return False, None
    path = getattr(import_processor, "module_qn_to_file_path", {}).get(module_qn)
    import_map = import_processor.import_mapping.get(module_qn)
    python_modules = getattr(import_processor, "python_runtime_exports", {})
    is_python = (path is not None and path.suffix in cs.PY_EXTENSIONS) or (
        module_qn in python_modules
    )
    if not is_python or not import_map:
        return False, None
    python_stars = import_processor.python_star_rules
    reexport_stars = getattr(
        import_processor, "python_runtime_star_rules", python_stars
    )
    order = python_stars.binding_order.get(module_qn)
    keys = reversed(order) if order is not None else reversed(tuple(import_map))
    has_wildcard = False
    for key in keys:
        if key.startswith(cs.GLOB_ALL):
            has_wildcard = True
            break
    runtime_states = getattr(reexport_stars, "runtime_exports", None)
    if runtime_states is not None:
        runtime_state = runtime_states.get(module_qn)
        if runtime_state is not None:
            # Runtime bindings exclude imports that do not execute, such as a
            # wildcard under `if TYPE_CHECKING:`. A source module that is not
            # indexed yet may still bind the name, so defer when it could
            # shadow the final binding, without letting an earlier unknown
            # wildcard block a later local binding.
            if any(
                _runtime_star_needs_deferral(
                    path,
                    class_name,
                    runtime_states,
                    reexport_stars,
                    import_processor.import_mapping,
                    function_registry,
                    frozenset((module_qn,)),
                )
                for path in runtime_state.paths
            ):
                return has_wildcard, None
            base_qn = f"{module_qn}{SEPARATOR_DOT}{class_name}"
            candidate = follow_reexports(
                base_qn,
                import_processor.import_mapping,
                function_registry,
                reexport_stars,
            )
            if candidate == base_qn or candidate not in function_registry:
                return has_wildcard, None
            node_type = function_registry.get(candidate)
            if node_type is not None and (
                node_type in kinds if kinds is not None else node_type == NodeType.CLASS
            ):
                return has_wildcard, candidate
            return has_wildcard, None
    for key in keys:
        source = import_map.get(key)
        if source is None or not key.startswith(cs.GLOB_ALL):
            continue
        if not _star_import_exports(source, class_name, python_stars.exports):
            continue
        source_qn = f"{source}{SEPARATOR_DOT}{class_name}"
        candidate = follow_reexports(
            source_qn,
            import_processor.import_mapping,
            function_registry,
            reexport_stars,
        )
        if candidate == source_qn and candidate not in function_registry:
            continue
        if candidate not in function_registry:
            return True, None
        node_type = function_registry.get(candidate)
        if node_type is not None and (
            node_type in kinds if kinds is not None else node_type == NodeType.CLASS
        ):
            return True, candidate
        return True, None
    return has_wildcard, None


def _runtime_star_needs_deferral(
    path: Mapping[str, RuntimeBindingValue],
    class_name: str,
    runtime_states: Mapping[str, PythonRuntimeExports],
    reexport_stars: PythonStarRules,
    import_mapping: dict[str, dict[str, str]],
    function_registry: FunctionRegistryTrieProtocol,
    visiting: frozenset[str] = frozenset(),
    seen_bindings: frozenset[int] = frozenset(),
) -> bool:
    """Whether an unindexed wildcard could still shadow the path's binding."""
    for key, value in reversed(tuple(path.items())):
        if key == class_name:
            if isinstance(value, str):
                return False
            if id(value) in seen_bindings:
                return False
            return _runtime_star_needs_deferral(
                dict(value.snapshot),
                value.name,
                runtime_states,
                reexport_stars,
                import_mapping,
                function_registry,
                visiting,
                seen_bindings | {id(value)},
            )
        if not key.startswith(cs.GLOB_ALL):
            continue
        if not isinstance(value, str):
            return True
        if value not in runtime_states:
            if _star_import_exports(value, class_name, reexport_stars.exports):
                return True
            continue
        if not _star_import_exports(value, class_name, reexport_stars.exports):
            continue
        if value not in visiting:
            source_state = runtime_states.get(value)
            if source_state is not None and any(
                _runtime_star_needs_deferral(
                    source_path,
                    class_name,
                    runtime_states,
                    reexport_stars,
                    import_mapping,
                    function_registry,
                    visiting | {value},
                    seen_bindings,
                )
                for source_path in source_state.paths
            ):
                return True
        candidate = follow_reexports(
            f"{value}{SEPARATOR_DOT}{class_name}",
            import_mapping,
            function_registry,
            reexport_stars,
        )
        if candidate in function_registry:
            return False
    return False


def _star_import_exports(
    source: str, class_name: str, exports: Mapping[str, frozenset[str]]
) -> bool:
    if (listed := exports.get(source)) is not None:
        return class_name in listed
    return not class_name.startswith(cs.PY_PRIVATE_PREFIX)


def _class_in_module_or_enclosing_package(
    class_name: str,
    module_qn: str,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None = None,
) -> str | None:
    same_module_qn = f"{module_qn}.{class_name}"
    if _is_wanted_kind(same_module_qn, function_registry, kinds):
        return same_module_qn
    module_parts = module_qn.split(SEPARATOR_DOT)
    for i in range(len(module_parts) - 1, 0, -1):
        parent_module = SEPARATOR_DOT.join(module_parts[:i])
        potential_qn = f"{parent_module}.{class_name}"
        if _is_wanted_kind(potential_qn, function_registry, kinds):
            return potential_qn
    return None


def _class_by_simple_name(
    class_name: str,
    module_qn: str,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None = None,
    same_module_only: bool = False,
) -> str | None:
    matches = [
        match
        for match in function_registry.find_ending_with(class_name)
        if kinds is None or function_registry.get(match) in kinds
    ]
    # Among same-named candidates in different files (gson's per-factory nested
    # `Adapter`), prefer one nested in the CURRENT module: a sibling/enclosing
    # nested class shadows a same-named class elsewhere, so `class Sub extends
    # Adapter` binds to its own file's Adapter, not another file's that merely
    # sorts first. Fall back to the first full-segment match otherwise. A
    # dotted name (`Outer.Inner`, a nested type through its outer) matches on
    # its whole segment sequence; `class_name in parts` could never match it
    # and left every such base unresolved (CodeRabbit, #1770).
    wanted = class_name.split(SEPARATOR_DOT)
    module_prefix = f"{module_qn}{SEPARATOR_DOT}"
    same_module = [
        match
        for match in matches
        if match.startswith(module_prefix) and _ends_with_segments(match, wanted)
    ]
    if same_module:
        return str(min(same_module, key=len))
    if same_module_only:
        return None
    for match in matches:
        if _ends_with_segments(match, wanted):
            return str(match)
    return None


def _ends_with_segments(qualified_name: str, wanted: list[str]) -> bool:
    """Whether the last `len(wanted)` dotted segments of `qualified_name` are
    exactly `wanted`: a full-segment match, one segment or several."""
    parts = qualified_name.split(SEPARATOR_DOT)
    return len(parts) >= len(wanted) and parts[-len(wanted) :] == wanted


def external_stdlib_base_method_names(parent_qns: list[str]) -> frozenset[str]:
    # Method names defined by any EXTERNAL stdlib base among a class's parents
    # (`textwrap.TextWrapper` -> its full attribute set). A subclass method with
    # one of these names overrides the stdlib base and is invoked by the base's
    # machinery (click's `_wrap_chunks` via textwrap's `wrap()`), so callers mark
    # it as an external-override reachability root. Only stdlib modules are
    # imported (sys.stdlib_module_names gate): importing them is side-effect-safe
    # and requires no third-party environment.
    names: set[str] = set()
    for parent_qn in parent_qns:
        if (base := _stdlib_class(parent_qn)) is not None:
            names.update(dir(base))
    return frozenset(names)


@cache
def external_class_members(qualified_name: str) -> frozenset[str] | None:
    """Every attribute name an external class has, when this process can
    know it: a builtin (`Exception`, `dict`) or a stdlib class. None for
    any other class, a third-party one, whose members are unknown."""
    import builtins

    if SEPARATOR_DOT not in qualified_name:
        base = getattr(builtins, qualified_name, None)
    else:
        base = _stdlib_class(qualified_name)
    return frozenset(dir(base)) if isinstance(base, type) else None


def _stdlib_class(qualified_name: str) -> type | None:
    import importlib
    import sys

    module_path, _, class_name = qualified_name.rpartition(SEPARATOR_DOT)
    if not module_path or not class_name:
        return None
    if module_path.split(SEPARATOR_DOT, 1)[0] not in sys.stdlib_module_names:
        return None
    try:
        module = importlib.import_module(module_path)
        base = getattr(module, class_name, None)
    except Exception:
        # Broad on purpose: importing a stdlib module executes its
        # module-level code, which can raise arbitrary platform-specific
        # errors; the parser must degrade to "no external base info"
        # rather than crash the indexing run.
        return None
    return base if isinstance(base, type) else None


def _target_binds_name(target: Node, name: str) -> bool:
    stack = [target]
    while stack:
        node = stack.pop()
        if node.type in (cs.TS_PY_ATTRIBUTE, cs.TS_PY_SUBSCRIPT):
            continue
        if node.type == cs.TS_PY_IDENTIFIER and safe_decode_text(node) == name:
            return True
        stack.extend(node.named_children)
    return False


def module_assigns_name(root_node: Node, name: str) -> bool:
    """Whether a module-scope assignment or type alias rebinds `name`."""
    stack = list(root_node.named_children)
    while stack:
        node = stack.pop()
        node_type = node.type
        if node_type in (
            cs.TS_PY_CLASS_DEFINITION,
            cs.TS_PY_FUNCTION_DEFINITION,
            cs.TS_PY_LAMBDA,
        ):
            continue
        if node_type in (cs.TS_PY_ASSIGNMENT, "type_alias_statement"):
            left = node.child_by_field_name(cs.TS_FIELD_LEFT)
            if left is not None and _target_binds_name(left, name):
                return True
            if node_type == cs.TS_PY_ASSIGNMENT and (
                right := node.child_by_field_name(cs.TS_FIELD_RIGHT)
            ):
                stack.append(right)
            continue
        stack.extend(node.named_children)
    return False


def class_object_target(
    annotation: str,
    imports: Mapping[str, str],
    *,
    is_defined: Callable[[str], bool] | None = None,
) -> str | None:
    """The class held by a `type[T]` parameter, resolving typing aliases."""
    wrapper, _, args = annotation.partition("[")
    if not args.endswith("]"):
        return None
    head, dot, tail = wrapper.strip().partition(SEPARATOR_DOT)
    if is_defined is not None and is_defined(head):
        return None
    resolved = imports.get(head, head) + dot + tail
    if resolved == "Type" and not any(
        target in cs.PY_OVERLOAD_MODULES
        for key, target in imports.items()
        if key.startswith("*")
    ):
        return None
    if resolved not in cs.PY_CLASS_OBJECT_QNS:
        return None
    target = args[:-1].strip().strip(cs.PY_ANNOTATION_QUOTES)
    return (
        target
        if all(part.isidentifier() for part in target.split(SEPARATOR_DOT))
        else None
    )


def reduce_optional_annotation(text: str) -> str:
    """`T` for an annotation that says "a T or None": `Optional[T]`,
    `typing.Optional[T]`, `Union[T, None]`, `T | None`, any of them quoted as
    a forward reference. Anything else (a container, a union of two classes)
    keeps its text, so the type readers downstream see what they did before.
    """
    current = text.strip()
    while (reduced := _reduce_optional_once(current)) != current:
        current = reduced
    return current


def _reduce_optional_once(text: str) -> str:
    text = text.strip().strip(cs.PY_ANNOTATION_QUOTES).strip()
    members = split_top_level(text, cs.PY_UNION_SEPARATOR)
    if len(members) == 1:
        if optional := re.match(cs.PY_OPTIONAL_PATTERN, text):
            return optional.group("inner")
        union = re.match("^(?:typing\\.)?Union\\[(?P<inner>.+)\\]$", text)
        if union is None:
            return text
        members = split_top_level(union.group("inner"))
    non_none = [member for member in members if member and member != cs.PY_NONE]
    return non_none[0] if len(non_none) == 1 else text


def annotation_text(type_node: Node) -> str | None:
    """An annotation's text, read through any `Annotated[T, ...]` to `T`.

    `Annotated[T, metadata]` is `T` to a type checker (PEP 593), so the name
    it annotates has type `T`. A quoted `T` (FastAPI's
    `Annotated["APIRouter", Doc(...)]`) is read unquoted (issue #2873).
    """
    subject = type_node
    while (inner := _annotated_subject(subject)) is not None:
        subject = inner
    if subject is type_node:
        return safe_decode_text(type_node)
    subject = _type_expression(subject)
    if subject.type == cs.TS_PY_STRING:
        content = next(
            (c for c in subject.named_children if c.type == cs.TS_PY_STRING_CONTENT),
            None,
        )
        return safe_decode_text(content)
    return safe_decode_text(subject)


def _type_expression(node: Node) -> Node:
    # A `type` node wraps the one expression it spells.
    if node.type == cs.TS_PY_TYPE and node.named_child_count == 1:
        return node.named_children[0]
    return node


def _annotated_subject(node: Node) -> Node | None:
    # The first argument of an `Annotated[...]`, else None. A bare head parses
    # as a `generic_type`, a dotted one (`typing.Annotated`) as a `subscript`.
    node = _type_expression(node)
    if node.type == cs.TS_PY_GENERIC_TYPE:
        head = node.named_children[0] if node.named_children else None
        parameters = next(
            (c for c in node.named_children if c.type == cs.TS_PY_TYPE_PARAMETER),
            None,
        )
        arguments = parameters.named_children if parameters is not None else []
    elif node.type == cs.TS_PY_SUBSCRIPT:
        head = node.child_by_field_name(cs.FIELD_VALUE)
        arguments = node.children_by_field_name(cs.TS_PY_FIELD_SUBSCRIPT)
    else:
        return None
    if not arguments or safe_decode_text(head) not in cs.PY_ANNOTATED_NAMES:
        return None
    return arguments[0]


def unrun_annotation_spans(
    caller_node: Node, language: Language
) -> list[tuple[int, int]]:
    """The byte spans of annotations inside `caller_node` that do not run
    when the caller is called (issue #2873).

    The caller's own parameter and return annotations run once, when its
    `def` does, in the enclosing scope, which is where a call in them is
    recorded. A local variable's annotation never runs at all. A nested
    `def`'s signature and a class body's annotations do run inside the
    caller, so they are not listed. Read from the caller's own fields and
    one query, never by walking up from each call: `Node.parent` itself
    walks down from the root, so a per-call ancestor walk is quadratic on a
    deep file.
    """
    spans: list[tuple[int, int]] = []
    if (parameters := caller_node.child_by_field_name(cs.FIELD_PARAMETERS)) is not None:
        for parameter in parameters.named_children:
            if parameter.type in (
                cs.TS_PY_TYPED_PARAMETER,
                cs.TS_PY_TYPED_DEFAULT_PARAMETER,
            ) and (annotation := parameter.child_by_field_name(cs.TS_FIELD_TYPE)):
                spans.append((annotation.start_byte, annotation.end_byte))
    if (returns := caller_node.child_by_field_name(cs.FIELD_RETURN_TYPE)) is not None:
        spans.append((returns.start_byte, returns.end_byte))
    if (body := caller_node.child_by_field_name(cs.FIELD_BODY)) is not None:
        cursor = QueryCursor(
            get_cached_query(language, cs.PY_ANNOTATED_ASSIGNMENT_QUERY)
        )
        captures = sorted_captures(cursor, body)
        for annotation in captures.get(cs.CAPTURE_PY_ANNOTATION, []):
            if (
                annotation.parent is not None
                and _nearest_scope_type(annotation.parent)
                == cs.TS_PY_FUNCTION_DEFINITION
            ):
                spans.append((annotation.start_byte, annotation.end_byte))
    return spans


def _nearest_scope_type(node: Node) -> str | None:
    scope = node.parent
    while scope is not None and scope.type not in (
        cs.TS_PY_FUNCTION_DEFINITION,
        cs.TS_PY_CLASS_DEFINITION,
    ):
        scope = scope.parent
    return scope.type if scope is not None else None
