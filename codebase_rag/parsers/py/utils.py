from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from functools import cache, lru_cache
from typing import TYPE_CHECKING, NamedTuple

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
from ..param_slots import is_comment_node
from ..utils import (
    _latest_first,
    _star_binds,
    follow_reexports,
    get_cached_query,
    safe_decode_text,
    sorted_captures,
)

if TYPE_CHECKING:
    from tree_sitter import Language, Node

    from ..import_processor import ImportProcessor

# What a name a star import binds may be, for a caller that names no kinds.
_PYTHON_CLASS_KINDS = frozenset({NodeType.CLASS})
_LITERAL_RECEIVER_START = re.compile("(?:[rRbBuUfF]{1,2})?[\"']|[\\[{(0-9]")


class AssignmentScope(NamedTuple):
    """The class or module whose `self.x = ...` writes were read, by its place.

    A key with its node would keep the whole syntax tree alive for as long as
    the answer. A module of one class can span the same bytes as that class, so
    the kind of node is part of the key."""

    module_qn: str
    node_type: str
    start_byte: int
    end_byte: int


def assignment_scope(node: Node, module_qn: str) -> AssignmentScope:
    return AssignmentScope(module_qn, node.type, node.start_byte, node.end_byte)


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


def literal_element_type(node: Node) -> str | None:
    """A literal of like constructors. One unknown element makes the
    whole sequence unsuitable for an exact receiver binding."""
    if node.type not in cs.PY_ITERABLE_LITERALS:
        return None
    element = None
    for child in node.named_children:
        if child.type == cs.TS_COMMENT:
            continue
        constructor = child.child_by_field_name(cs.FIELD_FUNCTION)
        if (
            child.type != cs.TS_PY_CALL
            or constructor is None
            or constructor.type != cs.TS_PY_IDENTIFIER
            or not (name := safe_decode_text(constructor))
            or not name[0].isupper()
            or (element is not None and name != element)
        ):
            return None
        element = name
    return element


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


def annotated_name_qn(spelling: str, import_map: Mapping[str, str]) -> str:
    """The qualified name a dotted name in an annotation stands for, by the
    module's imports; as spelled when it imports none of it.

    `import collections.abc` maps `collections` to `collections.abc`, so the
    segments the import's target ends in are not repeated:
    `collections.abc.Iterator`, not `collections.abc.abc.Iterator`.
    """
    head, *rest = spelling.split(SEPARATOR_DOT)
    if (resolved := import_map.get(head)) is None:
        return spelling
    while rest and resolved.endswith(f"{SEPARATOR_DOT}{rest[0]}"):
        rest = rest[1:]
    return SEPARATOR_DOT.join([resolved, *rest])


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
    bases = (
        [own_class]
        if own_class_rebinds
        else dotted_head_bases(head, module_qn, import_mapping.get(module_qn, {}))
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
    head: str, module_qn: str, import_map: dict[str, str]
) -> Iterator[str]:
    """What the first name of a dotted path can refer to: the module's import
    of it (`import pkg._client` binds `pkg`), then a name of its own."""
    if target := import_map.get(head):
        yield target
    yield f"{module_qn}{SEPARATOR_DOT}{head}"


def resolve_class_name(
    class_name: str,
    module_qn: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    require_registered: bool = False,
    kinds: frozenset[NodeType] | None = None,
) -> str | None:
    """The class qn `class_name` names from `module_qn`: import map first, then
    the module and its enclosing packages, then a Python module's star imports,
    then the registry's name search. A module with star imports gets no
    project-wide guess: a name they do not bind is not another module's class
    (issue #4292).

    `kinds` limits the two registry tiers to those node kinds. The name
    search matches any registered node whose last segment is the name, so
    without it a same-named method or property answers for a type.
    """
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
    stars = (
        python_star_sources(module_qn, import_processor)
        if SEPARATOR_DOT not in class_name
        else []
    )
    if stars and _rebound_by_module(class_name, module_qn, import_processor):
        starred = _runtime_class(
            f"{module_qn}{SEPARATOR_DOT}{class_name}",
            import_processor,
            function_registry,
            kinds,
        )
    else:
        starred = _star_imported_class(
            class_name, stars, import_processor, function_registry, kinds
        )
    return starred or _class_by_simple_name(
        class_name,
        module_qn,
        function_registry,
        kinds,
        same_module_only=bool(stars),
    )


def _is_wanted_type(
    qualified_name: str,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None,
) -> bool:
    # A C++ header `app.h` names its class as the package `app/` would, so a
    # name found must also be one the module's language can write (issue #4316).
    if not function_registry.is_nameable(qualified_name):
        return False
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


def python_star_sources(module_qn: str, import_processor: ImportProcessor) -> list[str]:
    """The modules a Python module star-imports, the last one bound first.

    One imported under `TYPE_CHECKING` alone comes after those that run: it
    can still name an annotation, but takes no name from them.
    """
    import_map = import_processor.import_mapping.get(module_qn)
    if not import_map or not _is_python_module(module_qn, import_processor):
        return []
    order = import_processor.python_star_rules.binding_order.get(module_qn)
    stars = [
        (key, source)
        for key, source in _latest_first(import_map, order)
        if key.startswith(cs.GLOB_ALL)
    ]
    states = getattr(import_processor, "python_runtime_export_states", {})
    if (state := states.get(module_qn)) is not None:
        stars.sort(key=lambda star: not any(star[0] in path for path in state.paths))
    return [source for _key, source in stars]


def _is_python_module(module_qn: str, import_processor: ImportProcessor) -> bool:
    path = getattr(import_processor, "module_qn_to_file_path", {}).get(module_qn)
    if path is not None:
        return path.suffix in cs.PY_EXTENSIONS
    return module_qn in getattr(import_processor, "python_runtime_exports", {})


def _rebound_by_module(
    class_name: str, module_qn: str, import_processor: ImportProcessor
) -> bool:
    """Whether the module binds `class_name` itself (`Alias = Base`), below
    every star import, on each path through it."""
    states = getattr(import_processor, "python_runtime_export_states", {})
    if (state := states.get(module_qn)) is None:
        return False
    return bool(state.paths) and all(
        class_name
        == next(
            (
                key
                for key in reversed(path)
                if key == class_name or key.startswith(cs.GLOB_ALL)
            ),
            None,
        )
        for path in state.paths
    )


def _runtime_class(
    qualified_name: str,
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None,
) -> str | None:
    """The class a module's name ends at once the module has run."""
    found = follow_reexports(
        qualified_name,
        import_processor.import_mapping,
        function_registry,
        import_processor.python_runtime_star_rules,
    )
    wanted = kinds or _PYTHON_CLASS_KINDS
    return found if function_registry.get(found) in wanted else None


def _star_imported_class(
    class_name: str,
    stars: list[str],
    import_processor: ImportProcessor,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None,
) -> str | None:
    """The class the first of `stars` that binds `class_name` gives it, and
    None when that one binds something else or none of them binds it.

    Asked only once every file is parsed: a source not read yet looks like
    one that does not bind the name, as one outside the project does.
    """
    rules = import_processor.python_star_rules
    states = getattr(import_processor, "python_runtime_export_states", {})
    for source in stars:
        binds = _star_binds(source, class_name, rules.exports)
        if binds is False:
            continue
        written = f"{source}{SEPARATOR_DOT}{class_name}"
        found = follow_reexports(
            written,
            import_processor.import_mapping,
            function_registry,
            getattr(import_processor, "python_runtime_star_rules", rules),
        )
        if found in function_registry:
            wanted = kinds or _PYTHON_CLASS_KINDS
            return found if function_registry.get(found) in wanted else None
        # One the source binds some other way (an assignment, one arm of a
        # `try`) is this star's too, and no earlier star's.
        state = states.get(source)
        if binds or found != written or (state and state.may_bind_name(class_name)):
            return None
    return None


def _class_in_module_or_enclosing_package(
    class_name: str,
    module_qn: str,
    function_registry: FunctionRegistryTrieProtocol,
    kinds: frozenset[NodeType] | None = None,
) -> str | None:
    same_module_qn = f"{module_qn}.{class_name}"
    if _is_wanted_type(same_module_qn, function_registry, kinds):
        return same_module_qn
    module_parts = module_qn.split(SEPARATOR_DOT)
    for i in range(len(module_parts) - 1, 0, -1):
        parent_module = SEPARATOR_DOT.join(module_parts[:i])
        potential_qn = f"{parent_module}.{class_name}"
        if _is_wanted_type(potential_qn, function_registry, kinds):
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
        if (kinds is None or function_registry.get(match) in kinds)
        # The search crosses files, so it crosses languages too: a C++ class
        # answered for a Dart receiver's type (issue #4316).
        and function_registry.is_nameable(match)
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


def external_class_may_bind(qualified_name: str, name: str) -> bool:
    """Whether a class the graph holds nothing for may have a member `name`."""
    members = external_class_members(qualified_name)
    return members is None or name in members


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
    return factory_result(annotation, imports, class_only=True, is_defined=is_defined)


def factory_result(
    annotation: str,
    imports: Mapping[str, str],
    *,
    class_only: bool = False,
    is_defined: Callable[[str], bool] | None = None,
) -> str | None:
    """The named result of a class or callable factory, without guessing unions."""
    wrapper, _, args = annotation.partition(cs.PY_ANNOTATION_ARGS_OPEN)
    if not args.endswith("]"):
        return None
    head, dot, tail = wrapper.strip().partition(SEPARATOR_DOT)
    if is_defined is not None and is_defined(head):
        return None
    qualified = imports.get(head, head) + dot + tail
    # Bare Type and Callable need a matching star import. A module-local
    # wrapper of the same name does not say what its instances return.
    if (modules := cs.PY_FACTORY_STAR_MODULES.get(qualified)) and not any(
        target in modules for key, target in imports.items() if key.startswith("*")
    ):
        return None
    if qualified in cs.PY_CLASS_OBJECT_QNS:
        result = args[:-1].strip()
    elif not class_only and qualified in cs.PY_CALLABLE_QNS:
        parts = split_top_level(args[:-1])
        if len(parts) != 2:
            return None
        result = parts[1]
    else:
        return None
    result = result.strip(cs.PY_ANNOTATION_QUOTES)
    return (
        result
        if all(part.isidentifier() for part in result.split(SEPARATOR_DOT))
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
    while arguments := annotated_arguments(subject):
        subject = arguments[0]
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


def annotated_arguments(node: Node) -> list[Node]:
    # The type and metadata of an `Annotated[...]`. A bare head parses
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
        return []
    if not arguments or safe_decode_text(head) not in cs.PY_ANNOTATED_NAMES:
        return []
    return arguments


def comprehension_clauses(caller: Node) -> dict[int, tuple[Node, ...]]:
    """Index what binds names around each call, outermost first, in one
    downward walk: the visible for clauses, and the lambdas it is written in.

    Node.parent searches from the root. Walking up from every receiver
    repeatedly traverses long call chains even outside comprehensions.
    """
    sites: dict[int, tuple[Node, ...]] = {}
    stack: list[tuple[Node, tuple[Node, ...]]] = [(caller, ())]
    while stack:
        node, visible = stack.pop()
        if node.type == cs.TS_PY_FUNCTION_DEFINITION:
            visible = ()
        if visible and node.type == TS_PY_CALL:
            sites[node.id] = visible
        if node.type in cs.PY_COMPREHENSION_TYPES:
            stack.extend(_comprehension_parts(node, visible))
        elif node.type == cs.TS_PY_LAMBDA:
            stack.extend(_lambda_parts(node, visible))
        else:
            stack.extend((child, visible) for child in node.named_children)
    return sites


def _comprehension_parts(
    comprehension: Node, visible: tuple[Node, ...]
) -> Iterator[tuple[Node, tuple[Node, ...]]]:
    """Each part of a comprehension with the bindings it sees.

    The body comes first in the source but runs after every clause. An
    iterable or filter sees only the targets introduced before it.
    """
    body = comprehension.child_by_field_name(cs.FIELD_BODY)
    for child in comprehension.named_children:
        if child == body:
            continue
        yield child, visible
        if child.type == cs.TS_PY_FOR_IN_CLAUSE:
            visible += (child,)
    if body is not None:
        yield body, visible


def _lambda_parts(
    function: Node, visible: tuple[Node, ...]
) -> Iterator[tuple[Node, tuple[Node, ...]]]:
    """A lambda's defaults, which run around it, and its body, which sees its
    parameters over everything it captures."""
    body = function.child_by_field_name(cs.FIELD_BODY)
    for child in function.named_children:
        yield child, (*visible, function) if child == body else visible


def first_parameter(function: Node) -> Node | None:
    """A def's first parameter, past a `# pylint: ...` after the bracket."""
    parameters = function.child_by_field_name(cs.FIELD_PARAMETERS)
    return next(
        (
            parameter
            for parameter in (parameters.named_children if parameters else ())
            if not is_comment_node(parameter)
        ),
        None,
    )


def lambda_parameter(function: Node, name: str) -> Node | None:
    """The parameter by which a lambda binds `name`."""
    parameters = function.child_by_field_name(cs.FIELD_PARAMETERS)
    for parameter in parameters.named_children if parameters is not None else ():
        # `x=default` binds its `name`; `x`, `*xs` and `**kw` what they are.
        target = parameter.child_by_field_name(cs.FIELD_NAME) or parameter
        if any(safe_decode_text(node) == name for node in pattern_names(target)):
            return parameter
    return None


def pattern_names(target: Node) -> Iterator[Node]:
    """The identifiers a binding target binds: itself, or every one inside a
    pattern; nothing for an attribute or subscript target."""
    if target.type == TS_PY_IDENTIFIER:
        yield target
    elif target.type in cs.PY_BINDING_PATTERN_TYPES:
        for child in target.named_children:
            yield from pattern_names(child)


def sequence_items(node: Node) -> list[Node]:
    """The targets or the values one side of an unpacking lists."""
    return [child for child in node.named_children if child.type != cs.TS_COMMENT]


def _is_starred_target(target: Node) -> bool:
    """`*rest` or `*self.rest`, whose star the grammar puts on the object."""
    if target.type == TS_PY_ATTRIBUTE:
        inner = target.child_by_field_name(TS_FIELD_OBJECT)
        return inner is not None and inner.type == cs.TS_PY_LIST_SPLAT
    return target.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_LIST_SPLAT_PATTERN)


def _has_splat(value: Node) -> bool:
    return any(
        node.type in (cs.TS_PY_LIST_SPLAT, cs.TS_PY_DICTIONARY_SPLAT)
        for node in (value, *value.named_children)
    )


def pair_unpacking_targets(targets: list[Node], right: Node) -> list[Node | None]:
    """The value each target of an unpacking takes from a literal sequence,
    None where no one value is known: the right-hand side is no literal
    sequence, the counts differ, a splat among the values shifts them, or the
    target is starred and takes a list. The targets on either side of one star
    keep the first and the last values."""
    unpaired: list[Node | None] = [None] * len(targets)
    if right.type not in cs.PY_UNPACKING_VALUE_TYPES:
        return unpaired
    values = sequence_items(right)
    stars = [i for i, target in enumerate(targets) if _is_starred_target(target)]
    missing = len(targets) - len(values)
    if len(stars) > 1 or any(map(_has_splat, values)):
        return unpaired
    if not stars:
        return unpaired if missing else [*values]
    if missing > 1:
        return unpaired
    star = stars[0]
    return [*values[:star], None, *values[star + 1 - missing :]]


def binds_around_call(binder: Node, name: str) -> bool:
    """Whether a `for` clause or lambda of `comprehension_clauses` binds `name`."""
    if binder.type == cs.TS_PY_LAMBDA:
        return lambda_parameter(binder, name) is not None
    target = binder.child_by_field_name(cs.TS_FIELD_LEFT)
    return target is not None and any(
        safe_decode_text(node) == name for node in pattern_names(target)
    )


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
