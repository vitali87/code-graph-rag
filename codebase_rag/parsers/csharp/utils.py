from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...types_defs import (
    CSharpCallShape,
    CSharpGenericBase,
    CSharpGenericShape,
    PropertyDict,
)
from ..param_slots import csharp_param_slots
from ..utils import safe_decode_text, strip_angle_type_arguments


def _normalize_type_name(text: str) -> str:
    # Strip generic arguments (`List<int>` -> `List`), a nullable suffix
    # (`Widget?`/`int?` -> the underlying type, so a nullable receiver still
    # binds), and whitespace, so a parameter signature is stable and matches
    # the registered, generic-free type names. Array brackets are kept (they
    # distinguish overloads).
    return strip_angle_type_arguments(text).strip().rstrip(cs.CHAR_QUESTION_MARK)


@lru_cache(maxsize=cs.CSHARP_TYPE_TEXT_CACHE_SIZE)
def strip_generic_arguments(text: str) -> str:
    """A type path with every segment's generic arguments removed.

    `Lib.Util<int>.Helper<T>` -> `Lib.Util.Helper`: unlike a cut at the
    first `<`, a generic NON-LEAF segment keeps the segments after it.
    """
    return strip_angle_type_arguments(text).replace(" ", "")


def leaf_type_segment(text: str) -> str:
    """The last segment of a type path, split at the last dot OUTSIDE generic
    arguments: `Lib.Helper<System.String>` -> `Helper<System.String>`, where a
    plain rsplit would hand back `String>`.
    """
    depth = 0
    cut = -1
    for index, ch in enumerate(text):
        if ch == cs.CHAR_ANGLE_OPEN:
            depth += 1
        elif ch == cs.CHAR_ANGLE_CLOSE:
            depth = max(depth - 1, 0)
        elif ch == cs.SEPARATOR_DOT and depth == 0:
            cut = index
    return text[cut + 1 :]


def generic_arity_of_type_text(text: str) -> int:
    # Number of top-level type arguments in a type reference:
    # `Builder` -> 0, `Builder<T>` -> 1, `Map<K, List<V>>` -> 2. Used to
    # disambiguate same-simple-name generic/non-generic type declarations.
    open_idx = text.find(cs.CHAR_ANGLE_OPEN, _type_leaf_start(text))
    if open_idx < 0:
        return 0
    return _count_top_level_type_args(text[open_idx + 1 :])


def _type_leaf_start(text: str) -> int:
    # Index where the last top-level `.`/`::`-separated segment begins, so
    # `Outer<A>.Inner<B, C>` counts Inner's arguments, not Outer's.
    leaf_start = 0
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == cs.CHAR_ANGLE_OPEN:
            depth += 1
        elif char == cs.CHAR_ANGLE_CLOSE and depth:
            depth -= 1
        elif depth == 0:
            if text.startswith(cs.SEPARATOR_DOUBLE_COLON, index):
                leaf_start = index + len(cs.SEPARATOR_DOUBLE_COLON)
                index += len(cs.SEPARATOR_DOUBLE_COLON) - 1
            elif char == cs.SEPARATOR_DOT:
                leaf_start = index + 1
        index += 1
    return leaf_start


def _count_top_level_type_args(args_text: str) -> int:
    # Comma-separated arguments up to the `>` closing the list `args_text`
    # opens after; nested `<>`, `()` and `[]` commas are not counted.
    depth = 0
    count = 1
    for ch in args_text:
        if ch in "<([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == cs.CHAR_ANGLE_CLOSE:
            if depth == 0:
                break
            depth -= 1
        elif ch == cs.CHAR_COMMA and depth == 0:
            count += 1
    return count


def type_argument_count(text_after_name: str) -> int:
    """The type arguments written right after a type name: `<int, T>` -> 2,
    anything not opening with `<` -> 0."""
    text = text_after_name.lstrip()
    if not text.startswith(cs.CHAR_ANGLE_OPEN):
        return 0
    return _count_top_level_type_args(text[1:])


GENERIC_ARITY_MARKER = cs.CSHARP_GENERIC_ARITY_MARKER


def annotate_type_ref(text: str) -> str:
    # Normalized type reference carrying its WRITTEN generic arity in CLR
    # style (`Builder<T>` -> "Builder`1", `Builder` -> "Builder"): a plain
    # name always means arity 0, so simple-name twins stay distinguishable
    # through every stored type map without touching method signatures.
    return type_ref(_normalize_type_name(text), generic_arity_of_type_text(text))


def split_array_type_text(type_text: str) -> tuple[str, str] | None:
    """Split an array type into `(element, rank)`: `T[]` -> `('T', '[]')`,
    `T[,]` -> `('T', '[,]')`, jagged `T[][]` -> `('T[]', '[]')`; non-arrays
    give None."""
    text = type_text.strip().removesuffix(cs.CHAR_QUESTION_MARK)
    if not text.endswith(cs.CSHARP_ARRAY_RANK_CLOSE):
        return None
    element, open_bracket, tail = text.rpartition(cs.CSHARP_ARRAY_RANK_OPEN)
    element = element.strip()
    if not open_bracket or not element:
        return None
    return element, f"{open_bracket}{''.join(tail.split())}"


def array_element_text(type_text: str) -> str | None:
    """The element type of an array type: `T[]` and `T[,]` give `T`, a
    jagged `T[][]` gives `T[]`; a type that is no array gives None."""
    split = split_array_type_text(type_text)
    return split[0] if split is not None else None


def awaited_type_text(type_text: str) -> str | None:
    """What `await` gives for a task type: `T` for `Task<T>`, `ValueTask<T>`
    or what `ConfigureAwait` returns, qualified or not; None for a plain
    `Task` and for any other type."""
    text = type_text.strip().removesuffix(cs.CHAR_QUESTION_MARK)
    head, _, rest = text.partition(cs.CHAR_ANGLE_OPEN)
    name = head.strip().removeprefix(cs.CSHARP_GLOBAL_PREFIX)
    if (
        name not in cs.CSHARP_AWAITABLE_GENERICS
        or not rest.endswith(cs.CHAR_ANGLE_CLOSE)
        or generic_arity_of_type_text(text) != 1
    ):
        return None
    return rest.removesuffix(cs.CHAR_ANGLE_CLOSE).strip() or None


def collection_element_text(type_text: str) -> str | None:
    """The element type a `foreach` over a value of `type_text` binds: an
    array's element type, and `T` for a known one-argument collection
    (`List<T>`, `IEnumerable<T>`); anything else gives None (issue #2938)."""
    if (element := array_element_text(type_text)) is not None:
        return element
    text = type_text.strip().removesuffix(cs.CHAR_QUESTION_MARK)
    head, angle, rest = text.partition(cs.CHAR_ANGLE_OPEN)
    if (
        not angle
        or not rest.endswith(cs.CHAR_ANGLE_CLOSE)
        or head.strip().rsplit(cs.SEPARATOR_DOT, 1)[-1]
        not in cs.CSHARP_ENUMERABLE_GENERICS
        or generic_arity_of_type_text(text) != 1
    ):
        return None
    return rest[: -len(cs.CHAR_ANGLE_CLOSE)].strip() or None


def type_ref(name: str, arity: int) -> str:
    return f"{name}{GENERIC_ARITY_MARKER}{arity}" if arity else name


def split_type_ref(name: str) -> tuple[str, int]:
    if GENERIC_ARITY_MARKER in name:
        base, _, tail = name.rpartition(GENERIC_ARITY_MARKER)
        if tail.isdigit():
            return base, int(tail)
    return name, 0


def normalize_csharp_type_text(text: str) -> str:
    """A written type's normalized name (`normalize_csharp_type_name`)."""
    return _normalize_type_name(text)


def normalize_csharp_type_name(type_node: Node) -> str | None:
    # A type node's normalized name (generic-free, nullable-stripped) or
    # None for unnameable types (`void` callers never chain off it, but a
    # void return is recorded harmlessly and simply never resolves).
    text = safe_decode_text(type_node)
    return _normalize_type_name(text) if text else None


def written_parameter_type(text: str) -> str:
    """A parameter's type as overload ranking reads it: as a signature
    spells it (`signature_type_name`), without a `params` mark, and with the
    trailing `?` a signature drops kept, since a struct's or a type
    parameter's `?` may be `Nullable<T>` (`M<T>(T? x) where T : struct`)."""
    written = text.strip().removeprefix(cs.CSHARP_PARAMS_PREFIX).strip()
    spelled = signature_type_name(written)
    if written.endswith(cs.CHAR_QUESTION_MARK) and not spelled.endswith(
        cs.CHAR_QUESTION_MARK
    ):
        return f"{spelled}{cs.CHAR_QUESTION_MARK}"
    return spelled


def signature_type_name(text: str, lifts: Mapping[str, bool] | None = None) -> str:
    """A type as a method signature spells it: `Ctx< T >?` -> `Ctx<T>`.

    Generic arguments are kept, because `Validate(Ctx<T>)` and
    `Validate(Ctx)` are two overloads and erasing them made the second a
    line-suffixed duplicate of the first (issue #2619). They get one
    canonical spacing so two spellings of a type name one overload. A
    trailing nullable `?` is dropped as the type maps drop it, except on a
    known value type: `int?` is `Nullable<int>`, so `F(int)` and `F(int?)`
    are two overloads (CodeRabbit, PR 2814). `lifts` are the type parameters
    in scope where the type is written (`nullable_lifts`): a `?` on one is
    kept as its constraint makes it `Nullable<T>`, whatever type its name
    also names (`M<String>(String?) where String : struct`; Greptile review
    of PR 2814).
    """
    collapsed = cs.CHAR_SPACE.join(text.split())
    out: list[str] = []
    depth = 0
    for index, char in enumerate(collapsed):
        if char == cs.CHAR_SPACE:
            if _drops_signature_space(out, collapsed[index + 1 : index + 2], depth):
                continue
        elif char == cs.CHAR_ANGLE_OPEN:
            depth += 1
        elif char == cs.CHAR_ANGLE_CLOSE and depth:
            depth -= 1
        out.append(char)
        if char == cs.CHAR_COMMA and depth:
            out.append(cs.CHAR_SPACE)
    return _nullable_spelled("".join(out).strip(), lifts)


def _nullable_spelled(spelled: str, lifts: Mapping[str, bool] | None) -> str:
    # `spelled` with its trailing `?` kept only where it makes the type
    # `Nullable<T>`: on a type parameter in scope as `lifts` say, else on a
    # known value type.
    underlying = spelled.rstrip(cs.CHAR_QUESTION_MARK)
    if underlying == spelled:
        return underlying
    lifted = lifts.get(underlying) if lifts is not None else None
    if lifted is None:
        lifted = _is_nullable_value_type(underlying)
    return f"{underlying}{cs.CSHARP_NULLABLE_SUFFIX}" if lifted else underlying


def _is_nullable_value_type(underlying: str) -> bool:
    # A value tuple (`(int, string)?`) or a known value type, however
    # qualified (`System.Int32?`).
    if underlying.startswith(cs.CHAR_PAREN_OPEN):
        return True
    return (
        underlying.removeprefix(cs.CSHARP_SYSTEM_PREFIX)
        in cs.CSHARP_NULLABLE_VALUE_TYPES
    )


def _drops_signature_space(out: list[str], following: str, depth: int) -> bool:
    # Whether `signature_type_name` leaves out the space between what it has
    # written so far and `following`, the character after that space.
    if following == cs.CHAR_ANGLE_OPEN:
        return True
    if not depth:
        return False
    if out and out[-1] in cs.CSHARP_SIGNATURE_TIGHT_CHARS + cs.CHAR_SPACE:
        return True
    return following in cs.CSHARP_SIGNATURE_TIGHT_CHARS


def extract_parameter_type_names(method_node: Node) -> list[str]:
    # The declared type of each parameter, in order, for the method-qn
    # signature that keeps C# overloads distinct.
    slots = csharp_param_slots(method_node)
    if not slots:
        return []
    lifts = lifts_in_scope(method_node)
    return [
        signature_type_name(name, lifts)
        for slot in slots
        if not slot.is_unreadable
        and slot.type_node is not None
        and slot.type_node.text
        and (name := safe_decode_text(slot.type_node))
    ]


def nullable_lifts(
    names: Iterable[str], constraints: Iterable[tuple[str, str]], lifted: bool
) -> dict[str, bool]:
    """Whether a `?` on each of `names`, the type parameters one declaration
    declares, makes it `Nullable<T>` (True) or only annotates it (False), as
    its `where` clauses (`constraints`) say: `struct` and `unmanaged` make
    it `Nullable<T>`, and C# 9 reads a `?` on any other type parameter as an
    annotation, save in an override or an explicit implementation
    (`lifted`), where it is `Nullable<T>` short of a `class` or `default`
    constraint (Greptile review of PR 2814)."""
    kinds: dict[str, set[str]] = {name: set() for name in names}
    for name, bound in constraints:
        if name in kinds:
            kinds[name].add(bound)
    return {
        name: bool(bound & cs.CSHARP_LIFTING_CONSTRAINTS)
        or (lifted and not bound & cs.CSHARP_ANNOTATING_CONSTRAINTS)
        for name, bound in kinds.items()
    }


def declared_lifts(declaration: Node) -> dict[str, bool]:
    """`nullable_lifts` of the type parameters a declaration declares."""
    names = [
        name
        for child in declaration.children
        if child.type == cs.TS_CSHARP_TYPE_PARAMETER_LIST
        for name in type_parameter_names(child)
    ]
    if not names:
        return {}
    return nullable_lifts(
        names, type_parameter_constraints(declaration), _reads_base_member(declaration)
    )


def _reads_base_member(declaration: Node) -> bool:
    # Whether a declaration overrides or explicitly implements a member,
    # whose `T?` C# 9 reads as `Nullable<T>` when nothing else is said.
    if declaration.type != cs.TS_CSHARP_METHOD_DECLARATION:
        return False
    return explicit_interface_name(declaration) is not None or any(
        child.type == cs.TS_CSHARP_MODIFIER
        and safe_decode_text(child) == cs.TS_CSHARP_MODIFIER_OVERRIDE
        for child in declaration.children
    )


def call_shape_lifts(shape: CSharpCallShape | None, method_qn: str) -> dict[str, bool]:
    """`nullable_lifts` of the type parameters a method declares itself, as
    its call shape records them; none when the shape is not known."""
    if shape is None:
        return {}
    return nullable_lifts(
        shape.type_parameters,
        shape.constraints,
        shape.overrides or is_explicit_member_qn(method_qn),
    )


def lifts_in_scope(node: Node) -> dict[str, bool]:
    """`declared_lifts` of every declaration from `node` out, which shadows
    a type parameter of the same name further out."""
    found: dict[str, bool] = {}
    current: Node | None = node
    while current is not None:
        if current.type in cs.CSHARP_GENERIC_DECLARATIONS:
            for name, lifted in declared_lifts(current).items():
                found.setdefault(name, lifted)
        current = current.parent
    return found


def explicit_interface_name(member_node: Node) -> str | None:
    """The interface an explicit implementation names, as written:
    `int IValidator.Validate(Ctx c)` -> `IValidator`; None for any other
    member."""
    for child in member_node.children:
        if child.type == cs.TS_CSHARP_EXPLICIT_INTERFACE_SPECIFIER:
            named = child.named_children
            text = safe_decode_text(named[0]) if named else None
            return signature_type_name(text) if text else None
    return None


def member_qn_leaf(member_node: Node) -> str | None:
    """The leaf a C# member registers under when its bare name is not enough.

    Parameters give `Validate(Ctx<T>)`, keeping overloads apart. An explicit
    interface implementation is prefixed with its interface,
    `IValidator#Validate(Ctx)`: C# reaches it only through that interface,
    so it is not an overload of the class's own `Validate` and must not
    share their name (issue #2619). None for a parameterless member that
    implements nothing explicitly, whose bare name is its leaf.
    """
    name, params = extract_method_signature(member_node)
    if not name:
        return None
    if interface := explicit_interface_name(member_node):
        separator = cs.CSHARP_EXPLICIT_IMPL_SEPARATOR
        name = f"{interface.replace(cs.SEPARATOR_DOT, separator)}{separator}{name}"
    elif not params:
        return None
    signature = (
        f"{cs.CHAR_PAREN_OPEN}{cs.SEPARATOR_COMMA_SPACE.join(params)}{cs.CHAR_PAREN_CLOSE}"
        if params
        else ""
    )
    return f"{name}{signature}"


def _base_type_name(node: Node | None) -> Node | None:
    # The name a base list entry writes its type arguments on: a qualified
    # base's last segment, a record's positional base's type.
    while node is not None and node.type in (
        cs.TS_CSHARP_QUALIFIED_NAME,
        cs.TS_CSHARP_PRIMARY_CONSTRUCTOR_BASE_TYPE,
    ):
        node = (
            node.child_by_field_name(cs.FIELD_NAME)
            if node.type == cs.TS_CSHARP_QUALIFIED_NAME
            else next(iter(node.named_children), None)
        )
    return node


def _generic_base(entry: Node, lifts: Mapping[str, bool]) -> CSharpGenericBase | None:
    # A base list entry that passes type arguments, else None: a plain base
    # binds no parameter.
    node = _base_type_name(entry)
    if node is None or node.type != cs.TS_CSHARP_GENERIC_NAME:
        return None
    name_node = next(
        (c for c in node.children if c.type == cs.TS_CSHARP_IDENTIFIER), None
    )
    arg_list = next(
        (c for c in node.children if c.type == cs.TS_CSHARP_TYPE_ARGUMENT_LIST), None
    )
    name = safe_decode_text(name_node) if name_node is not None else None
    if not name or arg_list is None:
        return None
    arguments = tuple(
        signature_type_name(text, lifts)
        for arg in arg_list.named_children
        if (text := safe_decode_text(arg))
    )
    return CSharpGenericBase(name, arguments) if arguments else None


def type_parameter_constraints(declaration: Node) -> tuple[tuple[str, str], ...]:
    """(type parameter, type) for each type a declaration's `where` clauses
    write: `where T : Shape, IThing, new()` -> (("T", "Shape"), ("T",
    "IThing")). `new()`, `class`, `struct` and the like name no type."""
    constraints: list[tuple[str, str]] = []
    for clause in declaration.children:
        if clause.type != "type_parameter_constraints_clause":
            continue
        target = next(
            (c for c in clause.named_children if c.type == cs.TS_CSHARP_IDENTIFIER),
            None,
        )
        name = safe_decode_text(target) if target is not None else None
        if name:
            constraints.extend((name, bound) for bound in _constraint_types(clause))
    return tuple(constraints)


def _constraint_types(clause: Node) -> list[str]:
    # The types one `where` clause constrains its parameter to, and the
    # kind it constrains it to (`struct`, `class`, `unmanaged`).
    types: list[str] = []
    for constraint in clause.named_children:
        if constraint.type != "type_parameter_constraint":
            continue
        inner = next(iter(constraint.named_children), None)
        if inner is None:
            if kind := _kind_constraint(constraint):
                types.append(kind)
            continue
        if inner.type == "constructor_constraint":
            continue
        text = safe_decode_text(inner)
        if text in cs.CSHARP_KIND_CONSTRAINTS:
            types.append(text)
        elif text and text not in cs.CSHARP_KEYWORD_CONSTRAINTS:
            types.append(signature_type_name(text))
    return types


def _kind_constraint(constraint: Node) -> str | None:
    # The kind a keyword constraint writes: `class?` is `class`.
    keyword = next(iter(constraint.children), None)
    text = safe_decode_text(keyword) if keyword is not None else None
    return text if text in cs.CSHARP_KIND_CONSTRAINTS else None


def type_parameter_names(parameter_list: Node | None) -> tuple[str, ...]:
    """The names a `type_parameter_list` declares: `<[A] T, out U>` ->
    ("T", "U"); () for no list."""
    if parameter_list is None:
        return ()
    return tuple(
        name
        for param in parameter_list.named_children
        if (name := safe_decode_text(param.child_by_field_name(cs.FIELD_NAME)))
    )


def type_parameter_variances(parameter_list: Node | None) -> tuple[str, ...]:
    """The variance each parameter of a `type_parameter_list` declares, in
    order: `<out T, in U, V>` -> ("out", "in", ""). () when none varies, as
    a class's or a method's never do."""
    if parameter_list is None:
        return ()
    variances = tuple(
        next((c.type for c in param.children if c.type in cs.CSHARP_VARIANCES), "")
        for param in parameter_list.named_children
        if safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
    )
    return variances if any(variances) else ()


def is_value_type_declaration(type_node: Node) -> bool:
    """Whether a type declaration declares a value type: a struct, or a
    `record struct`, which tree-sitter parses as a record."""
    if type_node.type == cs.TS_CSHARP_STRUCT_DECLARATION:
        return True
    return type_node.type == cs.TS_CSHARP_RECORD_DECLARATION and any(
        child.type == "struct" for child in type_node.children
    )


def generic_shape(type_node: Node) -> CSharpGenericShape | None:
    """`class PersonValidator : Inline<Person>` -> no parameters and the
    base `Inline<Person>`; `class Inline<T> : Validator<T>` -> `T` and
    `Validator<T>`; `interface IBox<out T>` -> `T`, covariant; a struct ->
    a value type. None for a reference type that takes and passes no type
    argument, which is most of them."""
    parameters: list[str] = []
    variances: tuple[str, ...] = ()
    entries: list[Node] = []
    for child in type_node.children:
        if child.type == cs.TS_CSHARP_TYPE_PARAMETER_LIST:
            parameters.extend(type_parameter_names(child))
            variances = type_parameter_variances(child)
        elif child.type == cs.TS_CSHARP_BASE_LIST:
            entries.extend(child.named_children)
    lifts = lifts_in_scope(type_node)
    bases = tuple(
        base for entry in entries if (base := _generic_base(entry, lifts)) is not None
    )
    # An enum's base list writes its underlying type, which is no base.
    written = [
        text
        for entry in entries
        if type_node.type != cs.TS_CSHARP_ENUM_DECLARATION
        and (text := _written_base(entry))
    ]
    if (implicit := _implicit_base(type_node, parameters)) is not None:
        written.append(implicit)
    value_type = is_value_type_declaration(type_node)
    indexers = _declared_indexers(type_node)
    if not (parameters or bases or value_type or written or indexers):
        return None
    return CSharpGenericShape(
        tuple(parameters),
        bases,
        variances,
        value_type,
        tuple(written),
        indexers,
        type_parameter_constraints(type_node),
    )


def _declared_indexers(type_node: Node) -> tuple[str, ...]:
    # Each indexer the type's body declares, as `indexer_entry` stores it.
    # Local import: the parameter readers import this module.
    from ..parameter_nodes import csharp_call_shape

    body = type_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return ()
    indexers: list[str] = []
    for member in body.named_children:
        # An explicit interface implementation (`Left IA.this[int i]`) is
        # reached through the interface alone, never the type's own index.
        if member.type != cs.TS_CSHARP_INDEXER_DECLARATION or any(
            child.type == cs.TS_CSHARP_EXPLICIT_INTERFACE_SPECIFIER
            for child in member.children
        ):
            continue
        returned = safe_decode_text(member.child_by_field_name(cs.FIELD_TYPE))
        if not returned or member.child_by_field_name(cs.FIELD_PARAMETERS) is None:
            continue
        indexers.append(
            indexer_entry(written_parameter_type(returned), csharp_call_shape(member))
        )
    return tuple(indexers)


def indexer_entry(returned: str, shape: CSharpCallShape) -> str:
    """An indexer as a type's shape keeps it: its return type, then each
    parameter's passing mode, written type and name, the name marked as
    `positional_params` marks a method's (`b?` defaulted, `...xs` a `params`
    tail), so a named, defaulted or expanded index binds it as a call's
    arguments bind a method: `Left this[in int a, string b = "x"]` ->
    `Left=>in int a, string b?`."""
    last = len(shape.types) - 1
    parameters = []
    for index, (written, name) in enumerate(
        zip(shape.types, shape.names, strict=False)
    ):
        if shape.variadic and index == last:
            marked = f"{cs.POSITIONAL_REST_PREFIX}{name}"
        elif index >= shape.required:
            marked = f"{name}{cs.POSITIONAL_OPTIONAL_SUFFIX}"
        else:
            marked = name
        mode = shape.modes[index] if index < len(shape.modes) else ""
        parameters.append(" ".join(part for part in (mode, written, marked) if part))
    return (
        f"{returned}{cs.CSHARP_STORED_PAIR_SEPARATOR}"
        f"{cs.SEPARATOR_COMMA_SPACE.join(parameters)}"
    )


def _implicit_base(type_node: Node, parameters: list[str]) -> str | None:
    # A record's `IEquatable<>` of itself, which no base list writes; None
    # for any other type.
    if type_node.type != cs.TS_CSHARP_RECORD_DECLARATION:
        return None
    name = safe_decode_text(type_node.child_by_field_name(cs.FIELD_NAME))
    if not name:
        return None
    own = (
        f"{cs.CHAR_ANGLE_OPEN}{cs.SEPARATOR_COMMA_SPACE.join(parameters)}{cs.CHAR_ANGLE_CLOSE}"
        if parameters
        else ""
    )
    return f"{'System.IEquatable'}{cs.CHAR_ANGLE_OPEN}{name}{own}{cs.CHAR_ANGLE_CLOSE}"


def _written_base(entry: Node) -> str | None:
    # A base list entry's type as written: a record's positional base
    # (`Animal(Name)`) by its type alone.
    if entry.type == cs.TS_CSHARP_PRIMARY_CONSTRUCTOR_BASE_TYPE:
        entry = next(iter(entry.named_children), entry)
    text = safe_decode_text(entry)
    return signature_type_name(text) if text else None


def is_explicit_member_qn(qn: str) -> bool:
    """Whether a C# method qn names an explicit interface implementation:
    its last segment, cut before the parameter list, spells the interface
    with `#` (`Runner.IRun#Go(int)`), which no C# identifier holds."""
    head = qn.split(cs.CHAR_PAREN_OPEN, 1)[0]
    return cs.CSHARP_EXPLICIT_IMPL_SEPARATOR in head.rpartition(cs.SEPARATOR_DOT)[2]


def split_explicit_member(leaf: str) -> tuple[str, str] | None:
    """(`IValidator`, `Validate(Ctx)`) for the leaf `IValidator#Validate(Ctx)`.

    The interface comes back with its dots restored; None for a leaf that
    is not an explicit interface implementation.
    """
    head, paren, params = leaf.partition(cs.CHAR_PAREN_OPEN)
    interface, separator, name = head.rpartition(cs.CSHARP_EXPLICIT_IMPL_SEPARATOR)
    if not (separator and interface and name):
        return None
    return (
        interface.replace(separator, cs.SEPARATOR_DOT),
        f"{name}{paren}{params}",
    )


def names_interface(written: str, interface_path: str, interface_arity: int) -> bool:
    """Whether the interface an explicit implementation spells (`IRun`,
    `B.IRun`, `IRun<T>`) can be the one whose namespace-qualified name is
    `interface_path` (`B.IRun`).

    Every segment the spelling writes must agree, so `A.IRun.Go` and
    `B.IRun.Go` on one class stay with their own interfaces (issue #2619),
    and so must the generic arity.
    """
    path = written.rpartition(cs.SEPARATOR_DOUBLE_COLON)[2]
    segments = strip_generic_arguments(path).split(cs.SEPARATOR_DOT)
    target = strip_generic_arguments(interface_path).split(cs.SEPARATOR_DOT)
    return (
        target[-len(segments) :] == segments
        and generic_arity_of_type_text(path) == interface_arity
    )


_CSHARP_TYPE_DECLARATIONS = frozenset(
    {
        cs.TS_CSHARP_CLASS_DECLARATION,
        cs.TS_CSHARP_STRUCT_DECLARATION,
        cs.TS_CSHARP_RECORD_DECLARATION,
        cs.TS_CSHARP_INTERFACE_DECLARATION,
        cs.TS_CSHARP_ENUM_DECLARATION,
    }
)


def _declared_name(node: Node) -> str | None:
    name_node = node.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
    if name_node is None or not name_node.text:
        return None
    return safe_decode_text(name_node)


def _scope_of(node: Node) -> tuple[bool, str] | None:
    # (is namespace, name) when `node` is a scope the qualified name walks.
    is_namespace = node.type in cs.CSHARP_NAMESPACE_DECLARATIONS
    if not is_namespace and node.type not in _CSHARP_TYPE_DECLARATIONS:
        return None
    name = _declared_name(node)
    return (is_namespace, name) if name else None


def member_owner(member: Node) -> Node | None:
    """What a member is read from: `s` in `s.Name` and in `s?.Name`."""
    if member.type == cs.TS_CSHARP_MEMBER_BINDING_EXPRESSION:
        return conditional_receiver(member)
    return member.child_by_field_name(cs.TS_CSHARP_FIELD_EXPRESSION)


def accessed_value(node: Node) -> Node:
    """What `a?.b` gives: the `.b`; any other node itself."""
    while node.type == cs.TS_CSHARP_CONDITIONAL_ACCESS_EXPRESSION:
        condition = node.child_by_field_name(cs.TS_FIELD_CONDITION)
        accessed = next(
            (child for child in reversed(node.named_children) if not child.is_extra),
            None,
        )
        if accessed is None or accessed == condition:
            break
        node = accessed
    return node


def access_text(node: Node) -> str | None:
    """A member access as it is written, a `?.` in it read as `.`.

    The `.b` of `a?.b.C()` stands without its receiver in the tree, so its
    own text would name nothing.
    """
    text = safe_decode_text(node)
    if not text or text[0] not in cs.CSHARP_BINDING_STARTS:
        return text
    first = node
    while first.type not in cs.CSHARP_BINDINGS:
        if not first.children:
            return text
        first = first.children[0]
    receiver = conditional_receiver(first)
    before = access_text(receiver) if receiver is not None else None
    return f"{before}{text}" if before else text


def conditional_receiver(binding: Node) -> Node | None:
    """What the `?.` or `?[` before a binding reads from: `s` in `s?.Next()`."""
    child, parent = binding, binding.parent
    while parent is not None:
        if parent.type == cs.TS_CSHARP_CONDITIONAL_ACCESS_EXPRESSION:
            condition = parent.child_by_field_name(cs.TS_FIELD_CONDITION)
            if condition != child:
                return condition
        child, parent = parent, parent.parent
    return None


def _enclosing_scopes(node: Node) -> tuple[list[str], list[str]]:
    # (namespace segments, enclosing type names) of `node`, outermost first.
    namespaces: list[str] = []
    types: list[str] = []
    current = node.parent
    while current is not None:
        scope = _scope_of(current)
        if scope is not None:
            (namespaces if scope[0] else types).append(scope[1])
        current = current.parent
    namespaces.reverse()
    types.reverse()
    return namespaces, types


def declared_namespace(node: Node) -> str | None:
    """The dotted namespace `node` is declared in, or None at the top level."""
    namespaces, _types = _enclosing_scopes(node)
    return cs.SEPARATOR_DOT.join(namespaces) if namespaces else None


def namespace_qualified_name(type_node: Node) -> str | None:
    """`N1.Outer.Widget` for a type declaration: namespace, enclosing types,
    own name. Read from the declaration rather than the qualified name,
    because a namespace the module's directory already spells is not in the
    qn (issue #1629). None for a declaration with no name: its enclosing
    path alone would be the key of the type that encloses it (bot review)."""
    own = _declared_name(type_node)
    if not own:
        return None
    namespaces, types = _enclosing_scopes(type_node)
    return cs.SEPARATOR_DOT.join([*namespaces, *types, own])


def type_parameter_count(type_node: Node) -> int:
    """How many type parameters a type declares: `Builder<TResult>` -> 1.

    A type's type_parameter_list carries no field name (unlike a method's),
    so the children are scanned.
    """
    for child in type_node.children:
        if child.type == cs.TS_CSHARP_TYPE_PARAMETER_LIST:
            return len(child.named_children)
    return 0


def arity_qualified_name(type_node: Node, name: str) -> str:
    """The qualified-name segment of a type declaration written as `name`.

    C# overloads a type name by generic arity: `PB` and `PB<TResult>` are two
    types, `PB` and ``PB`1`` in CLR metadata. A generic declaration whose
    scope also declares its name at another arity takes that CLR spelling,
    so each twin has a name of its own that an edit moving lines cannot
    change (issue #2579). Every other declaration keeps the written name, so
    a type with no such twin is named as it always was.
    """
    arity = type_parameter_count(type_node)
    if not arity:
        return name
    root = type_node
    while root.parent is not None:
        root = root.parent
    return type_ref(name, arity) if type_node.id in _arity_twin_ids(root) else name


def _enclosing_type_nodes(node: Node) -> tuple[list[str], list[Node]]:
    # (namespace segments, enclosing type declarations) of `node`,
    # outermost first — the node form of `_enclosing_scopes`, so each
    # enclosing type's own arity spelling can be read from it.
    namespaces: list[str] = []
    types: list[Node] = []
    current = node.parent
    while current is not None:
        scope = _scope_of(current)
        if scope is not None:
            if scope[0]:
                namespaces.append(scope[1])
            else:
                types.append(current)
        current = current.parent
    namespaces.reverse()
    types.reverse()
    return namespaces, types


def arity_qualified_path(type_node: Node) -> str | None:
    """`N1.Outer`1.Widget` for a type declaration: namespace, enclosing
    types and own name, each type segment spelled as the definition pass
    registers it (issue #2579). `namespace_qualified_name` spells every
    segment plain, so a nested type inside a generic twin would resolve
    to its non-generic namesake (issue #3339). None for a declaration
    with no name: its enclosing path alone would be the key of the type
    that encloses it (bot review)."""
    own = _declared_name(type_node)
    if not own:
        return None
    namespaces, enclosing = _enclosing_type_nodes(type_node)
    segments = [
        *namespaces,
        *(arity_qualified_name(node, _declared_name(node) or "") for node in enclosing),
        arity_qualified_name(type_node, own),
    ]
    return cs.SEPARATOR_DOT.join(segments)


@lru_cache(maxsize=cs.CSHARP_ARITY_TWIN_CACHE_SIZE)
def _arity_twin_ids(root: Node) -> frozenset[int]:
    # The generic type declarations of one file whose scope declares their
    # name at another arity too. A scope is keyed by what the qualified name
    # is built from, namespaces segment by segment and each enclosing type by
    # its CLR name, so two blocks of one namespace are one scope exactly when
    # their types' qualified names would collide.
    by_name: dict[tuple[tuple[str, ...], str], dict[int, list[int]]] = {}
    stack: list[tuple[Node, tuple[str, ...]]] = [(root, ())]
    while stack:
        node, scope = stack.pop()
        for child in node.children:
            child_scope = _declaration_scope(child, scope, by_name)
            if child_scope is not None:
                stack.append((child, child_scope))
    return frozenset(
        node_id
        for arities in by_name.values()
        if len(arities) > 1
        for arity, node_ids in arities.items()
        if arity
        for node_id in node_ids
    )


def _declaration_scope(
    child: Node,
    scope: tuple[str, ...],
    by_name: dict[tuple[tuple[str, ...], str], dict[int, list[int]]],
) -> tuple[str, ...] | None:
    # The scope the declarations inside `child` sit in, or None when it holds
    # none. A type declaration is first recorded in `by_name` under its scope,
    # name and arity.
    if child.type in _CSHARP_TYPE_DECLARATIONS:
        name = _declared_name(child)
        if not name:
            return None
        arity = type_parameter_count(child)
        by_name.setdefault((scope, name), {}).setdefault(arity, []).append(child.id)
        return (*scope, type_ref(name, arity))
    if child.type in cs.CSHARP_NAMESPACE_DECLARATIONS:
        name = _declared_name(child)
        return (*scope, *name.split(cs.SEPARATOR_DOT)) if name else None
    return scope if child.type == cs.TS_CSHARP_DECLARATION_LIST else None


def unique_carrier(
    carriers: set[str] | None, partial_groups: dict[str, list[str]]
) -> str | None:
    """The one class a declared name (`N.Widget`) names, or None.

    Several carriers are either the parts of ONE partial type, any of which
    spans the group, or two independent projects that each declare the name
    in their own directory; the latter must not be merged across assembly
    boundaries, so it is left unresolved like every other ambiguity here
    (bot review on #1999).
    """
    if not carriers:
        return None
    if len(carriers) == 1:
        return next(iter(carriers))
    ordered = sorted(carriers)
    group = partial_groups.get(ordered[0])
    if group is not None and all(partial_groups.get(qn) is group for qn in ordered):
        return ordered[0]
    return None


def extension_receiver_type(method_node: Node) -> str | None:
    # For an extension method, the normalized type of its receiver: the first
    # parameter, whose first modifier is `this` (`static int WordCount(this
    # string s)` -> "string"). Only extension methods carry `this` on a
    # parameter, so its presence both identifies the method and names the
    # receiver type a call binds against (`s.WordCount()`). Returns None for a
    # non-extension method.
    param_list = method_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if param_list is None:
        return None
    first = next(
        (c for c in param_list.children if c.type == cs.TS_CSHARP_PARAMETER), None
    )
    if first is None:
        return None
    has_this = any(
        c.type == cs.TS_CSHARP_MODIFIER and safe_decode_text(c) == cs.TS_CSHARP_THIS
        for c in first.children
    )
    if not has_this:
        return None
    type_node = first.child_by_field_name(cs.FIELD_TYPE)
    name = safe_decode_text(type_node) if type_node and type_node.text else None
    return annotate_type_ref(name) if name else None


def extension_block_methods(root: Node) -> frozenset[str]:
    """The names of the methods a file's C# 14 `extension(T t) { ... }`
    blocks declare."""
    names: set[str] = set()
    pending = [(root, False)]
    while pending:
        node, in_block = pending.pop()
        if node.type in cs.CSHARP_MEMBER_ONLY_TYPES:
            name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME))
            if in_block and name:
                names.add(name)
            continue
        in_block = in_block or node.type == cs.TS_CSHARP_EXTENSION_DECLARATION
        pending.extend((child, in_block) for child in node.named_children)
    return frozenset(names)


def index_extension_method(
    store: dict[str, list[tuple[str, str, str, int]]],
    ingested_qn: str,
    method_node: Node,
) -> None:
    # Index an extension method by simple name + receiver type + declaring
    # namespace so a `recv.Ext()` call binds to the static method even though it
    # lives on an unrelated static class (not in recv's hierarchy). Shared by the
    # class-member pass and the `#if`-truncation recovery so both stay in sync.
    # No-op for a non-extension method (no `this` receiver).
    if (facts := extension_method_facts(method_node)) is not None:
        add_extension_method(store, ingested_qn, *facts)


def add_extension_method(
    store: dict[str, list[tuple[str, str, str, int]]],
    ingested_qn: str,
    receiver_type: str,
    ext_namespace: str,
    receiver_arity: int,
) -> None:
    # Strip the parameter signature BEFORE taking the leaf: a qualified param
    # type (`Poke(N2.Widget)`) contains dots, so an rsplit-then-strip would key
    # on `Widget)` instead of the method name `Poke` and never match.
    leaf = ingested_qn.split(cs.CHAR_PAREN_OPEN, 1)[0].rsplit(cs.SEPARATOR_DOT, 1)[-1]
    store.setdefault(leaf, []).append(
        (ingested_qn, receiver_type, ext_namespace, receiver_arity)
    )


def extension_method_props(method_node: Node) -> PropertyDict:
    # The index entry's facts, on the Method node: an incremental run that
    # does not re-parse the declaring file reads them back (issue #3275).
    if (facts := extension_method_facts(method_node)) is None:
        return {}
    receiver_type, ext_namespace, receiver_arity = facts
    props: PropertyDict = {cs.KEY_EXTENSION_RECEIVER: receiver_type}
    if ext_namespace:
        props[cs.KEY_EXTENSION_NAMESPACE] = ext_namespace
    if receiver_arity:
        props[cs.KEY_EXTENSION_RECEIVER_ARITY] = receiver_arity
    return props


def extension_method_facts(method_node: Node) -> tuple[str, str, int] | None:
    # (receiver type, declaring namespace, receiver generic arity) of an
    # extension method, or None for any other method.
    receiver_type = extension_receiver_type(method_node)
    if not receiver_type:
        return None
    # The receiver's WRITTEN generic arity (`this Builder<TResult>` -> 1),
    # so a call receiver of known arity never binds an extension declared
    # for the other twin.
    receiver_arity = 0
    param_list = method_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if param_list is not None:
        first = next(
            (c for c in param_list.children if c.type == cs.TS_CSHARP_PARAMETER), None
        )
        if first is not None:
            type_node = first.child_by_field_name(cs.FIELD_TYPE)
            raw = safe_decode_text(type_node) if type_node is not None else None
            if raw:
                receiver_arity = generic_arity_of_type_text(raw)
    # The extension's declaring namespace (its class's namespace-qualified name
    # minus the class leaf) so an unqualified `this Widget` can resolve to
    # `<namespace>.Widget` against a qualified call receiver. Empty for a
    # top-level (namespace-less) class. Read from the declaration: the qn no
    # longer carries a namespace the directory spells (issue #1629).
    namespaces, enclosing_types = _enclosing_scopes(method_node)
    ext_namespace = cs.SEPARATOR_DOT.join([*namespaces, *enclosing_types[:-1]])
    return receiver_type, ext_namespace, receiver_arity


def _stored_member_type(text: str) -> str:
    # The rehydrated field map must still know what a foreach enumerates
    # (#3581) and what an `await` gives. Preserve the arguments of
    # collections, generic arrays and tasks, canonicalising whitespace so a
    # tab cannot split a stored field entry.
    if cs.CHAR_ANGLE_OPEN in text and (
        collection_element_text(text) or awaited_type_text(text)
    ):
        return signature_type_name(text)
    return annotate_type_ref(text)


def _property_field(member: Node) -> tuple[str, str] | None:
    """(name, stored type) for a property declaration, or None if either is absent."""
    name = safe_decode_text(member.child_by_field_name(cs.FIELD_NAME))
    type_text = safe_decode_text(member.child_by_field_name(cs.FIELD_TYPE))
    if not name or not type_text:
        return None
    return name, _stored_member_type(type_text)


def _declared_fields(member: Node) -> list[tuple[str, str]]:
    """(name, stored type) for every declarator of one field declaration.

    `private Widget _a, _b;` declares two names sharing one type.
    """
    var_decl = next(
        (c for c in member.children if c.type == cs.TS_CSHARP_VARIABLE_DECLARATION),
        None,
    )
    if var_decl is None:
        return []
    type_text = safe_decode_text(var_decl.child_by_field_name(cs.FIELD_TYPE))
    if not type_text:
        return []
    stored = _stored_member_type(type_text)
    declared: list[tuple[str, str]] = []
    for declarator in var_decl.children:
        if declarator.type != cs.TS_CSHARP_VARIABLE_DECLARATOR:
            continue
        name = safe_decode_text(declarator.child_by_field_name(cs.FIELD_NAME))
        if name:
            declared.append((name, stored))
    return declared


def member_type_map(type_node: Node) -> dict[str, str]:
    """{field or property name: type name} of a type declaration: its body's
    members (`build_field_type_map`) and, for a record, its positional
    parameters, which are public properties of it."""
    field_types = build_field_type_map(type_node) or {}
    if type_node.type == cs.TS_CSHARP_RECORD_DECLARATION:
        _record_parameter_types(type_node, field_types)
    return field_types


def _record_parameter_types(member_node: Node, field_types: dict[str, str]) -> None:
    # Records expose these as properties. A class or struct needs only
    # local bindings for receiver and delegate-invocation resolution.
    for pl in member_node.children:
        if pl.type != cs.TS_CSHARP_PARAMETER_LIST:
            continue
        for prm in pl.children:
            if prm.type != cs.TS_CSHARP_PARAMETER:
                continue
            pname = safe_decode_text(prm.child_by_field_name(cs.FIELD_NAME))
            ptype = safe_decode_text(prm.child_by_field_name(cs.FIELD_TYPE))
            if pname and ptype:
                field_types.setdefault(pname, _stored_member_type(ptype))


_INHERITABLE_MODIFIERS = frozenset(
    {
        cs.TS_CSHARP_MODIFIER_PUBLIC,
        cs.TS_CSHARP_MODIFIER_PROTECTED,
        cs.TS_CSHARP_MODIFIER_INTERNAL,
    }
)
_INHERITABLE_TYPE_NODES = frozenset(
    {cs.TS_CSHARP_CLASS_DECLARATION, cs.TS_CSHARP_RECORD_DECLARATION}
)


def _is_inheritable_member(member: Node) -> bool:
    return any(
        child.type == cs.TS_CSHARP_MODIFIER
        and safe_decode_text(child) in _INHERITABLE_MODIFIERS
        for child in member.children
    )


def _member_names(member: Node) -> list[str]:
    if member.type == cs.TS_CSHARP_PROPERTY_DECLARATION:
        prop = _property_field(member)
        return [prop[0]] if prop is not None else []
    if member.type == cs.TS_CSHARP_FIELD_DECLARATION:
        return [name for name, _ in _declared_fields(member)]
    return []


def _inheritable_member_names(type_node: Node) -> set[str]:
    names: set[str] = set()
    body = type_node.child_by_field_name(cs.FIELD_BODY)
    for member in body.children if body is not None else ():
        if _is_inheritable_member(member):
            names.update(_member_names(member))
    if type_node.type == cs.TS_CSHARP_RECORD_DECLARATION:
        record_params: dict[str, str] = {}
        _record_parameter_types(type_node, record_params)
        names.update(record_params)
    return names


@lru_cache(maxsize=64)
def inheritable_members_by_type(
    root_node: Node,
) -> Mapping[tuple[str, int], frozenset[str]]:
    """{(namespace-qualified name, generic arity): accessible inherited member names}."""
    members: dict[tuple[str, int], set[str]] = {}
    stack = [root_node]
    while stack:
        node = stack.pop()
        if node.type in _INHERITABLE_TYPE_NODES and (
            namespaced := namespace_qualified_name(node)
        ):
            key = (namespaced, type_parameter_count(node))
            members.setdefault(key, set()).update(_inheritable_member_names(node))
        stack.extend(node.named_children)
    return MappingProxyType({k: frozenset(v) for k, v in members.items()})


def build_field_type_map(class_node: Node) -> dict[str, str]:
    # {field-or-property name: type name} for members declared directly on
    # this class body, recorded at ingestion so a receiver typed to a field
    # (`_w.M()`) resolves, including a field inherited from a base class in
    # another file, reached by walking class_inheritance over these maps.
    body = class_node.child_by_field_name(cs.FIELD_BODY)
    if body is None:
        return {}
    fields: dict[str, str] = {}
    # `IKey IBuilder.Key` is read through `IBuilder` alone, so it never gives
    # its type to the class's own `Key`. Where the class writes no other, the
    # interface's type still tells more than none: the one it stands for may
    # come from a generic base, whose type parameter says nothing here.
    explicit: dict[str, str] = {}
    for member in body.children:
        if member.type == cs.TS_CSHARP_PROPERTY_DECLARATION:
            if (prop := _property_field(member)) is not None:
                own = explicit_interface_name(member) is None
                (fields if own else explicit)[prop[0]] = prop[1]
        elif member.type == cs.TS_CSHARP_FIELD_DECLARATION:
            fields.update(_declared_fields(member))
    return explicit | fields


def implicit_conversion(method_node: Node) -> tuple[str, str] | None:
    """(source, target) as written for `implicit operator Target(Source s)`;
    None for any other member, an `explicit` operator included."""
    if method_node.type != cs.TS_CSHARP_CONVERSION_OPERATOR_DECLARATION or not any(
        child.type == "implicit" for child in method_node.children
    ):
        return None
    target = safe_decode_text(method_node.child_by_field_name(cs.TS_CSHARP_FIELD_TYPE))
    params = method_node.child_by_field_name(cs.FIELD_PARAMETERS)
    source = next(
        (
            safe_decode_text(c.child_by_field_name(cs.FIELD_TYPE))
            for c in (params.named_children if params is not None else ())
            if c.type == cs.TS_CSHARP_PARAMETER
        ),
        None,
    )
    if not (target and source):
        return None
    return signature_type_name(source), signature_type_name(target)


def _operator_name(method_node: Node) -> str | None:
    """`operator_<symbol>` / `operator_<target-type>`, or None for a non-operator.

    Operators expose no `name` field, so the leaf is synthesized from the
    `operator` field (binary and unary) or the `type` field (conversion).
    """
    if method_node.type == cs.TS_CSHARP_OPERATOR_DECLARATION:
        field = "operator"
    elif method_node.type == cs.TS_CSHARP_CONVERSION_OPERATOR_DECLARATION:
        field = cs.TS_CSHARP_FIELD_TYPE
    else:
        return None
    node = method_node.child_by_field_name(field)
    symbol = safe_decode_text(node) if node is not None and node.text else None
    return cs.TS_CSHARP_OPERATOR_NAME_PREFIX + symbol if symbol else None


def synthesize_method_name(method_node: Node) -> str | None:
    # The registered leaf name for a C# member. Operators are synthesized (see
    # _operator_name). A destructor HAS a `name` field equal to the type name,
    # which would collide with the constructor, so prefix `~`. Everything else
    # uses the plain `name` leaf. Kept identical to _csharp_get_name so the FQN
    # scope walk and the node qn agree.
    if method_node.type == cs.TS_CSHARP_INDEXER_DECLARATION:
        return cs.CSHARP_INDEXER_METHOD
    if method_node.type in (
        cs.TS_CSHARP_OPERATOR_DECLARATION,
        cs.TS_CSHARP_CONVERSION_OPERATOR_DECLARATION,
    ):
        return _operator_name(method_node)
    name_node = method_node.child_by_field_name(cs.FIELD_NAME)
    name = safe_decode_text(name_node) if name_node and name_node.text else None
    if name and method_node.type == cs.TS_CSHARP_DESTRUCTOR_DECLARATION:
        return cs.TS_CSHARP_DESTRUCTOR_NAME_PREFIX + name
    # A reserved keyword as the name means tree-sitter parse-recovered a broken
    # construct (e.g. a `#if`-split `else if` chain -> local_function named
    # `if`); it is never a real member, so drop it rather than pollute the graph.
    if name in cs.CSHARP_RESERVED_KEYWORDS:
        return None
    return name


def extract_method_signature(method_node: Node) -> tuple[str | None, list[str]]:
    # (method name, parameter type names). The name matches the leaf
    # ingest_method registers (synthesized for operators/destructors), so the
    # signatured qn stays consistent. Overloaded operators (`operator +` on
    # two operand types) still get distinct qns via the parameter signature.
    return synthesize_method_name(method_node), extract_parameter_type_names(
        method_node
    )


# --- value names at a call site --------------------------------------------
#
# Whether a C# name at a call site can name a value (issue #2517).
#
# `Util.Ext(s, 1)` calls an extension method through its class and passes the
# receiver as an argument; `Util.Ext(1, 2)` with a local `string Util` takes
# the receiver from the left of the dot. Only the bindings around the call
# tell the two apart, so the structural delta never counts the receiver
# twice, or not at all, on a valid call.
#
# Read syntactically, and per scope once: the parameters, locals, pattern,
# `foreach`, `catch`, lambda and query variables of the type member holding
# the call, and the fields, properties and primary-constructor parameters of
# every enclosing type. A binder counts only at a call its scope holds, so a
# local in a sibling block leaves `Util` naming the class. An inherited
# member or one in another partial part does not count either, and the
# caller reads that name as undecided rather than as a class.

# Nodes whose `name` child binds a value.
_NAME_BINDERS = frozenset(
    {
        cs.TS_CSHARP_VARIABLE_DECLARATOR,
        cs.TS_CSHARP_PARAMETER,
        cs.TS_CSHARP_DECLARATION_PATTERN,
        cs.TS_CSHARP_RECURSIVE_PATTERN,
        cs.TS_CSHARP_DECLARATION_EXPRESSION,
        cs.TS_CSHARP_CATCH_DECLARATION,
        cs.TS_CSHARP_PROPERTY_DECLARATION,
        cs.TS_CSHARP_FROM_CLAUSE,
        cs.TS_CSHARP_VARIABLE_DESIGNATION,
        # A `params T[] xs` tail sits in the list itself, not in a `parameter`.
        cs.TS_CSHARP_PARAMETER_LIST,
    }
)
# Query clauses whose range variable has no `name` field: `let y = ...`,
# `join z in zs ...` and `... into g`.
_UNNAMED_QUERY_BINDERS = frozenset(
    {cs.TS_CSHARP_LET_CLAUSE, cs.TS_CSHARP_JOIN_CLAUSE, cs.TS_CSHARP_JOIN_INTO_CLAUSE}
)
_TYPE_DECLARATIONS = frozenset(
    {
        cs.TS_CSHARP_CLASS_DECLARATION,
        cs.TS_CSHARP_STRUCT_DECLARATION,
        cs.TS_CSHARP_RECORD_DECLARATION,
        cs.TS_CSHARP_INTERFACE_DECLARATION,
    }
)
_FIELD_DECLARATIONS = frozenset(
    {cs.TS_CSHARP_FIELD_DECLARATION, cs.TS_CSHARP_EVENT_FIELD_DECLARATION}
)
# Nodes that bound the scope of the names bound inside them, after the local
# variable declaration spaces of ECMA-334 §7.3: a block, switch block,
# catch clause, iteration statement and `using` statement each make one. A
# binder under none is in scope across its member. An `if` or a `lock` is
# not one: `if (o is not string s) return;` keeps `s` in scope in the
# enclosing block. A switch section's statements share its switch body's
# scope.
_VALUE_SCOPES = frozenset(
    {
        cs.TS_CSHARP_BLOCK,
        "for_statement",
        cs.TS_CSHARP_FOREACH_STATEMENT,
        "using_statement",
        "catch_clause",
        "while_statement",
        "do_statement",
        "fixed_statement",
        "switch_body",
        "switch_expression_arm",
        cs.TS_CSHARP_QUERY_EXPRESSION,
        *cs.TS_CSHARP_NESTED_SCOPE_TYPES,
    }
)
# Statements whose embedded statement, not being part of a statement list,
# is a scope of its own (§7.3): `if (c) M(o is string s);` binds `s` there.
_EMBEDDING_STATEMENTS = frozenset({"if_statement", "lock_statement"})
# Callables whose calls resolve with the enclosing method's type map.
_INLINE_CALLABLES = frozenset(
    {cs.TS_CSHARP_LAMBDA_EXPRESSION, cs.TS_CSHARP_ANONYMOUS_METHOD_EXPRESSION}
)
# The scans hold a few trees' nodes at most: one file is parsed at a time.
_SCOPE_CACHE_SIZE = 64
# Query clauses that declare a range variable of their own.
_QUERY_CLAUSES = frozenset(
    {cs.TS_CSHARP_FROM_CLAUSE, cs.TS_CSHARP_LET_CLAUSE, cs.TS_CSHARP_JOIN_CLAUSE}
)
# `join z in zs on x equals z`: past its variable, a join holds its source,
# then the outer and the inner key; any other count is a malformed parse.
_JOIN_PARTS = 3


class _Binder(NamedTuple):
    """A binder of a value name and the bytes its name is in scope over."""

    node: Node
    start: int
    end: int


class _NestedScopes(NamedTuple):
    """One name's binders in a type member, in the order their scopes start.

    Two scopes of a member are apart or one holds the other, so the scope
    nearest a site is the last to start before it or one of those around that
    one. Generated code gives thousands of lambdas in one method the same
    parameter name, and asking each of them cost more than all else together.
    """

    binders: tuple[_Binder, ...]
    starts: tuple[int, ...]
    # The place of the nearest scope around each, or None.
    around: tuple[int | None, ...]

    @classmethod
    def of(cls, found: Iterable[_Binder]) -> _NestedScopes:
        # Of two binders with one scope the later found is the nearer, and a
        # sort keeps their order.
        binders = tuple(sorted(found, key=lambda b: (b.start, -b.end)))
        around: list[int | None] = []
        held_open: list[int] = []
        for place, binder in enumerate(binders):
            while held_open and binders[held_open[-1]].end < binder.end:
                held_open.pop()
            around.append(held_open[-1] if held_open else None)
            held_open.append(place)
        return cls(binders, tuple(b.start for b in binders), tuple(around))

    def nearest(self, site: Node) -> Node | None:
        last = bisect_right(self.starts, site.start_byte) - 1
        place = last if last >= 0 else None
        while place is not None:
            if site.end_byte <= self.binders[place].end:
                return self.binders[place].node
            place = self.around[place]
        return None


class BlockLocal(NamedTuple):
    """Where a block declares a local."""

    statement: Node
    declaration: Node
    declarator: Node


def _text(node: Node | None) -> str | None:
    return safe_decode_text(node) if node is not None else None


def _binding(node: Node) -> str | None:
    """The name `node` binds as a value, if it is a binding position."""
    if node.type == cs.TS_CSHARP_IMPLICIT_PARAMETER:
        return _text(node)
    parent = node.parent
    if node.type != cs.TS_CSHARP_IDENTIFIER or parent is None:
        return None
    return _text(node) if _binds_as_name(node, parent) else None


def _binds_as_name(node: Node, parent: Node) -> bool:
    if parent.type in _NAME_BINDERS:
        # A deconstruction `var (a, b)` names each of its elements.
        return node in parent.children_by_field_name(cs.FIELD_NAME)
    if parent.type == cs.TS_CSHARP_FOREACH_STATEMENT:
        return node == parent.child_by_field_name(cs.FIELD_LEFT)
    if parent.type in _UNNAMED_QUERY_BINDERS:
        written = parent.child_by_field_name(cs.FIELD_TYPE)
        first = next(
            (
                c
                for c in parent.named_children
                if c.type == cs.TS_CSHARP_IDENTIFIER and c != written
            ),
            None,
        )
        return node == first
    # A query continuation's variable sits in the query itself: `into g`.
    return parent.type == cs.TS_CSHARP_QUERY_EXPRESSION


def _member_binders(member: Node) -> Mapping[str, tuple[_Binder, ...]]:
    """Every value name bound inside one type member, nested types aside:
    each binder of it, with the bytes of the scope nearest that binder."""
    binders: dict[str, list[_Binder]] = {}
    stack = [(member, member)]
    while stack:
        node, scope = stack.pop()
        if (name := _binding(node)) is not None:
            start, end = _query_span(node) or (scope.start_byte, scope.end_byte)
            binders.setdefault(name, []).append(_Binder(node, start, end))
        inner = node if node.type in _VALUE_SCOPES else scope
        stack.extend(
            (child, _child_scope(node, child, inner))
            for child in node.named_children
            if child.type not in _TYPE_DECLARATIONS
        )
    return MappingProxyType({name: tuple(found) for name, found in binders.items()})


def _child_scope(node: Node, child: Node, inner: Node) -> Node:
    """The scope `child` binds into, `inner` being the one inside `node`.

    A `foreach` variable is in scope in the loop's body alone, so the
    collection `foreach (var x in x.All())` still reads the outer `x`. An
    embedded statement of an `if` or a `lock` is its own. A case label's
    pattern and `when` guard bind into their switch section alone, while
    the section's statements bind into the switch body (§7.3).
    """
    if (
        node.type == cs.TS_CSHARP_FOREACH_STATEMENT
        and child == node.child_by_field_name(cs.FIELD_LEFT)
    ):
        body = node.child_by_field_name(cs.FIELD_BODY)
        return body if body is not None else child
    if node.type in _EMBEDDING_STATEMENTS and (
        child.type == cs.TS_CSHARP_BLOCK or child.type.endswith("_statement")
    ):
        return child
    if node.type == cs.TS_CSHARP_SWITCH_SECTION and (
        child.type == "when_clause" or child.type.endswith("_pattern")
    ):
        return node
    return inner


def _query_clause(binder: Node) -> Node | None:
    """The child of its query that declares the range variable `binder`."""
    parent = binder.parent
    if parent is None:
        return None
    if parent.type == cs.TS_CSHARP_QUERY_EXPRESSION:
        return binder
    if parent.type == cs.TS_CSHARP_JOIN_INTO_CLAUSE:
        return parent.parent
    return parent if parent.type in _QUERY_CLAUSES else None


def _join_inner_key(join: Node, binder: Node) -> Node | None:
    written = join.child_by_field_name(cs.FIELD_TYPE)
    parts = [
        c
        for c in join.named_children
        if c not in (written, binder) and c.type != cs.TS_CSHARP_JOIN_INTO_CLAUSE
    ]
    return parts[-1] if len(parts) == _JOIN_PARTS else None


def _query_span(binder: Node) -> tuple[int, int] | None:
    """The bytes a query's range variable is in scope over: the clauses
    after the one declaring it, up to the next continuation (`... into g`),
    which starts afresh. The declaring clause itself is not, so the source
    of `from x in x.All()` still reads the outer `x` (bot review on PR
    #2990). A `join` variable is in scope from its `equals` key on, and only
    there when the join ends `into` a group."""
    clause = _query_clause(binder)
    query = clause.parent if clause is not None else None
    if clause is None or query is None or query.type != cs.TS_CSHARP_QUERY_EXPRESSION:
        return None
    start = clause.end_byte
    if clause.type == cs.TS_CSHARP_JOIN_CLAUSE and binder.parent == clause:
        key = _join_inner_key(clause, binder)
        if key is not None:
            if _first_named_child(clause, cs.TS_CSHARP_JOIN_INTO_CLAUSE) is not None:
                return key.start_byte, key.end_byte
            start = key.start_byte
    end = next(
        (
            c.start_byte
            for c in query.named_children
            if c.type == cs.TS_CSHARP_IDENTIFIER and c.start_byte >= clause.end_byte
        ),
        query.end_byte,
    )
    return start, end


@lru_cache(maxsize=_SCOPE_CACHE_SIZE)
def _member_scopes(member: Node) -> Mapping[str, _NestedScopes]:
    return MappingProxyType(
        {
            name: _NestedScopes.of(found)
            for name, found in _member_binders(member).items()
        }
    )


def _in_inline_callable(node: Node) -> bool:
    current = node.parent
    while current is not None and current.type not in cs.TS_CSHARP_NESTED_SCOPE_TYPES:
        current = current.parent
    return current is not None and current.type in _INLINE_CALLABLES


def held_by_type_map(binder: Node) -> bool:
    """Whether a method's type map models `binder`: a declared local, or a
    parameter of the method itself or of a local function, whose calls get
    their own map. A lambda's parameters and locals are not in the map its
    calls use."""
    owner = binder.parent
    if owner is not None and owner.type == cs.TS_CSHARP_VARIABLE_DECLARATOR:
        return not _in_inline_callable(owner)
    if owner is not None and owner.type == cs.TS_CSHARP_PARAMETER:
        owner = owner.parent
    return (
        owner is not None
        and owner.type == cs.TS_CSHARP_PARAMETER_LIST
        and (owner.parent is None or owner.parent.type not in _INLINE_CALLABLES)
    )


@lru_cache(maxsize=_SCOPE_CACHE_SIZE)
def _names_bound_past_the_map(member: Node) -> tuple[str, ...]:
    """The names a member binds somewhere that a type map does not model. The
    others, most of a long method's, need no look at each of its calls."""
    return tuple(
        name
        for name, scopes in _member_scopes(member).items()
        if not all(held_by_type_map(binder.node) for binder in scopes.binders)
    )


def _is_mapped_local(binder: Node) -> bool:
    owner = binder.parent
    return (
        owner is not None
        and owner.type == cs.TS_CSHARP_VARIABLE_DECLARATOR
        and held_by_type_map(binder)
    )


@lru_cache(maxsize=_SCOPE_CACHE_SIZE)
def _names_declared_again(member: Node) -> tuple[str, ...]:
    return tuple(
        name
        for name, scopes in _member_scopes(member).items()
        if sum(_is_mapped_local(binder.node) for binder in scopes.binders) > 1
    )


def _declared_in(block: Node) -> Iterator[BlockLocal]:
    """Each local declared directly in `block`, in source order."""
    for statement in block.named_children:
        for declaration in statement.named_children:
            if declaration.type != cs.TS_CSHARP_VARIABLE_DECLARATION:
                continue
            for declarator in declaration.named_children:
                if declarator.type == cs.TS_CSHARP_VARIABLE_DECLARATOR:
                    yield BlockLocal(statement, declaration, declarator)


@lru_cache(maxsize=_SCOPE_CACHE_SIZE)
def block_locals(block: Node) -> Mapping[str, BlockLocal]:
    """The locals declared directly in `block`, by name. Of a name declared
    twice, which is an error, the first."""
    found: dict[str, BlockLocal] = {}
    for local in _declared_in(block):
        name = _text(local.declarator.child_by_field_name(cs.FIELD_NAME))
        if name is not None:
            found.setdefault(name, local)
    return MappingProxyType(found)


def _member_binder(member: Node, name: str, site: Node) -> Node | None:
    """The binder of `name` in `member` in scope at `site`, the one whose
    scope is nearest it."""
    scopes = _member_scopes(member).get(name)
    return scopes.nearest(site) if scopes is not None else None


def _value_member(site: Node) -> Node | None:
    """The type member holding `site`, the file's root for a top-level
    statement, or None in a type's own header."""
    child, current = site, site.parent
    while current is not None:
        if current.type in _TYPE_DECLARATIONS:
            return None
        if (
            current.type == cs.TS_CSHARP_DECLARATION_LIST
            and current.parent is not None
            and current.parent.type in _TYPE_DECLARATIONS
        ):
            return child
        child, current = current, current.parent
    return child


def _binders_at(site: Node, member: Node, names: Iterable[str]) -> dict[str, Node]:
    found = ((name, _member_binder(member, name, site)) for name in names)
    return {name: binder for name, binder in found if binder is not None}


def value_binders_at(site: Node) -> dict[str, Node]:
    """The innermost binder in scope at `site` of each value name that the
    member holding it binds: a parameter, a local, or a `foreach`, pattern,
    out, deconstruction, `catch`, lambda or query variable (bot review on PR
    #2990). A field of the type is not among them."""
    member = _value_member(site)
    if member is None:
        return {}
    return _binders_at(site, member, _member_scopes(member))


def binders_past_the_map_at(site: Node) -> dict[str, Node]:
    """`value_binders_at`, without those a method's type map models."""
    member = _value_member(site)
    if member is None:
        return {}
    found = _binders_at(site, member, _names_bound_past_the_map(member))
    return {name: node for name, node in found.items() if not held_by_type_map(node)}


def redeclared_locals_at(site: Node) -> dict[str, Node]:
    """`value_binders_at`, of the locals whose name the member declares more
    than once. A type map has one type per name, which is another block's
    (CodeRabbit on PR #4475)."""
    member = _value_member(site)
    if member is None:
        return {}
    found = _binders_at(site, member, _names_declared_again(member))
    return {name: node for name, node in found.items() if _is_mapped_local(node)}


def value_binder_at(site: Node, name: str) -> Node | None:
    """The innermost binder of `name` in scope at `site`, as in
    `value_binders_at`."""
    member = _value_member(site)
    return _member_binder(member, name, site) if member is not None else None


def _first_named_child(node: Node, node_type: str) -> Node | None:
    return next((c for c in node.named_children if c.type == node_type), None)


def _primary_parameters(type_node: Node) -> Node | None:
    """A type's primary-constructor parameter list, if it declares one."""
    params = type_node.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        params = _first_named_child(type_node, cs.TS_CSHARP_PARAMETER_LIST)
    return params


@lru_cache(maxsize=_SCOPE_CACHE_SIZE)
def primary_parameter_types(type_node: Node) -> tuple[tuple[str, str], ...]:
    """Class and struct primary parameters are lexical, not properties.

    A declared member of the same name wins in method bodies. Keep these
    bindings out of the field map used by callers and derived types.
    """
    if type_node.type not in (
        cs.TS_CSHARP_CLASS_DECLARATION,
        cs.TS_CSHARP_STRUCT_DECLARATION,
    ):
        return ()
    parameters: dict[str, str] = {}
    _record_parameter_types(type_node, parameters)
    if not parameters:
        return ()
    members = build_field_type_map(type_node)
    return tuple((name, typ) for name, typ in parameters.items() if name not in members)


def primary_parameter_written_type(type_node: Node, name: str) -> str | None:
    """Written type text of an unshadowed class or struct primary parameter."""
    if type_node.type not in (
        cs.TS_CSHARP_CLASS_DECLARATION,
        cs.TS_CSHARP_STRUCT_DECLARATION,
    ):
        return None
    param_list = _primary_parameters(type_node)
    if param_list is None or name in build_field_type_map(type_node):
        return None
    for child in param_list.named_children:
        if (
            child.type == cs.TS_CSHARP_PARAMETER
            and _text(child.child_by_field_name(cs.FIELD_NAME)) == name
        ):
            return _text(child.child_by_field_name(cs.FIELD_TYPE))
    return None


def _declarator_names(field: Node) -> Iterator[str | None]:
    """The name of each declarator of a field or event field declaration."""
    for declaration in field.named_children:
        if declaration.type == cs.TS_CSHARP_VARIABLE_DECLARATION:
            yield from (
                _text(declarator.child_by_field_name(cs.FIELD_NAME))
                for declarator in declaration.named_children
                if declarator.type == cs.TS_CSHARP_VARIABLE_DECLARATOR
            )


def _value_names(member: Node) -> Iterator[str | None]:
    """The value names a primary-constructor parameter or type member declares."""
    if member.type in (cs.TS_CSHARP_PARAMETER, cs.TS_CSHARP_PROPERTY_DECLARATION):
        yield _text(member.child_by_field_name(cs.FIELD_NAME))
    elif member.type in _FIELD_DECLARATIONS:
        yield from _declarator_names(member)


@lru_cache(maxsize=_SCOPE_CACHE_SIZE)
def _type_values(type_node: Node) -> frozenset[str]:
    """The fields, properties and primary-constructor parameters of a type."""
    params = _primary_parameters(type_node)
    members = _first_named_child(type_node, cs.TS_CSHARP_DECLARATION_LIST)
    candidates = [
        *(params.named_children if params is not None else ()),
        *(members.named_children if members is not None else ()),
    ]
    return frozenset(
        name for member in candidates for name in _value_names(member) if name
    )


def assigned_method_group(node: Node) -> tuple[Node, str] | None:
    if node.type == cs.TS_ASSIGNMENT_EXPRESSION:
        operator = node.child_by_field_name(cs.FIELD_OPERATOR)
        if safe_decode_text(operator) not in cs.CSHARP_DELEGATE_ASSIGNMENTS:
            return None
        rhs = node.child_by_field_name(cs.FIELD_RIGHT)
    elif node.type == cs.TS_CSHARP_VARIABLE_DECLARATOR:
        # The initializer has no field in tree-sitter-c-sharp.
        values = [c for c in node.named_children if not c.is_extra]
        rhs = values[-1] if len(values) > 1 else None
    else:
        return None
    if rhs is None or rhs.type not in (
        cs.TS_CSHARP_IDENTIFIER,
        cs.TS_CSHARP_GENERIC_NAME,
        cs.TS_CSHARP_MEMBER_ACCESS_EXPRESSION,
    ):
        return None
    name = safe_decode_text(rhs)
    if not name:
        return None
    if rhs.type == cs.TS_CSHARP_IDENTIFIER and binds_value(rhs, name):
        return None
    return rhs, strip_generic_arguments(name)


def binds_value(site: Node, name: str) -> bool:
    """Whether `name` at `site` may name a parameter, local or member value."""
    current = site.parent
    while current is not None:
        if current.type in _TYPE_DECLARATIONS and name in _type_values(current):
            return True
        current = current.parent
    return binds_local(site, name)


def binds_local(site: Node, name: str) -> bool:
    """Whether `name` at `site` may name a parameter or local in scope there:
    of the type member holding it, or a top-level statement's."""
    return local_binder(site, name) is not None


def local_binder(site: Node, name: str) -> Node | None:
    """The binder of the parameter or local `name` in scope at `site`, of
    the type member holding it or a top-level statement's; None when none
    is."""
    child: Node = site
    current = site.parent
    top_level = False
    while current is not None:
        if (
            current.type == cs.TS_CSHARP_DECLARATION_LIST
            and child.type not in _TYPE_DECLARATIONS
            and current.parent is not None
            and current.parent.type in _TYPE_DECLARATIONS
            and (binder := _member_binder(child, name, site)) is not None
        ):
            return binder
        top_level = top_level or current.type == "global_statement"
        child, current = current, current.parent
    # Top-level statements share their outermost locals across the file.
    return _member_binder(child, name, site) if top_level else None
