"""Read the element a Java loop walks before receiver typing erases it."""

from __future__ import annotations

from ... import constants as cs
from ...types_defs import ASTNode
from ..utils import safe_decode_text
from .element_types import LibraryType, collection_arguments, collection_declaration
from .utils import dimension_count

# A written type with the node it is written at, which is where its name is
# looked up.
type WrittenType = tuple[str, ASTNode]


def _entry_types(entries: ASTNode, is_library: LibraryType) -> list[ASTNode]:
    """The key and value types of the map an `entrySet()` call reads."""
    owner = entries.child_by_field_name(cs.FIELD_OBJECT)
    declared = collection_declaration(owner) if owner else None
    if declared is None:
        return []
    parts = collection_arguments(declared, cs.JAVA_MAP_TYPES, is_library)
    return parts if len(parts) == 2 else []


def _is_entry_set(value: ASTNode) -> bool:
    return (
        value.type == cs.TS_METHOD_INVOCATION
        and safe_decode_text(value.child_by_field_name(cs.FIELD_NAME))
        == cs.JAVA_ENTRY_SET
    )


def entry_component(
    receiver: ASTNode, types: dict[str, str], is_library: LibraryType
) -> ASTNode | None:
    """The type `entry.getValue()` or `entry.getKey()` has in a loop over a
    map's entries."""
    accessor = safe_decode_text(receiver.child_by_field_name(cs.FIELD_NAME))
    if accessor not in cs.JAVA_ENTRY_ACCESSORS:
        return None
    name = safe_decode_text(receiver.child_by_field_name(cs.FIELD_OBJECT))
    if not name or types.get(name) != cs.JAVA_MAP_ENTRY_TYPE:
        return None
    loop = receiver.parent
    while loop is not None:
        if (
            loop.type == cs.TS_ENHANCED_FOR_STATEMENT
            and safe_decode_text(loop.child_by_field_name(cs.FIELD_NAME)) == name
        ):
            value = loop.child_by_field_name(cs.FIELD_VALUE)
            if value is None or not _is_entry_set(value):
                return None
            parts = _entry_types(value, is_library)
            return parts[cs.JAVA_ENTRY_ACCESSORS.index(accessor)] if parts else None
        loop = loop.parent
    return None


def enhanced_for_type(loop: ASTNode, is_library: LibraryType) -> WrittenType | None:
    """What a loop variable declared `var` holds; None when it is unknown."""
    value = loop.child_by_field_name(cs.FIELD_VALUE)
    if value is None:
        return None
    if _is_entry_set(value):
        typed = _entry_types(value, is_library)
        return (cs.JAVA_MAP_ENTRY_TYPE, value) if typed else None
    declared = collection_declaration(value)
    if declared is None:
        return None
    if declared.type == cs.TS_JAVA_ARRAY_TYPE:
        return _array_element(declared)
    args = collection_arguments(declared, cs.JAVA_COLLECTION_TYPES, is_library)
    written = safe_decode_text(args[0]) if len(args) == 1 else None
    return (written, args[0]) if written else None


def _array_element(array: ASTNode) -> WrittenType | None:
    element = array.child_by_field_name(cs.TS_JAVA_FIELD_ELEMENT)
    written = safe_decode_text(element)
    if element is None or not written:
        return None
    # A loop takes one dimension off: the rows of an `int[][]` are `int[]`.
    dimensions = array.child_by_field_name(cs.TS_JAVA_FIELD_DIMENSIONS)
    left = dimension_count(dimensions) - 1
    return written + cs.JAVA_ARRAY_SUFFIX * left, element
