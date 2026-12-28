"""Whether a JS/TS module holds a variable another file's class types.

`const store = new Store()` gives every importer's `store.save()` its callee,
so a change to the file of `Store` moves calls in files that import only the
module holding `store` (issue #3115).
"""

import re
from collections.abc import Collection, Iterator

from tree_sitter import Node

from .. import constants as cs
from .utils import safe_decode_text

_NAME = re.compile(r"[^\W\d][\w$]*|\$[\w$]*")


def _js_module_declarators(root: Node) -> Iterator[Node]:
    for statement in root.named_children:
        declaration = (
            statement.child_by_field_name(cs.FIELD_DECLARATION)
            if statement.type == cs.TS_EXPORT_STATEMENT
            else statement
        )
        if declaration is not None and declaration.type in (
            cs.TS_LEXICAL_DECLARATION,
            cs.TS_VARIABLE_DECLARATION,
        ):
            for child in declaration.named_children:
                if child.type == cs.TS_VARIABLE_DECLARATOR:
                    yield child


def _js_type_source(declarator: Node) -> Node | None:
    """What types the variable: its annotation, else what it constructs or
    calls, without the arguments."""
    if (annotation := declarator.child_by_field_name(cs.FIELD_TYPE)) is not None:
        return annotation
    value = declarator.child_by_field_name(cs.FIELD_VALUE)
    if value is None:
        return None
    return value.child_by_field_name(cs.FIELD_CONSTRUCTOR) or value.child_by_field_name(
        cs.FIELD_FUNCTION
    )


def js_module_holds_instance(root: Node, names: Collection[str]) -> bool:
    """Whether a module-level variable's type is written with one of `names`."""
    return any(
        source is not None
        and not set(_NAME.findall(safe_decode_text(source) or "")).isdisjoint(names)
        for source in map(_js_type_source, _js_module_declarators(root))
    )
