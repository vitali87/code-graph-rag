"""The classes PHP members and functions are declared to hold or return.

`$this->store()->save()` calls the `save` of the class `store()` says it
returns. Only declared types are read: a member without one has no class
here, and a class the project does not declare is `EXTERNAL`.
"""

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import LANGUAGE_FQN_SPECS
from ...utils.fqn_resolver import scoped_name_parts
from ..utils import safe_decode_text
from .callables import declared_class, relative_scope, typed_properties
from .class_names import (
    ClassPath,
    NameScope,
    ascii_fold,
    declared_name,
    name_scope,
    properties_of,
    written_class_path,
)
from .utils import type_declaration_qn

if TYPE_CHECKING:
    from ..call_resolver import CallResolver

# A class known by name which is no single class of the project.
EXTERNAL = ""

# A written class, or the one a relative name stands for where it is read.
PhpType = ClassPath | cs.PhpRelativeScope

_TYPE_DECLARATIONS = frozenset(cs.SPEC_PHP_CLASS_TYPES)
_FUNCTIONS = frozenset(cs.FQN_PHP_FUNCTION_TYPES)


class ClassMembers(NamedTuple):
    """The declared class of each member, None for a member without one."""

    path: ClassPath
    is_trait: bool
    # Keyed by folded name: PHP compares method names without their case.
    returns: dict[str, PhpType | None]
    # Keyed as written, `$name`.
    properties: dict[str, PhpType | None]


class PropertyType(NamedTuple):
    class_qn: str
    written: PhpType | None


class _FileTypes(NamedTuple):
    classes: dict[str, ClassMembers]
    functions: dict[str, PhpType | None]


def _file_types(root: Node, module_qn: str) -> _FileTypes:
    # The body of a function is not searched. A class declared in one is
    # rare, and its members then count as unknown.
    spec = LANGUAGE_FQN_SPECS[cs.SupportedLanguage.PHP]
    found = _FileTypes({}, {})
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in _TYPE_DECLARATIONS:
            found.classes[type_declaration_qn(node, module_qn)] = _members(node)
        elif node.type == cs.TS_PHP_FUNCTION_DEFINITION:
            name = safe_decode_text(node.child_by_field_name(cs.FIELD_NAME)) or ""
            parts = scoped_name_parts(node.parent, spec, module_qn, None)
            qn = cs.SEPARATOR_DOT.join([module_qn, *parts, name])
            found.functions[qn] = _named_type(
                declared_class(node, cs.FIELD_RETURN_TYPE), name_scope(node)
            )
        elif node.type not in _FUNCTIONS:
            stack.extend(node.named_children)
    return found


def _members(declaration: Node) -> ClassMembers:
    names = name_scope(declaration)
    name = safe_decode_text(declaration.child_by_field_name(cs.FIELD_NAME)) or ""
    is_trait = declaration.type == cs.TS_PHP_TRAIT_DECLARATION
    members = ClassMembers((*names.namespace, name), is_trait, {}, {})
    body = declaration.child_by_field_name(cs.FIELD_BODY)
    for member in body.named_children if body else ():
        for name_node, written in typed_properties(member):
            if name := safe_decode_text(name_node):
                members.properties[name] = _named_type(written, names)
        if member.type == cs.TS_PHP_METHOD_DECLARATION and (
            name := safe_decode_text(member.child_by_field_name(cs.FIELD_NAME))
        ):
            members.returns[ascii_fold(name)] = _named_type(
                declared_class(member, cs.FIELD_RETURN_TYPE), names
            )
    return members


def _named_type(written: Node | None, names: NameScope) -> PhpType | None:
    if written is None:
        return None
    relative = relative_scope(safe_decode_text(written) or "")
    return relative or written_class_path(written, names)


class MemberTypes:
    """What the classes of the project say about their members.

    Each file is read once, when a receiver first leads to it.
    """

    def __init__(self, resolver: "CallResolver") -> None:
        self._resolver = resolver
        self._files: dict[str, _FileTypes] = {}

    def clear(self) -> None:
        self._files.clear()

    def class_at(self, path: ClassPath, module_qn: str) -> str | None:
        """The one class `path` names for a file, None when there is none.

        Separate scripts can each declare their own class of one name. A file
        that is one of them means its own.
        """
        imports = self._resolver.import_processor
        name = ascii_fold(cs.SEPARATOR_DOT.join(path))
        owners = list(imports.php_class_index.get(name, ()))
        if len(owners) > 1:
            modules = imports.php_class_module
            owners = [qn for qn in owners if modules.get(qn) == module_qn]
        return owners[0] if len(owners) == 1 else None

    def functions_at(self, path: ClassPath, module_qn: str) -> tuple[str, ...]:
        """The functions `path` names, the file's own ones before all others."""
        functions = self._resolver.import_processor.php_functions
        return functions.candidates(cs.SEPARATOR_DOT.join(path), module_qn)

    def method_at(self, class_qn: str, name: str) -> str | None:
        hit = self._resolver.php_method_at(class_qn, name)
        return hit[1] if hit else None

    def module_of(self, qualified_name: str) -> str | None:
        modules = self._resolver.import_processor.php_class_module
        return modules.get(qualified_name) or self._resolver._php_module_of(
            qualified_name
        )

    def is_trait(self, class_qn: str) -> bool:
        members = self._class(class_qn)
        return members is not None and members.is_trait

    def method_return(self, method_qn: str) -> PhpType | None:
        class_qn, _, name = method_qn.rpartition(cs.SEPARATOR_DOT)
        members = self._class(class_qn)
        name = name.partition(cs.DUP_QN_MARKER)[0]
        return members.returns.get(ascii_fold(name)) if members else None

    def function_return(self, function_qn: str) -> PhpType | None:
        return self._file(function_qn).functions.get(function_qn)

    def property_type(
        self, class_qn: str, name: str, note: Callable[[str], None]
    ) -> PropertyType | None:
        """The nearest declaration of the property, inherited ones included.

        `note` is told every class that was asked: an edit of any of them can
        change the answer, and no edge leads to it from the file that asks.
        """
        queue = deque([class_qn])
        seen = {class_qn}
        while queue:
            owner = queue.popleft()
            members = self._class(owner)
            path = members.path if members else tuple(owner.split(cs.SEPARATOR_DOT))
            note(properties_of(declared_name(path)))
            if members is not None and name in members.properties:
                return PropertyType(owner, members.properties[name])
            for base in self._resolver.class_inheritance.get(owner, ()):
                if base not in seen:
                    seen.add(base)
                    queue.append(base)
        return None

    def self_class(self, declaring_qn: str, class_qn: str) -> str:
        """The class `self` is in a member that `declaring_qn` declares and
        `class_qn` has: a trait's members belong to the class that uses it."""
        if not self.is_trait(declaring_qn):
            return declaring_qn
        user: str | None = class_qn
        seen: set[str] = set()
        while user and user not in seen:
            if self._uses(user, declaring_qn):
                return user
            seen.add(user)
            user = self.parent_class(user)
        return declaring_qn

    def parent_class(self, class_qn: str) -> str | None:
        """The class `extends` names, EXTERNAL outside the project."""
        kinds = self._resolver.function_registry
        bases = self._resolver.class_inheritance.get(class_qn, ())
        parents = [base for base in bases if not self.is_trait(base)]
        for base in parents:
            if kinds.get(base) == cs.NodeLabel.CLASS:
                return base
        return EXTERNAL if parents else None

    def _uses(self, class_qn: str, trait_qn: str) -> bool:
        stack = [class_qn]
        seen = {class_qn}
        while stack:
            for base in self._resolver.class_inheritance.get(stack.pop(), ()):
                if base == trait_qn:
                    return True
                if base not in seen and self.is_trait(base):
                    seen.add(base)
                    stack.append(base)
        return False

    def _class(self, class_qn: str) -> ClassMembers | None:
        return self._file(class_qn).classes.get(class_qn)

    def _file(self, qualified_name: str) -> _FileTypes:
        module_qn = self.module_of(qualified_name)
        if module_qn is None:
            return _FileTypes({}, {})
        if (known := self._files.get(module_qn)) is None:
            root = self._resolver._cached_module_root(module_qn)
            known = _FileTypes({}, {}) if root is None else _file_types(root, module_qn)
            self._files[module_qn] = known
        return known
