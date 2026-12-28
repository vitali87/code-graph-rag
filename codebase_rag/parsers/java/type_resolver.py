from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...types_defs import ASTNode, NodeType
from ..utils import module_qn_for_entity
from .utils import (
    find_package_start_index,
    is_private_java_declaration,
    safe_decode_text,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ...types_defs import ASTCacheProtocol, FunctionRegistryTrieProtocol
    from ..import_processor import ImportProcessor

# Node types an imported Java name can declare (records and annotation types
# register as CLASS).
JAVA_TYPE_DECL_NODE_TYPES = (NodeType.CLASS, NodeType.INTERFACE, NodeType.ENUM)

# The declarations a module's "current class" is read from: the first of
# these in the file.
_JAVA_HEADER_DECL_TYPES = (
    cs.TS_CLASS_DECLARATION,
    cs.TS_INTERFACE_DECLARATION,
    cs.TS_ENUM_DECLARATION,
)

# The declarations that open a member-type scope: a simple type name read
# inside one resolves first to a type it declares.
_JAVA_TYPE_DECL_AST_TYPES = frozenset(
    {
        cs.TS_CLASS_DECLARATION,
        cs.TS_INTERFACE_DECLARATION,
        cs.TS_ENUM_DECLARATION,
        cs.TS_RECORD_DECLARATION,
    }
)

# Members that can declare their own type parameters (`<T> void m(T t)`).
_JAVA_GENERIC_MEMBER_DECL_AST_TYPES = frozenset(
    {cs.TS_METHOD_DECLARATION, cs.TS_CONSTRUCTOR_DECLARATION}
)


def _declares_type_parameter(declaration: ASTNode, type_name: str) -> bool:
    params = declaration.child_by_field_name(cs.TS_FIELD_TYPE_PARAMETERS)
    return params is not None and any(
        child.type == cs.TS_TYPE_IDENTIFIER and safe_decode_text(child) == type_name
        for param in params.children
        if param.type == cs.TS_TYPE_PARAMETER
        for child in param.children
    )


def _member_declares_type_parameter(declaration: ASTNode, type_name: str) -> bool:
    return declaration.type in _JAVA_GENERIC_MEMBER_DECL_AST_TYPES and (
        _declares_type_parameter(declaration, type_name)
    )


class JavaCallScope(NamedTuple):
    # From the innermost class outwards. An annotation declaration can
    # qualify a nested type but cannot be the receiver of a qualified this.
    names: tuple[str, ...] = ()
    receivers: tuple[str, ...] = ()
    anonymous_base: str | None = None

    def enter(self, node: ASTNode, parent: ASTNode | None) -> JavaCallScope:
        if node.type in cs.JAVA_CLASS_NODE_TYPES and (name := _declared_name(node)):
            names = (name, *self.names)
            if node.type in _JAVA_TYPE_DECL_AST_TYPES:
                return JavaCallScope(names, (name, *self.receivers))
            return self._replace(names=names)
        if node.type == cs.TS_CLASS_BODY:
            if parent is not None and parent.type == cs.TS_OBJECT_CREATION_EXPRESSION:
                declared = safe_decode_text(parent.child_by_field_name(cs.FIELD_TYPE))
                base = declared.split(cs.CHAR_ANGLE_OPEN, 1)[0] if declared else None
                return self._replace(anonymous_base=base)
        return self


class JavaClassHeaders(NamedTuple):
    """What one file's type declarations name in their headers.

    Names are kept as written: resolving one reads the import map and the
    registry, so it happens at lookup time exactly as before. `superclasses`
    and `interfaces` hold, per class name, the first class declaration a
    pre-order walk of the file reaches that answers the lookup.
    """

    type_names: tuple[str, ...]
    superclasses: dict[str, str]
    interfaces: dict[str, tuple[str, ...]]
    starts: list[int]
    scopes: list[JavaCallScope]

    def scope_at(self, offset: int) -> JavaCallScope:
        return self.scopes[bisect_right(self.starts, offset) - 1]


def _declared_name(node: ASTNode) -> str | None:
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    return safe_decode_text(name_node) if name_node else None


def _header_type_name(parent_node: ASTNode) -> str | None:
    for child in parent_node.children:
        if child.type == cs.TS_GENERIC_TYPE:
            for subchild in child.children:
                if subchild.type == cs.TS_TYPE_IDENTIFIER:
                    return safe_decode_text(subchild)
        elif child.type == cs.TS_TYPE_IDENTIFIER:
            return safe_decode_text(child)
    return None


def _interface_type_names(interfaces_node: ASTNode, names: list[str]) -> None:
    for child in interfaces_node.children:
        if child.type == cs.TS_TYPE_IDENTIFIER:
            if interface_name := safe_decode_text(child):
                names.append(interface_name)
        elif child.children:
            _interface_type_names(child, names)


def _record_superclass(
    class_node: ASTNode, name: str, superclasses: dict[str, str]
) -> None:
    if name in superclasses:
        return
    if (superclass_node := class_node.child_by_field_name(cs.FIELD_SUPERCLASS)) and (
        superclass := _header_type_name(superclass_node)
    ):
        superclasses[name] = superclass


def _record_interfaces(
    class_node: ASTNode,
    name: str,
    interfaces: dict[str, tuple[str, ...]],
    cut: frozenset[str],
) -> frozenset[str]:
    # A class whose `implements` clause names no type (error recovery)
    # answers nothing, and the lookup moves on to the next declaration of
    # that name without looking inside this one, as the per-name walk this
    # index replaced did. `cut` carries such names into the class's body.
    if name in interfaces or name in cut:
        return cut
    if not (interfaces_node := class_node.child_by_field_name(cs.FIELD_INTERFACES)):
        return cut
    names: list[str] = []
    _interface_type_names(interfaces_node, names)
    if names:
        interfaces[name] = tuple(names)
        return cut
    return cut | {name}


def collect_java_class_headers(root: ASTNode) -> JavaClassHeaders:
    """Every class header of the file, read off one pre-order walk."""
    type_names: list[str] = []
    superclasses: dict[str, str] = {}
    interfaces: dict[str, tuple[str, ...]] = {}
    # Record only scope transitions in source order. Siblings inherit their
    # parent's scope, so leaving a nested class restores the previous one.
    starts = [0]
    scopes = [JavaCallScope()]
    stack: list[tuple[ASTNode, ASTNode | None, frozenset[str], JavaCallScope]] = [
        (root, None, frozenset(), scopes[0])
    ]
    while stack:
        node, parent, cut, outer = stack.pop()
        scope = outer.enter(node, parent)
        if scope is not scopes[-1]:
            starts.append(node.start_byte)
            scopes.append(scope)
        if node.type in _JAVA_HEADER_DECL_TYPES and (name := _declared_name(node)):
            type_names.append(name)
            if node.type == cs.TS_CLASS_DECLARATION:
                _record_superclass(node, name, superclasses)
                cut = _record_interfaces(node, name, interfaces, cut)
        stack.extend((child, node, cut, scope) for child in reversed(node.children))
    return JavaClassHeaders(tuple(type_names), superclasses, interfaces, starts, scopes)


class JavaTypeResolverMixin:
    __slots__ = ()
    import_processor: ImportProcessor
    function_registry: FunctionRegistryTrieProtocol
    module_qn_to_file_path: dict[str, Path]
    ast_cache: ASTCacheProtocol
    _fqn_to_module_qn: dict[str, list[str]]
    class_inheritance: dict[str, list[str]]
    _class_headers: dict[Path, JavaClassHeaders]
    _supertype_walks: dict[str, tuple[str, ...]]
    # Annotation only, never a def: this mixin precedes JavaMethodResolverMixin
    # in the MRO, so a stub here would shadow the real implementation.
    _java_direct_supertypes: Callable[..., tuple[list[str], bool]]
    _java_type_declaration: Callable[..., ASTNode | None]
    _instance_type_ref: Callable[..., str]
    same_package_type_qn: Callable[..., str | None]
    _static_import_class_qn: Callable[..., str | None]

    def _module_qn_to_java_fqn(self, module_qn: str) -> str | None:
        parts = module_qn.split(cs.SEPARATOR_DOT)
        package_start_idx = find_package_start_index(parts)
        if package_start_idx is None:
            return None
        class_parts = parts[package_start_idx:]
        return cs.SEPARATOR_DOT.join(class_parts) if class_parts else None

    def _calculate_module_distance(
        self, candidate_qn: str, caller_module_qn: str
    ) -> int:
        caller_parts = caller_module_qn.split(cs.SEPARATOR_DOT)
        candidate_parts = candidate_qn.split(cs.SEPARATOR_DOT)

        common_prefix = 0
        for caller_part, candidate_part in zip(caller_parts, candidate_parts):
            if caller_part == candidate_part:
                common_prefix += 1
            else:
                break

        base_distance = max(len(caller_parts), len(candidate_parts)) - common_prefix

        if (
            len(caller_parts) > 1
            and candidate_parts[: len(caller_parts) - 1] == caller_parts[:-1]
        ):
            base_distance -= 1

        return max(base_distance, 0)

    def _rank_module_candidates(
        self,
        candidates: list[str],
        class_qn: str,
        current_module_qn: str | None,
    ) -> list[str]:
        if not candidates or not current_module_qn:
            return candidates

        ranked: list[tuple[tuple[int, int, int], str]] = []
        for idx, candidate in enumerate(candidates):
            candidate_fqn = self._module_qn_to_java_fqn(candidate)

            if candidate_fqn == class_qn:
                match_penalty = 0
            elif candidate_fqn and class_qn.endswith(candidate_fqn):
                match_penalty = 1
            else:
                match_penalty = 2

            distance = self._calculate_module_distance(candidate, current_module_qn)
            ranked.append(((match_penalty, distance, idx), candidate))

        ranked.sort(key=lambda item: item[0])
        return [candidate for _, candidate in ranked]

    def _find_registry_entries_under(self, prefix: str) -> Iterable[tuple[str, str]]:
        finder = getattr(self.function_registry, cs.METHOD_FIND_WITH_PREFIX, None)
        if callable(finder):
            # The trie answers prefix lookups, so its result stands empty
            # or not; the scan below stays only for registries without it.
            return finder(prefix)

        items = getattr(self.function_registry, "items", None)
        if callable(items):
            prefix_with_dot = f"{prefix}{cs.SEPARATOR_DOT}"
            return [
                (qn, method_type)
                for qn, method_type in items()
                if qn.startswith(prefix_with_dot) or qn == prefix
            ]

        return []

    def _imported_class_qn(self, target: str, module_qn: str) -> str:
        # A normal import and the class part of a static import name the
        # same type. Find the file boundary before appending the enclosing
        # type and its entire member path (Input.Tok -> Input.Input.Tok).
        if self.function_registry.get(target) in JAVA_TYPE_DECL_NODE_TYPES:
            return target
        return self._static_import_class_qn(target, module_qn) or target

    def _enclosing_type_qns(self, scope: ASTNode, module_qn: str) -> list[str]:
        """The qualified names of the named types enclosing `scope`,
        innermost first: `module.Outer.Inner`, then `module.Outer`."""
        names: list[str] = []
        current = scope.parent
        while current is not None:
            if current.type in _JAVA_TYPE_DECL_AST_TYPES:
                name_node = current.child_by_field_name(cs.FIELD_NAME)
                if name_node is None or not (name := safe_decode_text(name_node)):
                    return []
                names.append(name)
            current = current.parent
        names.reverse()
        return [
            cs.SEPARATOR_DOT.join([module_qn, *names[:depth]])
            for depth in range(len(names), 0, -1)
        ]

    def _scoped_member_type(
        self, type_name: str, module_qn: str, scope: ASTNode
    ) -> str | None:
        # Java reads a simple type name as a member of the innermost
        # enclosing type that declares one, ahead of the file's other types
        # and its imports, so a same-named type elsewhere in the file does
        # not make it ambiguous (Greptile, PR #2973). None hands the name
        # back to the import and same-file lookups, as before scoping.
        for owner, enclosing in self._scoped_member_owners(type_name, module_qn, scope):
            if member := self._member_type(owner, enclosing, type_name):
                return member
        return None

    def _scoped_member_owners(
        self, type_name: str, module_qn: str, scope: ASTNode
    ) -> Iterator[tuple[str, str]]:
        """The types whose members `type_name` may name from `scope`, in
        lookup order, each with the enclosing type it is read from."""
        # Each enclosing type's members include those it inherits, ahead of
        # the next type out (JLS 8.5; CodeRabbit, PR #2973).
        # A type parameter named the same is the type variable instead, in
        # javac's order: a method's ahead of every member type around it, a
        # class's after the members it declares but ahead of those it
        # inherits (Greptile, PR #2973). The walk stops there.
        # A generator, so supertypes are only walked once the types nearer
        # the name have missed.
        enclosing_qns = iter(self._enclosing_type_qns(scope, module_qn))
        current = scope.parent
        while current is not None:
            if _member_declares_type_parameter(current, type_name):
                return
            if current.type in _JAVA_TYPE_DECL_AST_TYPES:
                if (enclosing := next(enclosing_qns, None)) is None:
                    return
                yield enclosing, enclosing
                if _declares_type_parameter(current, type_name):
                    return
                for owner in self._type_and_supertypes(enclosing)[1:]:
                    yield owner, enclosing
            current = current.parent

    def _member_type(self, owner: str, enclosing: str, type_name: str) -> str | None:
        member = f"{owner}{cs.SEPARATOR_DOT}{type_name}"
        if (
            member in self.function_registry
            and self.function_registry[member] in JAVA_TYPE_DECL_NODE_TYPES
            and (owner == enclosing or not self._is_private_member(member))
        ):
            return member
        return None

    def _is_private_member(self, member_qn: str) -> bool:
        # A supertype's private member type is not inherited (JLS 8.5), so it
        # must not shadow an import the way an inherited one does (Greptile,
        # PR #2973). The registry holds private nested types too.
        owner = module_qn_for_entity(member_qn, self.module_qn_to_file_path)
        if owner is None:
            return False
        declaration = self._java_type_declaration(member_qn, owner)
        return declaration is not None and is_private_java_declaration(declaration)

    def _type_and_supertypes(self, class_qn: str) -> tuple[str, ...]:
        """`class_qn`, then its superclasses and superinterfaces, nearest
        first, each once."""
        # Every scoped parameter and local walks the hierarchies around it,
        # and reading a type's interfaces reads its declaration, so a walk is
        # kept until the pass's memos are reset.
        if (walk := self._supertype_walks.get(class_qn)) is not None:
            return walk
        order: list[str] = []
        seen = {class_qn}
        pending = [class_qn]
        while pending:
            current = pending.pop(0)
            order.append(current)
            # class_inheritance holds a superclass and an interface's
            # superinterfaces but never the interfaces a class implements,
            # which are read off its declaration, nested or not (CodeRabbit,
            # PR #2973).
            for supertype in self._java_direct_supertypes(current)[0]:
                if supertype not in seen:
                    seen.add(supertype)
                    pending.append(supertype)
        walk = self._supertype_walks[class_qn] = tuple(order)
        return walk

    def _resolve_java_type_name(
        self, type_name: str, module_qn: str, scope: ASTNode | None = None
    ) -> str:
        if not type_name:
            return "Object"

        if cs.SEPARATOR_DOT in type_name:
            return self._qualified_type_name(type_name, module_qn, scope)

        if type_name in cs.JAVA_PRIMITIVE_TYPES:
            return type_name

        if type_name in cs.JAVA_WRAPPER_TYPES:
            return f"{cs.JAVA_LANG_PREFIX}{type_name}"

        if type_name.endswith(cs.JAVA_ARRAY_SUFFIX):
            base_type = type_name[:-2]
            resolved_base = self._resolve_java_type_name(base_type, module_qn, scope)
            return f"{resolved_base}{cs.JAVA_ARRAY_SUFFIX}"

        if cs.CHAR_ANGLE_OPEN in type_name and cs.CHAR_ANGLE_CLOSE in type_name:
            base_type = type_name.split(cs.CHAR_ANGLE_OPEN, maxsplit=1)[0]
            return self._resolve_java_type_name(base_type, module_qn, scope)

        if scope is not None and (
            member := self._scoped_member_type(type_name, module_qn, scope)
        ):
            return member

        if module_qn in self.import_processor.import_mapping:
            import_map = self.import_processor.import_mapping[module_qn]
            if type_name in import_map:
                return self._imported_class_qn(import_map[type_name], module_qn)

        return (
            self._module_local_type(type_name, module_qn)
            or self.same_package_type_qn(type_name, module_qn)
            or type_name
        )

    def _qualified_type_name(
        self, type_name: str, module_qn: str, scope: ASTNode | None
    ) -> str:
        # A receiver can be read in another file (holder.token). Bind
        # the enclosing type where the declaration's imports are visible.
        if self.function_registry.get(type_name) in JAVA_TYPE_DECL_NODE_TYPES:
            return type_name
        outer, _, member = type_name.partition(cs.SEPARATOR_DOT)
        owner = (
            scope is not None and self._scoped_member_type(outer, module_qn, scope)
        ) or self._instance_type_ref(outer, module_qn)
        nested = f"{owner}{cs.SEPARATOR_DOT}{member}"
        if self.function_registry.get(nested) in JAVA_TYPE_DECL_NODE_TYPES:
            return nested
        return type_name

    def _is_library_type(self, written: ASTNode, module_qn: str) -> bool:
        """Whether a written type is none the project declares."""
        resolved = self._resolve_java_type_name(
            safe_decode_text(written) or "", module_qn, written
        )
        return self.function_registry.get(resolved) not in JAVA_TYPE_DECL_NODE_TYPES

    def _module_local_type(self, type_name: str, module_qn: str) -> str | None:
        # An enum is a type declaration like a class or an interface: a
        # receiver of a nested enum's type was left untyped (issue #2922).
        same_package_qn = f"{module_qn}{cs.SEPARATOR_DOT}{type_name}"
        if (
            same_package_qn in self.function_registry
            and self.function_registry[same_package_qn] in JAVA_TYPE_DECL_NODE_TYPES
        ):
            return same_package_qn

        # A nested class referenced by its simple name from within the same file
        # (`RECORD_HELPER` typed by the nested `RecordHelper`): the qn is
        # `module.Outer.Nested`, not `module.Nested`, so the direct check above
        # misses it. Ask for this module's definitions of the simple name (by name,
        # as listing the module for each type name cost a large file O(N^2)), used
        # only when unambiguous so a same-named nested type elsewhere cannot
        # mis-resolve.
        nested = [
            qn
            for qn in self.function_registry.find_with_prefix_and_suffix(
                module_qn, type_name
            )
            if self.function_registry[qn] in JAVA_TYPE_DECL_NODE_TYPES
        ]
        if len(nested) == 1:
            return nested[0]

        return None

    def _java_class_headers(self, module_qn: str) -> JavaClassHeaders | None:
        # Call resolution asks for a class's superclass and interfaces once
        # per call site and per level of an inherited-method climb; walking
        # the whole file for each answer cost gson most of its sync (#2470).
        # A tree holds still for a whole call pass, so one walk serves every
        # lookup until the pass's memos are reset.
        file_path = self.module_qn_to_file_path.get(module_qn)
        if file_path is None:
            return None
        if (headers := self._class_headers.get(file_path)) is not None:
            return headers
        if not (entry := self.ast_cache.load(file_path)):
            return None
        headers = collect_java_class_headers(entry[0])
        self._class_headers[file_path] = headers
        return headers

    def _java_call_scope(self, node: ASTNode, module_qn: str) -> JavaCallScope:
        if headers := self._java_class_headers(module_qn):
            return headers.scope_at(node.start_byte)
        # Standalone resolver calls can supply a node without a cached file.
        ancestors: list[ASTNode] = []
        current = node.parent
        while current is not None:
            ancestors.append(current)
            current = current.parent
        scope = JavaCallScope()
        for ancestor in reversed(ancestors):
            scope = scope.enter(ancestor, ancestor.parent)
        return scope

    def _get_superclass_name(self, class_qn: str) -> str | None:
        module_qn, _, class_name = class_qn.rpartition(cs.SEPARATOR_DOT)
        if not module_qn or not (headers := self._java_class_headers(module_qn)):
            return None
        if superclass := headers.superclasses.get(class_name):
            return self._resolve_java_type_name(superclass, module_qn)
        return None

    def _get_implemented_interfaces(self, class_qn: str) -> list[str]:
        module_qn, _, class_name = class_qn.rpartition(cs.SEPARATOR_DOT)
        if not module_qn or not (headers := self._java_class_headers(module_qn)):
            return []
        return [
            self._resolve_java_type_name(interface, module_qn)
            for interface in headers.interfaces.get(class_name, ())
        ]

    def _get_current_class_name(self, module_qn: str) -> str | None:
        if cs.SEPARATOR_DOT not in module_qn or not (
            headers := self._java_class_headers(module_qn)
        ):
            return None
        if not headers.type_names:
            return None
        return f"{module_qn}{cs.SEPARATOR_DOT}{headers.type_names[0]}"
