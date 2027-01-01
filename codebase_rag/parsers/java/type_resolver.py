from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

from ... import constants as cs
from ...types_defs import ASTNode, NodeType
from ..class_ingest.utils import find_child_by_type
from ..utils import module_qn_for_entity
from .utils import (
    extract_superclass,
    extract_type_identifier_name,
    find_package_start_index,
    is_private_java_declaration,
    safe_decode_text,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ...types_defs import (
        ASTCacheProtocol,
        FunctionRegistryTrieProtocol,
        SimpleNameLookup,
    )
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

# Where a type declaration is a member or a file's own, not a method body's.
_JAVA_MEMBER_TYPE_PARENTS = frozenset(
    {
        cs.TS_PROGRAM,
        cs.TS_CLASS_BODY,
        cs.TS_INTERFACE_BODY,
        cs.TS_JAVA_ENUM_BODY_DECLARATIONS,
        cs.TS_JAVA_ANNOTATION_TYPE_BODY,
    }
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


class JavaEnclosingClass(NamedTuple):
    """A class body around a call: a named class's, or an anonymous one's."""

    # What its methods' qualified names start with below the module. An
    # anonymous class has no name of its own, so the method around it stands in.
    path: str
    anonymous_base: str | None = None


class JavaCallScope(NamedTuple):
    # From the innermost class outwards. An annotation declaration can
    # qualify a nested type but cannot be the receiver of a qualified this.
    receivers: tuple[str, ...] = ()
    anonymous_base: str | None = None
    # The innermost receiver class's qualified name below the module, set by
    # the walk over a whole file.
    path: str | None = None
    # Every class body around the node, innermost first, set by the same walk.
    enclosing: tuple[JavaEnclosingClass, ...] = ()

    def enter(self, node: ASTNode, parent: ASTNode | None) -> JavaCallScope:
        if node.type in _JAVA_TYPE_DECL_AST_TYPES and (name := _declared_name(node)):
            return JavaCallScope((name, *self.receivers))
        if node.type == cs.TS_CLASS_BODY:
            if parent is not None and parent.type == cs.TS_OBJECT_CREATION_EXPRESSION:
                declared = safe_decode_text(parent.child_by_field_name(cs.FIELD_TYPE))
                base = declared.split(cs.CHAR_ANGLE_OPEN, 1)[0] if declared else None
                return self._replace(anonymous_base=base)
        return self


class JavaLocalType(NamedTuple):
    """A type declared in a method body, which its name means from its own
    declaration to the end of the block around it (JLS 6.3), or a member of a
    record or an annotation type, which its name means in all of that body."""

    start: int
    line: int
    block_end: int
    # Its qualified name below the module, without a repeat's line.
    path: str


def _innermost_type_at(
    types: Sequence[JavaLocalType], offset: int
) -> JavaLocalType | None:
    # A record's member counts from the start of the record's body, so an outer
    # one can come after an inner one in the list.
    open_types = [found for found in types if found.start <= offset < found.block_end]
    return max(open_types, key=lambda found: found.start) if open_types else None


class JavaClassHeaders(NamedTuple):
    """What one file's type declarations name in their headers.

    Names are kept as written: resolving one reads the import map and the
    registry, so it happens at lookup time exactly as before. `supertypes`
    holds each type's superclass and the interfaces its header names, by the
    type's qualified name below the module: two nested classes of one file
    can share a simple name. The type's start comes first, as which type of
    a method's block or of a record a name means depends on the position.
    """

    type_names: tuple[str, ...]
    supertypes: dict[str, tuple[int, str | None, tuple[str, ...]]]
    starts: list[int]
    scopes: list[JavaCallScope]
    local_types: dict[str, list[JavaLocalType]]
    # Apart from the local types: a qualified name leaves out the record or
    # annotation type a member stands in, so only its position tells.
    unscoped_members: dict[str, list[JavaLocalType]]

    def local_type_at(self, name: str, offset: int) -> JavaLocalType | None:
        """The local type `name` means at `offset`: the last one declared
        before it whose block is still open is the innermost."""
        return _innermost_type_at(self.local_types.get(name, ()), offset)

    def unscoped_member_at(self, name: str, offset: int) -> JavaLocalType | None:
        """The member `name` of the record or annotation type around `offset`."""
        return _innermost_type_at(self.unscoped_members.get(name, ()), offset)

    def scope_at(self, offset: int) -> JavaCallScope:
        return self.scopes[bisect_right(self.starts, offset) - 1]


def _declared_name(node: ASTNode) -> str | None:
    name_node = node.child_by_field_name(cs.FIELD_NAME)
    return safe_decode_text(name_node) if name_node else None


def _interface_type_names(class_node: ASTNode) -> tuple[str, ...]:
    # The grammar gives an interface's `extends` clause no field name.
    clause = class_node.child_by_field_name(cs.FIELD_INTERFACES) or find_child_by_type(
        class_node, cs.TS_JAVA_EXTENDS_INTERFACES
    )
    if clause is None:
        return ()
    return tuple(
        name
        for type_list in clause.children
        if type_list.type == cs.TS_TYPE_LIST
        for entry in type_list.children
        if (name := extract_type_identifier_name(entry))
    )


def _record_local_type(
    node: ASTNode,
    parent: ASTNode | None,
    owner: ASTNode | None,
    name: str,
    path: str,
    local_types: dict[str, list[JavaLocalType]],
    unscoped_members: dict[str, list[JavaLocalType]],
) -> None:
    if parent is None:
        return
    if parent.type not in _JAVA_MEMBER_TYPE_PARENTS:
        local_types.setdefault(name, []).append(
            JavaLocalType(
                node.start_byte, node.start_point[0] + 1, parent.end_byte, path
            )
        )
    elif owner is not None and (
        owner.type in cs.JAVA_CLASS_NODE_TYPES
        and owner.type not in cs.FQN_JAVA_SCOPE_TYPES
    ):
        unscoped_members.setdefault(name, []).append(
            JavaLocalType(
                parent.start_byte, node.start_point[0] + 1, parent.end_byte, path
            )
        )


def collect_java_class_headers(root: ASTNode) -> JavaClassHeaders:
    """Every class header of the file, read off one pre-order walk."""
    type_names: list[str] = []
    supertypes: dict[str, tuple[int, str | None, tuple[str, ...]]] = {}
    # Record only scope transitions in source order. Siblings inherit their
    # parent's scope, so leaving a nested class restores the previous one.
    starts = [0]
    scopes = [JavaCallScope()]
    local_types: dict[str, list[JavaLocalType]] = {}
    unscoped_members: dict[str, list[JavaLocalType]] = {}
    type_paths: set[str] = set()
    # The names around a node that a type's qualified name spells out below
    # the module: a record's or an annotation type's is not among them.
    # Each node goes with its parent and the parent's own.
    stack: list[
        tuple[ASTNode, ASTNode | None, ASTNode | None, tuple[str, ...], JavaCallScope]
    ] = [(root, None, None, (), scopes[0])]
    while stack:
        node, parent, owner, path, outer = stack.pop()
        scope = outer.enter(node, parent)
        if node.type in cs.JAVA_CLASS_NODE_TYPES and (name := _declared_name(node)):
            natural = cs.SEPARATOR_DOT.join((*path, name))
            _record_local_type(
                node, parent, owner, name, natural, local_types, unscoped_members
            )
            # The registry files a later declaration of a name under its line.
            type_path = (
                f"{natural}{cs.DUP_QN_MARKER}{node.start_point[0] + 1}"
                if natural in type_paths
                else natural
            )
            type_paths.add(type_path)
            if node.type in _JAVA_TYPE_DECL_AST_TYPES:
                scope = scope._replace(
                    path=type_path,
                    enclosing=(JavaEnclosingClass(type_path), *outer.enclosing),
                )
            if node.type in _JAVA_HEADER_DECL_TYPES:
                type_names.append(name)
            if node.type in _JAVA_TYPE_DECL_AST_TYPES:
                supertypes[type_path] = (
                    node.start_byte,
                    extract_superclass(node),
                    _interface_type_names(node),
                )
        elif node.type == cs.TS_CLASS_BODY and scope is not outer:
            anonymous = JavaEnclosingClass(
                cs.SEPARATOR_DOT.join(path), scope.anonymous_base
            )
            scope = scope._replace(enclosing=(anonymous, *outer.enclosing))
        if scope is not scopes[-1]:
            starts.append(node.start_byte)
            scopes.append(scope)
        if node.type in cs.FQN_JAVA_SCOPE_TYPES and (declared := _declared_name(node)):
            path = (*path, declared)
        stack.extend(
            (child, node, parent, path, scope) for child in reversed(node.children)
        )
    return JavaClassHeaders(
        tuple(type_names), supertypes, starts, scopes, local_types, unscoped_members
    )


class JavaTypeResolverMixin:
    __slots__ = ()
    import_processor: ImportProcessor
    function_registry: FunctionRegistryTrieProtocol
    simple_name_lookup: SimpleNameLookup
    module_qn_to_file_path: dict[str, Path]
    ast_cache: ASTCacheProtocol
    _fqn_to_module_qn: dict[str, list[str]]
    class_inheritance: dict[str, list[str]]
    _class_headers: dict[Path, JavaClassHeaders]
    _supertype_walks: dict[str, tuple[str, ...]]
    _overriding_first: dict[str, tuple[str, ...]]
    # Annotation only, never a def: this mixin precedes JavaMethodResolverMixin
    # in the MRO, so a stub here would shadow the real implementation.
    _java_direct_supertypes: Callable[..., tuple[list[str], bool]]
    _java_type_declaration: Callable[..., ASTNode | None]
    _instance_type_ref: Callable[..., str]
    same_package_type_qn: Callable[..., str | None]
    wildcard_import_type_qn: Callable[..., str | None]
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
        innermost first: `module.Outer.Inner`, then `module.Outer`. A local
        type's holds the method around it, `module.Outer.run.Local`."""
        # Each type's name, after the methods between it and the next type out.
        names: list[list[str]] = []
        current = scope.parent
        while current is not None:
            if current.type in _JAVA_TYPE_DECL_AST_TYPES:
                if not (name := _declared_name(current)):
                    return []
                names.append([name])
            elif names and current.type in cs.JAVA_METHOD_NODE_TYPES:
                if not (name := _declared_name(current)):
                    return []
                names[-1].insert(0, name)
            current = current.parent
        qns: list[str] = []
        enclosing = module_qn
        for path in reversed(names):
            enclosing = cs.SEPARATOR_DOT.join([enclosing, *path])
            qns.append(enclosing)
        qns.reverse()
        return qns

    def _scoped_member_type(
        self, type_name: str, module_qn: str, scope: ASTNode
    ) -> str | None:
        # Java reads a simple type name as a member of the innermost
        # enclosing type that declares one, ahead of the file's other types
        # and its imports, so a same-named type elsewhere in the file does
        # not make it ambiguous (Greptile, PR #2973). None hands the name
        # back to the import and same-file lookups, as before scoping. A class
        # declared in the method body around the name comes ahead of both.
        if local := self._local_type(type_name, module_qn, scope):
            return local
        for owner, enclosing in self._scoped_member_owners(type_name, module_qn, scope):
            if member := self._member_type(owner, enclosing, type_name):
                return member
        return None

    def _local_type(self, type_name: str, module_qn: str, scope: ASTNode) -> str | None:
        headers = self._java_class_headers(module_qn)
        if headers is None or not headers.local_types:
            return None
        return self._local_type_qn(
            headers.local_type_at(type_name, scope.start_byte), module_qn
        )

    def _local_type_qn(self, local: JavaLocalType | None, module_qn: str) -> str | None:
        if local is None:
            return None
        qn = f"{module_qn}{cs.SEPARATOR_DOT}{local.path}"
        # Two blocks of one method may each declare the name: a later
        # declaration is filed under its line.
        for spelled in (f"{qn}{cs.DUP_QN_MARKER}{local.line}", qn):
            if self.function_registry.get(spelled) in JAVA_TYPE_DECL_NODE_TYPES:
                return spelled
        return None

    def annotation_type_qn(
        self, name: str, module_qn: str, scope_qn: str, offset: int | None = None
    ) -> str | None:
        """The project type the `name` of an annotation or a supertype means in
        the declaration `scope_qn`, a type or the method a local type stands
        in, and where known at `offset` in the file."""
        head, _, path = name.partition(cs.SEPARATOR_DOT)
        found = self._visible_type(head, module_qn, scope_qn, offset)
        if not path:
            return found
        # A class in scope hides a package of its name (JLS 6.4.2).
        for member in path.split(cs.SEPARATOR_DOT):
            if found is None:
                break
            found = self._own_or_inherited_type(found, member)
        return found or self._static_import_class_qn(name, module_qn)

    def _visible_type(
        self, name: str, module_qn: str, scope_qn: str, offset: int | None
    ) -> str | None:
        # Most annotations name a JDK type, which no walk below can find.
        if not any(
            self.function_registry.get(qn) in JAVA_TYPE_DECL_NODE_TYPES
            for qn in self.simple_name_lookup.get(name, ())
        ):
            return None
        placed = self._types_placed_at(name, module_qn, offset)
        scope = scope_qn
        while True:
            if found := placed.get(scope):
                return found
            if len(scope) <= len(module_qn):
                break
            # A method's name alone would also find a type of a closed block.
            if (
                offset is None
                or self.function_registry.get(scope) in JAVA_TYPE_DECL_NODE_TYPES
            ) and (member := self._own_or_inherited_type(scope, name)):
                return member
            scope = scope.rpartition(cs.SEPARATOR_DOT)[0]
        resolved = self._instance_type_ref(name, module_qn)
        if self.function_registry.get(resolved) in JAVA_TYPE_DECL_NODE_TYPES:
            return resolved
        return None

    def _types_placed_at(
        self, name: str, module_qn: str, offset: int | None
    ) -> dict[str, str]:
        """The types `name` means at `offset` by position, not by qualified
        name alone, each under the scope its qualified name puts it in."""
        if offset is None or not (headers := self._java_class_headers(module_qn)):
            return {}
        found = (
            headers.unscoped_member_at(name, offset),
            headers.local_type_at(name, offset),
        )
        # Both can be under one scope, as a record is not in a qualified name.
        # The inner one starts later, and it is the one to keep.
        return {
            qn.rpartition(cs.SEPARATOR_DOT)[0]: qn
            for placed in sorted(filter(None, found), key=lambda each: each.start)
            if (qn := self._local_type_qn(placed, module_qn))
        }

    def _own_or_inherited_type(self, owner_qn: str, name: str) -> str | None:
        if own := self._member_type(owner_qn, owner_qn, name):
            return own
        if self.function_registry.get(owner_qn) not in JAVA_TYPE_DECL_NODE_TYPES:
            return None
        return next(
            (
                member
                for supertype in self._type_and_supertypes(owner_qn)[1:]
                if (member := self._member_type(supertype, owner_qn, name))
            ),
            None,
        )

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
            or self.wildcard_import_type_qn(type_name, module_qn)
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

    def _written_supertypes(
        self, class_qn: str
    ) -> tuple[str, int, str | None, tuple[str, ...]] | None:
        """The class's module and start, then the superclass and the interfaces
        its header names, as written."""
        module_qn = module_qn_for_entity(class_qn, self.module_qn_to_file_path)
        if not module_qn or not (headers := self._java_class_headers(module_qn)):
            return None
        path = class_qn[len(module_qn) + len(cs.SEPARATOR_DOT) :]
        if (written := headers.supertypes.get(path)) is None:
            return None
        return module_qn, *written

    def _supertype_qn(
        self, name: str, class_qn: str, module_qn: str, start: int
    ) -> str:
        # A header names a type from the scope the class is declared in: a
        # nested class's superclass may be a sibling, or a member type its
        # outer class inherits, that shares its name with others in the file.
        scope_qn = class_qn.rpartition(cs.SEPARATOR_DOT)[0]
        return self.annotation_type_qn(
            name, module_qn, scope_qn, start
        ) or self._resolve_java_type_name(name, module_qn)

    def _get_superclass_name(self, class_qn: str) -> str | None:
        if (written := self._written_supertypes(class_qn)) is None:
            return None
        module_qn, start, superclass, _ = written
        return (
            self._supertype_qn(superclass, class_qn, module_qn, start)
            if superclass
            else None
        )

    def _get_implemented_interfaces(self, class_qn: str) -> list[str]:
        if (written := self._written_supertypes(class_qn)) is None:
            return []
        module_qn, start, _, interfaces = written
        return [
            self._supertype_qn(name, class_qn, module_qn, start) for name in interfaces
        ]

    def _supertypes_overriding_first(self, class_qn: str) -> tuple[str, ...]:
        """Every supertype of `class_qn`, each ahead of its own supertypes, so
        an override comes before the method it overrides (JLS 8.4.8, 9.4.1).

        Empty below a library superclass: its methods win over an interface's,
        and what it declares is not known here."""
        # Every call whose method no class declares asks, so an answer is kept
        # until the pass's memos are reset.
        if (known := self._overriding_first.get(class_qn)) is not None:
            return known
        finished: list[str] = []
        seen: set[str] = set()
        stack = [(class_qn, False)]
        while stack:
            current, supertypes_done = stack.pop()
            if supertypes_done:
                finished.append(current)
                continue
            if current in seen:
                continue
            seen.add(current)
            stack.append((current, True))
            superclass = self._get_superclass_name(current)
            if superclass and superclass not in self.function_registry:
                finished.clear()
                break
            stack.extend(
                (supertype, False)
                for supertype in (
                    *((superclass,) if superclass else ()),
                    *self._get_implemented_interfaces(current),
                )
            )
        order = self._overriding_first[class_qn] = tuple(reversed(finished))[1:]
        return order

    def _get_current_class_name(self, module_qn: str) -> str | None:
        if cs.SEPARATOR_DOT not in module_qn or not (
            headers := self._java_class_headers(module_qn)
        ):
            return None
        if not headers.type_names:
            return None
        return f"{module_qn}{cs.SEPARATOR_DOT}{headers.type_names[0]}"
