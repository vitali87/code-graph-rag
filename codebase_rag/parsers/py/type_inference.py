from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from tree_sitter import Node

from ... import constants as cs
from ... import logs as lg
from ...types_defs import (
    FunctionRegistryTrieProtocol,
    LanguageQueries,
    SimpleNameLookup,
)
from ..import_processor import ImportProcessor
from .ast_analyzer import PythonAstAnalyzerMixin, pattern_rebinds, scope_facts
from .definition_index import PythonDefinitionIndexes
from .dependency_injection import PytestFixtures
from .expression_analyzer import PythonExpressionAnalyzerMixin
from .type_bounds import inline_bounds, typevar_bound
from .utils import (
    AssignmentScope,
    external_class_may_bind,
    factory_result,
    first_parameter,
)
from .variable_analyzer import PythonVariableAnalyzerMixin
from .with_analyzer import PythonWithBindingMixin

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ..factory import ASTCacheProtocol
    from ..js_ts import JsTypeInferenceEngine


# A name an annotation reads by itself, not as an attribute of another.
_BARE_NAME = re.compile(r"(?<![\w.])[^\W\d]\w*")
# Node types whose BODY is an inner scope; the named fields listed are the
# parts that still evaluate in the enclosing scope.
_INNER_SCOPE_OUTER_FIELDS: dict[str, tuple[str, ...]] = {
    cs.TS_PY_FUNCTION_DEFINITION: (cs.FIELD_PARAMETERS, cs.FIELD_RETURN_TYPE),
    cs.TS_PY_LAMBDA: (cs.FIELD_PARAMETERS, cs.FIELD_RETURN_TYPE),
    cs.TS_PY_CLASS_DEFINITION: (cs.FIELD_SUPERCLASSES,),
}
# Binding nodes whose target is the `left` field.
_LEFT_TARGET_TYPES = frozenset(
    {cs.TS_PY_ASSIGNMENT, cs.TS_PY_AUGMENTED_ASSIGNMENT, cs.TS_PY_FOR_STATEMENT}
)
# Destructuring targets whose identifiers are bindings; anything else under a
# target (attribute, subscript, call) is a mutation, not a rebinding. A plain
# `tuple` / `list` appears only under `as_pattern_target`
# (`with f() as (a, self):`), where it destructures like a pattern.
_PATTERN_TYPES = frozenset(
    {
        cs.TS_PY_PATTERN_LIST,
        cs.TS_PY_TUPLE_PATTERN,
        cs.TS_PY_LIST_PATTERN,
        cs.TS_PY_AS_PATTERN_TARGET,
        cs.TS_PY_TUPLE,
        cs.TS_PY_LIST,
    }
)


class PythonTypeInferenceEngine(
    PythonExpressionAnalyzerMixin,
    PythonWithBindingMixin,
    PythonAstAnalyzerMixin,
    PythonVariableAnalyzerMixin,
):
    __slots__ = (
        "import_processor",
        "function_registry",
        "repo_path",
        "project_name",
        "ast_cache",
        "queries",
        "module_qn_to_file_path",
        "class_inheritance",
        "simple_name_lookup",
        "_js_type_inference_getter",
        "_method_return_type_cache",
        "_type_inference_in_progress",
        "_available_classes_cache",
        "_enum_members",
        "_self_assignment_cache",
        "_class_member_type_cache",
        "_definition_indexes",
        "fixtures",
    )

    def __init__(
        self,
        import_processor: ImportProcessor,
        function_registry: FunctionRegistryTrieProtocol,
        repo_path: Path,
        project_name: str,
        ast_cache: ASTCacheProtocol,
        queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        module_qn_to_file_path: dict[str, Path],
        class_inheritance: dict[str, list[str]],
        simple_name_lookup: SimpleNameLookup,
        js_type_inference_getter: Callable[[], JsTypeInferenceEngine],
    ):
        self.import_processor = import_processor
        self.function_registry = function_registry
        self.repo_path = repo_path
        self.project_name = project_name
        self.ast_cache = ast_cache
        self.queries = queries
        self.module_qn_to_file_path = module_qn_to_file_path
        self.class_inheritance = class_inheritance
        self.simple_name_lookup = simple_name_lookup
        self._js_type_inference_getter = js_type_inference_getter

        self._method_return_type_cache: dict[str, str | None] = {}
        self._type_inference_in_progress: set[str] = set()
        # Each enum's members by its qualified name. A Node as the key, or in
        # the value, would keep the enum's whole tree alive for the run.
        self._enum_members: dict[str, frozenset[str]] = {}
        self._available_classes_cache: dict[str, list[str]] = {}
        # Keyed by place: a Node in the key keeps its tree alive, as above, and
        # a freed wrapper's id() is reused by unrelated nodes, whose stale hits
        # varied with memory layout. An edit can leave every place as it was, so
        # each run and reingest starts with none.
        self._self_assignment_cache: dict[AssignmentScope, dict[str, str] | None] = {}
        self._class_member_type_cache: dict[str, dict[str, str]] = {}
        self._definition_indexes = PythonDefinitionIndexes()
        self.fixtures = PytestFixtures(self)

    @staticmethod
    def _first_parameter_name(def_node: Node) -> str | None:
        first = first_parameter(def_node)
        if first is not None and first.type != cs.TS_PY_IDENTIFIER:
            first = next(
                (c for c in first.named_children if c.type == cs.TS_PY_IDENTIFIER), None
            )
        if first is None or first.text is None:
            return None
        return first.text.decode(cs.ENCODING_UTF8)

    @staticmethod
    def _parameter_names(def_node: Node) -> set[str]:
        params = def_node.child_by_field_name(cs.FIELD_PARAMETERS)
        names: set[str] = set()
        for param in params.named_children if params else []:
            ident = (
                param
                if param.type == cs.TS_PY_IDENTIFIER
                else next(
                    (c for c in param.named_children if c.type == cs.TS_PY_IDENTIFIER),
                    None,
                )
            )
            if ident is not None and ident.text is not None:
                names.add(ident.text.decode(cs.ENCODING_UTF8))
        return names

    @staticmethod
    def _has_decorator(def_node: Node, names: frozenset[str]) -> bool:
        parent = def_node.parent
        if parent is None or parent.type != cs.TS_PY_DECORATED_DEFINITION:
            return False
        for child in parent.named_children:
            if child.type == cs.TS_PY_DECORATOR and child.text is not None:
                text = child.text.decode(cs.ENCODING_UTF8).lstrip("@").strip()
                if text.split("(", 1)[0].rsplit(".", 1)[-1] in names:
                    return True
        return False

    @classmethod
    def _is_static_method(cls, def_node: Node) -> bool:
        return cls._has_decorator(def_node, cs.STATIC_DECORATORS)

    @classmethod
    def receiver_is_the_class(cls, caller_node: Node) -> bool:
        """Whether the method enclosing `caller_node` receives the class itself.

        A property read through such a receiver (`cls.name` in a classmethod)
        yields the property object and never runs the getter.
        """
        method: Node | None = None
        node: Node | None = caller_node
        while node is not None and node.type != cs.TS_PY_CLASS_DEFINITION:
            if node.type == cs.TS_PY_FUNCTION_DEFINITION:
                method = node
            node = node.parent
        if node is None or method is None:
            return False
        name = method.child_by_field_name(cs.FIELD_NAME)
        return cls._has_decorator(method, cs.CLASSMETHOD_DECORATORS) or (
            name is not None
            and name.text is not None
            and name.text.decode(cs.ENCODING_UTF8) in cs.PY_IMPLICIT_CLASS_RECEIVERS
        )

    @staticmethod
    def _binds_name(target: Node, name: str) -> bool:
        """Whether a binding target binds `name` as a plain local.

        A bare identifier, or one inside a destructuring pattern
        (`a, self = pair`). An identifier inside an attribute or subscript
        target (`self.cache = value`, `self[k] = v`) mutates something the
        receiver refers to and rebinds nothing, so those are not entered.
        """
        stack = [target]
        while stack:
            node = stack.pop()
            if node.type == cs.TS_PY_IDENTIFIER:
                if node.text is not None and node.text.decode(cs.ENCODING_UTF8) == name:
                    return True
                continue
            if node.type in _PATTERN_TYPES:
                stack.extend(node.named_children)
        return False

    @classmethod
    def _rebinds(cls, def_node: Node, name: str) -> bool:
        """Whether the def's OWN body rebinds `name` in any binding form.

        Assignment and augmented assignment (`self = pick()`, `a, self = pair`),
        a `for self in ...` target, a `with ... as self` / `except ... as self`
        alias, a walrus `(self := pick())`, a `case` capture (`case self:`,
        `case Foo(x=self):`, `case [self, *rest]:`, `case Foo() as self:`)
        and an import (`import self`, `from m import f as self`). Nested def,
        lambda and class BODIES are not descended into (a binding there
        belongs to that scope); their parameter defaults, annotations, return
        annotation and superclass arguments are, because those evaluate in
        this scope. An attribute or subscript target (`self.cache = value`)
        is a mutation, not a rebinding.
        """
        stack = list(def_node.named_children)
        while stack:
            node = stack.pop()
            if node.type in _INNER_SCOPE_OUTER_FIELDS:
                stack.extend(cls._outer_scope_parts(node))
                continue
            if cls._node_binds(node, name):
                return True
            stack.extend(node.named_children)
        return False

    @staticmethod
    def _outer_scope_parts(node: Node) -> list[Node]:
        """The children of a nested def, lambda or class that evaluate OUTSIDE it.

        The body is the inner scope. The PARAMETERS (default values and
        annotations such as `x=(self := pick())`), the RETURN ANNOTATION
        (`-> (self := pick())`) and a class's superclass arguments evaluate
        in the enclosing scope, so the walk continues into those alone.
        """
        parts = (
            node.child_by_field_name(field)
            for field in _INNER_SCOPE_OUTER_FIELDS[node.type]
        )
        return [part for part in parts if part is not None]

    @classmethod
    def _node_binds(cls, node: Node, name: str) -> bool:
        """Whether this ONE node, ignoring its descendants, binds `name`."""
        target = cls._binding_target(node)
        if target is not None:
            return cls._binds_name(target, name)
        if node.type in (cs.TS_PY_CASE_PATTERN, cs.TS_PY_KEYWORD_PATTERN):
            return cls._case_pattern_captures(node, name)
        if node.type == cs.TS_PY_IMPORT_FROM_STATEMENT:
            # `from m import self` binds the bare name; an aliased import
            # is handled as its own node by `_binding_target`.
            return any(
                cls._is_bare_name(imported, name)
                for imported in node.children_by_field_name(cs.FIELD_NAME)
            )
        if node.type == cs.TS_PY_IMPORT_STATEMENT:
            return any(
                cls._import_binds(imported, name)
                for imported in node.children_by_field_name(cs.FIELD_NAME)
            )
        return False

    @staticmethod
    def _binding_target(node: Node) -> Node | None:
        """The target subtree of a binding node, or None for a non-binding node.

        Assignment, augmented assignment and `for` bind their left side; a
        walrus its name; a `with`/`except`/`case ... as` its alias; an
        `import a as b` its alias.
        """
        if node.type in _LEFT_TARGET_TYPES:
            return node.child_by_field_name(cs.FIELD_LEFT)
        if node.type == cs.TS_PY_NAMED_EXPRESSION:
            return node.child_by_field_name(cs.FIELD_NAME)
        if node.type == cs.TS_PY_ALIASED_IMPORT:
            return node.child_by_field_name(cs.FIELD_ALIAS)
        if node.type == cs.TS_PY_AS_PATTERN:
            alias = node.child_by_field_name(cs.FIELD_ALIAS)
            if alias is not None:
                return alias
            # `case <pattern> as self:` has no alias field; the capture is
            # the trailing identifier.
            return node.named_children[-1] if node.named_children else None
        return None

    @classmethod
    def _import_binds(cls, imported: Node, name: str) -> bool:
        """Whether `import self` / `import self.sub` binds `name`.

        A plain import binds its FIRST component; `import a as self` is the
        `aliased_import` node, handled by `_binding_target`.
        """
        if imported.type != cs.TS_PY_DOTTED_NAME or not imported.named_children:
            return False
        return cls._is_bare_name(imported.named_children[0], name)

    @staticmethod
    def _is_bare_name(node: Node, name: str) -> bool:
        """Whether `node` is a one-part `dotted_name` (or identifier) spelling `name`.

        In a case pattern a one-part dotted name is a CAPTURE; a multi-part
        one (`Colour.RED`) is a value pattern and binds nothing.
        """
        if node.type == cs.TS_PY_DOTTED_NAME:
            if node.named_child_count != 1:
                return False
            node = node.named_children[0]
        return (
            node.type == cs.TS_PY_IDENTIFIER
            and node.text is not None
            and node.text.decode(cs.ENCODING_UTF8) == name
        )

    @classmethod
    def _case_pattern_captures(cls, node: Node, name: str) -> bool:
        """Whether the DIRECT children of a case/keyword pattern capture `name`.

        A bare dotted name (`case self:`), or a splat (`case [*self]:`). The
        class name of `Foo(...)` sits under `class_pattern`, not here, and the
        keyword of `Foo(x=self)` is the first child of `keyword_pattern`, so
        neither is taken. Nested patterns are reached by the caller's walk.
        """
        children = node.named_children
        if node.type == cs.TS_PY_KEYWORD_PATTERN:
            children = children[1:]
        for child in children:
            if child.type == cs.TS_PY_SPLAT_PATTERN:
                child = child.named_children[0] if child.named_children else child
            if cls._is_bare_name(child, name):
                return True
        return False

    @classmethod
    def _receiver_parameter_names(cls, caller_node: Node) -> list[str]:
        """The bound receiver (`self` or `cls`) visible to `caller_node`, or nothing.

        Only the method DIRECTLY in the class body has a bound receiver, and
        only when it is not a staticmethod: its first parameter, named `self`
        or `cls`. A staticmethod's `self` or a nested def's own `self`
        parameter is a caller-supplied value of unknown type. A closure inside
        a method sees the method's receiver unless one of the defs between
        them declares a parameter of that name (shadowing). A def that
        rebinds the receiver in its body (`self = pick()`) gets no seed: the
        alias pass yields to an existing entry, so the seed would have kept
        the class type over the factory's.
        """
        chain: list[Node] = []
        node: Node | None = caller_node
        while node is not None and node.type != cs.TS_PY_CLASS_DEFINITION:
            if node.type == cs.TS_PY_FUNCTION_DEFINITION:
                chain.append(node)
            node = node.parent
        if node is None or not chain:
            return []  # not inside a class at all
        method = chain[-1]
        if cls._is_static_method(method):
            return []
        receiver = cls._first_parameter_name(method)
        if receiver not in (cs.PY_KEYWORD_SELF, cs.PY_KEYWORD_CLS):
            return []
        for inner in chain[:-1]:
            if receiver in cls._parameter_names(inner):
                return []
        if any(cls._rebinds(d, receiver) for d in chain):
            return []
        return [receiver]

    def _inherited_return_type(self, requested: str) -> str | None:
        """Read the first declaration in C3 order, binding Self at the call."""
        receiver, _, method = requested.rpartition(cs.SEPARATOR_DOT)
        registry = self.function_registry
        if registry.get(receiver) != cs.NodeLabel.CLASS:
            return None
        for owner in self._get_mro(receiver):
            if registry.binds_non_method(owner, method) or (
                registry.get(owner) is None and external_class_may_bind(owner, method)
            ):
                return None
            declared = f"{owner}{cs.SEPARATOR_DOT}{method}"
            if declared not in registry:
                continue
            if owner == receiver or registry[declared] != cs.NodeLabel.METHOD:
                return None
            node = self._find_method_ast_node(declared)
            if not node or node.type != cs.TS_PY_FUNCTION_DEFINITION:
                return None
            return self._return_type_through(
                node, owner, requested
            ) or self._get_method_return_type_from_ast(declared)
        return None

    def _return_type_through(
        self, method: Node, owner: str, requested: str
    ) -> str | None:
        """What `owner`'s inherited `method` returns when that is the class it was
        looked up on, or a container of it."""
        if self._is_static_method(method) or any(
            child.type == cs.TS_PY_ASYNC for child in method.children
        ):
            return None
        receiver = requested.rpartition(cs.SEPARATOR_DOT)[0]
        if method.child_by_field_name(cs.FIELD_RETURN_TYPE) is not None:
            module = owner.rpartition(cs.SEPARATOR_DOT)[0]
            written = self._annotated_return_type(method, requested, module)
            container = cs.PY_LIST_TYPE_FORMAT.format(element=receiver)
            return written if written in (receiver, container) else None
        names = self._receiver_parameter_names(method)
        if names and self._returns_receiver(
            method, names[0], self.receiver_is_the_class(method)
        ):
            return receiver
        return None

    def name_typed_parameters(
        self, caller_node: Node, module_qn: str
    ) -> dict[str, str]:
        """The untyped parameters of `caller_node` typed only by their name.

        `payload` typed as `Payload` is a guess about the receiver, so a call
        through it is `heuristic`, never `exact` (issue #2608). A parameter
        the body rebinds gets no guess at all: it holds what its bindings
        give it (`payload = Payload()` binds exactly), and a binding of
        unknown type (`payload = factory()`) leaves it untyped rather than
        keep a guess no label would mark.
        """
        params_node = caller_node.child_by_field_name(cs.TS_FIELD_PARAMETERS)
        if params_node is None:
            return {}
        guessed: dict[str, str] = {}
        for param in params_node.named_children:
            if (
                param.type == cs.TS_PY_IDENTIFIER
                and param.text is not None
                and (name := param.text.decode(cs.ENCODING_UTF8))
                and (
                    class_name := self._infer_type_from_parameter_name(name, module_qn)
                )
                and not self._rebinds(caller_node, name)
            ):
                guessed[name] = class_name
        if guessed:
            for name in self.fixtures.injections(caller_node, module_qn):
                guessed.pop(name, None)
        return guessed

    def _seed_fixture_types(
        self, caller_node: Node, local_var_types: dict[str, str], module_qn: str
    ) -> None:
        """Type the parameters pytest passes a fixture's value to. One the
        body binds again is left out: the walk keeps a type it finds, so
        `store = opaque()` would leave the fixture's on the new value."""
        injected = self.fixtures.parameter_types(caller_node, module_qn)
        for name, inferred in injected.items():
            if name not in local_var_types and not self._rebinds(caller_node, name):
                local_var_types[name] = inferred

    def build_local_variable_type_map(
        self, caller_node: Node, module_qn: str, class_context: str | None = None
    ) -> dict[str, str]:
        local_var_types: dict[str, str] = {}

        try:
            self._infer_parameter_types(caller_node, local_var_types, module_qn)
            self._seed_fixture_types(caller_node, local_var_types, module_qn)
            # A method's `self` (a classmethod's `cls`) IS the enclosing
            # class. Seeded HERE, before the assignment walk, because that
            # walk types `w = self.parse()` through the receiver's entry:
            # without one the local stayed untyped and a later `w.render()`
            # fell to the bare-name fallback (issue #1901). Only a name that
            # is the FIRST PARAMETER of this def or of an enclosing def under
            # the class is seeded: a staticmethod has neither, and a body
            # binding `cls = pick()` in any def must keep the type the alias
            # pass gives it, which it could not with a seed already present
            # (that pass yields to an existing entry). The seed is an aid to
            # the walk only and is removed again below: `self.m()` CALLS keep
            # their own resolution (the concrete-sibling-over-abstract-stub
            # policy the resolver applies to self calls), which a typed `self`
            # in the returned map would override. An annotated parameter of
            # that name is kept as it is.
            seeded: list[str] = []
            if class_context:
                for name in self._receiver_parameter_names(caller_node):
                    if name not in local_var_types:
                        local_var_types[name] = class_context
                        seeded.append(name)
            # Single-pass traversal avoids O(5*N) traversals for type inference.
            comprehensions, for_statements, decisions = self._traverse_single_pass(
                caller_node, local_var_types, module_qn
            )
            self._infer_instance_attributes(caller_node, local_var_types, module_qn)
            self._infer_property_return_types(caller_node, local_var_types, module_qn)
            self._infer_class_annotation_types(caller_node, local_var_types, module_qn)
            # Attribute-backed iterables (`for w in self.widgets`) only type
            # after the attribute passes above populated `self.x`; re-running
            # the loop analyzers picks them up (they never downgrade a type).
            self.analyze_scoped_comprehensions(
                caller_node, comprehensions, local_var_types, module_qn
            )
            for for_stmt in for_statements:
                self._analyze_for_loop(for_stmt, local_var_types, module_qn)
            # Those passes write the map without the last-binding rule, so
            # a name a later `case` alias or capture decides gets that
            # decision back (CodeRabbit review on #3585).
            decisions.apply(local_var_types)
            # A decided name is settled: an earlier `t = other` must not
            # retype one a decision left untyped (CodeRabbit review on
            # #3585).
            aliases = {
                name: alias
                for name, alias in self._collect_local_aliases(caller_node).items()
                if name not in decisions.types
            }
            self._expand_chained_attribute_types(local_var_types, module_qn, aliases)
            # The seed itself goes (a body binding that replaced it stays), and
            # so do the `cls.<field>` entries the chained-attribute pass
            # derives from a seeded `cls`, which no pass produces otherwise.
            # `self.<attr>` entries are KEPT: the instance-attribute passes
            # produce them without any seed and the property / chained-
            # attribute resolution reads them, so removing them broke it.
            cls_prefix = f"{cs.PY_KEYWORD_CLS}{cs.SEPARATOR_DOT}"
            for key in [
                k
                for k in local_var_types
                if (k in seeded and local_var_types[k] == class_context)
                or (cs.PY_KEYWORD_CLS in seeded and k.startswith(cls_prefix))
            ]:
                del local_var_types[key]

        except Exception as e:
            logger.debug(lg.PY_BUILD_VAR_MAP_FAILED, error=e)

        return local_var_types

    @staticmethod
    def _shadows_module_name(caller: Node, annotation: str) -> bool:
        scope = caller.parent
        while scope is not None:
            if scope.type in (cs.TS_PY_FUNCTION_DEFINITION, cs.TS_PY_CLASS_DEFINITION):
                facts = scope_facts(scope)
                if annotation in facts.bound or annotation in facts.params:
                    return True
            scope = scope.parent
        return False

    def _apply_parameter_bounds(
        self, caller: Node, module_qn: str, types: dict[str, str]
    ) -> None:
        if not types:
            return
        root, inline = inline_bounds(caller)
        for name, annotation in tuple(types.items()):
            if not annotation.isidentifier():
                continue
            if annotation in inline:
                bound, owner = inline[annotation], module_qn
            elif declared := self._typevar_bound(caller, annotation, module_qn, root):
                bound, owner = declared
            else:
                continue
            if target := self._bound_class_qn(bound, owner):
                types[name] = target
            else:
                del types[name]

    def _qualify_rebound_annotations(
        self, caller: Node, module_qn: str, types: dict[str, str]
    ) -> None:
        """Spell out the module's class in each annotation whose name the body
        binds again (`def f(item: Item)` with a `class Item` inside). The
        annotation runs before the body, and a copy (`other = item`) or an
        element takes its type along, where the bare name would then read as
        the body's own class."""
        if not types or not (rebound := scope_facts(caller).bound):
            return

        def spelled(match: re.Match[str]) -> str:
            name = match[0]
            if name not in rebound or self._shadows_module_name(caller, name):
                return name
            return self._bound_class_qn(name, module_qn) or name

        for name, annotation in types.items():
            types[name] = _BARE_NAME.sub(spelled, annotation)

    def _typevar_bound(
        self, caller: Node, annotation: str, module_qn: str, root: Node
    ) -> tuple[str, str] | None:
        """The bound of the TypeVar an annotation names, and the module that
        declares it; None when the annotation names no TypeVar."""
        if self._shadows_module_name(caller, annotation):
            return None
        imports = self.import_processor.import_mapping
        owner = module_qn
        if mapped := imports.get(module_qn, {}).get(annotation):
            if mapped in self.function_registry:
                return None
            owner, _, annotation = mapped.rpartition(cs.SEPARATOR_DOT)
            path = self.module_qn_to_file_path.get(owner)
            if not path or not (entry := self.ast_cache.load(path)):
                return None
            root = entry[0]
        definitions = self._definition_indexes(root)
        value = definitions.assigned_value(annotation)
        if not value or value.type != cs.TS_PY_CALL:
            return None
        bound = typevar_bound(value, imports.get(owner, {}), definitions)
        return None if bound is None else (bound, owner)

    def _bound_class_qn(self, bound: str | None, owner: str) -> str | None:
        # Resolve the bound where the TypeVar was declared, even for a
        # caller that has another class with the same name.
        # A generic on the left of a union does not make that
        # alternative the single class of the receiver.
        if not bound or "|" in bound:
            return None
        bound = bound.strip(cs.PY_ANNOTATION_QUOTES).partition(
            cs.PY_ANNOTATION_ARGS_OPEN
        )[0]
        if bound.isidentifier():
            imports = self.import_processor.import_mapping.get(owner, {})
            bound = imports.get(bound, f"{owner}{cs.SEPARATOR_DOT}{bound}")
        return self._indexed_class_qn(bound, owner) if bound else None

    def _parameter_annotation(self, call: Node, callee: str) -> tuple[Node, str] | None:
        """The function whose parameter `callee` is, and its annotation."""
        scope = call.parent
        while scope is not None and scope.type not in cs.PY_NESTED_SCOPE_TYPES:
            scope = scope.parent
        if scope is None or scope.type != cs.TS_PY_FUNCTION_DEFINITION:
            return None
        facts = scope_facts(scope)
        if callee not in facts.params or callee in facts.bound:
            return None
        # The declared annotation distinguishes a factory from an instance.
        annotation = self.annotated_parameter_types(scope).get(callee)
        if not annotation or pattern_rebinds(scope, callee):
            return None
        return scope, annotation

    def _aliased_annotation(
        self, scope: Node, name: str, module_qn: str
    ) -> tuple[str, str] | None:
        """What the alias `name` stands for, and the module that defines it."""
        if self._shadows_module_name(scope, name):
            return None
        # A result name in an alias belongs to the file defining the
        # alias, even when the caller has a different class of that name.
        mapped = self.import_processor.import_mapping.get(module_qn, {}).get(name)
        if mapped:
            module_qn, _, name = mapped.rpartition(cs.SEPARATOR_DOT)
        path = self.module_qn_to_file_path.get(module_qn)
        if not path or not (entry := self.ast_cache.load(path)):
            return None
        alias = self._definition_indexes(entry[0]).annotation_alias(name)
        return (alias, module_qn) if alias else None

    def _parameter_call_type(
        self, call: Node, callee: str, module_qn: str
    ) -> str | None:
        declared = self._parameter_annotation(call, callee)
        if declared is None:
            return None
        scope, annotation = declared
        if annotation.isidentifier():
            aliased = self._aliased_annotation(scope, annotation, module_qn)
            if aliased is None:
                return None
            annotation, module_qn = aliased
        bindings = self.import_processor.import_mapping.get(module_qn, {})
        result = factory_result(
            annotation,
            bindings,
            is_defined=lambda name: self._is_defined_in_module(name, module_qn),
        )
        if not result:
            return None
        # An unresolved return name is not evidence for an unrelated
        # same-named class elsewhere in the project.
        if result.isidentifier():
            result = bindings.get(result, f"{module_qn}{cs.SEPARATOR_DOT}{result}")
        return self._indexed_class_qn(result, module_qn)

    def expression_type(
        self, value: Node, module_qn: str, local_var_types: dict[str, str]
    ) -> str | None:
        """The type one value expression gives the name it is bound to, by the
        same rules the map's assignment passes apply: what a flow-sensitive
        caller asks of each binding that reaches a call separately."""
        try:
            return self._infer_type_from_expression_simple(
                value, module_qn
            ) or self._infer_type_from_expression_complex(
                value, module_qn, local_var_types
            )
        except Exception as e:
            logger.debug(lg.PY_BUILD_VAR_MAP_FAILED, error=e)
            return None
