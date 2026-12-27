from __future__ import annotations

from collections.abc import Callable, Iterator

from tree_sitter import Node

from ... import constants as cs
from ..utils import safe_decode_text
from .utils import tuple_group_inner


def _scoped_chain_segments(node: Node) -> list[str] | None:
    # `Type::assoc`: keep the FULL base path (`crate::cmd::Command`) so a
    # fully-qualified inline call disambiguates by path in the return-type
    # lookup.
    path = node.child_by_field_name(cs.TS_RS_FIELD_PATH)
    if path is not None and path.type == cs.TS_GENERIC_TYPE:
        # `Factory::<u8>::build`: type arguments do not change whose fn is
        # called, and `Factory::<u8>` names no type to look it up on (#3168).
        path = path.child_by_field_name(cs.FIELD_TYPE)
    name = node.child_by_field_name(cs.FIELD_NAME)
    base = safe_decode_text(path) if path else None
    leaf = safe_decode_text(name) if name else None
    return [base, leaf] if base and leaf else None


_Entry = tuple[str, str, int, int, int]
_Binding = tuple[int, int, str, str]


def _type_parameter_names(item: Node) -> Iterator[str]:
    params = item.child_by_field_name(cs.TS_RS_TYPE_PARAMETERS)
    for param in params.children if params else ():
        if param.type == cs.TS_RS_TYPE_PARAMETER and (
            name := safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
        ):
            yield name


class RustTypeInferenceEngine:
    # Maps local names (parameters, `let` bindings, enum-match variant bindings)
    # to their bare Rust type within a function/method body, so the resolver binds
    # a receiver-dispatch call (`cmd.apply()`) to the method on the type instead of
    # the ambiguous name-only trie fallback. Directly knowable types only;
    # call-return bindings (`let x = T::new()`) are typed separately by the unified
    # engine (which has the return-type map).
    __slots__ = ()

    def build_local_variable_type_map(
        self,
        caller_node: Node,
        *,
        constructor_return: Callable[[str, str], str | None] | None = None,
    ) -> dict[str, str]:
        var_types: dict[str, str] = {}
        self._collect_parameters(caller_node, var_types)
        if body := caller_node.child_by_field_name(cs.FIELD_BODY):
            self._collect_bindings(body, var_types, constructor_return)
        # `other: &Self`, `let s: Self = ..`, `let p = Self { .. }` name the
        # enclosing impl's type; left as `Self`, no receiver typed (#3168).
        # Only a `Self` local needs the impl, so only then walk up to it.
        if (
            cs.RS_SELF_TYPE in var_types.values()
            and (impl_type := _enclosing_impl_type(caller_node)) is not None
        ):
            for name, type_name in var_types.items():
                if type_name == cs.RS_SELF_TYPE:
                    var_types[name] = impl_type
        return var_types

    def build_field_type_map(self, class_node: Node) -> dict[str, str]:
        # Fields are resolved in the declaring module. Keep the path there
        # so `ignore::DirEntry` cannot bind to an example's own DirEntry.
        fields: dict[str, str] = {}
        field_list = class_node.child_by_field_name(cs.FIELD_BODY)
        if field_list is None or field_list.type != cs.TS_RS_FIELD_DECLARATION_LIST:
            return fields
        for decl in field_list.children:
            if decl.type != cs.TS_RS_FIELD_DECLARATION:
                continue
            name_node = decl.child_by_field_name(cs.FIELD_NAME)
            type_node = decl.child_by_field_name(cs.FIELD_TYPE)
            if name_node is None or type_node is None:
                continue
            if (name := safe_decode_text(name_node)) and (
                type_name := self._binding_type_name(type_node)
            ):
                fields[name] = type_name
        return fields

    def build_field_guard_inner_map(self, class_node: Node) -> dict[str, str]:
        # For struct fields whose type is a guard container (`state: Mutex<State>`),
        # record field -> inner type (`state` -> State). The field map keeps the
        # WRAPPER (`Mutex`), so a direct `self.state.is_poisoned()` resolves against
        # it (correct); the inner applies ONLY when a chain reaches a lock/read/borrow
        # guard accessor. Guard containers do not deref-coerce, so this is the only
        # sound place to unwrap.
        inners: dict[str, str] = {}
        field_list = class_node.child_by_field_name(cs.FIELD_BODY)
        if field_list is None or field_list.type != cs.TS_RS_FIELD_DECLARATION_LIST:
            return inners
        for decl in field_list.children:
            if decl.type != cs.TS_RS_FIELD_DECLARATION:
                continue
            name_node = decl.child_by_field_name(cs.FIELD_NAME)
            type_node = decl.child_by_field_name(cs.FIELD_TYPE)
            if name_node is None or type_node is None:
                continue
            name = safe_decode_text(name_node)
            if name and (inner := self._guard_inner_type(type_node)):
                inners[name] = inner
        return inners

    def build_field_element_map(self, class_node: Node) -> dict[str, str]:
        # For struct fields holding a sequence (`workers: Vec<Worker>`),
        # record field -> element type (`workers` -> Worker). The field map
        # keeps the container (`Vec`); the element applies only when an
        # iterator adaptor's closure parameter binds it (issue #1045).
        elements: dict[str, str] = {}
        field_list = class_node.child_by_field_name(cs.FIELD_BODY)
        if field_list is None or field_list.type != cs.TS_RS_FIELD_DECLARATION_LIST:
            return elements
        for decl in field_list.children:
            if decl.type != cs.TS_RS_FIELD_DECLARATION:
                continue
            name_node = decl.child_by_field_name(cs.FIELD_NAME)
            type_node = decl.child_by_field_name(cs.FIELD_TYPE)
            if name_node is None or type_node is None:
                continue
            name = safe_decode_text(name_node)
            if name and (elem := _rust_element_type_name(type_node)):
                elements[name] = elem
        return elements

    def collect_element_entries(self, caller_node: Node) -> list[_Entry]:
        # Collection-typed parameters and annotated lets -> element type
        # (`workers: Vec<Worker>` / `&[Worker]` -> Worker), feeding the
        # iterator-adaptor closure-parameter bindings. Entries are
        # (name, element, scope_start, scope_end, decl_end): a let is in
        # scope only within its enclosing block and only AFTER its own
        # declaration (Rust shadowing is positional), while parameters
        # span the whole body from position zero.
        entries: list[_Entry] = []
        body = caller_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return entries
        body_span = (body.start_byte, body.end_byte)
        self._collect_element_params(caller_node, body_span, entries)
        self._collect_element_lets(body, body_span, entries)
        return entries

    def _collect_element_params(
        self,
        caller_node: Node,
        span: tuple[int, int],
        entries: list[_Entry],
    ) -> None:
        params = caller_node.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is None:
            return
        for param in params.children:
            if param.type != cs.TS_RS_PARAMETER:
                continue
            pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
            type_node = param.child_by_field_name(cs.FIELD_TYPE)
            if pattern is None or pattern.type != cs.TS_IDENTIFIER or type_node is None:
                continue
            if (name := safe_decode_text(pattern)) and (
                elem := _rust_element_type_name(type_node)
            ):
                entries.append((name, elem, *span, 0))

    def _collect_element_lets(
        self,
        node: Node,
        scope: tuple[int, int],
        entries: list[_Entry],
    ) -> None:
        stack = [(node, scope)]
        while stack:
            current, current_scope = stack.pop()
            if current.type == cs.TS_RS_FUNCTION_ITEM:
                # A nested fn item shares no scope with the enclosing body:
                # its lets must not leak out (closures DO share attribution
                # scope and keep descending, span-gated by their block).
                continue
            if current.type == cs.TS_RS_LET_DECLARATION:
                self._element_let_entry(current, current_scope, entries)
            child_scope = (
                (current.start_byte, current.end_byte)
                if current.type == cs.TS_RS_BLOCK
                else current_scope
            )
            stack.extend((child, child_scope) for child in reversed(current.children))

    def _element_let_entry(
        self,
        node: Node,
        scope: tuple[int, int],
        entries: list[_Entry],
    ) -> None:
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        if pattern is None or pattern.type != cs.TS_IDENTIFIER:
            return
        name = safe_decode_text(pattern)
        if not name:
            return
        annotation = node.child_by_field_name(cs.FIELD_TYPE)
        elem = _rust_element_type_name(annotation) if annotation is not None else None
        if elem is None and (
            annotation is None or self._inferred_container(annotation)
        ):
            # `let workers: Vec<_> = ...map(|s| Worker { .. }).collect();`
            # leaves the element inferred: the collect chain's mapped
            # struct literal supplies it. A NON-sequence annotation
            # (`Result<Vec<T>, E>`) stands: the bound value is not a
            # sequence of the mapped type.
            elem = self._collected_element_type(
                node.child_by_field_name(cs.FIELD_VALUE)
            )
        if elem:
            entries.append((name, elem, *scope, node.end_byte))

    def _inferred_container(self, annotation: Node) -> bool:
        # `Vec<_>` / `VecDeque<_>`: a sequence annotation whose element is
        # left for inference.
        if annotation.type != cs.TS_GENERIC_TYPE:
            return False
        outer = annotation.child_by_field_name(cs.FIELD_TYPE)
        outer_name = safe_decode_text(outer) if outer else None
        return (
            outer_name in cs.RS_ELEMENT_CONTAINERS
            and _rust_element_type_name(annotation) is None
        )

    def _collected_element_type(self, value: Node | None) -> str | None:
        # Element type of a `<chain>.map(|..| Type { .. })....collect()`
        # value: descend receiver hops from `collect` (plain or turbofish;
        # a typed `collect::<Vec<Worker>>()` answers directly) through
        # element-preserving adaptors to the nearest `map` whose closure
        # returns a struct literal. Any other hop changes or hides the
        # element, so the walk stops undecided.
        if value is None:
            return None
        node = self._unwrap_try(value)
        seen_collect = False
        while node is not None and node.type in cs.RS_CALL_OR_GENERIC_FN:
            step = self._collect_chain_step(node, seen_collect)
            if step is None:
                return None
            elem, seen_collect, node = step
            if elem is not None:
                return elem
        return None

    def _collect_chain_step(
        self, node: Node, seen_collect: bool
    ) -> tuple[str | None, bool, Node | None] | None:
        # One hop of the collect chain: (found element or None, updated
        # collect flag, next receiver). None means the chain left the
        # supported shape entirely.
        func = node.child_by_field_name(cs.FIELD_FUNCTION)
        turbofish = None
        if func is not None and func.type == cs.TS_GENERIC_FUNCTION:
            turbofish = func.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS)
            func = func.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.TS_RS_FIELD_EXPRESSION:
            return None
        field = func.child_by_field_name(cs.FIELD_FIELD)
        field_name = safe_decode_text(field) if field else None
        receiver = func.child_by_field_name(cs.FIELD_VALUE)
        if field_name == "collect" and not seen_collect:
            elem = (
                self._turbofish_element_type(turbofish)
                if turbofish is not None
                else None
            )
            return elem, True, receiver
        if seen_collect and field_name == "map":
            args = node.child_by_field_name(cs.FIELD_ARGUMENTS)
            return self._closure_struct_literal_type(args), True, None
        if seen_collect and field_name in cs.RS_ITER_NEUTRAL_HOPS:
            return None, True, receiver
        return None

    def _turbofish_element_type(self, type_arguments: Node) -> str | None:
        target = next(
            (
                c
                for c in type_arguments.children
                if c.type in cs.RS_RETURN_TYPE_NODE_TYPES
            ),
            None,
        )
        return _rust_element_type_name(target) if target is not None else None

    def _closure_struct_literal_type(self, args: Node | None) -> str | None:
        closure = (
            next(
                (c for c in args.children if c.type == cs.TS_RS_CLOSURE_EXPRESSION),
                None,
            )
            if args is not None
            else None
        )
        body = (
            closure.child_by_field_name(cs.FIELD_BODY) if closure is not None else None
        )
        if body is not None and body.type == cs.TS_RS_BLOCK:
            # The block's VALUE is its last expression; trailing comments
            # are named nodes and must not hide it.
            named = [
                c for c in body.named_children if c.type not in cs.RS_COMMENT_TYPES
            ]
            body = named[-1] if named else None
        if body is not None and body.type == cs.TS_RS_STRUCT_EXPRESSION:
            struct_name = body.child_by_field_name(cs.FIELD_NAME)
            if struct_name is not None:
                return self._bare_type_name(struct_name)
        return None

    def collect_closure_param_bindings(
        self, caller_node: Node, element_entries: list[_Entry]
    ) -> list[tuple[int, int, str, str]]:
        # Span-scoped closure-parameter types: (closure_start_byte,
        # closure_end_byte, name, type), overlaid at call sites like match
        # arms. An explicit `|w: Worker|` annotation binds directly; a bare
        # parameter binds when the closure is the argument of an iterator
        # adaptor whose receiver chain reaches a collection of known
        # element type through element-preserving hops (issue #1045).
        # Calls inside closures attribute to the enclosing fn, so the
        # enclosing map is exactly where these bindings belong.
        bindings: list[tuple[int, int, str, str]] = []
        body = caller_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return bindings
        closures = self._descendants_of_type(body, cs.TS_RS_CLOSURE_EXPRESSION)
        shadows = self._closure_shadow_spans(closures)
        for closure in closures:
            params = closure.child_by_field_name(cs.FIELD_PARAMETERS)
            if params is None:
                continue
            annotated = [c for c in params.children if c.type == cs.TS_RS_PARAMETER]
            bare = [c for c in params.children if c.type == cs.TS_IDENTIFIER]
            self._annotated_param_bindings(closure, annotated, bindings)
            if len(bare) == 1 and not annotated:
                elem = self._adaptor_element_type(closure, element_entries, shadows)
                if elem and (name := safe_decode_text(bare[0])):
                    bindings.append((closure.start_byte, closure.end_byte, name, elem))
        return bindings

    def _annotated_param_bindings(
        self,
        closure: Node,
        annotated: list[Node],
        bindings: list[tuple[int, int, str, str]],
    ) -> None:
        for param in annotated:
            pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
            type_node = param.child_by_field_name(cs.FIELD_TYPE)
            if (
                pattern is not None
                and pattern.type == cs.TS_IDENTIFIER
                and type_node is not None
                and (name := safe_decode_text(pattern))
                and (type_name := self._bare_type_name(type_node))
            ):
                bindings.append((closure.start_byte, closure.end_byte, name, type_name))

    def _closure_shadow_spans(self, closures: list[Node]) -> list[tuple[str, int, int]]:
        # Every name a closure's parameter list binds shadows same-named
        # outer collections within the closure's span: `|items|` over one
        # collection hides a fn param `items`, so the inner adaptor's
        # receiver is the closure's binding, not the outer entry.
        shadows: list[tuple[str, int, int]] = []
        for closure in closures:
            params = closure.child_by_field_name(cs.FIELD_PARAMETERS)
            if params is None:
                continue
            for name in self._closure_bound_names(params):
                shadows.append((name, closure.start_byte, closure.end_byte))
        return shadows

    def _closure_bound_names(self, params: Node) -> set[str]:
        # All identifiers a closure parameter list binds: bare params,
        # annotated params' pattern side, and pattern contents (`|(i, w)|`).
        names: set[str] = set()
        for child in params.children:
            target: Node | None = child
            if child.type == cs.TS_RS_PARAMETER:
                target = child.child_by_field_name(cs.TS_FIELD_PATTERN)
            if target is None:
                continue
            if target.type == cs.TS_IDENTIFIER:
                if text := safe_decode_text(target):
                    names.add(text)
                continue
            for ident in self._descendants_of_type(target, cs.TS_IDENTIFIER):
                if text := safe_decode_text(ident):
                    names.add(text)
        return names

    def _adaptor_element_type(
        self,
        closure: Node,
        element_entries: list[_Entry],
        shadows: list[tuple[str, int, int]],
    ) -> str | None:
        receiver = self._adaptor_receiver(closure)
        if receiver is None:
            return None
        segments, pos = receiver
        return self._sequence_element(segments, pos, element_entries, shadows)

    def _sequence_element(
        self,
        segments: list[str],
        pos: int,
        element_entries: list[_Entry],
        shadows: list[tuple[str, int, int]],
    ) -> str | None:
        # Longest known prefix names the collection (locals are one
        # segment, `self.field` two); everything after it must preserve
        # the element or the closure sees a different type.
        for k in range(len(segments), 0, -1):
            key = cs.SEPARATOR_DOT.join(segments[:k])
            elem = self._element_at(key, pos, element_entries, shadows)
            if elem is not None:
                hops = segments[k:]
                if all(hop in cs.RS_ITER_NEUTRAL_HOPS for hop in hops):
                    return elem
                return None
        return None

    def collect_pattern_bindings(
        self, caller: Node, elements: list[_Entry]
    ) -> list[_Binding]:
        """Keep extraction of an element or payload inside its lexical scope."""
        body = caller.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return []
        elements = list(elements)
        payloads: list[_Entry] = []
        if params := caller.child_by_field_name(cs.FIELD_PARAMETERS):
            for param in params.named_children:
                self._wrapper_entry(param, body, elements, payloads)
        bindings: list[_Binding] = []
        stack = [(body, body)]
        while stack:
            node, scope = stack.pop()
            if node.type == cs.TS_RS_FUNCTION_ITEM:
                continue
            if node.type == cs.TS_RS_BLOCK:
                scope = node
            self._step_pattern_node(node, scope, elements, payloads, bindings)
            stack.extend((child, scope) for child in reversed(node.named_children))
        return bindings

    def _step_pattern_node(
        self,
        node: Node,
        scope: Node,
        elements: list[_Entry],
        payloads: list[_Entry],
        bindings: list[_Binding],
    ) -> None:
        if node.type == cs.TS_RS_CLOSURE_EXPRESSION:
            self._shadow_closure_wrappers(node, elements, payloads, bindings)
        elif node.type == cs.TS_RS_LET_DECLARATION:
            self._wrapper_entry(node, scope, elements, payloads)
        if node.type not in _PATTERN_NODES or (
            not payloads and node.type == cs.TS_RS_CALL_EXPRESSION
        ):
            return
        if binding := self._pattern_binding(node, scope, elements, payloads):
            bindings.append(binding)
            if node.type in (
                cs.TS_RS_FOR_EXPRESSION,
                cs.TS_RS_LET_CONDITION,
                cs.TS_RS_MATCH_ARM,
            ):
                b_start, b_end, b_name, _ = binding
                shadow = (b_name, "", b_start, b_end, b_start)
                elements.append(shadow)
                payloads.append(shadow)
        elif node.type == cs.TS_RS_LET_DECLARATION:
            self._shadow_pattern_bindings(node, scope, bindings)

    @staticmethod
    def _carve_binding_range(
        bindings: list[_Binding], name: str, start: int, end: int
    ) -> None:
        updated: list[_Binding] = []
        for b_start, b_end, b_name, b_type in bindings:
            if b_name != name or b_end <= start or b_start >= end:
                updated.append((b_start, b_end, b_name, b_type))
                continue
            if b_start < start:
                updated.append((b_start, start, b_name, b_type))
            if end < b_end:
                updated.append((end, b_end, b_name, b_type))
        bindings[:] = updated

    def _shadow_closure_wrappers(
        self,
        closure: Node,
        elements: list[_Entry],
        payloads: list[_Entry],
        bindings: list[_Binding],
    ) -> None:
        params = closure.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is None:
            return
        for name in self._closure_bound_names(params):
            shadow = (
                name,
                "",
                closure.start_byte,
                closure.end_byte,
                closure.start_byte,
            )
            elements.append(shadow)
            payloads.append(shadow)
            self._carve_binding_range(
                bindings, name, closure.start_byte, closure.end_byte
            )

    def _let_binding_type(self, node: Node) -> str | None:
        if annotation := node.child_by_field_name(cs.FIELD_TYPE):
            return self._binding_type_name(annotation)
        value = node.child_by_field_name(cs.FIELD_VALUE)
        return _constructed_type(value) if value is not None else None

    def _shadow_pattern_bindings(
        self, node: Node, scope: Node, bindings: list[_Binding]
    ) -> None:
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        ident = self._pattern_identifier(pattern) if pattern is not None else None
        name = safe_decode_text(ident) if ident is not None else None
        if not name:
            return
        pos = node.start_byte
        if not any(b[2] == name and b[0] <= pos < b[1] for b in bindings):
            return
        if let_type := self._let_binding_type(node):
            bindings.append((node.end_byte, scope.end_byte, name, let_type))
            return
        self._carve_binding_range(bindings, name, node.end_byte, scope.end_byte)

    @staticmethod
    def _annotation_wrapper(annotation: Node) -> tuple[str | None, str | None]:
        if not (wrapper := _wrapper_type(annotation)):
            return None, None
        kind, inner = wrapper
        if kind in cs.RS_PAYLOAD_VARIANTS:
            return None, f"{kind}<{inner}>"
        return inner, None

    def _inferred_wrapper(
        self, node: Node, elements: list[_Entry], payloads: list[_Entry]
    ) -> tuple[str | None, str | None]:
        if annotation := node.child_by_field_name(cs.FIELD_TYPE):
            return self._annotation_wrapper(annotation)
        value = node.child_by_field_name(cs.FIELD_VALUE)
        if value is None:
            return None, None
        while value.type == cs.TS_RS_REFERENCE_EXPRESSION:
            referent = value.child_by_field_name(cs.FIELD_VALUE)
            if referent is None:
                return None, None
            value = referent
        parts = self._callee_chain_segments(value)
        if not parts:
            return None, None
        if value.type == cs.TS_RS_CALL_EXPRESSION:
            if parts[-1] in cs.RS_ITER_NEUTRAL_HOPS:
                return (
                    self._sequence_element(parts, value.start_byte, elements, []),
                    None,
                )
            return None, None
        elem = self._sequence_element(parts, value.start_byte, elements, [])
        payload = (
            self._element_at(parts[0], value.start_byte, payloads, [])
            if len(parts) == 1
            else None
        )
        return elem, payload

    def _shadow_pattern_names(
        self,
        pattern: Node,
        span: tuple[int, int, int],
        elements: list[_Entry],
        payloads: list[_Entry],
    ) -> None:
        for bound in self._descendants_of_type(pattern, cs.TS_IDENTIFIER):
            if bname := safe_decode_text(bound):
                shadow = (bname, "", *span)
                elements.append(shadow)
                payloads.append(shadow)

    def _wrapper_entry(
        self, node: Node, scope: Node, elements: list[_Entry], payloads: list[_Entry]
    ) -> None:
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        if pattern is None:
            return
        is_let = node.type == cs.TS_RS_LET_DECLARATION
        span = (
            scope.start_byte,
            scope.end_byte,
            node.end_byte if is_let else scope.start_byte,
        )
        ident = self._pattern_identifier(pattern)
        if ident is None:
            if is_let:
                self._shadow_pattern_names(pattern, span, elements, payloads)
            return
        name = safe_decode_text(ident)
        if not name:
            return
        new_elem, new_payload = self._inferred_wrapper(node, elements, payloads)
        if new_elem is not None:
            elements.append((name, new_elem, *span))
        elif is_let:
            elements.append((name, "", *span))
        if new_payload is not None:
            payloads.append((name, new_payload, *span))
        elif is_let:
            payloads.append((name, "", *span))

    @staticmethod
    def _unwrap_reference(value: Node) -> Node | None:
        while value.type == cs.TS_RS_REFERENCE_EXPRESSION:
            referent = value.child_by_field_name(cs.FIELD_VALUE)
            if referent is None:
                return None
            value = referent
        return value

    def _for_pattern_binding(
        self, node: Node, pattern: Node, value: Node, elements: list[_Entry]
    ) -> _Binding | None:
        body = node.child_by_field_name(cs.FIELD_BODY)
        ident = self._pattern_identifier(pattern)
        if not body or not ident or not (name := safe_decode_text(ident)):
            return None
        parts = self._callee_chain_segments(value)
        elem = (
            self._sequence_element(parts, value.start_byte, elements, [])
            if parts
            else None
        )
        if not elem and value.type == cs.TS_RS_CALL_EXPRESSION:
            elem = _local_sequence_return(value)
        return body.start_byte, body.end_byte, name, elem or cs.CHAR_UNDERSCORE

    def _variant_pattern_binding(
        self,
        node: Node,
        pattern: Node,
        value: Node,
        elements: list[_Entry],
        payloads: list[_Entry],
    ) -> _Binding | None:
        if node.type == cs.TS_RS_MATCH_ARM:
            if not pattern.named_children:
                return None
            pattern = pattern.named_children[0]
        if pattern.type != cs.TS_RS_TUPLE_STRUCT_PATTERN or not (
            pair := self._tuple_struct_binding(pattern)
        ):
            return None
        name, variant = pair
        if not (inner := self._variant_inner(value, variant, elements, payloads)):
            return None
        if node.type == cs.TS_RS_MATCH_ARM:
            return node.start_byte, node.end_byte, name, inner
        parent = node.parent
        if parent and (
            body := parent.child_by_field_name(cs.FIELD_CONSEQUENCE)
            or parent.child_by_field_name(cs.FIELD_BODY)
        ):
            return body.start_byte, body.end_byte, name, inner
        return None

    def _pattern_binding(
        self,
        node: Node,
        scope: Node,
        elements: list[_Entry],
        payloads: list[_Entry],
    ) -> _Binding | None:
        if node.type == cs.TS_RS_CALL_EXPRESSION:
            return self._extracted_payload(node, node, scope, payloads)
        if node.type == cs.TS_RS_MATCH_ARM:
            parent = node.parent
            match = parent.parent if parent else None
            raw_value = match.child_by_field_name(cs.FIELD_VALUE) if match else None
        else:
            raw_value = node.child_by_field_name(cs.FIELD_VALUE)
        if raw_value is None or (value := self._unwrap_reference(raw_value)) is None:
            return None
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        if node.type == cs.TS_RS_FOR_EXPRESSION and pattern is not None:
            return self._for_pattern_binding(node, pattern, value, elements)
        if node.type == cs.TS_RS_LET_DECLARATION:
            return self._extracted_payload(node, value, scope, payloads)
        if (
            node.type not in (cs.TS_RS_LET_CONDITION, cs.TS_RS_MATCH_ARM)
            or pattern is None
        ):
            return None
        return self._variant_pattern_binding(node, pattern, value, elements, payloads)

    def _variant_inner(
        self, value: Node, variant: str, elements: list[_Entry], payloads: list[_Entry]
    ) -> str | None:
        parts = self._callee_chain_segments(value)
        if not parts:
            return None
        leaf = variant.rsplit(cs.TS_RS_TOKEN_SCOPE, 1)[-1]
        if parts[-1] == cs.RS_ITER_NEXT and leaf == cs.RS_PAYLOAD_VARIANTS["Option"]:
            return self._sequence_element(parts[:-1], value.start_byte, elements, [])
        if len(parts) != 1 or not (
            wrapper := self._element_at(parts[0], value.start_byte, payloads, [])
        ):
            return None
        outer, _, inner = wrapper.partition(cs.CHAR_ANGLE_OPEN)
        return inner[:-1] if cs.RS_PAYLOAD_VARIANTS[outer] == leaf else None

    def _payload_unwrap_receiver(self, value: Node) -> str | None:
        if value.type == cs.TS_RS_TRY_EXPRESSION:
            base = self._unwrap_try(value)
        elif value.type == cs.TS_RS_CALL_EXPRESSION:
            func = value.child_by_field_name(cs.FIELD_FUNCTION)
            if not func or func.type != cs.TS_RS_FIELD_EXPRESSION:
                return None
            field = func.child_by_field_name(cs.FIELD_FIELD)
            if not field or safe_decode_text(field) not in cs.RS_RESULT_UNWRAP_METHODS:
                return None
            base = func.child_by_field_name(cs.FIELD_VALUE)
        else:
            return None
        if not base or base.type != cs.TS_IDENTIFIER:
            return None
        return safe_decode_text(base)

    def _extracted_payload(
        self,
        node: Node,
        value: Node,
        scope: Node,
        payloads: list[_Entry],
    ) -> _Binding | None:
        if not payloads or not (receiver := self._payload_unwrap_receiver(value)):
            return None
        wrapper = self._element_at(receiver, value.start_byte, payloads, [])
        if not wrapper:
            return None
        if node == value:
            # Preserve the wrapper for the unwrap hop on a chained call only.
            return node.start_byte, node.end_byte, receiver, wrapper
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        if (
            pattern
            and pattern.type == cs.TS_IDENTIFIER
            and (name := safe_decode_text(pattern))
        ):
            return (
                node.end_byte,
                scope.end_byte,
                name,
                wrapper.partition(cs.CHAR_ANGLE_OPEN)[2][:-1],
            )
        return None

    def _adaptor_receiver(self, closure: Node) -> tuple[list[str], int] | None:
        # The receiver chain of the iterator adaptor this closure is an
        # argument of, with the adaptor call's position: None when the
        # closure sits anywhere else.
        parent = closure.parent
        if parent is None or parent.type != cs.TS_ARGUMENTS:
            return None
        call = parent.parent
        if call is None or call.type != cs.TS_RS_CALL_EXPRESSION:
            return None
        func = call.child_by_field_name(cs.FIELD_FUNCTION)
        if func is None or func.type != cs.TS_RS_FIELD_EXPRESSION:
            return None
        field = func.child_by_field_name(cs.FIELD_FIELD)
        if not field or safe_decode_text(field) not in cs.RS_ITER_ADAPTORS:
            return None
        value = func.child_by_field_name(cs.FIELD_VALUE)
        segments = self._callee_chain_segments(value) if value is not None else None
        if not segments:
            return None
        return segments, call.start_byte

    def _element_at(
        self,
        key: str,
        pos: int,
        element_entries: list[_Entry],
        shadows: list[tuple[str, int, int]],
    ) -> str | None:
        # The binding visible for `key` at byte position `pos`: entries
        # whose scope contains the position and whose declaration precedes
        # it; the innermost scope wins, later declarations shadow earlier
        # ones within it. An enclosing closure PARAMETER of the same name
        # hides every entry declared outside that closure.
        best: tuple[int, int, str] | None = None
        for name, elem, start, end, decl_end in element_entries:
            if name != key or not (start <= pos < end) or pos < decl_end:
                continue
            if any(
                sname == key and s0 <= pos < s1 and start < s0
                for sname, s0, s1 in shadows
            ):
                continue
            rank = (end - start, -decl_end)
            if best is None or rank < (best[0], best[1]):
                best = (end - start, -decl_end, elem)
        return (best[2] or None) if best is not None else None

    def _guard_inner_type(self, type_node: Node) -> str | None:
        # `Mutex<State>` / `Arc<Mutex<State>>` -> State; None for a non-guard type.
        # A guard wrapped in a deref pointer (`Arc<Mutex<T>>`) still unwraps to its
        # inner, so peel deref pointers first.
        if type_node.type == cs.TS_RS_REFERENCE_TYPE:
            target = type_node.child_by_field_name(cs.FIELD_TYPE)
            return self._guard_inner_type(target) if target else None
        if type_node.type != cs.TS_GENERIC_TYPE:
            return None
        outer = type_node.child_by_field_name(cs.FIELD_TYPE)
        outer_name = _rust_bare_type_name(outer) if outer else None
        args = type_node.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS)
        inner = (
            next(
                (c for c in args.children if c.type in cs.RS_RETURN_TYPE_NODE_TYPES),
                None,
            )
            if args is not None
            else None
        )
        if inner is None:
            return None
        if outer_name in cs.RS_GUARD_WRAPPERS:
            return self._bare_type_name(inner)
        if outer_name in cs.RS_DEREF_WRAPPERS:
            return self._guard_inner_type(inner)
        return None

    def collect_call_var_bindings(
        self, caller_node: Node
    ) -> list[tuple[str, list[str], int]]:
        # `let x = Type::assoc(...)` / `let x = Type::assoc(...).unwrap()`: pair the
        # bound name with the callee chain segments (base type first, then method
        # hops: `['Command', 'from_frame']`). The unified engine walks the segments
        # through the return-type map to type `x`. Only type-rooted associated-call
        # chains are collected.
        bindings: list[tuple[str, list[str], int]] = []
        if body := caller_node.child_by_field_name(cs.FIELD_BODY):
            self._collect_call_bindings(body, bindings)
        # `Self::build()` calls the enclosing impl's fn: read `Self` as the
        # impl target, as a `Self` local is, so its return type is found and
        # outranks a constructor guess for `Self::Build()` (#3168).
        if any(segments[0] == cs.RS_SELF_TYPE for _, segments, _ in bindings) and (
            impl_type := _enclosing_impl_type(caller_node)
        ):
            for _, segments, _ in bindings:
                if segments[0] == cs.RS_SELF_TYPE:
                    segments[0] = impl_type
        return bindings

    def collect_generic_bounds(self, caller_node: Node) -> dict[str, list[str]]:
        # Trait bounds for every generic type parameter in scope at this
        # caller: the fn's own generics and where clause, then each
        # enclosing impl/trait block's (a method's field receiver takes its
        # bound from the impl header). Innermost declaration wins outright:
        # a fn-level `M` shadows an impl-level `M` entirely, so the outer
        # list is not merged in. Scoped bound spellings keep their path
        # (`crate::x::Matcher`); bare names stay bare. A where clause may also
        # bound a concrete type (`where Globals: Send`), which stays that type.
        bounds: dict[str, list[str]] = {}
        declared: set[str] = set()
        node: Node | None = caller_node
        while node is not None:
            if node.type in cs.RS_GENERIC_SCOPE_ITEMS:
                declared.update(_type_parameter_names(node))
                for name, spellings in self._item_generic_bounds(node).items():
                    bounds.setdefault(name, spellings)
            node = node.parent
        return {name: bounds[name] for name in bounds if name in declared}

    def _item_generic_bounds(self, item: Node) -> dict[str, list[str]]:
        # One item's parameter-list bounds (`<M: Matcher + Clone>`) merged
        # with its where-clause bounds (`where M: Matcher`); a parameter
        # bounded in both places gets both lists.
        merged: dict[str, list[str]] = {}
        if params := item.child_by_field_name(cs.TS_RS_TYPE_PARAMETERS):
            for param in params.children:
                if param.type != cs.TS_RS_TYPE_PARAMETER:
                    continue
                self._merge_bound_entry(
                    merged,
                    param.child_by_field_name(cs.FIELD_NAME),
                    param.child_by_field_name(cs.FIELD_BOUNDS),
                )
        for child in item.children:
            if child.type != "where_clause":
                continue
            for pred in child.children:
                if pred.type != "where_predicate":
                    continue
                self._merge_bound_entry(
                    merged,
                    pred.child_by_field_name(cs.FIELD_LEFT),
                    pred.child_by_field_name(cs.FIELD_BOUNDS),
                )
        return merged

    def _merge_bound_entry(
        self,
        merged: dict[str, list[str]],
        name_node: Node | None,
        bounds_node: Node | None,
    ) -> None:
        # Only a plain identifier binds a substitutable parameter name: a
        # where-clause left side like `Self::Item` or `Vec<M>` constrains a
        # projection, not a bare parameter.
        if name_node is None or name_node.type != cs.TS_TYPE_IDENTIFIER:
            return
        name = safe_decode_text(name_node)
        if not name:
            return
        # A parameter without a resolvable bound still shadows other types
        # of the same name. T::item must stop here even for T: Send (#3107).
        merged.setdefault(name, [])
        if bounds_node is None:
            return
        spellings = [
            spelling
            for child in bounds_node.children
            if (spelling := self._bound_spelling(child))
        ]
        merged[name].extend(spellings)

    def _bound_spelling(self, node: Node) -> str | None:
        # A bound's usable spelling: a bare trait name as-is, a scoped path
        # whole (the consumer resolves it strictly by module path), a generic
        # bound (`From<NoError>`) by its base path. Lifetimes, `?Sized`
        # markers, and fn-trait bounds yield nothing.
        if node.type == cs.TS_TYPE_IDENTIFIER:
            return safe_decode_text(node)
        if node.type == cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            return safe_decode_text(node)
        if node.type == cs.TS_GENERIC_TYPE:
            inner = node.child_by_field_name(cs.FIELD_TYPE)
            return self._bound_spelling(inner) if inner is not None else None
        return None

    def _collect_parameters(self, caller_node: Node, var_types: dict[str, str]) -> None:
        params = caller_node.child_by_field_name(cs.FIELD_PARAMETERS)
        if params is None:
            return
        for param in params.children:
            if param.type != cs.TS_RS_PARAMETER:
                continue
            pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
            type_node = param.child_by_field_name(cs.FIELD_TYPE)
            if pattern is None or pattern.type != cs.TS_IDENTIFIER or type_node is None:
                continue
            if (name := safe_decode_text(pattern)) and (
                type_name := self._binding_type_name(type_node)
            ):
                var_types[name] = type_name

    def _collect_bindings(
        self,
        node: Node,
        var_types: dict[str, str],
        constructor_return: Callable[[str, str], str | None] | None,
    ) -> None:
        # Only `let` bindings go in the flat map. Match-variant bindings are NOT
        # flattened here: a shared name across arms (or a nested match rebinding a
        # param) would clobber the entry with the wrong (last) type. They come
        # per-arm-scoped via collect_match_arm_bindings, overlaid by the resolver at
        # each call's position.
        # An explicit stack, not recursion: a generated `else if` chain or a
        # long `||` condition nests ~1,000 levels deep (issue #3173).
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == cs.TS_RS_LET_DECLARATION:
                self._collect_let_binding(current, var_types, constructor_return)
            stack.extend(reversed(current.children))

    def _collect_let_binding(
        self,
        node: Node,
        var_types: dict[str, str],
        constructor_return: Callable[[str, str], str | None] | None,
    ) -> None:
        # `let x: T = ...` (explicit annotation) and `let x = T { .. }` (struct
        # literal) yield a directly-known type. `let x = T::assoc(..)` is left for
        # collect_call_var_bindings (needs the return-type map).
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        if pattern is None or pattern.type != cs.TS_IDENTIFIER:
            return
        name = safe_decode_text(pattern)
        if not name:
            return
        if annotation := node.child_by_field_name(cs.FIELD_TYPE):
            if type_name := self._binding_type_name(annotation):
                var_types[name] = type_name
            return
        value = node.child_by_field_name(cs.FIELD_VALUE)
        if value is not None and (
            type_name := _constructed_guard(value, var_types, constructor_return)
            or _constructed_type(value)
        ):
            var_types[name] = type_name

    def _tuple_struct_binding(self, pattern: Node) -> tuple[str, str] | None:
        # `Variant(x)`: bind x to the variant as written (`Strategy::Literal`),
        # which the unified engine maps to the payload type the enum declares
        # (issue #2923). Only single-field patterns bind; `ref s`, `ref mut s`,
        # `mut s` and `&s` bind the identifier they wrap.
        variant = pattern.child_by_field_name(cs.FIELD_TYPE)
        if variant is None or self._path_leaf_name(variant) is None:
            return None
        fields = [c for c in pattern.named_children if c != variant]
        if len(fields) != 1:
            return None
        bound = self._pattern_identifier(fields[0])
        if bound is not None and (name := safe_decode_text(bound)):
            if variant_path := safe_decode_text(variant):
                return (name, variant_path)
        return None

    @staticmethod
    def _pattern_identifier(pattern: Node) -> Node | None:
        # The identifier a binding pattern names, through any `ref`/`mut`/`&`
        # wrappers.
        while pattern.type in cs.RS_BINDING_WRAPPER_PATTERNS:
            inner = [
                c
                for c in pattern.named_children
                if c.type != cs.TS_RS_MUTABLE_SPECIFIER
            ]
            if len(inner) != 1:
                return None
            pattern = inner[0]
        return pattern if pattern.type == cs.TS_IDENTIFIER else None

    def build_variant_payload_map(self, enum_node: Node) -> dict[str, str]:
        # {variant: payload type} for an enum's single-field tuple variants
        # (`Literal(LiteralStrategy)` -> {"Literal": "LiteralStrategy"}). The
        # payload keeps the module path it is written with, since
        # `a::Handler` and `b::Handler` are two types; the spelling is the
        # enum module's, so it is resolved there (PR #3014 review).
        payloads: dict[str, str] = {}
        if enum_node.type != cs.TS_RS_ENUM_ITEM:
            return payloads
        body = enum_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return payloads
        # A payload naming one of the enum's own type parameters (`Value(T)`
        # in `enum Command<T>`) is whatever the matched value's argument is,
        # which this map cannot know: it is no type of that name in the module
        # (bot review on PR #3014).
        params = enum_node.child_by_field_name(cs.TS_RS_TYPE_PARAMETERS)
        generic = {
            safe_decode_text(param.child_by_field_name(cs.FIELD_NAME))
            for param in (params.children if params is not None else ())
            if param.type == cs.TS_RS_TYPE_PARAMETER
        }
        for variant in body.named_children:
            if variant.type != cs.TS_RS_ENUM_VARIANT:
                continue
            fields = variant.child_by_field_name(cs.FIELD_BODY)
            name_node = variant.child_by_field_name(cs.FIELD_NAME)
            if (
                fields is None
                or name_node is None
                or fields.type != "ordered_field_declaration_list"
            ):
                continue
            types = fields.children_by_field_name(cs.FIELD_TYPE)
            if len(types) != 1:
                continue
            if (
                (name := safe_decode_text(name_node))
                and (payload := self._binding_type_name(types[0]))
                and payload.partition(cs.SEPARATOR_DOUBLE_COLON)[0] not in generic
            ):
                payloads[name] = payload
        return payloads

    def collect_match_arm_bindings(
        self, caller_node: Node
    ) -> list[tuple[int, int, str, str]]:
        # Per-arm scoped match-variant bindings: (arm_start_byte, arm_end_byte,
        # binding_name, variant_type). Lets the resolver overlay the binding whose
        # arm range contains a call, so each `cmd.apply()` in a distinct arm resolves
        # to its OWN variant type, not the flat map's last-arm one.
        bindings: list[tuple[int, int, str, str]] = []
        body = caller_node.child_by_field_name(cs.FIELD_BODY)
        if body is None:
            return bindings
        for arm in self._descendants_of_type(body, cs.TS_RS_MATCH_ARM):
            # Extract only THIS arm's own pattern bindings, not descendants: a
            # nested `match` lives in the arm's value/body and is a separate
            # match_arm (collected in its own iteration with its own range).
            # Scanning descendants would scope a nested arm's binding to the outer
            # arm, mis-overlaying outer-scope calls.
            arm_pattern = arm.child_by_field_name(cs.TS_FIELD_PATTERN)
            if arm_pattern is None:
                continue
            for pattern in self._descendants_of_type(
                arm_pattern, cs.TS_RS_TUPLE_STRUCT_PATTERN
            ):
                if binding := self._tuple_struct_binding(pattern):
                    bindings.append((arm.start_byte, arm.end_byte, *binding))
        return bindings

    def _collect_call_bindings(
        self, node: Node, bindings: list[tuple[str, list[str], int]]
    ) -> None:
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == cs.TS_RS_LET_DECLARATION:
                self._collect_call_binding(current, bindings)
            stack.extend(reversed(current.children))

    def _collect_call_binding(
        self, node: Node, bindings: list[tuple[str, list[str], int]]
    ) -> None:
        pattern = node.child_by_field_name(cs.TS_FIELD_PATTERN)
        value = node.child_by_field_name(cs.FIELD_VALUE)
        if pattern is None or pattern.type != cs.TS_IDENTIFIER or value is None:
            return
        name = safe_decode_text(pattern)
        if not name:
            return
        value_expr = self._unwrap_try(value)
        if segments := self._callee_chain_segments(value_expr):
            # A single bare identifier is a move or fn-pointer binding
            # (`let f = make;`), not a call: `f` holds the function, not a value of
            # its return type. Only an invoked base counts.
            if len(segments) == 1 and value_expr.type not in cs.RS_CALL_OR_GENERIC_FN:
                return
            # The offset of the CALL, not of the `let`: it is the call whose
            # name a block item shadows, and the two differ when the call sits
            # in a block nested inside the initializer. Every other block-scope
            # probe is handed the call node's own start (issue #1069).
            bindings.append((name, segments, value_expr.start_byte))

    def _callee_chain_segments(self, node: Node) -> list[str] | None:
        # Flatten a Rust value expression into ordered chain segments, base first:
        # `Type::assoc().m()` -> ['Type','assoc','m']; `self.shared.state.lock()
        # .unwrap()` -> ['self','shared','state','lock','unwrap']. Method calls and
        # field accesses are both segments (the resolver disambiguates each hop).
        # Base must be an identifier, `self`, or a scoped `Type::assoc` path;
        # anything else (index, literal) yields None.
        node = self._unwrap_try(node)
        if node.type in cs.RS_CALL_OR_GENERIC_FN:
            # generic_function is turbofish (`f::<T>()`); descend to its callee.
            func = node.child_by_field_name(cs.FIELD_FUNCTION)
            return self._callee_chain_segments(func) if func is not None else None
        if node.type == cs.TS_RS_FIELD_EXPRESSION:
            return self._field_chain_segments(node)
        if node.type == cs.TS_SCOPED_IDENTIFIER:
            return _scoped_chain_segments(node)
        if node.type in cs.RS_IDENT_OR_SELF:
            return [text] if (text := safe_decode_text(node)) else None
        return None

    def _field_chain_segments(self, node: Node) -> list[str] | None:
        # `receiver.field`: the receiver's chain plus the field.
        receiver = node.child_by_field_name(cs.FIELD_VALUE)
        field = node.child_by_field_name(cs.FIELD_FIELD)
        field_name = safe_decode_text(field) if field else None
        if receiver is None or not field_name:
            return None
        if base := self._callee_chain_segments(receiver):
            return [*base, field_name]
        return None

    def _unwrap_try(self, node: Node) -> Node:
        # `expr?` is a try_expression wrapping the real value.
        while node.type == cs.TS_RS_TRY_EXPRESSION and node.child_count:
            node = node.children[0]
        return node

    def _bare_type_name(self, type_node: Node) -> str | None:
        return _rust_bare_type_name(type_node)

    def _binding_type_name(self, type_node: Node) -> str | None:
        # A local's declared type keeps a module path it is written with
        # (`x: crate::a::Builder`): the path names one type wherever it
        # stands, while the bare leaf would be re-read through the caller's
        # scope, where a body `use crate::b::Builder;` rebinds it (PR #2791
        # review). Unlike a callee's recorded return type, the spelling is
        # the caller's own, so its relative path resolves where it is used.
        return _rust_bare_type_name(type_node, keep_path=True)

    def _path_leaf_name(self, node: Node) -> str | None:
        # Last identifier of a path: `Command` from a bare identifier,
        # `Unknown` from `Command::Unknown`.
        if node.type in cs.RS_IDENTIFIER_TYPES:
            return safe_decode_text(node)
        if node.type in cs.RS_SCOPED_TYPES:
            name = node.child_by_field_name(cs.FIELD_NAME)
            return safe_decode_text(name) if name else None
        return None

    def _descendants_of_type(self, node: Node, node_type: str) -> list[Node]:
        found: list[Node] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == node_type:
                found.append(current)
            stack.extend(reversed(current.children))
        return found


_PATTERN_NODES = frozenset(
    {
        cs.TS_RS_FOR_EXPRESSION,
        cs.TS_RS_MATCH_ARM,
        cs.TS_RS_LET_DECLARATION,
        cs.TS_RS_LET_CONDITION,
        cs.TS_RS_CALL_EXPRESSION,
    }
)


def _matching_fn_return(container: Node, target: bytes) -> tuple[bool, str | None]:
    functions = [
        fn
        for fn in container.named_children
        if fn.type == cs.TS_RS_FUNCTION_ITEM
        and (name := fn.child_by_field_name(cs.FIELD_NAME))
        and name.text == target
    ]
    if not functions:
        return False, None
    if len(functions) != 1:
        return True, None
    result = functions[0].child_by_field_name(cs.FIELD_RETURN_TYPE)
    return True, (_rust_element_type_name(result) if result else None)


def _use_node_binds_name(node: Node, target: bytes) -> bool | None:
    if node.type == cs.TS_IDENTIFIER:
        return node.text == target
    if node.type == cs.TS_SCOPED_IDENTIFIER:
        leaf = node.child_by_field_name(cs.FIELD_NAME)
        return leaf is not None and leaf.text == target
    if node.type == "use_as_clause":
        alias = node.child_by_field_name(cs.FIELD_ALIAS)
        return alias is not None and alias.text == target
    return None


def _use_binds_name(use_node: Node, target: bytes) -> bool:
    stack = list(use_node.named_children)
    while stack:
        node = stack.pop()
        matched = _use_node_binds_name(node, target)
        if matched is True:
            return True
        if matched is None:
            stack.extend(node.named_children)
    return False


def _block_shadows_fn(block: Node, target: bytes, call_pos: int) -> bool:
    for stmt in block.named_children:
        if stmt.type == cs.TS_RS_USE_DECLARATION and _use_binds_name(stmt, target):
            return True
        if stmt.type != cs.TS_RS_LET_DECLARATION or stmt.end_byte > call_pos:
            continue
        pattern = stmt.child_by_field_name(cs.TS_FIELD_PATTERN)
        if (
            pattern is not None
            and pattern.type == cs.TS_IDENTIFIER
            and pattern.text == target
        ):
            return True
    return False


def _param_shadows_fn(fn_item: Node, target: bytes) -> bool:
    params = fn_item.child_by_field_name(cs.FIELD_PARAMETERS)
    if params is None:
        return False
    for param in params.named_children:
        if param.type != cs.TS_RS_PARAMETER:
            continue
        pattern = param.child_by_field_name(cs.TS_FIELD_PATTERN)
        if (
            pattern is not None
            and pattern.type == cs.TS_IDENTIFIER
            and pattern.text == target
        ):
            return True
    return False


def _module_sequence_return(scope: Node, target: bytes) -> str | None:
    body = (
        scope.child_by_field_name(cs.FIELD_BODY)
        if scope.type == cs.TS_RS_MOD_ITEM
        else scope
    )
    if body is None:
        return None
    found, elem = _matching_fn_return(body, target)
    return elem if found else None


def _block_sequence_return(
    scope: Node, target: bytes, call_pos: int
) -> tuple[bool, str | None]:
    if _block_shadows_fn(scope, target, call_pos):
        return True, None
    return _matching_fn_return(scope, target)


def _local_sequence_return(call: Node) -> str | None:
    """Read a bare factory's declared sequence type from the innermost visible scope."""
    callee = call.child_by_field_name(cs.FIELD_FUNCTION)
    if not callee or callee.type != cs.TS_IDENTIFIER or callee.text is None:
        return None
    target = callee.text
    in_callable = True
    scope = call.parent
    while scope is not None:
        if in_callable and scope.type == cs.TS_RS_BLOCK:
            resolved, elem = _block_sequence_return(scope, target, call.start_byte)
            if resolved:
                return elem
        elif in_callable and scope.type == cs.TS_RS_FUNCTION_ITEM:
            if _param_shadows_fn(scope, target):
                return None
            in_callable = False
        elif scope.type in (cs.TS_RS_MOD_ITEM, cs.TS_RS_SOURCE_FILE):
            return _module_sequence_return(scope, target)
        scope = scope.parent
    return None


def _unwrap_wrapper_annotation(annotation: Node) -> Node | None:
    while annotation.type in (cs.TS_RS_REFERENCE_TYPE, cs.TS_RS_ABSTRACT_TYPE):
        nested = annotation.child_by_field_name(
            cs.FIELD_TYPE
        ) or annotation.child_by_field_name(cs.FIELD_TRAIT)
        if not nested:
            return None
        annotation = nested
    return annotation


def _wrapper_arg_node(kind: str, arg: Node) -> Node | None:
    if kind == cs.RS_ITER_TRAIT and arg.type == cs.TS_RS_TYPE_BINDING:
        name = arg.child_by_field_name(cs.FIELD_NAME)
        bound = arg.child_by_field_name(cs.FIELD_TYPE)
        if not name or not bound or safe_decode_text(name) != cs.RS_ITER_ITEM:
            return None
        arg = bound
    return arg if arg.type in cs.RS_RETURN_TYPE_NODE_TYPES else None


def _wrapper_type(annotation: Node) -> tuple[str, str] | None:
    unwrapped = _unwrap_wrapper_annotation(annotation)
    if unwrapped is None:
        return None
    outer = unwrapped.child_by_field_name(cs.FIELD_TYPE)
    args = unwrapped.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS)
    if not outer or not args or not (kind := _rust_bare_type_name(outer)):
        return None
    if (
        kind not in cs.RS_PAYLOAD_VARIANTS
        and kind not in cs.RS_ITER_TYPES
        and kind != cs.RS_ITER_TRAIT
    ):
        return None
    for arg in args.named_children:
        if (target := _wrapper_arg_node(kind, arg)) is not None:
            inner = _rust_bare_type_name(target, keep_path=True)
            return (kind, inner) if inner else None
    return None


def _rust_bare_generic_name(type_node: Node, keep_path: bool = False) -> str | None:
    outer = type_node.child_by_field_name(cs.FIELD_TYPE)
    outer_name = _rust_bare_type_name(outer) if outer else None
    # A receiver type strips only transparent deref pointers (Arc<Shared>
    # -> Shared); Option/Result/Vec are kept (a call dispatches to them).
    guard = keep_path and outer_name in cs.RS_GUARD_WRAPPERS
    if not guard and outer_name not in cs.RS_DEREF_WRAPPERS:
        return _rust_bare_type_name(outer, keep_path) if outer else None
    args = type_node.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS)
    if args is None:
        return outer_name
    inner = next(
        (c for c in args.children if c.type in cs.RS_RETURN_TYPE_NODE_TYPES),
        None,
    )
    result = _rust_bare_type_name(inner, keep_path) if inner else outer_name
    return f"{outer_name}<{result}>" if guard and result else result


def _rust_element_type_name(type_node: Node) -> str | None:
    # Element type of a sequence-shaped type, or None: `Vec<Worker>` /
    # `&[Worker]` / `[Worker; 4]` -> Worker, recursing through references
    # and transparent deref pointers (`Arc<Vec<Worker>>`, `Box<[Worker]>`).
    match type_node.type:
        case cs.TS_RS_REFERENCE_TYPE:
            for child in type_node.children:
                if (
                    child.type in cs.RS_RETURN_TYPE_NODE_TYPES
                    or child.type == cs.TS_RS_ARRAY_TYPE
                ):
                    return _rust_element_type_name(child)
            return None
        case cs.TS_RS_ARRAY_TYPE:
            element = type_node.child_by_field_name("element")
            return _rust_bare_type_name(element, keep_path=True) if element else None
        case cs.TS_GENERIC_TYPE:
            return _rust_generic_element_name(type_node)
        case _:
            return None


def _rust_generic_element_name(type_node: Node) -> str | None:
    outer = type_node.child_by_field_name(cs.FIELD_TYPE)
    outer_name = safe_decode_text(outer) if outer else None
    args = type_node.child_by_field_name(cs.TS_RS_TYPE_ARGUMENTS)
    inner = (
        next(
            (
                c
                for c in args.children
                if c.type in cs.RS_RETURN_TYPE_NODE_TYPES
                or c.type == cs.TS_RS_ARRAY_TYPE
            ),
            None,
        )
        if args is not None
        else None
    )
    if inner is None:
        return None
    if outer_name in cs.RS_ELEMENT_CONTAINERS:
        if inner.type == cs.TS_RS_ARRAY_TYPE:
            return _rust_element_type_name(inner)
        name = _rust_bare_type_name(inner, keep_path=True)
        # `Vec<_>` leaves the element inferred: no type, so the caller
        # may derive it from the value expression instead.
        return None if name == cs.CHAR_UNDERSCORE else name
    if outer_name in cs.RS_DEREF_WRAPPERS:
        return _rust_element_type_name(inner)
    return None


def _wrapped_argument(value: Node) -> tuple[str, Node] | None:
    """The known pointer or guard `value` constructs, and its one argument."""
    if value.type != cs.TS_RS_CALL_EXPRESSION:
        return None
    func = value.child_by_field_name(cs.FIELD_FUNCTION)
    parts = _scoped_chain_segments(func) if func else None
    if not parts or parts[1] != cs.RS_NEW_METHOD:
        return None
    outer = parts[0].rsplit(cs.SEPARATOR_DOUBLE_COLON, 1)[-1]
    if outer not in cs.RS_DEREF_WRAPPERS and outer not in cs.RS_GUARD_WRAPPERS:
        return None
    args = value.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None or args.named_child_count != 1:
        return None
    return outer, args.named_children[0]


def _guarded_value_type(
    value: Node,
    var_types: dict[str, str],
    constructor_return: Callable[[str, str], str | None] | None,
) -> str | None:
    inner = _constructed_type(value)
    if value.type == cs.TS_IDENTIFIER:
        return var_types.get(safe_decode_text(value) or "", inner)
    if value.type != cs.TS_RS_CALL_EXPRESSION:
        return inner
    constructor = value.child_by_field_name(cs.FIELD_FUNCTION)
    target = _scoped_chain_segments(constructor) if constructor else None
    if not target or target[1] not in (cs.RS_NEW_METHOD, cs.RS_DEFAULT_METHOD):
        return inner
    # new/default can be associated functions returning another type.
    declared = constructor_return(target[0], target[1]) if constructor_return else None
    return declared if declared and declared != cs.RS_SELF_TYPE else target[0]


def _constructed_guard(
    value: Node,
    var_types: dict[str, str],
    constructor_return: Callable[[str, str], str | None] | None,
) -> str | None:
    # Rc::new(RefCell::new(Counter::new())) retains RefCell<Counter>.
    # Only look inside the single argument of a known pointer or guard.
    while wrapped := _wrapped_argument(value):
        outer, value = wrapped
        if outer not in cs.RS_DEREF_WRAPPERS:
            inner = _guarded_value_type(value, var_types, constructor_return)
            return f"{outer}<{inner}>" if inner else None
    return None


def _constructed_type(value: Node) -> str | None:
    """The type a `let` initializer constructs, read from the syntax alone.

    A struct literal was the only constructor typed: a unit struct
    (`Widget`), a tuple struct (`Pair(1, 2)`), an enum variant
    (`Shape::Circle(1)`, `Shape::Unit`, `Shape::Rect { .. }`, typed as the
    enum) and any of them behind `&`/`&mut` left the local untyped, so the
    name-only fallback picked a same-named method of another type (#3168).
    """
    while value.type == cs.TS_RS_REFERENCE_EXPRESSION:
        inner = value.child_by_field_name(cs.FIELD_VALUE)
        if inner is None:
            return None
        value = inner
    if value.type == cs.TS_RS_STRUCT_EXPRESSION:
        # A struct literal names a type whatever its spelling, a turbofish
        # (`Point::<u32> { .. }`) included.
        name = value.child_by_field_name(cs.FIELD_NAME)
        if name is None:
            return None
        return _constructor_path_type(name) or _rust_bare_type_name(
            name, keep_path=True
        )
    if value.type == cs.TS_RS_CALL_EXPRESSION:
        # A call may build an all-caps tuple struct or variant (`ID(1)`,
        # `Value::I64(1)`), where a bare `MAX` is a const.
        path = value.child_by_field_name(cs.FIELD_FUNCTION)
        if path is None:
            return None
        return _constructor_path_type(path, allow_all_upper=True)
    if value.type in (cs.TS_IDENTIFIER, cs.TS_SCOPED_IDENTIFIER):
        return _constructor_path_type(value)
    return None


def _constructor_path_type(path: Node, allow_all_upper: bool = False) -> str | None:
    # `Point` / `Self` -> itself; `shapes::Point` -> shapes::Point, keeping
    # the module path as a declared type does (#2622); `Shape::Circle` (a
    # type-named qualifier) -> Shape. A lowercase leaf is a function or an
    # associated fn (`Type::new`), typed from its return type elsewhere.
    if path.type in (cs.TS_IDENTIFIER, cs.TS_TYPE_IDENTIFIER):
        text = safe_decode_text(path)
        return text if text and _is_type_like(text, allow_all_upper) else None
    if path.type in cs.RS_GENERIC_CONSTRUCTOR_PATHS:
        # Type arguments do not change which type is built: `Tree::<u8>`.
        inner = path.child_by_field_name(
            cs.FIELD_FUNCTION if path.type == cs.TS_GENERIC_FUNCTION else cs.FIELD_TYPE
        )
        if inner is None:
            return None
        return _constructor_path_type(inner, allow_all_upper)
    if path.type not in (cs.TS_SCOPED_IDENTIFIER, cs.TS_RS_SCOPED_TYPE_IDENTIFIER):
        return None
    leaf = safe_decode_text(path.child_by_field_name(cs.FIELD_NAME))
    if not leaf or not _is_type_like(leaf, allow_all_upper):
        return None
    qualifier = path.child_by_field_name(cs.TS_RS_FIELD_PATH)
    owner = (
        _constructor_path_type(qualifier, allow_all_upper)
        if qualifier is not None
        else None
    )
    return owner or _rust_module_type_path(path) or leaf


def is_constructor_guess(type_name: str, segments: list[str]) -> bool:
    """Whether `type_name` is only what `let x = <segments>(..)` reads as a
    constructor from its spelling (`Pair(..)`, `Shape::Circle(..)`): a
    PascalCase function (`Factory::Build()`) is spelled the same, and its
    declared return type, when known, outranks the guess."""
    return (
        0 < len(segments) <= 2
        and type_name == segments[0]
        and _is_type_like(segments[-1], allow_all_upper=True)
    )


def _is_type_like(name: str, allow_all_upper: bool = False) -> bool:
    # UpperCamelCase, the convention for types and variants; SCREAMING_CASE
    # names a const, not something constructed, unless it is called.
    return name[0].isupper() and (allow_all_upper or not name.isupper())


def _enclosing_impl_type(node: Node) -> str | None:
    current = node.parent
    while current is not None:
        if current.type == cs.TS_RS_IMPL_ITEM:
            # `impl crate::a::Thing` keeps its path, as a declared local type
            # does: the bare leaf would be re-read through the file's scope,
            # where `use crate::b::Thing;` names another type.
            target = current.child_by_field_name(cs.FIELD_TYPE)
            if target is None:
                return None
            return _rust_bare_type_name(target, keep_path=True)
        current = current.parent
    return None


def _rust_bare_type_name(type_node: Node, keep_path: bool = False) -> str | None:
    # Bare type name, stripping references/generics/wrappers down to the leaf
    # identifier: `&'a mut Shutdown` -> Shutdown, `Result<Command>` -> Command.
    # `keep_path` keeps a module path the leaf is written under.
    match type_node.type:
        case cs.TS_TYPE_IDENTIFIER | cs.TS_RS_PRIMITIVE_TYPE:
            return safe_decode_text(type_node)
        case cs.TS_GENERIC_TYPE:
            return _rust_bare_generic_name(type_node, keep_path)
        case cs.TS_RS_SCOPED_TYPE_IDENTIFIER:
            if keep_path and (path := _rust_module_type_path(type_node)):
                return path
            name = type_node.child_by_field_name(cs.FIELD_NAME)
            return safe_decode_text(name) if name else None
        case cs.TS_RS_TUPLE_TYPE:
            inner = tuple_group_inner(type_node)
            return _rust_bare_type_name(inner, keep_path) if inner else None
        case _:
            # reference_type / dyn / impl / bounded / other wrappers: descend
            # to the first typed child (a bounded type's first bound is the
            # principal trait; the rest are auto-trait markers).
            for child in type_node.children:
                if child.type in cs.RS_RETURN_TYPE_NODE_TYPES:
                    return _rust_bare_type_name(child, keep_path)
            return None


def _rust_module_type_path(type_node: Node) -> str | None:
    # `crate::a::Builder`, `a::Builder`, `std::path::PathBuf`: a type reached
    # through modules. A path through a type (`Self::Item`, `T::Output`) is
    # an associated type, whose leaf is all the type map can use, and a
    # generic segment (`a::B<T>::C`) has no plain spelling, so both give None.
    text = "".join((safe_decode_text(type_node) or "").split())
    head = text.split(cs.SEPARATOR_DOUBLE_COLON, 1)[0]
    if (
        not head
        or head == cs.RS_SELF_TYPE
        or head[0].isupper()
        or cs.CHAR_ANGLE_OPEN in text
    ):
        return None
    return text
