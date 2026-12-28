from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from tree_sitter import Node

from ... import constants as cs
from ...function_registry import TYPE_SPACE_KINDS
from ...types_defs import (
    DeferredCppInherit,
    DeferredInherit,
    NodeType,
    PropertyDict,
    SiteSpan,
)
from ..cpp import utils as cpp_utils
from . import parent_extraction as pe

if TYPE_CHECKING:
    from ...services import IngestorProtocol
    from ...types_defs import FunctionRegistryTrieProtocol
    from ..import_processor import ImportProcessor


def create_class_relationships(
    class_node: Node,
    class_qn: str,
    module_qn: str,
    node_type: NodeType,
    is_exported: bool,
    language: cs.SupportedLanguage,
    class_inheritance: dict[str, list[str]],
    ingestor: IngestorProtocol,
    import_processor: ImportProcessor,
    resolve_to_qn: Callable[[str, str], str],
    function_registry: FunctionRegistryTrieProtocol,
    interface_implementers: dict[str, set[str]] | None = None,
    defer_cpp_inherits: list[DeferredCppInherit] | None = None,
    defer_inherits: list[DeferredInherit] | None = None,
    csharp_base_kinds: dict[str, str] | None = None,
) -> None:
    cpp_bases: list[tuple[str, str, SiteSpan | None]] | None = None
    if class_node.type in cs.CPP_CLASS_TYPES:
        cpp_bases = pe.extract_cpp_parent_bases_with_sites(class_node, module_qn)
        parent_entries: list[tuple[str, SiteSpan | None]] = [
            (guess, site) for _, guess, site in cpp_bases
        ]
    else:
        parent_entries = pe.extract_parent_classes_with_sites(
            class_node, module_qn, import_processor, resolve_to_qn, csharp_base_kinds
        )
    parent_classes = [qn for qn, _ in parent_entries]
    base_offset = 0
    if function_registry.type_kind(class_qn) != function_registry.get(class_qn):
        # A TS class and an interface merged under one name (issue #2520)
        # describe one instance type, so the second one's heritage clause adds
        # to the first's bases rather than replacing them. Its base indexes
        # continue the list, which keeps a rehydrated order unambiguous.
        inherited = class_inheritance.get(class_qn, [])
        base_offset = len(inherited)
        class_inheritance[class_qn] = inherited + parent_classes
    else:
        class_inheritance[class_qn] = parent_classes
    # The C# bases as written ride along with the deferred edges, in the
    # same order and split as the qns above, so the deferred pass can look
    # each one up by scope instead of by the parse-time guess alone, and bind
    # it to the type of its written arity (issues #2534, #2579).
    inherited_refs, implemented_refs = (
        pe.split_csharp_base_refs(class_node, csharp_base_kinds)
        if language == cs.SupportedLanguage.CSHARP
        else ([], [])
    )
    if language == cs.SupportedLanguage.LEAN:
        # The names each base can stand for where it is written, for the
        # deferred pass to look up once every type is registered.
        inherited_refs = pe.lean_base_refs(class_node)
    elif language in cs.JS_TS_LANGUAGES:
        inherited_refs, implemented_refs = pe.js_ts_base_refs(class_node)

    # The DEFINES containment edge is emitted by the caller via
    # _emit_or_defer_defines, so a non-module parent is verified against
    # the registry after all passes instead of risking a phantom endpoint.

    if is_exported and language == cs.SupportedLanguage.CPP:
        ingestor.ensure_relationship_batch(
            (cs.NodeLabel.MODULE, cs.KEY_QUALIFIED_NAME, module_qn),
            cs.RelationshipType.EXPORTS,
            (node_type, cs.KEY_QUALIFIED_NAME, class_qn),
        )

    if cpp_bases is not None and defer_cpp_inherits is not None:
        _defer_cpp_bases(class_node, class_qn, node_type, cpp_bases, defer_cpp_inherits)
    else:
        _link_parent_classes(
            parent_entries,
            class_qn,
            module_qn,
            node_type,
            language,
            ingestor,
            function_registry,
            defer_inherits,
            inherited_refs,
            base_offset,
        )

    # A class OR an enum can `implements` interfaces; both expose them via the
    # `interfaces` field (a super_interfaces clause), so handle both. C#
    # struct/record types implement interfaces through their base_list too
    # (a C# class reuses the class_declaration node type already listed);
    # a C# interface's base_list is inheritance, so it is excluded here. A TS
    # `abstract class` carries the same class_heritage as a plain one; leaving
    # it out dropped every abstract implementor of an interface (issue #2524).
    # A PHP anonymous class carries the same class_interface_clause as a named
    # one (issue #2538).
    if class_node.type in (
        cs.TS_CLASS_DECLARATION,
        cs.TS_ABSTRACT_CLASS_DECLARATION,
        cs.TS_ENUM_DECLARATION,
        cs.TS_CSHARP_STRUCT_DECLARATION,
        cs.TS_CSHARP_RECORD_DECLARATION,
        cs.TS_DART_CLASS_DEFINITION,
        cs.TS_PHP_ANONYMOUS_CLASS,
    ):
        _link_implemented_interfaces(
            pe.extract_implemented_interfaces_with_sites(
                class_node, module_qn, resolve_to_qn, csharp_base_kinds
            ),
            class_qn,
            module_qn,
            node_type,
            language,
            ingestor,
            interface_implementers,
            defer_inherits,
            implemented_refs,
        )


def _written_ref(written_refs: list[str], index: int) -> str | None:
    return written_refs[index] if index < len(written_refs) else None


def site_properties(
    site: SiteSpan | None, path: str | None = None
) -> PropertyDict | None:
    if site is None:
        return None
    props: PropertyDict = {
        cs.KEY_LINE: site[0],
        cs.KEY_COL: site[1],
        cs.KEY_END_LINE: site[2],
        cs.KEY_END_COL: site[3],
    }
    if path is not None:
        props[cs.KEY_PATH] = path
    return props


def _link_parent_classes(
    parent_entries: list[tuple[str, SiteSpan | None]],
    class_qn: str,
    module_qn: str,
    node_type: NodeType,
    language: cs.SupportedLanguage,
    ingestor: IngestorProtocol,
    function_registry: FunctionRegistryTrieProtocol,
    defer_inherits: list[DeferredInherit] | None,
    written_refs: list[str],
    base_offset: int = 0,
) -> None:
    if defer_inherits is None:
        for base_index, (parent_class_qn, site) in enumerate(
            parent_entries, base_offset
        ):
            create_inheritance_relationship(
                node_type,
                class_qn,
                parent_class_qn,
                function_registry,
                ingestor,
                base_index,
                site_props=site_properties(site),
            )
        return
    # A non-C++ parent may live in a file not yet parsed, in which case the qn
    # above is only the module-anchored fallback guess; hold the edge back for
    # resolve_deferred_inherits so it is re-resolved against the full registry
    # (an unresolvable parent emits no edge).
    # The written refs follow this clause's own list, so they are indexed by
    # position in it; base_index continues a merged declaration's list.
    for position, (parent_class_qn, site) in enumerate(parent_entries):
        defer_inherits.append(
            DeferredInherit(
                rel_type=cs.RelationshipType.INHERITS,
                child_qn=class_qn,
                parent_qn=parent_class_qn,
                module_qn=module_qn,
                base_index=base_offset + position,
                language=language,
                child_label=str(node_type),
                written_ref=_written_ref(written_refs, position),
                site=site,
            )
        )


def _link_implemented_interfaces(
    interface_entries: list[tuple[str, SiteSpan | None]],
    class_qn: str,
    module_qn: str,
    node_type: NodeType,
    language: cs.SupportedLanguage,
    ingestor: IngestorProtocol,
    interface_implementers: dict[str, set[str]] | None,
    defer_inherits: list[DeferredInherit] | None,
    written_refs: list[str],
) -> None:
    for position, (interface_qn, site) in enumerate(interface_entries):
        if defer_inherits is not None:
            defer_inherits.append(
                DeferredInherit(
                    rel_type=cs.RelationshipType.IMPLEMENTS,
                    child_qn=class_qn,
                    parent_qn=interface_qn,
                    module_qn=module_qn,
                    base_index=0,
                    language=language,
                    child_label=str(node_type),
                    written_ref=_written_ref(written_refs, position),
                    site=site,
                )
            )
        else:
            create_implements_relationship(
                node_type,
                class_qn,
                interface_qn,
                ingestor,
                site_props=site_properties(site),
            )
        # Record implementers so the resolver can dispatch an interface-typed
        # call to the concrete method when the interface has exactly one impl.
        # A deferred C# base records the interface it resolves to instead:
        # this parse-time guess drops the arity, so `: IRun<int>` named the
        # plain `IRun` beside it an implementer too (PR 2814 review).
        # PHP likewise defers mapping a namespace path to its interface.
        if interface_implementers is not None and not (
            defer_inherits is not None
            and language in (cs.SupportedLanguage.CSHARP, cs.SupportedLanguage.PHP)
        ):
            interface_implementers.setdefault(interface_qn, set()).add(class_qn)


def _defer_cpp_bases(
    class_node: Node,
    class_qn: str,
    node_type: NodeType,
    cpp_bases: list[tuple[str, str, SiteSpan | None]],
    defer_cpp_inherits: list[DeferredCppInherit],
) -> None:
    # A C++ base often lives in another header, so its qn cannot resolve until
    # every class is registered; hold the INHERITS edge back for
    # resolve_deferred_cpp_inherits instead of emitting the module-anchored
    # guess (a phantom the database drops for every cross-file base).
    namespace_path = cs.SEPARATOR_DOT.join(cpp_utils.extract_namespace_path(class_node))
    for base_index, (written_name, guess_qn, site) in enumerate(cpp_bases):
        defer_cpp_inherits.append(
            DeferredCppInherit(
                child_label=str(node_type),
                child_qn=class_qn,
                base_name=written_name,
                guess_qn=guess_qn,
                namespace_path=namespace_path,
                base_index=base_index,
                site=site,
            )
        )


def get_node_type_for_inheritance(
    qualified_name: str,
    function_registry: FunctionRegistryTrieProtocol,
    type_position: bool = False,
) -> str:
    # `implements X` and an interface's `extends X` name a type. Where a TS
    # type shares its name with a value (issue #2520) the registry entry is
    # the value's, so a type position asks for the type side instead.
    node_type = (
        function_registry.type_kind(qualified_name)
        if type_position
        else function_registry.get(qualified_name)
    )
    return str(node_type if node_type is not None else NodeType.CLASS)


def create_inheritance_relationship(
    child_node_type: str,
    child_qn: str,
    parent_qn: str,
    function_registry: FunctionRegistryTrieProtocol,
    ingestor: IngestorProtocol,
    base_index: int = 0,
    parent_label: str | None = None,
    resolution: cs.EdgeResolution | None = None,
    site_props: PropertyDict | None = None,
) -> None:
    parent_type = parent_label or get_node_type_for_inheritance(
        parent_qn,
        function_registry,
        # An interface's `extends` names a type, a class's names a value.
        type_position=child_node_type in TYPE_SPACE_KINDS,
    )
    properties: PropertyDict = {cs.KEY_BASE_INDEX: base_index}
    if resolution is not None:
        properties[cs.KEY_RESOLUTION] = resolution
    if site_props is not None:
        properties.update(site_props)
    # Persist the base's position in the child's base list. An incremental run
    # rehydrates class_inheritance from these edges; ordering by base_index
    # restores the original source order, which method resolution (Pass 3) and
    # override attribution (Pass 4) depend on for multiple inheritance.
    ingestor.ensure_relationship_batch(
        (child_node_type, cs.KEY_QUALIFIED_NAME, child_qn),
        cs.RelationshipType.INHERITS,
        (parent_type, cs.KEY_QUALIFIED_NAME, parent_qn),
        properties,
    )


def create_implements_relationship(
    class_type: str,
    class_qn: str,
    interface_qn: str,
    ingestor: IngestorProtocol,
    interface_label: str | None = None,
    resolution: cs.EdgeResolution | None = None,
    site_props: PropertyDict | None = None,
) -> None:
    source = (class_type, cs.KEY_QUALIFIED_NAME, class_qn)
    target = (
        interface_label or cs.NodeLabel.INTERFACE,
        cs.KEY_QUALIFIED_NAME,
        interface_qn,
    )
    properties: PropertyDict = {}
    if resolution is not None:
        properties[cs.KEY_RESOLUTION] = resolution
    if site_props is not None:
        properties.update(site_props)
    if not properties:
        ingestor.ensure_relationship_batch(
            source, cs.RelationshipType.IMPLEMENTS, target
        )
        return
    ingestor.ensure_relationship_batch(
        source,
        cs.RelationshipType.IMPLEMENTS,
        target,
        properties,
    )
