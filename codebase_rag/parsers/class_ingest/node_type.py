from __future__ import annotations

from loguru import logger
from tree_sitter import Node

from ... import constants as cs
from ... import logs
from ...types_defs import NodeType
from ..lean import utils as lean_utils
from ..utils import safe_decode_with_fallback


def determine_node_type(
    class_node: Node,
    class_name: str | None,
    class_qn: str,
    language: cs.SupportedLanguage,
) -> NodeType:
    if language == cs.SupportedLanguage.LEAN:
        return _lean_type_node_type(class_node, class_name, class_qn)
    match class_node.type:
        case cs.TS_GO_TYPE_SPEC | cs.TS_GO_TYPE_ALIAS if (
            language == cs.SupportedLanguage.GO
        ):
            return _go_type_node_type(class_node, class_name, class_qn)
        case cs.TS_INTERFACE_DECLARATION | cs.TS_RS_TRAIT_ITEM:
            logger.debug(
                logs.CLASS_FOUND_INTERFACE.format(name=class_name, qn=class_qn)
            )
            return NodeType.INTERFACE
        case (
            cs.TS_ENUM_DECLARATION
            | cs.TS_ENUM_SPECIFIER
            | cs.TS_ENUM_CLASS_SPECIFIER
            | cs.TS_RS_ENUM_ITEM
        ):
            logger.debug(logs.CLASS_FOUND_ENUM.format(name=class_name, qn=class_qn))
            return NodeType.ENUM
        case cs.TS_TYPE_ALIAS_DECLARATION | cs.TS_RS_TYPE_ITEM:
            logger.debug(logs.CLASS_FOUND_TYPE.format(name=class_name, qn=class_qn))
            return NodeType.TYPE
        case cs.TS_STRUCT_SPECIFIER | cs.TS_RS_STRUCT_ITEM:
            logger.debug(logs.CLASS_FOUND_STRUCT.format(name=class_name, qn=class_qn))
            return NodeType.CLASS
        case cs.TS_UNION_SPECIFIER | cs.TS_RS_UNION_ITEM:
            logger.debug(logs.CLASS_FOUND_UNION.format(name=class_name, qn=class_qn))
            return NodeType.UNION
        case cs.CppNodeType.TEMPLATE_DECLARATION:
            node_type = extract_template_class_type(class_node) or NodeType.CLASS
            logger.debug(
                logs.CLASS_FOUND_TEMPLATE.format(
                    node_type=node_type, name=class_name, qn=class_qn
                )
            )
            return node_type
        case cs.CppNodeType.FUNCTION_DEFINITION if language == cs.SupportedLanguage.CPP:
            log_exported_class_type(class_node, class_name, class_qn)
            return NodeType.CLASS
        case _:
            logger.debug(logs.CLASS_FOUND_CLASS.format(name=class_name, qn=class_qn))
            return NodeType.CLASS


def _lean_type_node_type(
    class_node: Node, class_name: str | None, class_qn: str
) -> NodeType:
    # A type class (`class`, `class inductive`) is what its instances
    # implement; an `inductive` is the type its constructors are the cases
    # of; a `structure` is a record.
    if lean_utils.lean_is_type_class(class_node):
        logger.debug(logs.CLASS_FOUND_INTERFACE.format(name=class_name, qn=class_qn))
        return NodeType.INTERFACE
    if class_node.type == cs.TS_LEAN_INDUCTIVE:
        logger.debug(logs.CLASS_FOUND_ENUM.format(name=class_name, qn=class_qn))
        return NodeType.ENUM
    logger.debug(logs.CLASS_FOUND_STRUCT.format(name=class_name, qn=class_qn))
    return NodeType.CLASS


def _go_type_node_type(
    class_node: Node, class_name: str | None, class_qn: str
) -> NodeType:
    underlying = class_node.child_by_field_name(cs.FIELD_TYPE)
    match underlying.type if underlying else None:
        case cs.TS_GO_STRUCT_TYPE:
            logger.debug(logs.CLASS_FOUND_STRUCT.format(name=class_name, qn=class_qn))
            return NodeType.CLASS
        case cs.TS_GO_INTERFACE_TYPE:
            logger.debug(
                logs.CLASS_FOUND_INTERFACE.format(name=class_name, qn=class_qn)
            )
            return NodeType.INTERFACE
        case _:
            logger.debug(logs.CLASS_FOUND_TYPE.format(name=class_name, qn=class_qn))
            return NodeType.TYPE


def log_exported_class_type(
    class_node: Node, class_name: str | None, class_qn: str
) -> None:
    node_text = safe_decode_with_fallback(class_node) if class_node.text else ""
    match _detect_export_type(node_text):
        case cs.CPP_EXPORT_STRUCT_PREFIX:
            logger.debug(
                logs.CLASS_FOUND_EXPORTED_STRUCT.format(name=class_name, qn=class_qn)
            )
        case cs.CPP_EXPORT_UNION_PREFIX:
            logger.debug(
                logs.CLASS_FOUND_EXPORTED_UNION.format(name=class_name, qn=class_qn)
            )
        case cs.CPP_EXPORT_TEMPLATE_PREFIX:
            logger.debug(
                logs.CLASS_FOUND_EXPORTED_TEMPLATE.format(name=class_name, qn=class_qn)
            )
        case _:
            logger.debug(
                logs.CLASS_FOUND_EXPORTED_CLASS.format(name=class_name, qn=class_qn)
            )


def _detect_export_type(node_text: str) -> str | None:
    return next(
        (prefix for prefix in cs.CPP_EXPORT_PREFIXES if prefix in node_text),
        None,
    )


def extract_template_class_type(template_node: Node) -> NodeType | None:
    for child in template_node.children:
        match child.type:
            case cs.CppNodeType.CLASS_SPECIFIER | cs.TS_STRUCT_SPECIFIER:
                return NodeType.CLASS
            case cs.TS_ENUM_SPECIFIER:
                return NodeType.ENUM
            case cs.TS_UNION_SPECIFIER:
                return NodeType.UNION
    return None
