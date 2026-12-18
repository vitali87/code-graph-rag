from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from tree_sitter import Node

from ... import constants as cs
from ...language_spec import LANGUAGE_FQN_SPECS
from ...utils.fqn_resolver import scoped_name_parts
from .. import export_detection
from ..cpp import utils as cpp_utils
from ..rs import utils as rs_utils
from ..utils import safe_decode_text, warn_if_name_truncated

if TYPE_CHECKING:
    from ...language_spec import LanguageSpec


def resolve_class_identity(
    class_node: Node,
    module_qn: str,
    language: cs.SupportedLanguage,
    lang_config: LanguageSpec,
    file_path: Path | None,
) -> tuple[str, str, bool] | None:
    if (fqn_config := LANGUAGE_FQN_SPECS.get(language)) and file_path:
        class_name = fqn_config.get_name(class_node)
        warn_if_name_truncated(class_node, class_name, file_path)
        if class_name:
            scope_name = (
                fqn_config.get_scope_name(class_node)
                if fqn_config.get_scope_name
                else None
            )
            parts = [
                *scoped_name_parts(class_node.parent, fqn_config, module_qn, file_path),
                scope_name or class_name,
            ]

            # Use the module's already-resolved (and collision-disambiguated)
            # qualified name as the prefix rather than recomputing from the path,
            # so same-stem cross-language siblings get distinct class/method qns.
            class_qn = module_qn + cs.SEPARATOR_DOT + cs.SEPARATOR_DOT.join(parts)
            if language == cs.SupportedLanguage.CPP:
                is_exported = (
                    class_node.type == cs.CppNodeType.FUNCTION_DEFINITION
                    or cpp_utils.is_exported(class_node)
                )
            else:
                is_exported = export_detection.is_exported(
                    class_node, class_name, language
                )
            return class_qn, class_name, is_exported
        if language == cs.SupportedLanguage.LEAN:
            # A Lean type's name is read from the source by Lean's own rule
            # (parsers.lean.utils); one with no name there has none.
            return None

    return resolve_class_identity_fallback(class_node, module_qn, language, lang_config)


def resolve_class_identity_fallback(
    class_node: Node,
    module_qn: str,
    language: cs.SupportedLanguage,
    lang_config: LanguageSpec,
) -> tuple[str, str, bool] | None:
    if language == cs.SupportedLanguage.CPP:
        if class_node.type == cs.CppNodeType.FUNCTION_DEFINITION:
            class_name = cpp_utils.extract_exported_class_name(class_node)
            is_exported = True
        else:
            class_name = extract_cpp_class_name(class_node)
            is_exported = cpp_utils.is_exported(class_node)

        if not class_name:
            return None
        class_qn = cpp_utils.build_qualified_name(class_node, module_qn, class_name)
        return class_qn, class_name, is_exported

    class_name = extract_class_name(class_node)
    if not class_name:
        return None
    nested_qn = build_nested_qualified_name_for_class(
        class_node, module_qn, class_name, lang_config
    )
    is_exported = export_detection.is_exported(class_node, class_name, language)
    return nested_qn or f"{module_qn}.{class_name}", class_name, is_exported


def extract_cpp_class_name(class_node: Node) -> str | None:
    if class_node.type == cs.CppNodeType.TEMPLATE_DECLARATION:
        for child in class_node.children:
            if child.type in cs.CPP_COMPOUND_TYPES:
                return extract_cpp_class_name(child)

    for child in class_node.children:
        if child.type == cs.TS_TYPE_IDENTIFIER and child.text:
            return safe_decode_text(child)

    name_node = class_node.child_by_field_name(cs.KEY_NAME)
    if name_node is None or not name_node.text:
        return None
    return cpp_utils.type_name_text(name_node)


def extract_class_name(class_node: Node) -> str | None:
    name_node = class_node.child_by_field_name(cs.KEY_NAME)
    if name_node and name_node.text:
        return safe_decode_text(name_node)

    current = class_node.parent
    while current:
        if current.type == cs.TS_VARIABLE_DECLARATOR:
            for child in current.children:
                if child.type == cs.TS_IDENTIFIER and child.text:
                    return safe_decode_text(child)
        current = current.parent

    return None


def build_nested_qualified_name_for_class(
    class_node: Node,
    module_qn: str,
    class_name: str,
    lang_config: LanguageSpec,
    include_impl_targets: bool = False,
) -> str | None:
    if not isinstance(class_node.parent, Node):
        return None

    # An inline mod under an `impl Type` body keys under that target
    # (foo.S.inner), exactly as the items inside it do, so their DEFINES chain
    # agrees with the Module node (issue #1018). Class/struct qns keep the
    # default (impl targets excluded) so this stays opt-in.
    path_parts = rs_utils.build_module_path(
        class_node,
        include_impl_targets=include_impl_targets,
        include_classes=True,
        class_node_types=lang_config.class_node_types,
    )

    if path_parts:
        return f"{module_qn}.{cs.SEPARATOR_DOT.join(path_parts)}.{class_name}"
    return None
