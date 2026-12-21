"""Read static component import aliases without executing the Vite config."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from pathlib import Path

    from tree_sitter import Node


def _pairs(node: Node | None) -> dict[str, Node]:
    pairs: dict[str, Node] = {}
    if node is None or node.type != cs.TS_OBJECT:
        return pairs
    for field in node.named_children:
        if field.type == cs.TS_SPREAD_ELEMENT:
            pairs.clear()
            continue
        if field.type != cs.TS_PAIR:
            continue
        key = field.child_by_field_name(cs.FIELD_KEY)
        value = field.child_by_field_name(cs.FIELD_VALUE)
        if key is not None and key.type in (cs.TS_STRING, cs.TS_PROPERTY_IDENTIFIER):
            if value is not None and (name := safe_decode_text(key)):
                pairs[name.strip("'\"")] = value
    return pairs


def _args(call: Node) -> list[Node]:
    args = call.child_by_field_name(cs.FIELD_ARGUMENTS)
    if args is None:
        return []
    return [child for child in args.named_children if child.type != cs.TS_COMMENT]


def _relative_alias(node: Node) -> str | None:
    if node.type != cs.TS_CALL_EXPRESSION:
        return None
    callee = safe_decode_text(node.child_by_field_name(cs.FIELD_FUNCTION))
    args = _args(node)
    if callee == cs.JS_FILE_URL_TO_PATH and len(args) == 1:
        url = args[0]
        if (
            url.type != cs.TS_NEW_EXPRESSION
            or safe_decode_text(url.child_by_field_name(cs.FIELD_CONSTRUCTOR))
            != cs.JS_URL_CONSTRUCTOR
        ):
            return None
        parts = _args(url)
        if len(parts) != 2 or safe_decode_text(parts[1]) != cs.JS_IMPORT_META_URL:
            return None
        target = parts[0]
    elif (
        callee in cs.JS_PATH_RESOLVE
        and len(args) == 2
        and safe_decode_text(args[0]) == "__dirname"
    ):
        target = args[1]
    else:
        return None
    if target.type != cs.TS_STRING or not (text := safe_decode_text(target)):
        return None
    value = text[1:-1]
    if (
        not value
        or value.startswith(cs.SEPARATOR_SLASH)
        or ":" in value
        or "\\" in value
    ):
        return None
    return value


def vite_aliases(path: Path, base: str) -> tuple[tuple[str, str, bool], ...]:
    from ...parser_loader import load_parsers

    parsers, _ = load_parsers()
    lang = (
        cs.SupportedLanguage.TS
        if path.suffix in cs.TS_EXTENSIONS
        else cs.SupportedLanguage.JS
    )
    if (parser := parsers.get(lang)) is None:
        return ()
    try:
        root = parser.parse(path.read_bytes()).root_node
    except OSError:
        return ()
    aliases: list[tuple[str, str, bool]] = []
    for export in root.named_children:
        if export.type != cs.TS_EXPORT_STATEMENT:
            continue
        obj = export.child_by_field_name(cs.FIELD_VALUE)
        if obj is not None and obj.type == cs.TS_CALL_EXPRESSION:
            if (
                safe_decode_text(obj.child_by_field_name(cs.FIELD_FUNCTION))
                != cs.VITE_DEFINE_CONFIG
            ):
                continue
            args = _args(obj)
            obj = args[0] if args else None
        resolve = _pairs(obj).get(cs.VITE_RESOLVE)
        for name, target in _pairs(_pairs(resolve).get(cs.VITE_ALIAS)).items():
            if relative := _relative_alias(target):
                prefix = name.rstrip(cs.SEPARATOR_SLASH) + cs.SEPARATOR_SLASH
                source = base + relative.rstrip(cs.SEPARATOR_SLASH) + cs.SEPARATOR_SLASH
                aliases.append((prefix, source, True))
    return tuple(aliases)
