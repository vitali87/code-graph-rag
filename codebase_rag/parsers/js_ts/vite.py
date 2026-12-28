"""Read static component import aliases without executing the Vite config."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import constants as cs
from ..utils import safe_decode_text

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tree_sitter import Node

    from ...types_defs import TsAlias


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
    """The folder or file, relative to the config, an alias is set to."""
    target = _alias_target(node)
    if (
        target is None
        or target.type != cs.TS_STRING
        or not (text := safe_decode_text(target))
    ):
        return None
    value = text[1:-1]
    absolute = value.startswith(cs.SEPARATOR_SLASH) or ":" in value or "\\" in value
    return None if not value or absolute else value


def _alias_target(node: Node) -> Node | None:
    # `fileURLToPath(new URL('./src', import.meta.url))` or
    # `path.resolve(__dirname, './src')`.
    if node.type != cs.TS_CALL_EXPRESSION:
        return None
    callee = safe_decode_text(node.child_by_field_name(cs.FIELD_FUNCTION))
    args = _args(node)
    if callee == cs.JS_FILE_URL_TO_PATH and len(args) == 1:
        return _module_url_target(args[0])
    if (
        callee in cs.JS_PATH_RESOLVE
        and len(args) == 2
        and safe_decode_text(args[0]) == "__dirname"
    ):
        return args[1]
    return None


def _module_url_target(url: Node) -> Node | None:
    if (
        url.type != cs.TS_NEW_EXPRESSION
        or safe_decode_text(url.child_by_field_name(cs.FIELD_CONSTRUCTOR))
        != cs.JS_URL_CONSTRUCTOR
    ):
        return None
    parts = _args(url)
    if len(parts) != 2 or safe_decode_text(parts[1]) != cs.JS_IMPORT_META_URL:
        return None
    return parts[0]


def _alias_rules(name: str, target: str) -> tuple[TsAlias, TsAlias]:
    # Vite replaces an alias that is the whole specifier or that a `/` follows
    # in it, so a file's alias (`@helper`) matches as it stands.
    name, target = name.rstrip(cs.SEPARATOR_SLASH), target.rstrip(cs.SEPARATOR_SLASH)
    return (
        (name, target, False),
        (f"{name}{cs.SEPARATOR_SLASH}", f"{target}{cs.SEPARATOR_SLASH}", True),
    )


def _exported_configs(root: Node) -> Iterator[Node | None]:
    """The object of `export default {...}` or `export default defineConfig({...})`."""
    for export in root.named_children:
        if export.type != cs.TS_EXPORT_STATEMENT:
            continue
        value = export.child_by_field_name(cs.FIELD_VALUE)
        if value is None or value.type != cs.TS_CALL_EXPRESSION:
            yield value
        elif (
            safe_decode_text(value.child_by_field_name(cs.FIELD_FUNCTION))
            == cs.VITE_DEFINE_CONFIG
        ):
            yield next(iter(_args(value)), None)


def vite_aliases(source: bytes, suffix: str, base: str) -> tuple[TsAlias, ...]:
    """The aliases a Vite config sets, targets relative to the repository;
    `base` is the config's own folder in it, ending in `/`."""
    from ...parser_loader import load_parsers

    parsers, _ = load_parsers()
    lang = (
        cs.SupportedLanguage.TS
        if suffix in cs.TS_EXTENSIONS
        else cs.SupportedLanguage.JS
    )
    if (parser := parsers.get(lang)) is None:
        return ()
    aliases: list[TsAlias] = []
    for config in _exported_configs(parser.parse(source).root_node):
        resolve = _pairs(config).get(cs.VITE_RESOLVE)
        for name, target in _pairs(_pairs(resolve).get(cs.VITE_ALIAS)).items():
            if relative := _relative_alias(target):
                aliases.extend(_alias_rules(name, base + relative))
    return tuple(aliases)
