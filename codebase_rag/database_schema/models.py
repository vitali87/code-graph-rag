"""Declared JPA, GORM, EF Core and TypeORM model names, including column overrides."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from tree_sitter import Node

from ..constants import SupportedLanguage
from .facts import Attribute, Column, Facts, Model, SourceKind, data_type, table_name
from .trees import child, site, text, walk

_ANNOTATIONS = frozenset({"annotation", "marker_annotation", "attribute", "decorator"})
_DECLARATIONS = frozenset(
    {"field_declaration", "property_declaration", "public_field_definition"}
)
_GORM_COLUMN = re.compile(r"(?:^|;)column:([^;]+)")
_GORM_TAG = re.compile(r'\bgorm:"([^"]+)"')
_GO_TABLE = re.compile(r"func\s*\(\s*(?:\w+\s+)?\*?(\w+)\s*\)\s*TableName\s*\(")
_DB_SET = re.compile(r"\bDbSet\s*<\s*(\w+)\s*>\s+(\w+)")
_TO_TABLE = re.compile(
    r'\bEntity\s*<\s*(\w+)\s*>\s*\(\s*\)\s*\.\s*ToTable\s*\(\s*"([^"]+)"'
)
_NAME = re.compile(r'\b(?:name|Name)\s*[:=]\s*["\x27]([^"\x27]+)')
_SCHEMA = re.compile(r'\b(?:schema|Schema)\s*[:=]\s*["\x27]([^"\x27]+)')
_ARGUMENT = re.compile(r'\(\s*["\x27]([^"\x27]+)')
_ANNOTATION_NAME = re.compile(r"@?(?:\w+\.)*(\w+)")
_TYPESCRIPT = (SupportedLanguage.JS, SupportedLanguage.TS, SupportedLanguage.TSX)


def _annotations(node: Node) -> dict[str, str]:
    parts = node.named_children
    if node.parent and node.parent.type == "export_statement":
        parts = parts + node.parent.named_children
    found: dict[str, str] = {}
    for part in parts:
        items = (
            part.named_children
            if part.type in ("modifiers", "attribute_list")
            else [part]
        )
        for item in items:
            if item.type in _ANNOTATIONS:
                value = text(item)
                if match := _ANNOTATION_NAME.match(value):
                    found[match[1]] = value
    return found


def _mapped(annotation: str, positional: bool = False) -> str:
    if match := _NAME.search(annotation):
        return match[1]
    if positional and (arg := _ARGUMENT.search(annotation)):
        return arg[1]
    return ""


def _class_fields(body: Node, facts: Facts) -> Iterator[Attribute]:
    for field in body.named_children:
        if field.type not in _DECLARATIONS:
            continue
        attrs = _annotations(field)
        if attrs.keys() & {"Transient", "NotMapped", "OneToMany", "ManyToMany"}:
            continue
        join = attrs.get("JoinColumn", "")
        if attrs.keys() & {"OneToOne", "ManyToOne"} and not _mapped(join):
            continue
        if (
            child(field, "modifier")
            and "static" in text(child(field, "modifier")).split()
        ):
            continue
        if modifiers := child(field, "modifiers"):
            if re.search(r"\b(?:static|transient)\b", text(modifiers)):
                continue
        if facts.language in _TYPESCRIPT and not set(attrs).intersection(
            ("Column", "PrimaryColumn", "PrimaryGeneratedColumn")
        ):
            continue
        typ = data_type(text(field.child_by_field_name("type")).strip(": ?"))
        annotation = join or attrs.get("Column", "") or attrs.get("PrimaryColumn", "")
        if join:
            typ = ""
        column = _mapped(annotation, facts.language == SupportedLanguage.CSHARP)
        primary = bool(
            set(attrs).intersection(
                ("PrimaryColumn", "PrimaryGeneratedColumn", "Id", "Key")
            )
        )
        nullable = (
            False
            if primary
            or "Required" in attrs
            or re.search(r"\bnullable\s*[:=]\s*false\b", annotation)
            else None
        )
        declarators = [
            n for n in field.named_children if n.type == "variable_declarator"
        ] or [field]
        for decl in declarators:
            name = text(decl.child_by_field_name("name"))
            if name:
                yield Attribute(
                    name,
                    Column(
                        column or name, site(facts.path, decl), typ, nullable, primary
                    ),
                    _snake(name)
                    if facts.language == SupportedLanguage.JAVA and not column
                    else "",
                )


def _class(node: Node, facts: Facts) -> None:
    name = text(node.child_by_field_name("name"))
    body = node.child_by_field_name("body")
    if not name or body is None:
        return
    attrs = _annotations(node)
    declaration = attrs.get("Table", "") or attrs.get("Entity", "")
    if not declaration and facts.language != SupportedLanguage.CSHARP:
        return
    fields = tuple(_class_fields(body, facts))
    schema = _SCHEMA.search(declaration)
    raw = _mapped(declaration, facts.language != SupportedLanguage.JAVA)
    model = Model(
        name,
        table_name(raw or name, schema[1] if schema else ""),
        site(facts.path, node),
        fields,
        SourceKind.ORM if raw else SourceKind.INFERRED,
        node.end_point.row + 1,
    )
    if declaration:
        facts.models.append(model)
    elif fields:
        facts.candidates.append(model)


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _struct(node: Node, facts: Facts) -> None:
    struct = node.child_by_field_name("type")
    if not struct or struct.type != "struct_type":
        return
    name = text(node.child_by_field_name("name"))
    attrs: list[Attribute] = []
    tagged = False
    for field in walk(struct):
        if field.type != "field_declaration":
            continue
        tag = _GORM_TAG.search(text(field.child_by_field_name("tag")))
        tagged |= bool(tag)
        if tag and tag[1].startswith("-"):
            continue
        member = text(field.child_by_field_name("name"))
        if not member or not member[0].isupper():
            continue
        mapped = _GORM_COLUMN.search(tag[1]) if tag else None
        typ = text(field.child_by_field_name("type")).lstrip("*")
        primary = member == "ID" or bool(tag and "primarykey" in tag[1].lower())
        attrs.append(
            Attribute(
                member,
                Column(
                    mapped[1] if mapped else _snake(member),
                    site(facts.path, field),
                    data_type(typ),
                    False if primary or tag and "not null" in tag[1].lower() else None,
                    primary,
                ),
            )
        )
    model = Model(
        name,
        table_name(_snake(name) + "s"),
        site(facts.path, node),
        tuple(attrs),
        SourceKind.INFERRED,
        node.end_point.row + 1,
    )
    facts.candidates.append(model)
    if tagged:
        facts.default_models.add(name)


def declarations(root: Node, facts: Facts) -> None:
    for node in walk(root):
        if node.type == "class_declaration":
            _class(node, facts)
        elif facts.language == SupportedLanguage.GO:
            if node.type == "type_spec":
                _struct(node, facts)
            elif (
                node.type == "method_declaration"
                and text(node.child_by_field_name("name")) == "TableName"
            ):
                owner = _GO_TABLE.match(text(node))
                values = [
                    n
                    for n in walk(node)
                    if n.type in ("interpreted_string_literal", "raw_string_literal")
                ]
                if owner and len(values) == 1:
                    facts.bindings[owner[1]] = table_name(text(values[0])[1:-1])
        elif facts.language == SupportedLanguage.CSHARP:
            if node.type == "property_declaration" and (
                prop := _DB_SET.search(text(node))
            ):
                facts.bindings.setdefault(prop[1], table_name(prop[2]))
            if node.type == "invocation_expression" and (
                fluent := _TO_TABLE.search(text(node))
            ):
                facts.bindings[fluent[1]] = table_name(fluent[2])


def bind_external_names(files: Sequence[Facts]) -> None:
    """DbSet and TableName can live in a file separate from the model."""
    bindings: dict[tuple[str, str], set[str]] = {}
    for facts in files:
        for name, table in facts.bindings.items():
            bindings.setdefault((facts.language, name), set()).add(table)
    for facts in files:
        for model in facts.candidates:
            tables = bindings.get((facts.language, model.name), set())
            if len(tables) == 1:
                facts.models.append(
                    model._replace(table=next(iter(tables)), kind=SourceKind.ORM)
                )
            elif not tables and model.name in facts.default_models:
                facts.models.append(model)
