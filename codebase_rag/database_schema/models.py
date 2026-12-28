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
_ENTITY = re.compile(r"\bEntity\s*<\s*(\w+)\s*>\s*\(\s*\)")
_TO_TABLE = re.compile(r'\s*\.\s*ToTable\s*\(\s*"([^"]+)"')
_NAME = re.compile(r'\b(?:name|Name)\s*[:=]\s*["\x27]([^"\x27]+)')
_SCHEMA = re.compile(r'\b(?:schema|Schema)\s*[:=]\s*["\x27]([^"\x27]+)')
_ARGUMENT = re.compile(r'\(\s*["\x27]([^"\x27]+)')
_ANNOTATION_NAME = re.compile(r"@?(?:\w+\.)*(\w+)")
_NO_COLUMN = frozenset({"Transient", "NotMapped", "OneToMany", "ManyToMany"})
_LINKS = frozenset({"OneToOne", "ManyToOne"})
_TYPEORM_COLUMNS = frozenset({"Column", "PrimaryColumn", "PrimaryGeneratedColumn"})
_PRIMARY = frozenset({"PrimaryColumn", "PrimaryGeneratedColumn", "Id", "Key"})
_REQUIRED = re.compile(r"\bnullable\s*[:=]\s*false\b")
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


def _is_column(field: Node, attrs: dict[str, str], language: str) -> bool:
    """Whether a field of a model class has a column of its own."""
    if field.type not in _DECLARATIONS or attrs.keys() & _NO_COLUMN:
        return False
    if attrs.keys() & _LINKS and not _mapped(attrs.get("JoinColumn", "")):
        return False
    if "static" in text(child(field, "modifier")).split():
        return False
    if re.search(r"\b(?:static|transient)\b", text(child(field, "modifiers"))):
        return False
    return language not in _TYPESCRIPT or bool(attrs.keys() & _TYPEORM_COLUMNS)


def _declared_columns(
    field: Node, attrs: dict[str, str], facts: Facts
) -> Iterator[Attribute]:
    """The column of each variable that a field declares."""
    join = attrs.get("JoinColumn", "")
    annotation = join or attrs.get("Column", "") or attrs.get("PrimaryColumn", "")
    declared = text(field.child_by_field_name("type")).strip(": ?")
    kind = "" if join else data_type(declared)
    column = _mapped(annotation, facts.language == SupportedLanguage.CSHARP)
    primary = bool(attrs.keys() & _PRIMARY)
    required = primary or "Required" in attrs or bool(_REQUIRED.search(annotation))
    nullable = False if required else None
    guessed = facts.language == SupportedLanguage.JAVA and not column
    variables = [n for n in field.named_children if n.type == "variable_declarator"]
    for decl in variables or [field]:
        if name := text(decl.child_by_field_name("name")):
            where = site(facts.path, decl)
            yield Attribute(
                name,
                Column(column or name, where, kind, nullable, primary),
                _snake(name) if guessed else "",
            )


def _class_fields(body: Node, facts: Facts) -> Iterator[Attribute]:
    for field in body.named_children:
        attrs = _annotations(field)
        if _is_column(field, attrs, facts.language):
            yield from _declared_columns(field, attrs, facts)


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


def _go_field(field: Node, tag: str, path: str) -> Attribute | None:
    """The column of an exported field, as its `gorm` tag declares it."""
    member = text(field.child_by_field_name("name"))
    if tag.startswith("-") or not member[:1].isupper():
        return None
    mapped = _GORM_COLUMN.search(tag)
    declared = text(field.child_by_field_name("type")).lstrip("*")
    primary = member == "ID" or "primarykey" in tag.lower()
    column = Column(
        mapped[1] if mapped else _snake(member),
        site(path, field),
        data_type(declared),
        False if primary or "not null" in tag.lower() else None,
        primary,
    )
    return Attribute(member, column)


def _struct(node: Node, facts: Facts) -> None:
    struct = node.child_by_field_name("type")
    if not struct or struct.type != "struct_type":
        return
    name = text(node.child_by_field_name("name"))
    attrs: list[Attribute] = []
    tagged = False
    for field in walk(struct):
        if field.type == "field_declaration":
            tag = _GORM_TAG.search(text(field.child_by_field_name("tag")))
            tagged |= bool(tag)
            if attr := _go_field(field, tag[1] if tag else "", facts.path):
                attrs.append(attr)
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


def _go_declaration(node: Node, facts: Facts) -> None:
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


def _csharp_declaration(node: Node, facts: Facts) -> None:
    if node.type == "property_declaration":
        if prop := _DB_SET.search(text(node)):
            facts.bindings.setdefault(prop[1], table_name(prop[2]))
    elif node.type == "invocation_expression":
        source = text(node)
        for entity in _ENTITY.finditer(source):
            if table := _TO_TABLE.match(source, entity.end()):
                facts.bindings[entity[1]] = table_name(table[1])
                return


def declarations(root: Node, facts: Facts) -> None:
    for node in walk(root):
        if node.type == "class_declaration":
            _class(node, facts)
        elif facts.language == SupportedLanguage.GO:
            _go_declaration(node, facts)
        elif facts.language == SupportedLanguage.CSHARP:
            _csharp_declaration(node, facts)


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
