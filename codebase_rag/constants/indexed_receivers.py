"""Simple declared element types recognized by the call resolver."""

import re

ABSTRACT_CLASS = "abstract_class_declaration"
SEQUENCE = re.compile(r"(?:List|Array|ReadonlyArray|Vec)\s*<\s*([\w.]+)\s*>")
PY_LIST = re.compile(r"(?:typing\.)?(?:list|List|Sequence)\[\s*([\w.]+)\s*\]")
ARRAY = re.compile(r"([\w.]+)\s*\[\s*\]")
GO_ARRAY = re.compile(r"\[\d*\]\s*\*?([\w.]+)")
RUST_TRAIT = re.compile(r"Vec\s*<\s*(?:Box|Rc|Arc)\s*<\s*dyn\s+([\w:]+)\s*>\s*>")
RECEIVER = re.compile(r"(?:(\w+)\s*(?:\.|->)\s*)?(\w+)")
SELF = frozenset({"this", "self"})
