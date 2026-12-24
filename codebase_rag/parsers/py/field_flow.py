"""Durable inputs to Python's callable-field pre-pass.

The call graph alone cannot tell a constructor site that supplied a
callback from the call that invokes the callback through a field. Keep
their derivation inputs on the owning Module, not in a process-local cache.
Field-name readers deliberately include unsuccessful lookups: adding a
second class's field also changes the resolver's name-only fallback.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

from tree_sitter import Node

type Site = tuple[str, int | str, str]
type Ctor = tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]
type Input = tuple[str, str]
# Constants cannot name a Python function. Excluding them from both the
# pre-pass and its input signature avoids invalidating bindings when a
# transaction appends a literal flag to an ordinary call.
NON_CALLABLE_CONSTANTS = frozenset(
    {
        "true",
        "false",
        "none",
        "integer",
        "float",
        "string",
        "concatenated_string",
        "ellipsis",
    }
)


class FieldInputs(NamedTuple):
    environment: str
    arguments: frozenset[Input]
    has_class: bool
    source_digest: str


def source_digest(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _text(node: Node | None) -> str:
    return (node.text or b"").decode("utf-8", errors="replace") if node else ""


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def scan_field_inputs(root: Node) -> FieldInputs:
    """Summarize possible constructor bindings, without resolving names yet.

    Retain argument slots (not argument source strings) and hashes. The
    scope fingerprint is conservative: when definitions, imports, aliases
    or constructor shapes move, name resolution may change even at a site
    whose own tokens did not. A change of a normal function signature alone
    does not change the textual inputs to the callable-field pre-pass.
    """
    environment: list[str] = []
    arguments: dict[str, set[tuple[str, str]]] = defaultdict(set)
    has_class = False
    declarations: list[tuple[str, int]] = []
    stack: list[tuple[Node, tuple[str, ...], bool]] = [(root, (), False)]
    while stack:
        node, scope, is_function = stack.pop()
        if node.type in ("class_definition", "function_definition"):
            name = _text(node.child_by_field_name("name"))
            scope = (*scope, name)
            declarations.append((".".join(scope), node.start_point.row))
            environment.append(f"{node.type}:{'.'.join(scope)}")
            if node.type == "class_definition":
                has_class = True
                environment.append(_text(node.child_by_field_name("superclasses")))
            elif name == "__init__":
                environment.append(_text(node.child_by_field_name("parameters")))
                environment.append(_text(node.child_by_field_name("body")))
            is_function = is_function or node.type == "function_definition"
        elif node.type in (
            "import_statement",
            "import_from_statement",
            "future_import_statement",
        ):
            environment.append(_text(node))
        elif not is_function and node.type in ("assignment", "augmented_assignment"):
            environment.append(_text(node))
        elif node.type == "decorator":
            environment.append(_text(node))
        if node.type == "call":
            callee = _text(node.child_by_field_name("function"))
            args = node.child_by_field_name("arguments")
            if callee and args is not None:
                positional = 0
                for arg in args.named_children:
                    if arg.type == "keyword_argument":
                        slot = "k:" + _text(arg.child_by_field_name("name"))
                        value = arg.child_by_field_name("value")
                    else:
                        slot = f"p:{positional}"
                        positional += 1
                        value = arg
                    if value is not None and value.type not in NON_CALLABLE_CONSTANTS:
                        arguments[slot].add((callee, _text(value)))
        stack.extend(
            (child, scope, is_function) for child in reversed(node.named_children)
        )
    # The registry's duplicate definitions have line-qualified identities.
    counts = Counter(name for name, _line in declarations)
    environment.extend(
        f"{name}@{line}" for name, line in declarations if counts[name] > 1
    )
    return FieldInputs(
        "" if root.has_error else _digest(json.dumps(environment)),
        frozenset(
            (slot, _digest(json.dumps(sorted(values))))
            for slot, values in arguments.items()
        ),
        has_class,
        source_digest(root.text or b""),
    )


@dataclass(frozen=True, slots=True)
class FieldFacts:
    inputs: FieldInputs
    sites: tuple[Site, ...]
    ctors: tuple[Ctor, ...]
    reads: frozenset[str]
    binds: frozenset[str]

    def encode(self) -> str:
        return json.dumps(
            [
                1,
                self.inputs.environment,
                sorted(self.inputs.arguments),
                self.inputs.has_class,
                self.inputs.source_digest,
                sorted(self.sites, key=lambda site: (site[0], str(site[1]), site[2])),
                sorted(self.ctors),
                sorted(self.reads),
                sorted(self.binds),
            ],
            separators=(",", ":"),
        )

    @classmethod
    def decode(cls, value: object) -> FieldFacts | None:
        if not isinstance(value, str):
            return None
        try:
            version, env, arguments, has_class, digest, sites, ctors, reads, binds = (
                json.loads(value)
            )
            if (
                type(version) is not int
                or version != 1
                or not isinstance(env, str)
                or type(has_class) is not bool
                or not isinstance(digest, str)
                or len(digest) != 64
                or not all(
                    isinstance(table, list)
                    for table in (arguments, sites, ctors, reads, binds)
                )
                or not all(isinstance(row, list) for row in arguments + sites + ctors)
                or not all(
                    isinstance(row, list)
                    and len(row) == 3
                    and isinstance(row[1], list)
                    and isinstance(row[2], list)
                    and all(isinstance(a, list) for a in row[2])
                    for row in ctors
                )
            ):
                return None
            result = cls(
                FieldInputs(
                    env, frozenset(tuple(arg) for arg in arguments), has_class, digest
                ),
                tuple((qn, key, target) for qn, key, target in sites),
                tuple(
                    (qn, tuple(params), tuple(tuple(attr) for attr in attrs))
                    for qn, params, attrs in ctors
                ),
                frozenset(reads),
                frozenset(binds),
            )
            if not (
                all(
                    len(arg) == 2
                    and all(isinstance(v, str) for v in arg)
                    and (
                        arg[0].startswith("k:")
                        or arg[0].startswith("p:")
                        and arg[0][2:].isascii()
                        and arg[0][2:].isdigit()
                        and len(arg[0]) < 12
                    )
                    for arg in result.inputs.arguments
                )
                and all(
                    isinstance(qn, str)
                    and isinstance(target, str)
                    and (isinstance(key, str) or type(key) is int and key >= 0)
                    for qn, key, target in result.sites
                )
                and all(
                    isinstance(qn, str)
                    and all(isinstance(param, str) for param in params)
                    and all(
                        len(attr) == 2 and all(isinstance(v, str) for v in attr)
                        for attr in attrs
                    )
                    for qn, params, attrs in result.ctors
                )
                and all(isinstance(v, str) for v in result.reads | result.binds)
            ):
                return None
            return result
        except (ValueError, TypeError):
            return None


def _potential_fields(slots: Iterable[str], facts: Iterable[FieldFacts]) -> set[str]:
    """A new site cannot yet be resolved against the staged registry. A slot
    may bind any constructor's parameter at that position/name. Include the
    parameter itself and its field alias, as the resolver does. The keyword
    fallback can bind a field even without a recorded ctor."""
    keys = set(slots)
    names = {key[2:] for key in keys if key.startswith("k:")}
    positions = {int(key[2:]) for key in keys if key.startswith("p:")}
    for record in facts:
        for _qn, params, aliases in record.ctors:
            attributes = dict(aliases)
            for index, param in enumerate(params):
                if index in positions or f"k:{param}" in keys:
                    names.add(attributes.get(param, param))
    return names


def affected_field_readers(
    prior: Mapping[str, FieldFacts | None],
    staged: Mapping[str, FieldInputs | None],
    gone: Iterable[str],
) -> set[str]:
    """Plan using stored facts, retaining a conservative structural path.

    If the name-resolution environment changed, an unchanged textual site
    could acquire a different binding. Re-walk the cohort with constructor
    schemas, possible argument bindings or field lookups. Otherwise, only
    input slots whose values moved can change a field's targets. Whole-file
    re-walks restore each selected consumer's complete set of call edges.
    """
    if any(record is None for record in prior.values()):
        # An index from before these facts (or an incomplete record) has no
        # evidence about who read which field. Rebuild this project's Python
        # modules once, never silently trust absent facts.
        return set(prior)
    known = {key: record for key, record in prior.items() if record is not None}
    removed = set(gone)
    # A class-less Python project cannot produce any of these edges. In
    # particular, a new ordinary function must not pull in every call site.
    if not any(record.inputs.has_class for record in known.values()) and all(
        new is not None and not new.has_class and new.environment
        for new in staged.values()
    ):
        return set()
    fields: set[str] = set()
    slots: set[str] = set()
    for key in {*staged, *removed}:
        old = known.get(key)
        new = staged.get(key)
        if (
            old is None
            or new is None
            or not new.environment
            or old.inputs.environment != new.environment
        ):
            # Constructor metadata in unchanged files is rehydrated, so
            # just its existence does not warrant re-parsing the file.
            # If no site could pass a named callback, there is no field edge
            # to change (e.g. a normal function rename in a class-only repo).
            providers = {
                path
                for path, record in known.items()
                if record.inputs.arguments or record.sites
            }
            possible = set(providers)
            if providers or any(
                new is not None and new.arguments for new in staged.values()
            ):
                possible.update(path for path, record in known.items() if record.reads)
            return possible
        if changed := old.inputs.arguments ^ new.arguments:
            fields.update(old.binds)
            slots.update(slot for slot, _digest in changed)
    fields.update(_potential_fields(slots, known.values()))
    return {key for key, record in known.items() if record.reads & fields}
