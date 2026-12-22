from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from rich.console import Console

from .constants import SupportedLanguage
from .types_defs import MCPHandlerType, MCPInputSchema, PropertyValue
from .utils.terminal_console import terminal_aware_console

if TYPE_CHECKING:
    from tree_sitter import Node


def _stderr_console() -> Console:
    return terminal_aware_console(stderr=True)


@dataclass
class AppContext:
    console: Console = field(default_factory=terminal_aware_console)
    # Errors and status lines of report commands: their stdout is the report
    # a CI step redirects to a file or a JSON parser (issue #2642).
    err_console: Console = field(default_factory=_stderr_console)


@dataclass
class GraphNode:
    node_id: int
    labels: list[str]
    properties: dict[str, PropertyValue]


@dataclass
class GraphRelationship:
    from_id: int
    to_id: int
    type: str
    properties: dict[str, PropertyValue]


class FQNSpec(NamedTuple):
    scope_node_types: frozenset[str]
    function_node_types: frozenset[str]
    get_name: Callable[[Node], str | None]
    file_to_module_parts: Callable[[Path, Path], list[str]]
    # The scope names a definition sits under, as (node type, name) pairs
    # outermost first, folded against the module holding it: C# drops a
    # namespace run the module's directory already spells (issue #1629).
    # None keeps every scope name.
    fold_scopes: (
        Callable[[list[tuple[str, str]], str, Path | None], list[str]] | None
    ) = None
    # A scope's qn segment where it is more than its name: a PHP anonymous
    # class is named `anonymous_<row>_<col>` but sits in the qn under the
    # callables it is written in (issue #2538). None uses `get_name`.
    get_scope_name: Callable[[Node], str | None] | None = None


@dataclass(frozen=True)
class LanguageSpec:
    language: SupportedLanguage | str
    file_extensions: tuple[str, ...]
    function_node_types: tuple[str, ...]
    class_node_types: tuple[str, ...]
    module_node_types: tuple[str, ...]
    call_node_types: tuple[str, ...] = ()
    import_node_types: tuple[str, ...] = ()
    import_from_node_types: tuple[str, ...] = ()
    name_field: str = "name"
    body_field: str = "body"
    package_indicators: tuple[str, ...] = ()
    function_query: str | None = None
    class_query: str | None = None
    call_query: str | None = None


@dataclass
class Dependency:
    name: str
    spec: str
    properties: dict[str, str] = field(default_factory=dict)


@dataclass
class MethodModifiersAndAnnotations:
    modifiers: list[str] = field(default_factory=list)
    annotations: list[str] = field(default_factory=list)


@dataclass
class ToolMetadata:
    name: str
    description: str
    input_schema: MCPInputSchema
    handler: MCPHandlerType
    returns_json: bool
