from __future__ import annotations

import os
import re
import stat
from functools import lru_cache, partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from loguru import logger

from . import constants as cs
from .models import FQNSpec, LanguageSpec
from .sql_names import normalize_sql_reference
from .utils import path_utils
from .utils.path_utils import module_extension, module_stem, should_skip_path
from .utils.qn_markers import strip_arity_marker, strip_dup_marker, with_leaf_arity

if TYPE_CHECKING:
    from tree_sitter import Node

    from .types_defs import LanguageFamily


def decode_node_text(raw: bytes) -> str:
    """Decode node text without letting one bad byte delete a whole file.

    `node.text` is a slice of the raw file bytes, which are never validated
    as UTF-8. A strict decode raises `UnicodeDecodeError`, and the per-file
    handler in `graph_updater` catches it and abandons the file, so a single
    undecodable byte drops EVERY definition in that file from the graph --
    including definitions nowhere near the bad byte (issue #1797).

    Several passes decode node text independently -- the name extractors
    below, the call pass, and `parsers.utils.safe_decode_text` (decorators,
    modifiers, import paths) -- and each one abandons the file on its own.
    Every such site must route through here; fixing one leaves the rest
    losing data on the same input.

    `errors="replace"` keeps the rest of the file indexable and leaves a
    visibly mangled identifier, matching what `document_tier`, `java_lombok`
    and `build_lock` already do with the same class of input.
    """
    return raw.decode(cs.ENCODING_UTF8, errors="replace")


def _python_get_name(node: Node) -> str | None:
    name_node = node.child_by_field_name("name")
    return decode_node_text(name_node.text) if name_node and name_node.text else None


def _file_to_module(
    file_path: Path,
    repo_root: Path,
    *,
    package_marker: str | None = None,
    source_roots: tuple[str, ...] = (),
) -> list[str]:
    # The repo-relative path parts, minus the extension. `package_marker`
    # drops a trailing package sentinel (__init__/index/mod) so the file maps
    # to its package; `source_roots` drops a leading source dir (PHP's
    # src/app/lib), which is not part of the namespace.
    try:
        rel = file_path.relative_to(repo_root)
    except ValueError:
        return []
    parts = list(rel.with_suffix("").parts)
    if package_marker and parts and parts[-1] == package_marker:
        parts = parts[:-1]
    if source_roots and parts and parts[0] in source_roots:
        parts = parts[1:]
    return parts


_python_file_to_module = partial(_file_to_module, package_marker=cs.INDEX_INIT)


def _js_get_name(node: Node) -> str | None:
    if node.type in (cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION):
        from .parsers.js_ts.utils import named_expression_binding

        return named_expression_binding(node)
    if node.type == cs.TS_CLASS_EXPRESSION:
        # An anonymous class expression carries its name on the binding it is
        # the value of (`static Proxy = class {...}`); recover it so the class
        # and its methods get a real qn (issue #970).
        from .parsers.js_ts import utils as js_ts_utils

        return js_ts_utils.class_binding_name(node)
    if node.type in cs.JS_NAME_NODE_TYPES:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        return (
            decode_node_text(name_node.text) if name_node and name_node.text else None
        )
    return None


def _js_scope_name(node: Node) -> str | None:
    if node.type == cs.TS_ARROW_FUNCTION:
        from .parsers.js_ts.utils import arrow_binding_name

        return arrow_binding_name(node)
    if node.type in (cs.TS_FUNCTION_EXPRESSION, cs.TS_GENERATOR_FUNCTION):
        name = node.child_by_field_name(cs.FIELD_NAME)
        return _js_get_name(node) or (
            decode_node_text(name.text) if name and name.text else None
        )
    return _js_get_name(node)


_js_file_to_module = partial(_file_to_module, package_marker=cs.INDEX_INDEX)


def _generic_get_name(node: Node) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node and name_node.text:
        return decode_node_text(name_node.text)

    for field_name in cs.NAME_FIELDS:
        name_node = node.child_by_field_name(field_name)
        if name_node and name_node.text:
            return decode_node_text(name_node.text)

    return None


def sql_object_reference_name(node: Node) -> str | None:
    """The normalized routine name a node's first `object_reference` spells.

    `create_function` (the routine it defines) and `invocation` (the routine
    it calls) both name their routine through an unnamed `object_reference`
    child, not a `name` or `function` field, so the generic extractors find
    nothing. The schema qualifier is KEPT: `app.usp_x` and `audit.usp_x` are
    different routines, and collapsing both to `usp_x` would register them
    under one key and fan a schema-qualified call onto every same-named
    routine. The registry indexes the last dotted segment, so an unqualified
    caller still finds a qualified definition.
    """
    for child in node.named_children:
        if child.type != "object_reference":
            continue
        if not child.text:
            return None
        reference = decode_node_text(child.text).strip()
        # The shared normalizer applies PostgreSQL's folding rules (unquoted
        # lowercases, quoted keeps case); definitions, call sites and the
        # string-call side all use the SAME one, or a definition and the call
        # naming it would never connect.
        return normalize_sql_reference(reference) or None
    return None


def _sql_get_name(node: Node) -> str | None:
    if name := sql_object_reference_name(node):
        return name
    # A routine the grammar parsed but could not name: with the upstream
    # grammar's partial PL/pgSQL coverage a low hit rate is usually the
    # grammar, not the schema, and this line is how a user can tell.
    logger.debug(
        "SQL routine name extraction failed for a {} node at line {}",
        node.type,
        node.start_point[0] + 1,
    )
    return None


_generic_file_to_module = _file_to_module


def _rust_get_name(node: Node) -> str | None:
    if node.type in cs.RS_TYPE_NODE_TYPES:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.type == cs.TS_TYPE_IDENTIFIER and name_node.text:
            return decode_node_text(name_node.text)
    elif node.type in cs.RS_IDENT_NODE_TYPES:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.type == cs.TS_IDENTIFIER and name_node.text:
            return decode_node_text(name_node.text)
    elif node.type == cs.TS_IMPL_ITEM:
        # An `impl Foo` block is an FQN scope but has no `name` field; its
        # target type anchors its methods' qns (owner_module.Foo.method).
        # Without this the scope walk drops `Foo`, so a nested fn in an impl
        # method binds to a phantom parent qn.
        from .parsers.rs import utils as rs_utils

        return rs_utils.extract_impl_target(node)

    return _generic_get_name(node)


_rust_file_to_module = partial(_file_to_module, package_marker=cs.INDEX_MOD)


_php_file_to_module = partial(_file_to_module, source_roots=("src", "app", "lib"))


def _c_unwrap_declarator(declarator: Node | None) -> Node | None:
    while declarator and declarator.type == cs.CppNodeType.POINTER_DECLARATOR:
        declarator = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
    return declarator


def _c_get_name(node: Node) -> str | None:
    if node.type in cs.C_NAME_NODE_TYPES:
        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.text:
            return decode_node_text(name_node.text)

        from .parsers.cpp import utils as cpp_utils

        return cpp_utils.anonymous_typedef_name(node)
    elif node.type == cs.TS_CPP_FUNCTION_DEFINITION:
        declarator = node.child_by_field_name(cs.FIELD_DECLARATOR)
        declarator = _c_unwrap_declarator(declarator)
        if declarator and declarator.type == cs.TS_CPP_FUNCTION_DECLARATOR:
            name_node = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
            if name_node and name_node.type == cs.TS_IDENTIFIER and name_node.text:
                return decode_node_text(name_node.text)
        # `int CJSON_CDECL main(void)`: recovery moved the name into `type`
        # (issue #2528). The call pass names the caller through the same
        # helper, so both passes agree on the node.
        from .parsers.cpp import utils as cpp_utils

        if split_name := cpp_utils.c_macro_split_function_name(node):
            return split_name
    return _generic_get_name(node)


def _cpp_get_name(node: Node) -> str | None:
    # C++17 `namespace a::b {` is ONE node named `a::b`; render it as
    # dotted segments so both nesting spellings, the namespace walk in
    # cpp/utils, and the libclang frontend agree on qns.
    if node.type == cs.CppNodeType.NAMESPACE_DEFINITION:
        name = _generic_get_name(node)
        if name:
            return name.replace(cs.SEPARATOR_DOUBLE_COLON, cs.SEPARATOR_DOT)
        return name
    if node.type in cs.CPP_NAME_NODE_TYPES:
        from .parsers.cpp import utils as cpp_utils

        name_node = node.child_by_field_name(cs.FIELD_NAME)
        if name_node and name_node.text:
            # A specialization's `Box<T, int>` is rendered from its tokens,
            # so it stays one line and free of `.` (issue #2434).
            return cpp_utils.type_name_text(name_node)
        return cpp_utils.anonymous_typedef_name(node)
    elif node.type == cs.TS_CPP_FUNCTION_DEFINITION:
        declarator = node.child_by_field_name(cs.FIELD_DECLARATOR)
        if declarator and declarator.type == cs.TS_CPP_FUNCTION_DECLARATOR:
            name_node = declarator.child_by_field_name(cs.FIELD_DECLARATOR)
            if name_node and name_node.type == cs.TS_IDENTIFIER and name_node.text:
                return decode_node_text(name_node.text)

    return _generic_get_name(node)


_CSHARP_NAMESPACE_SCOPES = frozenset(
    {
        cs.TS_CSHARP_COMPILATION_UNIT,
        cs.TS_CSHARP_NAMESPACE_DECLARATION,
        cs.TS_CSHARP_FILE_SCOPED_NAMESPACE_DECLARATION,
    }
)


def module_directory_qn(module_qn: str, file_path: Path | None) -> str:
    # The module qn minus the file's own segment. The stem may carry dots
    # (`Foo.TResult.cs`), so it is removed by name rather than at the last
    # dot, and a same-stem sibling of another language gives the module a
    # `<stem>.<ext>` segment instead (`proj.src.Foo.cs`). A module whose
    # own segment is neither has no known directory, and nothing folds
    # (bot review); without a path the last segment is the only guess.
    if file_path is not None:
        stem = module_stem(file_path.name)
        for own in (stem, f"{stem}{cs.SEPARATOR_DOT}{file_path.suffix.lstrip('.')}"):
            suffix = f"{cs.SEPARATOR_DOT}{own}"
            if module_qn.endswith(suffix):
                return module_qn[: -len(suffix)]
        return ""
    if cs.SEPARATOR_DOT in module_qn:
        return module_qn.rsplit(cs.SEPARATOR_DOT, 1)[0]
    return ""


def _csharp_fold_scopes(
    parts: list[tuple[str, str]], module_qn: str, file_path: Path | None
) -> list[str]:
    """Drop the namespace run the module's directory already spells.

    The leading namespace scopes (a file-scoped `namespace N;` arrives as
    the compilation unit's name, see `_csharp_get_name`) join to one dotted
    run. When the module's directory qn ends with that run, as in
    `src/Serilog/Capturing/PropertyBinder.cs` under `namespace
    Serilog.Capturing`, the run says nothing the path does not and is left
    out of the qualified name. Otherwise it is kept whole: it is what tells
    two same-named types in one file apart, and what a reader searching by
    the natural name expects to find (issue #1629). The declared namespace
    is recorded on the type node either way.
    """
    names = [name for _node_type, name in parts]
    run = 0
    for node_type, _name in parts:
        if node_type not in _CSHARP_NAMESPACE_SCOPES:
            break
        run += 1
    if not run:
        return names
    namespace = cs.SEPARATOR_DOT.join(names[:run])
    directory = module_directory_qn(module_qn, file_path)
    if directory.endswith(f"{cs.SEPARATOR_DOT}{namespace}"):
        return names[run:]
    return names


def csharp_namespaced_from_graph(
    qn: str, path: str, project_name: str, namespace: str | None
) -> str | None:
    """`N.Outer.Widget` for a C# type read back from the graph, or None.

    An incremental run re-parses only changed files, so the declared-form
    index is rebuilt for the rest from what the node stores: its qn, path
    and declared namespace. The fold is undone by the same directory rule
    `_csharp_fold_scopes` applied, and a duplicate-qn marker (`Bench@24`)
    is dropped as the parsed form never carries it (bot review on #1999),
    as is a generic twin's arity (`PB`1`, issue #2579): the declared form
    is the written name, which both twins share.
    A module qn that is neither of the two path spellings is not guessed.
    """
    split = _csharp_graph_scope(qn, path, project_name)
    if split is None:
        return None
    directory, suffix = split
    scoped = [
        strip_arity_marker(strip_dup_marker(part))
        for part in suffix.split(cs.SEPARATOR_DOT)
    ]
    if namespace and directory.endswith(f"{cs.SEPARATOR_DOT}{namespace}"):
        scoped.insert(0, namespace)
    return cs.SEPARATOR_DOT.join(scoped)


def csharp_module_qn_from_graph(qn: str, path: str, project_name: str) -> str | None:
    """The module qn of the file a C# type read back from the graph was
    declared in: the qn's prefix that spells that file. None when neither
    path spelling prefixes the qn."""
    split = _csharp_graph_scope(qn, path, project_name)
    if split is None:
        return None
    _directory, suffix = split
    return qn[: len(qn) - len(suffix) - 1]


def csharp_partial_key_from_graph(
    qn: str, path: str, project_name: str, arity: int
) -> str | None:
    """The partial-group key parsing gives a C# type, for one read back from
    the graph: its declaring directory plus its declared name, marker
    stripped and generic arity spelled. Whether the type was `partial` is
    not stored, so an unchanged part must rejoin its siblings by this key or
    a declared name spanning two unchanged parts reads as two projects (bot
    review on #1999).
    """
    split = _csharp_graph_scope(qn, path, project_name)
    if split is None:
        return None
    directory, suffix = split
    return f"{directory}{cs.SEPARATOR_DOT}{with_leaf_arity(suffix, arity)}"


def _csharp_graph_scope(
    qn: str, path: str, project_name: str
) -> tuple[str, str] | None:
    # The type's directory qn and its qn below the file's own segment.
    rel = PurePosixPath(path)
    stem = module_stem(rel.name)
    directory = cs.SEPARATOR_DOT.join([project_name, *rel.parent.parts])
    # The `<stem>.<ext>` spelling first: the bare stem is its prefix.
    for own in (f"{stem}{cs.SEPARATOR_DOT}{rel.suffix.lstrip('.')}", stem):
        prefix = f"{directory}{cs.SEPARATOR_DOT}{own}{cs.SEPARATOR_DOT}"
        if qn.startswith(prefix):
            return directory, qn[len(prefix) :]
    return None


def _csharp_get_name(node: Node) -> str | None:
    # A file-scoped `namespace N;` is a SIBLING of the declarations it
    # governs, not their ancestor, so it never appears in a type's ancestor
    # walk. compilation_unit IS every top-level type's ancestor, so fold the
    # file-scoped namespace in here. Block `namespace N { }` is an ordinary
    # ancestor and needs no shim.
    if node.type == cs.TS_CSHARP_COMPILATION_UNIT:
        for child in node.children:
            if child.type == cs.TS_CSHARP_FILE_SCOPED_NAMESPACE_DECLARATION:
                name_node = child.child_by_field_name(cs.TS_CSHARP_FIELD_NAME)
                if name_node and name_node.text:
                    return decode_node_text(name_node.text)
        return None
    # Operators expose no `name` field and a destructor's `name` collides
    # with the constructor; delegate to the shared synthesizer so the FQN
    # scope walk and the registered node qn agree. Local import avoids a
    # module-load cycle (csharp.utils -> parsers.utils).
    if node.type in cs.CSHARP_SYNTHESIZED_NAME_TYPES:
        from .parsers.csharp import utils as csharp_utils

        return csharp_utils.synthesize_method_name(node)
    name = _generic_get_name(node)
    # A reserved keyword as the name means tree-sitter parse-recovered a broken
    # construct into a declaration node (e.g. a `#if` splitting an if/else chain
    # makes the trailing `else if` parse as a local_function named `if`). Such a
    # node is never a real definition, so drop it.
    if name in cs.CSHARP_RESERVED_KEYWORDS:
        return None
    # `Foo<T>` beside a `Foo` is a different type (issue #2579); its segment
    # is decided here so the graph, a nested type's scope walk and the
    # source lookup by qualified name all spell it alike.
    if name and node.type in cs.SPEC_CSHARP_CLASS_TYPES:
        from .parsers.csharp import utils as csharp_utils

        return csharp_utils.arity_qualified_name(node, name)
    return name


def _php_get_name(node: Node) -> str | None:
    # An anonymous class has no `name` field; it is named by position. The
    # implementation lives in parsers.php.utils, which the call pass reaches
    # directly; deferred for the same import cycle as Dart's below.
    if node.type == cs.TS_PHP_ANONYMOUS_CLASS:
        from .parsers.php import utils as php_utils

        return php_utils.anonymous_class_name(node)
    return _generic_get_name(node)


def scala_node_name(node: Node) -> str | None:
    if node.type == cs.TS_SCALA_GIVEN_DEFINITION and not node.child_by_field_name(
        cs.FIELD_NAME
    ):
        row, col = node.start_point
        return f"{cs.PREFIX_ANONYMOUS}{row}_{col}"
    return _generic_get_name(node)


def scala_scope_name(node: Node) -> str | None:
    """Use the JVM singleton suffix only for an object with a sibling type.

    A companion can precede its class or trait, so consult the source scope
    before the registry assigns duplicate names (#3330).
    """
    name = scala_node_name(node)
    if (
        name
        and node.type == cs.TS_SCALA_OBJECT_DEFINITION
        and (parent := node.parent) is not None
        and any(
            other.type in cs.SCALA_COMPANION_TYPES and _generic_get_name(other) == name
            for other in parent.named_children
        )
    ):
        return name + cs.SCALA_COMPANION_SUFFIX
    return name


def _php_get_scope_name(node: Node) -> str | None:
    if node.type == cs.TS_PHP_ANONYMOUS_CLASS:
        from .parsers.php import utils as php_utils

        return php_utils.anonymous_class_scope_name(node)
    return _generic_get_name(node)


def _dart_get_name(node: Node) -> str | None:
    # The single implementation lives in parsers.dart.utils, which the
    # parsers-internal callers (ingest_method) reach directly; the import is
    # deferred here because language_spec is imported from inside parsers.
    from .parsers.dart import utils as dart_utils

    return dart_utils.dart_get_name(node)


def _julia_get_name(node: Node) -> str | None:
    # The single implementation of function naming lives in
    # parsers.julia.utils, which the call pass reaches directly; the import
    # is deferred here because language_spec is imported from inside parsers.
    from .parsers.julia import utils as julia_utils

    if node.type in (
        cs.TS_JULIA_FUNCTION_DEFINITION,
        cs.TS_JULIA_MACRO_DEFINITION,
        cs.TS_JULIA_ASSIGNMENT,
    ):
        return julia_utils.julia_function_head_name(node)
    if node.type == cs.TS_JULIA_ARROW_FUNCTION_EXPRESSION:
        return julia_utils.julia_arrow_assigned_name(node)
    if node.type in cs.JULIA_TYPE_DEFINITION_TYPES:
        # The name sits in a positional `type_head` child; with a `<:` base
        # the head's first named child is a binary_expression whose own
        # first named child is the type name (`struct Point <: Shape`).
        type_head = next(
            (c for c in node.children if c.type == cs.TS_JULIA_TYPE_HEAD), None
        )
        head = next(iter(type_head.named_children), None) if type_head else None
        if head is not None and head.type == cs.TS_BINARY_EXPRESSION:
            head = next(iter(head.named_children), None)
        if head is not None and head.type == cs.TS_JULIA_PARAMETRIZED_TYPE_EXPRESSION:
            # `struct Point{T}` wraps the name in a parametrized expression;
            # the base name is its first named child (drop `{T}` from the qn).
            head = next(iter(head.named_children), None)
        if head is None or not head.text:
            return None
        name = decode_node_text(head.text)
        # The same recovered-span refusal as the function path: a multi-line
        # type head is a grammar error-recovery span, not a name.
        if "\n" in name:
            return None
        return name
    if node.type == cs.TS_JULIA_SOURCE_FILE:
        # The file's own name comes from file_to_module_parts, not here.
        return None
    # module_definition (and anything else) names through a `name` field.
    return _generic_get_name(node)


def _systemverilog_head(node: Node) -> Node:
    """The header or routine body, which holds the name. An optional closing
    identifier after endmodule/endfunction repeats it."""
    for i in range(node.named_child_count):
        child = node.named_child(i)
        if child is None:
            break
        if child.type in cs.SV_HEADERS or child.type in cs.SV_ROUTINE_BODIES:
            return child
    return node


def systemverilog_name(node: Node) -> str | None:
    if node.type == cs.SV_CONSTRUCTOR:
        return "new"
    if node.type in cs.SV_DESIGN_UNITS or node.type in cs.SV_ROUTINES:
        node = _systemverilog_head(node)
    name = node.child_by_field_name(cs.FIELD_NAME)
    # In a computed name the grammar can recover the macro identifier
    # alone, leaving just the backtick as a preceding error node.
    if name and (previous := name.prev_named_sibling) and previous.is_error:
        return None
    return decode_node_text(name.text) if name and name.text else None


def _lean_get_name(node: Node) -> str | None:
    # A Lean declaration's qn segment is its whole dotted name under the
    # namespaces open where it stands (`namespace` is a sibling command, not
    # an ancestor), so the name carries what other languages get from scope
    # nodes. The one implementation lives in parsers.lean.utils; the import
    # is deferred because language_spec is imported from inside parsers.
    from .parsers.lean import utils as lean_utils

    if node.type in cs.LEAN_TYPE_DEFINITION_TYPES:
        # A type's `name` is its last part; `_lean_get_scope_name` gives the
        # whole dotted name its qn is built from.
        return lean_utils.lean_simple_name(node)
    return lean_utils.lean_declaration_name(node)


def _lean_get_scope_name(node: Node) -> str | None:
    from .parsers.lean import utils as lean_utils

    if node.type in cs.LEAN_TYPE_DEFINITION_TYPES:
        return lean_utils.lean_declaration_name(node)
    return None


PYTHON_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_PY_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_PY_FUNCTION_TYPES),
    get_name=_python_get_name,
    file_to_module_parts=_python_file_to_module,
)

JS_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_JS_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_JS_FUNCTION_TYPES),
    get_name=_js_get_name,
    get_scope_name=_js_scope_name,
    file_to_module_parts=_js_file_to_module,
)

TS_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_TS_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_TS_FUNCTION_TYPES),
    get_name=_js_get_name,
    get_scope_name=_js_scope_name,
    file_to_module_parts=_js_file_to_module,
)

RUST_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_RS_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_RS_FUNCTION_TYPES),
    get_name=_rust_get_name,
    file_to_module_parts=_rust_file_to_module,
)

JAVA_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_JAVA_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_JAVA_FUNCTION_TYPES),
    get_name=_generic_get_name,
    file_to_module_parts=_generic_file_to_module,
)

CPP_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_CPP_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_CPP_FUNCTION_TYPES),
    get_name=_cpp_get_name,
    file_to_module_parts=_generic_file_to_module,
)

C_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_C_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_C_FUNCTION_TYPES),
    get_name=_c_get_name,
    file_to_module_parts=_generic_file_to_module,
)

LUA_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_LUA_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_LUA_FUNCTION_TYPES),
    get_name=_generic_get_name,
    file_to_module_parts=_generic_file_to_module,
)

SQL_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_SQL_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_SQL_FUNCTION_TYPES),
    get_name=_sql_get_name,
    file_to_module_parts=_generic_file_to_module,
)

GO_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_GO_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_GO_FUNCTION_TYPES),
    get_name=_generic_get_name,
    file_to_module_parts=_generic_file_to_module,
)

SCALA_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_SCALA_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_SCALA_FUNCTION_TYPES),
    get_scope_name=scala_scope_name,
    get_name=scala_node_name,
    file_to_module_parts=_generic_file_to_module,
)

PHP_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_PHP_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_PHP_FUNCTION_TYPES),
    get_name=_php_get_name,
    file_to_module_parts=_php_file_to_module,
    get_scope_name=_php_get_scope_name,
)

CSHARP_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_CSHARP_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_CSHARP_FUNCTION_TYPES),
    get_name=_csharp_get_name,
    file_to_module_parts=_generic_file_to_module,
    fold_scopes=_csharp_fold_scopes,
)

DART_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_DART_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_DART_FUNCTION_TYPES),
    get_name=_dart_get_name,
    file_to_module_parts=_generic_file_to_module,
)

JULIA_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_JULIA_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_JULIA_FUNCTION_TYPES),
    get_name=_julia_get_name,
    file_to_module_parts=_generic_file_to_module,
)

SYSTEMVERILOG_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.SV_CONTAINERS),
    function_node_types=frozenset(cs.SV_CALLABLES),
    get_name=systemverilog_name,
    file_to_module_parts=_generic_file_to_module,
)

LEAN_FQN_SPEC = FQNSpec(
    scope_node_types=frozenset(cs.FQN_LEAN_SCOPE_TYPES),
    function_node_types=frozenset(cs.FQN_LEAN_FUNCTION_TYPES),
    get_name=_lean_get_name,
    file_to_module_parts=_generic_file_to_module,
    get_scope_name=_lean_get_scope_name,
)

LANGUAGE_FQN_SPECS: dict[cs.SupportedLanguage, FQNSpec] = {
    cs.SupportedLanguage.PYTHON: PYTHON_FQN_SPEC,
    cs.SupportedLanguage.JS: JS_FQN_SPEC,
    cs.SupportedLanguage.TS: TS_FQN_SPEC,
    cs.SupportedLanguage.TSX: TS_FQN_SPEC,
    cs.SupportedLanguage.RUST: RUST_FQN_SPEC,
    cs.SupportedLanguage.JAVA: JAVA_FQN_SPEC,
    cs.SupportedLanguage.C: C_FQN_SPEC,
    cs.SupportedLanguage.CPP: CPP_FQN_SPEC,
    cs.SupportedLanguage.LUA: LUA_FQN_SPEC,
    cs.SupportedLanguage.GO: GO_FQN_SPEC,
    cs.SupportedLanguage.SCALA: SCALA_FQN_SPEC,
    cs.SupportedLanguage.PHP: PHP_FQN_SPEC,
    cs.SupportedLanguage.CSHARP: CSHARP_FQN_SPEC,
    cs.SupportedLanguage.DART: DART_FQN_SPEC,
    cs.SupportedLanguage.SQL: SQL_FQN_SPEC,
    cs.SupportedLanguage.JULIA: JULIA_FQN_SPEC,
    cs.SupportedLanguage.SYSTEMVERILOG: SYSTEMVERILOG_FQN_SPEC,
    cs.SupportedLanguage.LEAN: LEAN_FQN_SPEC,
}


# Node-type sets shared by the typescript and tsx grammar variants.
_TS_FUNCTION_NODE_TYPES = cs.JS_TS_FUNCTION_NODES + (cs.TS_FUNCTION_SIGNATURE,)
_TS_CLASS_NODE_TYPES = cs.JS_TS_CLASS_NODES + (
    cs.TS_ABSTRACT_CLASS_DECLARATION,
    cs.TS_ENUM_DECLARATION,
    cs.TS_INTERFACE_DECLARATION,
    cs.TS_TYPE_ALIAS_DECLARATION,
    cs.TS_INTERNAL_MODULE,
)
# Bodiless members are captured by POSITION, not by type (issue #2524): see
# a class overload or inline annotation may use the same grammar node. The
# class pass reads a named alias's object literals and callable properties
# directly (#3603). Signatures stay out of function_node_types, whose consumers
# treat a listed type as a scope that can hold calls and closures.
_TS_FUNCTION_QUERY = " ".join(
    [
        *(
            f"({node_type}) @{cs.CAPTURE_FUNCTION}"
            for node_type in _TS_FUNCTION_NODE_TYPES
        ),
        f"({cs.TS_INTERFACE_BODY} ({cs.TS_METHOD_SIGNATURE}) @{cs.CAPTURE_FUNCTION})",
        f"({cs.TS_CLASS_BODY} ({cs.TS_ABSTRACT_METHOD_SIGNATURE}) @{cs.CAPTURE_FUNCTION})",
    ]
)

LANGUAGE_SPECS: dict[cs.SupportedLanguage, LanguageSpec] = {
    cs.SupportedLanguage.PYTHON: LanguageSpec(
        language=cs.SupportedLanguage.PYTHON,
        file_extensions=cs.PY_EXTENSIONS,
        function_node_types=cs.SPEC_PY_FUNCTION_TYPES,
        class_node_types=cs.SPEC_PY_CLASS_TYPES,
        module_node_types=cs.SPEC_PY_MODULE_TYPES,
        call_node_types=cs.SPEC_PY_CALL_TYPES,
        import_node_types=cs.SPEC_PY_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_PY_IMPORT_FROM_TYPES,
        package_indicators=cs.SPEC_PY_PACKAGE_INDICATORS,
    ),
    cs.SupportedLanguage.JS: LanguageSpec(
        language=cs.SupportedLanguage.JS,
        file_extensions=cs.JS_EXTENSIONS,
        function_node_types=cs.JS_TS_FUNCTION_NODES,
        class_node_types=cs.JS_TS_CLASS_NODES,
        module_node_types=cs.SPEC_JS_MODULE_TYPES,
        call_node_types=cs.SPEC_JS_CALL_TYPES,
        import_node_types=cs.JS_TS_IMPORT_NODES,
        import_from_node_types=cs.JS_TS_IMPORT_NODES,
    ),
    cs.SupportedLanguage.TS: LanguageSpec(
        language=cs.SupportedLanguage.TS,
        file_extensions=cs.TS_EXTENSIONS,
        function_node_types=_TS_FUNCTION_NODE_TYPES,
        function_query=_TS_FUNCTION_QUERY,
        class_node_types=_TS_CLASS_NODE_TYPES,
        module_node_types=cs.SPEC_JS_MODULE_TYPES,
        call_node_types=cs.SPEC_JS_CALL_TYPES,
        import_node_types=cs.JS_TS_IMPORT_NODES,
        import_from_node_types=cs.JS_TS_IMPORT_NODES,
    ),
    # .tsx needs the SEPARATE tsx grammar: the plain typescript grammar turns
    # JSX into an ERROR forest (dropping every call inside a component), and
    # the tsx grammar misparses bare generic arrows (`<T>(x) => x`) that are
    # legal .ts, so each extension keeps its own grammar with a shared spec.
    cs.SupportedLanguage.TSX: LanguageSpec(
        language=cs.SupportedLanguage.TSX,
        file_extensions=cs.TSX_EXTENSIONS,
        function_node_types=_TS_FUNCTION_NODE_TYPES,
        function_query=_TS_FUNCTION_QUERY,
        class_node_types=_TS_CLASS_NODE_TYPES,
        module_node_types=cs.SPEC_JS_MODULE_TYPES,
        call_node_types=cs.SPEC_JS_CALL_TYPES,
        import_node_types=cs.JS_TS_IMPORT_NODES,
        import_from_node_types=cs.JS_TS_IMPORT_NODES,
    ),
    cs.SupportedLanguage.RUST: LanguageSpec(
        language=cs.SupportedLanguage.RUST,
        file_extensions=cs.RS_EXTENSIONS,
        function_node_types=cs.SPEC_RS_FUNCTION_TYPES,
        class_node_types=cs.SPEC_RS_CLASS_TYPES,
        module_node_types=cs.SPEC_RS_MODULE_TYPES,
        call_node_types=cs.SPEC_RS_CALL_TYPES,
        import_node_types=cs.SPEC_RS_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_RS_IMPORT_FROM_TYPES,
        package_indicators=cs.SPEC_RS_PACKAGE_INDICATORS,
        function_query="""
        (function_item
            name: (identifier) @name) @function
        (function_signature_item
            name: (identifier) @name) @function
        (closure_expression) @function
        (macro_definition
            name: (identifier) @name) @function
        """,
        class_query="""
        (struct_item
            name: (type_identifier) @name) @class
        (enum_item
            name: (type_identifier) @name) @class
        (union_item
            name: (type_identifier) @name) @class
        (trait_item
            name: (type_identifier) @name) @class
        (type_item
            name: (type_identifier) @name) @class
        (impl_item) @class
        (mod_item
            name: (identifier) @name) @module
        """,
        call_query="""
        (call_expression
            function: (identifier) @name) @call
        (call_expression
            function: (field_expression
                field: (field_identifier) @name)) @call
        (call_expression
            function: (scoped_identifier
                "::"
                name: (identifier) @name)) @call
        (call_expression
            function: (generic_function) @name) @call
        (macro_invocation
            macro: (identifier) @name) @call
        (binary_expression) @call
        (unary_expression) @call
        (compound_assignment_expr) @call
        (index_expression) @call
        (token_tree
            (identifier) @name @call
            .
            (token_tree . "("))
        (token_tree
            (identifier) @name @call
            .
            "::"
            .
            "<")
        """,
    ),
    cs.SupportedLanguage.SQL: LanguageSpec(
        language=cs.SupportedLanguage.SQL,
        file_extensions=cs.SQL_EXTENSIONS,
        function_node_types=cs.SPEC_SQL_FUNCTION_TYPES,
        class_node_types=cs.SPEC_SQL_CLASS_TYPES,
        module_node_types=cs.SPEC_SQL_MODULE_TYPES,
        call_node_types=cs.SPEC_SQL_CALL_TYPES,
    ),
    cs.SupportedLanguage.GO: LanguageSpec(
        language=cs.SupportedLanguage.GO,
        file_extensions=cs.GO_EXTENSIONS,
        function_node_types=cs.SPEC_GO_FUNCTION_TYPES,
        class_node_types=cs.SPEC_GO_CLASS_TYPES,
        module_node_types=cs.SPEC_GO_MODULE_TYPES,
        call_node_types=cs.SPEC_GO_CALL_TYPES,
        # With one value argument F[T](x) parses like a conversion (#3104).
        call_query="""
        (call_expression) @call
        (type_conversion_expression type: (generic_type)) @call
        """,
        import_node_types=cs.SPEC_GO_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_GO_IMPORT_TYPES,
    ),
    cs.SupportedLanguage.SCALA: LanguageSpec(
        language=cs.SupportedLanguage.SCALA,
        file_extensions=cs.SCALA_EXTENSIONS,
        function_node_types=cs.SPEC_SCALA_FUNCTION_TYPES,
        class_node_types=cs.SPEC_SCALA_CLASS_TYPES,
        module_node_types=cs.SPEC_SCALA_MODULE_TYPES,
        call_node_types=cs.SPEC_SCALA_CALL_TYPES,
        import_node_types=cs.SPEC_SCALA_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_SCALA_IMPORT_TYPES,
    ),
    cs.SupportedLanguage.JAVA: LanguageSpec(
        language=cs.SupportedLanguage.JAVA,
        file_extensions=cs.JAVA_EXTENSIONS,
        function_node_types=cs.SPEC_JAVA_FUNCTION_TYPES,
        class_node_types=cs.SPEC_JAVA_CLASS_TYPES,
        module_node_types=cs.SPEC_JAVA_MODULE_TYPES,
        call_node_types=cs.SPEC_JAVA_CALL_TYPES,
        import_node_types=cs.SPEC_JAVA_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_JAVA_IMPORT_TYPES,
        function_query="""
        (method_declaration
            name: (identifier) @name) @function
        (constructor_declaration
            name: (identifier) @name) @function
        (compact_constructor_declaration
            name: (identifier) @name) @function
        """,
        class_query="""
        (class_declaration
            name: (identifier) @name) @class
        (interface_declaration
            name: (identifier) @name) @class
        (enum_declaration
            name: (identifier) @name) @class
        (annotation_type_declaration
            name: (identifier) @name) @class
        (record_declaration
            name: (identifier) @name) @class
        """,
        # A method reference is no call, but it is captured with the calls so
        # it is owned by the same caller (method, anonymous-class method, or
        # the module for a field initializer) and turned into REFERENCES.
        call_query="""
        (method_invocation
            name: (identifier) @name) @call
        (object_creation_expression
            type: (_) @name) @call
        (method_reference) @call
        """,
    ),
    cs.SupportedLanguage.C: LanguageSpec(
        language=cs.SupportedLanguage.C,
        file_extensions=cs.C_EXTENSIONS,
        function_node_types=cs.SPEC_C_FUNCTION_TYPES,
        class_node_types=cs.SPEC_C_CLASS_TYPES,
        module_node_types=cs.SPEC_C_MODULE_TYPES,
        call_node_types=cs.SPEC_C_CALL_TYPES,
        import_node_types=cs.IMPORT_NODES_INCLUDE,
        import_from_node_types=cs.IMPORT_NODES_INCLUDE,
        package_indicators=cs.SPEC_C_PACKAGE_INDICATORS,
        function_query="""
    (function_definition) @function
    """,
        class_query="""
    (struct_specifier) @class
    (union_specifier) @class
    (enum_specifier) @class
    """,
        call_query="""
    (call_expression) @call
    """,
    ),
    cs.SupportedLanguage.CPP: LanguageSpec(
        language=cs.SupportedLanguage.CPP,
        file_extensions=cs.CPP_EXTENSIONS,
        function_node_types=cs.SPEC_CPP_FUNCTION_TYPES,
        class_node_types=cs.SPEC_CPP_CLASS_TYPES,
        module_node_types=cs.SPEC_CPP_MODULE_TYPES,
        call_node_types=cs.SPEC_CPP_CALL_TYPES,
        import_node_types=cs.CPP_IMPORT_NODES,
        import_from_node_types=cs.CPP_IMPORT_NODES,
        package_indicators=cs.SPEC_CPP_PACKAGE_INDICATORS,
        function_query="""
    (field_declaration) @function
    (declaration) @function
    (function_definition) @function
    (template_declaration (function_definition)) @function
    (lambda_expression) @function
    """,
        class_query="""
    (class_specifier) @class
    (struct_specifier) @class
    (union_specifier) @class
    (enum_specifier) @class
    (template_declaration (class_specifier)) @class
    (template_declaration (struct_specifier)) @class
    (template_declaration (union_specifier)) @class
    (template_declaration (enum_specifier)) @class
    """,
        call_query="""
    (call_expression) @call
    (binary_expression) @call
    (unary_expression) @call
    (update_expression) @call
    (field_expression) @call
    (subscript_expression) @call
    (new_expression) @call
    (delete_expression) @call
    """,
    ),
    cs.SupportedLanguage.PHP: LanguageSpec(
        language=cs.SupportedLanguage.PHP,
        file_extensions=cs.PHP_EXTENSIONS,
        function_node_types=cs.SPEC_PHP_FUNCTION_TYPES,
        class_node_types=cs.SPEC_PHP_CLASS_TYPES,
        module_node_types=cs.SPEC_PHP_MODULE_TYPES,
        call_node_types=cs.SPEC_PHP_CALL_TYPES,
        import_node_types=cs.SPEC_PHP_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_PHP_IMPORT_FROM_TYPES,
        function_query="""
        (function_definition
            name: (name) @name) @function
        (method_declaration
            name: (name) @name) @function
        (anonymous_function) @function
        (arrow_function) @function
        """,
        class_query="""
        (class_declaration
            name: (name) @name) @class
        (interface_declaration
            name: (name) @name) @class
        (trait_declaration
            name: (name) @name) @class
        (enum_declaration
            name: (name) @name) @class
        (anonymous_class) @class
        """,
        call_query="""
        (function_call_expression
            function: (name) @name) @call
        (function_call_expression
            function: (qualified_name) @name) @call
        (binary_expression "instanceof"
            right: [(name) (qualified_name) (relative_name)]) @call
        (function_call_expression
            function: (relative_name) @name) @call
        (member_call_expression
            name: (name) @name) @call
        (scoped_call_expression
            name: (name) @name) @call
        (nullsafe_member_call_expression
            name: (name) @name) @call
        (object_creation_expression
            (name) @name) @call
        (object_creation_expression
            (qualified_name) @name) @call
        (object_creation_expression
            (relative_name) @name) @call
        """,
    ),
    cs.SupportedLanguage.LUA: LanguageSpec(
        language=cs.SupportedLanguage.LUA,
        file_extensions=cs.LUA_EXTENSIONS,
        function_node_types=cs.SPEC_LUA_FUNCTION_TYPES,
        class_node_types=cs.SPEC_LUA_CLASS_TYPES,
        module_node_types=cs.SPEC_LUA_MODULE_TYPES,
        call_node_types=cs.SPEC_LUA_CALL_TYPES,
        import_node_types=cs.SPEC_LUA_IMPORT_TYPES,
    ),
    cs.SupportedLanguage.CSHARP: LanguageSpec(
        language=cs.SupportedLanguage.CSHARP,
        file_extensions=cs.CS_EXTENSIONS,
        function_node_types=cs.SPEC_CSHARP_FUNCTION_TYPES,
        class_node_types=cs.SPEC_CSHARP_CLASS_TYPES,
        module_node_types=cs.SPEC_CSHARP_MODULE_TYPES,
        call_node_types=cs.SPEC_CSHARP_CALL_TYPES,
        import_node_types=cs.SPEC_CSHARP_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_CSHARP_IMPORT_TYPES,
        # Bare captures (like C/C++): names come from _csharp_get_name, since
        # operators/ctors/dtors have no uniform `name` field.
        function_query="""
        (method_declaration) @function
        (constructor_declaration) @function
        (destructor_declaration) @function
        (local_function_statement) @function
        (operator_declaration) @function
        (conversion_operator_declaration) @function
        (indexer_declaration) @function
        (property_declaration) @function
        """,
        class_query="""
        (class_declaration) @class
        (struct_declaration) @class
        (record_declaration) @class
        (interface_declaration) @class
        (enum_declaration) @class
        """,
        call_query="""
        (invocation_expression) @call
        (object_creation_expression) @call
        (implicit_object_creation_expression) @call
        (binary_expression) @call
        (prefix_unary_expression) @call
        (postfix_unary_expression) @call
        (element_access_expression) @call
        """,
    ),
    cs.SupportedLanguage.DART: LanguageSpec(
        language=cs.SupportedLanguage.DART,
        file_extensions=cs.DART_EXTENSIONS,
        function_node_types=cs.SPEC_DART_FUNCTION_TYPES,
        class_node_types=cs.SPEC_DART_CLASS_TYPES,
        module_node_types=cs.SPEC_DART_MODULE_TYPES,
        # The grammar has no call-expression node: a call site is a
        # `selector` (or `cascade_section`) holding an `argument_part`,
        # invoking whatever the preceding sibling chain names; the call
        # name is reassembled by dart_call_name. Names come from
        # _dart_get_name (bare captures); the signature/body split is
        # repaired by dart_definition_end_point at ingestion.
        call_node_types=cs.SPEC_DART_CALL_TYPES,
        call_query="\n(selector (argument_part)) @call\n(cascade_section (argument_part)) @call\n(new_expression) @call\n(const_object_expression) @call\n(constructor_invocation) @call\n(relational_expression\n  (relational_expression)\n  (relational_operator)\n  (parenthesized_expression)) @call\n",
        import_node_types=cs.SPEC_DART_IMPORT_TYPES,
        import_from_node_types=cs.SPEC_DART_IMPORT_TYPES,
    ),
    cs.SupportedLanguage.JULIA: LanguageSpec(
        language=cs.SupportedLanguage.JULIA,
        file_extensions=cs.JULIA_EXTENSIONS,
        function_node_types=cs.SPEC_JULIA_FUNCTION_TYPES,
        class_node_types=cs.SPEC_JULIA_CLASS_TYPES,
        module_node_types=cs.SPEC_JULIA_MODULE_TYPES,
        call_node_types=cs.SPEC_JULIA_CALL_TYPES,
        import_node_types=cs.SPEC_JULIA_IMPORT_TYPES,
        import_from_node_types=(),
        # Bare captures (like C/C++/C#): no `name` field on function heads,
        # and the concise method `f(x) = ...` is an `assignment` that must
        # be constrained to its LEFT side (`.` first-child anchor) or every
        # `x = f()` call site becomes a function.
        function_query="""
        (function_definition) @function
        (macro_definition) @function
        (arrow_function_expression) @function
        (assignment . (call_expression)) @function
        (assignment . (where_expression (call_expression))) @function
        (assignment . (typed_expression (call_expression))) @function
        (assignment . (where_expression (typed_expression (call_expression)))) @function
        """,
        class_query="""
        (struct_definition) @class
        (abstract_definition) @class
        (primitive_definition) @class
        """,
        call_query="""
        (call_expression) @call
        (macrocall_expression) @call
        (broadcast_call_expression) @call
        """,
    ),
    cs.SupportedLanguage.SYSTEMVERILOG: LanguageSpec(
        language=cs.SupportedLanguage.SYSTEMVERILOG,
        file_extensions=cs.SYSTEMVERILOG_EXTENSIONS,
        function_node_types=cs.SV_CALLABLES,
        class_node_types=cs.SV_CONTAINERS,
        module_node_types=(cs.SV_SOURCE,),
        call_node_types=cs.SV_CALLS,
        import_node_types=cs.SV_IMPORTS,
    ),
    cs.SupportedLanguage.LEAN: LanguageSpec(
        language=cs.SupportedLanguage.LEAN,
        file_extensions=cs.LEAN_EXTENSIONS,
        function_node_types=cs.SPEC_LEAN_FUNCTION_TYPES,
        class_node_types=cs.SPEC_LEAN_CLASS_TYPES,
        module_node_types=cs.SPEC_LEAN_MODULE_TYPES,
        call_node_types=cs.SPEC_LEAN_CALL_TYPES,
        import_node_types=cs.SPEC_LEAN_IMPORT_TYPES,
        import_from_node_types=(),
        package_indicators=(cs.PKG_LAKEFILE_LEAN, cs.PKG_LAKEFILE_TOML),
        # Bare captures: a declaration's name is several `name` children
        # (`Point`, `.`, `add`) or none (an anonymous `instance`), read by
        # lean_declaration_name. Application nests to the left (`f x y` is
        # `(f x) y`), so every argument adds an `application` around the
        # same call; the call pass keeps the innermost (lean_call_name).
        function_query="""
        (definition) @function
        (opaque) @function
        (axiom) @function
        (constant) @function
        """,
        class_query="""
        (structure) @class
        (inductive) @class
        (class_inductive) @class
        """,
        call_query="""
        (application) @call
        """,
    ),
}

_EXTENSION_TO_SPEC: dict[str, LanguageSpec] = {}
for _config in LANGUAGE_SPECS.values():
    for _ext in _config.file_extensions:
        _EXTENSION_TO_SPEC[_ext] = _config


_SHEBANG_LIMIT = 256
_SCRIPT_BINARY_SAMPLE = 4096
_INTERPRETER_VERSIONS = re.compile(rb"[0-9]+(?:\.[0-9]+)*$")
_INTERPRETER_EXTENSIONS = {
    b"sh": ".sh",
    b"bash": ".sh",
    b"dash": ".sh",
    b"zsh": ".sh",
    b"ksh": ".sh",
    b"python": cs.EXT_PY,
    b"pypy": cs.EXT_PY,
    b"node": cs.EXT_JS,
    b"nodejs": cs.EXT_JS,
    b"ruby": ".rb",
    b"lua": cs.EXT_LUA,
    b"luajit": cs.EXT_LUA,
    b"php": cs.EXT_PHP,
}


def _script_extension(line: bytes) -> str | None:
    if not line.startswith(b"#!") or b"\x00" in line or len(line) > _SHEBANG_LIMIT:
        return None
    words = line[2:].split()
    if not words:
        return None
    interpreter = words[0].rsplit(b"/", 1)[-1]
    if interpreter == b"env":
        index = 2 if words[1:2] == [b"-S"] else 1
        if len(words) <= index:
            return None
        interpreter = words[index].rsplit(b"/", 1)[-1]
    return _INTERPRETER_EXTENSIONS.get(_INTERPRETER_VERSIONS.sub(b"", interpreter))


def _open_script(path: str, flags: int) -> int:
    return os.open(
        path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    )


def parser_extension(path: Path) -> str:
    """The extension selecting the parser, including a script's interpreter.

    The path stays unchanged for module identity, exclusions and hash keys.
    A suffix already owned by any tier always wins.
    """
    suffix = path.suffix
    if suffix in _EXTENSION_TO_SPEC or suffix == cs.EXT_IPYNB:
        return suffix
    if suffix:
        from .parsers.ast_grep_tier import structural_tier_extensions
        from .parsers.document_tier import DOCUMENT_EXTENSIONS

        if (
            suffix in structural_tier_extensions()
            or suffix.lower() in DOCUMENT_EXTENSIONS
        ):
            return suffix
    if path.name.lower() in cs.DEPENDENCY_FILES or suffix.lower() == cs.CSPROJ_SUFFIX:
        return suffix
    if path_utils.is_symlink_entry(path) or not path_utils.is_regular_file(path):
        return suffix
    try:
        # A pipe replacing an entry after the walk must never block the run.
        with open(path, "rb", opener=_open_script) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return suffix
            extension = _script_extension(stream.readline(_SHEBANG_LIMIT + 1))
            # Executable archives (e.g. PHP's Composer PHAR) also start with
            # an interpreter line. Keep their binary payload out of the parser.
            if extension is None or b"\x00" in stream.read(_SCRIPT_BINARY_SAMPLE):
                return suffix
            return extension
    except OSError:
        return suffix


def get_language_spec(file_extension: str) -> LanguageSpec | None:
    return _EXTENSION_TO_SPEC.get(file_extension)


def get_language_for_extension(file_extension: str) -> cs.SupportedLanguage | None:
    spec = _EXTENSION_TO_SPEC.get(file_extension)
    if spec and isinstance(spec.language, cs.SupportedLanguage):
        return spec.language
    return None


def get_indexed_language(file_extension: str) -> cs.SupportedLanguage | None:
    """The language a file of `file_extension` is indexed as: its grammar's,
    or Python for a notebook, which maps to no grammar but whose cells are
    parsed as Python (issue #2480) and registered as Python's."""
    if file_extension == cs.EXT_IPYNB:
        return cs.SupportedLanguage.PYTHON
    return get_language_for_extension(file_extension)


def indexed_path_language(root: Path, relative: str) -> cs.SupportedLanguage | None:
    """Read a stored path's interpreter only when the suffix cannot tell us."""
    path = PurePosixPath(relative)
    if language := get_indexed_language(path.suffix):
        return language
    if path.is_absolute() or ".." in path.parts:
        return None
    return get_indexed_language(parser_extension(root / relative))


def language_family(language: cs.SupportedLanguage) -> LanguageFamily:
    """The group of languages `language` shares definitions and modules with."""
    for family in cs.LANGUAGE_FAMILIES:
        if language in family:
            return family
    return frozenset({language})


# Named after their folder, not their stem (`base_module_qn`): a package's
# `__init__.py`, its stub `__init__.pyi`, and a Rust `mod.rs`.
_PACKAGE_NAMED_FILES = frozenset({*cs.PY_PACKAGE_INIT_FILES, cs.MOD_RS})


def _other_family_extensions(
    family: LanguageFamily,
) -> tuple[str, ...]:
    # Every extension a same-stem module of another family can carry,
    # compound ones included: a lone `util.d.ts` beside `util.py` shares the
    # stem as surely as `util.ts` would.
    return tuple(
        sorted(
            ext
            for ext in {*_EXTENSION_TO_SPEC, *cs.JS_TS_MODULE_EXTENSIONS}
            if (other := get_language_for_extension(PurePosixPath(f"_{ext}").suffix))
            and other not in family
            and ext not in cs.COMPONENT_EXTENSIONS
        )
    )


# Built once per family: the probe below runs for every indexed file.
_OTHER_FAMILY_EXTENSIONS: dict[cs.SupportedLanguage, tuple[str, ...]] = {
    language: _other_family_extensions(language_family(language))
    for language in cs.SupportedLanguage
}


def has_other_language_sibling(
    path: Path,
    repo_path: Path,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> bool:
    """Will a same-stem module of ANOTHER language family be indexed beside it?

    Asked of the filesystem rather than of what has been parsed so far, like
    `has_implementation_sibling`: the parse order is the walk order, and the
    answer must not depend on which of the two the walk reaches first. The
    candidates go through `should_skip_path`, the predicate the walk prunes
    with, so an excluded or ignored file counts for nothing.
    """
    language = get_language_for_extension(path.suffix)
    # `__init__.py`, `__init__.pyi` and `mod.rs` are named after their
    # directory, not their stem, so they share no name with a file of the
    # same stem.
    if (
        language is None
        or path.name in _PACKAGE_NAMED_FILES
        or path.suffix in cs.COMPONENT_EXTENSIONS
    ):
        return False
    parent = os.fspath(path.parent)
    try:
        names = _directory_names(parent, os.stat(parent).st_mtime_ns)
    except OSError:
        return False
    stem = module_stem(path.name)
    for ext in _OTHER_FAMILY_EXTENSIONS[language]:
        name = f"{stem}{ext}"
        # `x.d` + `.ts` is `x.d.ts`, the declaration of `x`, not of `x.d`.
        if (
            name not in names
            or name in _PACKAGE_NAMED_FILES
            or module_stem(name) != stem
        ):
            continue
        candidate = path.parent / name
        # A linked file is no sibling: the walk leaves links out (#2451).
        if path_utils.is_symlink_entry(candidate):
            continue
        if candidate.is_file() and not should_skip_path(
            candidate,
            repo_path,
            exclude_paths=exclude_paths,
            unignore_paths=unignore_paths,
            is_file=True,
        ):
            return True
    return False


@lru_cache(maxsize=1024)
def _directory_names(directory: str, mtime_ns: int) -> frozenset[str]:
    # One listing per directory rather than a stat per candidate extension
    # per file, which cost a full index seconds per ten thousand files. The
    # mtime is in the key only: adding or removing an entry changes it, so a
    # later run never reads a listing from before its tree changed.
    try:
        return frozenset(os.listdir(directory))
    except OSError:
        return frozenset()


def own_extension_module_qn(module_qn: str, filename: str) -> str:
    """`module_qn` with the file's module extension as its last segment."""
    extension = module_extension(filename).lstrip(cs.SEPARATOR_DOT)
    return f"{module_qn}{cs.SEPARATOR_DOT}{extension}"
