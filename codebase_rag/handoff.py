"""The data the Python engine hands from one stage of an index to the next.

Phase 1 of the Rust rewrite (docs/reports/PHASE1_SEAMS.md, section 3). Most of
what `GraphUpdater.run`'s stages hand on are shared objects the stages keep
changing, so two points are written out, the two the Rust engine replaces
first: the file plan (`files.txt`), once discovery and change detection are
done, and the project index (`index.txt`), once the deferred definitions are
resolved. Each engine writes them, and the `both` engine mode compares them,
so a difference names the first stage at which the two engines part.

Each line is `kind<TAB>key<TAB>value`, the value JSON written the reference
graphs' way (sorted keys, no ASCII escaping, no spaces), in UTF-8 with `\\n`
line ends on every system. The first line names the file and the format
version. Nothing in them depends on the checkout's path, the hash seed or the
operating system: paths are relative to the repository root with `/`, and
every set is sorted. A list keeps its order only where the order means
something: the walk order of the files, which decides which of two same-stem
files claims a module's bare name (#1569), and a class's parents.

An empty set, map or list states no fact (Python's registries create some on
a mere lookup), so a simple name with no definitions, a module with no
imports and a class with no parents get no line.

From format version 2 the project index also holds Go's own tables
(docs/reports/PHASE3_GO.md, section 6), the facts Go's analysis keeps beside
the shared registries: each module's package clause, each method's
signature, each interface's embeds as written, each implementation pair with
who paired it and the builds it holds in, each free function's first result,
and each file's build constraint, written in the `//go:build` grammar
(`_constraint_text`). A file that every build compiles states no constraint
and gets no line.

From format version 3 it also holds JS/TS's own tables
(docs/reports/PHASE4_JSTS.md, section 7): what each module exports under each
name, and whether that is one of its own bindings, another module's export, a
whole module, or a property destructured from another module's object; the
sources of each module's `export *` statements, in the order its import map
holds them; each module's ESM default export and its
CommonJS whole-module export (`module.exports = function`); each workspace
package's name and folder; each tsconfig or jsconfig file found, in the
order found, with its own `paths` aliases and, where it is the file its
folder takes them from, its `baseUrl` and `customConditions`; and the start
bytes of each TypeScript module's overload signatures folded into another
declaration. What a CommonJS module publishes (`module.exports = { a }`) is
in its export table, as Python keeps it, so it is written as its exports.
The export tables come from the import parse, so an incremental run holds a
fresh index's, as it does the import maps (#3796); the default and CommonJS
exports and the folded overloads come from the definition pass, so a new
updater's sync holds those of the files it parsed alone, as its registries
do. The `both` cells compare a sync on its file plan and graph, not on this
file.

From format version 4 it also holds Python's own tables
(docs/reports/PHASE4_PYTHON.md, section 7): the names each module's `__all__`
lists; the names it imports, a star import as `*<module>`, in the order it
binds them last; every target of a name that two imports bind; why an import
does not run when the module is loaded, because a function holds it or
`TYPE_CHECKING` guards it; the names imported under an `if` or a `try`; what
the module's namespace holds once it has run; the start bytes of its
`@overload` stubs folded into an implementation; each class body's alias of
a method (`run = _run`) and its members that are no methods; each source root
an import is looked up under; and each `.pyi` stub that is not read, with the
implementation indexed in its place. An `__all__` that lists nothing gets a
line, for such a module exports nothing, while one that is computed gets
none, as a module without one. The namespace is written path by path, one for
each way through the module's branches (`_runtime_value`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from pathlib import Path

from . import constants as cs
from .canonical_graph import canonical_json
from .language_spec import get_language_for_extension, parser_extension
from .parsers.js_ts.reexports import JsExport, JsMemberExport, JsNamespaceExport
from .parsers.notebook import is_notebook_path
from .parsers.python_runtime_exports import (
    DeferredRuntimeBinding,
    PythonRuntimeExports,
    RuntimeBindingValue,
)
from .types_defs import (
    GoBuildConstraint,
    GoProjectIndex,
    JsonValue,
    JsProjectIndex,
    PlannedFile,
    ProjectIndex,
    PyModuleTables,
    PyProjectIndex,
    TsconfigRules,
)
from .utils.path_utils import cached_relative_path

# What a file or a pair no constraint is held of has: an all-of of nothing.
_EVERY_BUILD = GoBuildConstraint("and")
_NO_BUILD = GoBuildConstraint("or")
# The three constraints the `//go:build` grammar has no words for get words no
# tag can be.
_TEXT_EVERY_BUILD = "<always>"
_TEXT_NO_BUILD = "<never>"
_TEXT_UNKNOWN = "<unknown>"


def _constraint_text(constraint: GoBuildConstraint) -> str:
    """`constraint` as a `//go:build` line writes it, the same for the same
    one: its operands in the order it holds them, each compound one of a
    compound in parentheses."""
    if constraint == _EVERY_BUILD:
        return _TEXT_EVERY_BUILD
    if constraint == _NO_BUILD:
        return _TEXT_NO_BUILD
    match constraint.op:
        case "unknown":
            return _TEXT_UNKNOWN
        case "tag":
            return constraint.name
        case "not":
            return f"!{_operand_text(constraint.parts[0])}"
        case "and":
            return " && ".join(_operand_text(part) for part in constraint.parts)
        case _:
            return " || ".join(_operand_text(part) for part in constraint.parts)


def _operand_text(part: GoBuildConstraint) -> str:
    text = _constraint_text(part)
    return f"({text})" if part.op in ("and", "or") and part.parts else text


def _line(kind: cs.HandoffKind, key: str, value: JsonValue) -> str:
    return cs.REFERENCE_FIELD_SEPARATOR.join((kind, key, canonical_json(value)))


def _write(directory: Path, file: cs.HandoffFile, lines: Iterable[str]) -> None:
    header = cs.HANDOFF_HEADER.format(
        file=file, version=cs.HANDOFF_FORMAT_VERSIONS[file]
    )
    text = "".join(f"{line}{cs.LINE_FEED}" for line in (header, *lines))
    directory.mkdir(parents=True, exist_ok=True)
    # Bytes, not text: text mode would end each line with `\r\n` on Windows.
    (directory / file).write_bytes(text.encode(cs.ENCODING_UTF8))


def clear_handoffs(directory: Path) -> None:
    """Remove the hand-offs an earlier run left in `directory`.

    A run writes each file only when it reaches that file's point, so one
    that returns early (already in sync) or stops between the two would
    otherwise leave files describing another run as if they were its own.
    """
    for file in cs.HandoffFile:
        (directory / file).unlink(missing_ok=True)


def write_file_plan(
    directory: Path,
    files: Iterable[PlannedFile],
    reparse: Mapping[str, cs.ReparseReason] | None = None,
    deleted: Iterable[str] | None = None,
) -> None:
    """Write `files.txt`: every eligible file in walk order, with the tier and
    language `_route` gives it and the hash the run records for it, then, on
    an incremental run, the files it re-parses and those it deletes, each
    sorted. A full build passes neither: it re-parses every file."""
    lines = [
        _line(
            cs.HandoffKind.FILE,
            file.path,
            {
                cs.HANDOFF_KEY_LANGUAGE: file.route.language,
                "route": file.route.tier,
                "md5": file.md5,
            },
        )
        for file in files
    ]
    lines.extend(
        _line(cs.HandoffKind.REPARSE, path, {"reason": reason})
        for path, reason in sorted((reparse or {}).items())
    )
    lines.extend(
        _line(cs.HandoffKind.DELETED, path, {}) for path in sorted(deleted or ())
    )
    _write(directory, cs.HandoffFile.FILES, lines)


def module_language(path: Path) -> cs.SupportedLanguage | None:
    """The language a module's `index.txt` line names for its file."""
    # A notebook's cells are parsed as Python (issue #2480), as the call
    # resolver reads a module's language.
    if is_notebook_path(path):
        return cs.SupportedLanguage.PYTHON
    return get_language_for_extension(parser_extension(path))


def module_line(module_qn: str, path: str, language: str | None) -> str:
    """A module's line in `index.txt`: its qualified name, then the language
    and the path from the root of the file that claimed it."""
    return _line(
        cs.HandoffKind.MODULE,
        module_qn,
        {cs.HANDOFF_KEY_LANGUAGE: language, cs.HANDOFF_KEY_PATH: path},
    )


def _go_lines(
    repo_path: Path,
    modules: Mapping[str, Path],
    definitions: Set[str],
    go: GoProjectIndex,
) -> list[str]:
    """The lines of Go's own tables, one per entry, each pair once for each
    side that paired it, and a build constraint for each Go file that has
    one.

    Of the modules and definitions the index holds only. Python's tables
    keep what a deleted file declared on a reused updater (the watcher's, the
    MCP server's): its clause, its methods and interfaces, under the qns the
    file gave them, though those left the index with the file. A fresh index
    holds none of it, and the Rust engine re-reads every Go file each run.
    """
    lines = [
        _line(cs.HandoffKind.GO_PACKAGE, module_qn, {"clause": clause})
        for module_qn, clause in go.packages.items()
        if module_qn in modules
    ]
    lines.extend(
        _line(
            cs.HandoffKind.GO_METHOD,
            method_qn,
            {
                cs.HANDOFF_KEY_FILE: spec.file,
                cs.HANDOFF_KEY_PACKAGE: spec.package,
                "params": [*spec.signature.params],
                "results": None
                if spec.signature.results is None
                else [*spec.signature.results],
            },
        )
        for method_qn, spec in go.methods.items()
        if method_qn in definitions
    )
    lines.extend(
        _line(
            cs.HandoffKind.GO_INTERFACE,
            interface_qn,
            {
                "embeds": [*decl.embeds],
                cs.HANDOFF_KEY_FILE: decl.file,
                cs.HANDOFF_KEY_PACKAGE: decl.package,
            },
        )
        for interface_qn, decl in go.interfaces.items()
        if interface_qn in definitions
    )
    sources = (
        (cs.GoPairSource.PROVEN, go.proven),
        (cs.GoPairSource.GUESSED, go.guessed),
    )
    lines.extend(
        _line(
            cs.HandoffKind.GO_IMPLEMENTS,
            implementer,
            {
                "builds": _constraint_text(
                    go.pair_builds.get((interface_qn, implementer), _EVERY_BUILD)
                ),
                "interface": interface_qn,
                "source": source,
            },
        )
        for source, pairs in sources
        for interface_qn, implementer in pairs
    )
    lines.extend(
        _line(cs.HandoffKind.GO_RETURN_TYPE, qn, {"type": return_type})
        for qn, return_type in go.return_types.items()
        if qn in definitions
    )
    go_files = {
        cached_relative_path(path, repo_path).as_posix()
        for path in modules.values()
        if module_language(path) == cs.SupportedLanguage.GO
    }
    for rel_path in go_files:
        if (constraint := go.builds.get(rel_path, _EVERY_BUILD)) != _EVERY_BUILD:
            lines.append(
                _line(
                    cs.HandoffKind.GO_BUILD,
                    rel_path,
                    {"constraint": _constraint_text(constraint)},
                )
            )
    return lines


def _js_export_kind(export: JsExport) -> cs.JsExportKind:
    if isinstance(export, JsNamespaceExport):
        return cs.JsExportKind.NAMESPACE
    if isinstance(export, JsMemberExport):
        return cs.JsExportKind.MEMBER
    return cs.JsExportKind.LOCAL if export.local else cs.JsExportKind.REEXPORT


def _js_module_lines(
    modules: Mapping[str, Path],
    imports: Mapping[str, Mapping[str, str]],
    js: JsProjectIndex,
) -> list[str]:
    """The lines of JS/TS's tables keyed by module: each exported name, the
    `export *` sources, the default and CommonJS exports and the folded
    overloads.

    Of the modules the index holds only, as Go's are: a reused updater keeps
    a deleted module's entries in some of these tables.
    """
    lines = [
        _line(
            cs.HandoffKind.JS_EXPORT,
            module_qn,
            {
                cs.HANDOFF_KEY_BINDING: export.target,
                "kind": _js_export_kind(export),
                "name": name,
            },
        )
        for module_qn, exported in js.exports.items()
        if module_qn in modules
        for name, export in exported.items()
    ]
    for module_qn, mapping in imports.items():
        if not _is_js_ts_module(modules, module_qn):
            continue
        if sources := _js_star_sources(mapping):
            lines.append(_line(cs.HandoffKind.JS_STAR_EXPORT, module_qn, sources))
    for kind, table in (
        (cs.HandoffKind.JS_DEFAULT_EXPORT, js.default_exports),
        (cs.HandoffKind.JS_COMMONJS_EXPORT, js.commonjs_exports),
    ):
        lines.extend(
            _line(kind, module_qn, {cs.HANDOFF_KEY_BINDING: target})
            for module_qn, target in table.items()
            if module_qn in modules
        )
    lines.extend(
        _line(cs.HandoffKind.TS_OVERLOAD, module_qn, [*sorted(starts)])
        for module_qn, starts in js.overloads.items()
        if starts and _is_js_ts_module(modules, module_qn)
    )
    return lines


def _is_js_ts_module(modules: Mapping[str, Path], module_qn: str) -> bool:
    # The tables below hold other languages' modules too: Python's folded
    # `@overload` stubs, a Python or Java wildcard import.
    path = modules.get(module_qn)
    return path is not None and module_language(path) in cs.JS_TS_LANGUAGES


def _js_star_sources(mapping: Mapping[str, str]) -> list[JsonValue]:
    """The sources of a module's `export *` statements, which its import map
    holds under `*<source>`, in the order the map holds them."""
    return [
        source
        for key, source in mapping.items()
        if key.startswith(cs.IMPORTED_NAME_WILDCARD)
    ]


def _tsconfig_value(order: int, rules: TsconfigRules) -> JsonValue:
    value: dict[str, JsonValue] = {
        "order": order,
        "paths": [[*alias] for alias in rules.aliases],
    }
    # Only the file its folder takes them from says what they are.
    if rules.governs:
        value["base_url"] = rules.base_url
        value["custom_conditions"] = [*sorted(rules.custom_conditions)]
    return value


def _js_resolution_lines(repo_path: Path, js: JsProjectIndex) -> list[str]:
    """The lines of what JS/TS module resolution reads beside the source:
    each workspace package's folder, and each tsconfig file's rules with
    its place in the order they were found, which breaks ties between two
    files' aliases.

    A manifest's or tsconfig's JSON can spell a lone surrogate, which a str
    holds and UTF-8 cannot: writing one raised UnicodeEncodeError and ended
    the run, so each is written as its `\\uXXXX` escape, before the lines
    are sorted."""
    lines = [
        _line(
            cs.HandoffKind.JS_PACKAGE,
            name,
            {cs.HANDOFF_KEY_PATH: cached_relative_path(path, repo_path).as_posix()},
        )
        for name, path in js.packages
    ]
    lines.extend(
        _line(cs.HandoffKind.JS_TSCONFIG, rules.path, _tsconfig_value(order, rules))
        for order, rules in enumerate(js.tsconfigs)
    )
    return [_surrogates_escaped(line) for line in lines]


def _surrogates_escaped(line: str) -> str:
    return line.encode(cs.ENCODING_UTF8, cs.DECODE_ERRORS_BACKSLASHREPLACE).decode(
        cs.ENCODING_UTF8
    )


class _LateReads:
    """The aliases a module binds to a name that an earlier star import may
    have replaced (`run = impl` below `from x import *`), each written once.

    One holds the bindings it was read among, and those can hold another, so
    a chain of them written in place would grow with its square and nest as
    deep as it is long. Each is a row here instead, after the rows it reads,
    and is named by its number wherever it is bound."""

    def __init__(self) -> None:
        self.rows: list[JsonValue] = []
        self._numbers: dict[str, int] = {}
        # By identity: comparing two chains would walk both.
        self._seen: dict[int, int] = {}

    def value(self, bound: RuntimeBindingValue) -> JsonValue:
        if isinstance(bound, str):
            # Empty where a later write or a branch leaves the name unknown.
            return bound or None
        pending = [bound]
        while pending:
            binding = pending[-1]
            unread = [
                held
                for _name, held in binding.snapshot
                if isinstance(held, DeferredRuntimeBinding)
                and id(held) not in self._seen
            ]
            if unread:
                pending.extend(unread)
                continue
            self._add(binding)
            pending.pop()
        return self._seen[id(bound)]

    def _add(self, binding: DeferredRuntimeBinding) -> None:
        if id(binding) in self._seen:
            return
        row: dict[str, JsonValue] = {
            "among": [[name, self._held(held)] for name, held in binding.snapshot],
            "name": binding.name,
        }
        if binding.attr is not None:
            row["attribute"] = binding.attr
        text = canonical_json(row)
        if text not in self._numbers:
            self._numbers[text] = len(self.rows)
            self.rows.append(row)
        self._seen[id(binding)] = self._numbers[text]

    def _held(self, bound: RuntimeBindingValue) -> JsonValue:
        if isinstance(bound, str):
            return bound or None
        return self._seen[id(bound)]


def _runtime_value(runtime: PythonRuntimeExports) -> JsonValue:
    """What a Python module's namespace may hold once it has run: for each way
    through its branches, in the order the source reaches them, the names it
    binds, each above or below the star imports it was bound above or below.
    A name goes with what it is bound to, null where that is not known, or the
    number of a row of `late`."""
    late = _LateReads()
    paths: list[JsonValue] = [
        [[name, late.value(bound)] for name, bound in path.items()]
        for path in runtime.paths
    ]
    value: dict[str, JsonValue] = {"paths": paths}
    if late.rows:
        value["late"] = late.rows
    return value


def _py_module_lines(module_qn: str, tables: PyModuleTables) -> list[str]:
    """The lines of what Python keeps of one module."""
    lines = [
        _line(
            cs.HandoffKind.PY_REBIND,
            module_qn,
            {"name": name, "targets": [*sorted(targets)]},
        )
        for name, targets in tables.rebinds.items()
    ]
    lines.extend(
        _line(cs.HandoffKind.PY_IMPORT_SCOPE, module_qn, {"name": name, "scope": scope})
        for name, scope in tables.import_scopes.items()
    )
    if tables.exported is not None:
        exported = [*sorted(tables.exported)]
        lines.append(_line(cs.HandoffKind.PY_ALL, module_qn, exported))
    if tables.runtime is not None and any(tables.runtime.paths):
        value = _runtime_value(tables.runtime)
        lines.append(_line(cs.HandoffKind.PY_RUNTIME, module_qn, value))
    lists: tuple[tuple[cs.HandoffKind, list[JsonValue]], ...] = (
        (cs.HandoffKind.PY_BINDING_ORDER, [*tables.binding_order]),
        (cs.HandoffKind.PY_CONDITIONAL, [*sorted(tables.conditional)]),
        (cs.HandoffKind.PY_OVERLOAD, [*sorted(tables.overloads)]),
    )
    lines.extend(_line(kind, module_qn, found) for kind, found in lists if found)
    return lines


def _py_lines(repo_path: Path, definitions: Set[str], py: PyProjectIndex) -> list[str]:
    """The lines of Python's own tables, of the classes the index holds only,
    as Go's are."""
    lines = [
        line
        for module_qn, tables in py.modules.items()
        for line in _py_module_lines(module_qn, tables)
    ]
    for alias_qn, targets in py.member_aliases:
        class_qn, _, alias = alias_qn.rpartition(cs.SEPARATOR_DOT)
        if class_qn in definitions:
            lines.append(
                _line(
                    cs.HandoffKind.PY_CLASS_ALIAS,
                    class_qn,
                    {"alias": alias, "members": [*targets]},
                )
            )
    lines.extend(
        _line(cs.HandoffKind.PY_NON_METHOD, class_qn, [*sorted(names)])
        for class_qn, names in py.non_method_members
        if class_qn in definitions
    )
    lines.extend(
        # In the order they are asked: the first that holds the module answers.
        _line(cs.HandoffKind.PY_SOURCE_ROOT, top, [[*root] for root in roots])
        for top, roots in py.source_roots.items()
        if roots
    )
    lines.extend(
        _line(
            cs.HandoffKind.PY_STUB,
            cached_relative_path(stub, repo_path).as_posix(),
            {
                "implementation": cached_relative_path(
                    implementation, repo_path
                ).as_posix()
            },
        )
        for stub, implementation in py.stubs
    )
    return lines


def write_project_index(directory: Path, repo_path: Path, index: ProjectIndex) -> None:
    """Write `index.txt`: the modules, definitions, simple names, imports and
    parents the run registered, and Go's, JS/TS's and Python's own tables,
    every line sorted."""
    lines = [
        module_line(
            module_qn,
            cached_relative_path(path, repo_path).as_posix(),
            module_language(path),
        )
        for module_qn, path in index.modules.items()
    ]
    definitions = dict(index.definitions)
    lines.extend(
        _line(cs.HandoffKind.DEFINITION, qn, {"label": label})
        for qn, label in definitions.items()
    )
    for name, qns in index.simple_names.items():
        if found := sorted(qns):
            lines.append(_line(cs.HandoffKind.SIMPLE_NAME, name, [*found]))
    for module_qn, mapping in index.imports.items():
        if mapping:
            lines.append(_line(cs.HandoffKind.IMPORTS, module_qn, {**mapping}))
    for class_qn, parents in index.parents.items():
        if parents:
            lines.append(_line(cs.HandoffKind.INHERITS, class_qn, [*parents]))
    lines.extend(_go_lines(repo_path, index.modules, definitions.keys(), index.go))
    lines.extend(_js_module_lines(index.modules, index.imports, index.js))
    lines.extend(_js_resolution_lines(repo_path, index.js))
    lines.extend(_py_lines(repo_path, definitions.keys(), index.py))
    _write(directory, cs.HandoffFile.INDEX, sorted(lines))
