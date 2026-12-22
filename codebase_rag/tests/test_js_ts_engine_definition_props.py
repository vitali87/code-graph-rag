"""JS/TS definitions on the Rust engine against Python's pass 2.

docs/reports/PHASE4_JSTS.md, step 4a: the engine reads every JS/TS file of a
run and extracts what pass 2 registers from it up to its module extras: the
Module, every function the function pass names, and every class, interface,
enum, type alias and namespace with its members, each under the name the
file's registrations give it and with the properties pass 2 writes on its
node (`js_ts_engine.js_ts_read`). These tests index the same repository on
Python, record what the Module node pass, the function pass and the class
pass wrote, and hold the engine's rows to them node for node and key by key,
absent keys included: the corners of each rule (JSDoc and the comments that
are not, the export forms, modifiers from the highlights query, decorators,
parameter shapes, overloads, bindings, members, namespaces, TypeScript's
two declaration spaces, recovered parses, text that is not UTF-8 or is
UTF-16), every JS/TS source the JS/TS tests write, and files generated from
all those pieces. The rows are the same on one thread, two and every core.

The module extras pass 2 runs after the class pass are held the same way:
the object literals' methods, the CommonJS and ES exports, the assigned
arrows and functions, the prototype methods, the functions with no name no
pass claimed, and the direct `module.exports = function f () {}`, which
marks the function it exports `is_exported`; with them the tables they fill
(the direct and the default export, what an invoked direct export calls at
load, the prototype links) and each class's parents as the class pass read
them. No later pass writes again on a node the engine reads
(`test_later_passes_rewrite_only_what_the_next_slice_moves`).

The imports pass is held too: the engine reads each import statement, each
`require`, each `export ... from`, each side-effect `require` or `import()`
and each CommonJS destructuring, hands their specifiers to Python's import
processor to resolve, and builds the module's tables from the answers; each
is compared with what `parse_imports` and `_ingest_missing_import_patterns`
left. A parent the module's imports bind is held to what the class pass
resolved it to; any other is the registry's as the walk stood, which the
fold resolves.
"""

from __future__ import annotations

import ast
import codecs
import hashlib
import inspect
import random
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Language, Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, index_engine, js_ts_engine, parser_loader
from codebase_rag.constants import ast_js
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.language_spec import LANGUAGE_SPECS
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor
from codebase_rag.parsers.class_ingest import parent_extraction, relationships
from codebase_rag.parsers.definition_processor import DefinitionProcessor
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.js_ts import ingest, module_system
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.types_defs import (
    JsTsClaim,
    JsTsClassParents,
    JsTsDefinitionFile,
    JsTsImports,
    JsTsParentRef,
    LanguageQueries,
    PropertyDict,
    PropertyValue,
)
from codebase_rag.utils.path_utils import cached_relative_path
from evals.cgr_graph import _StatefulIngestor

L = cs.SupportedLanguage
_PROJECT = "demo"
_SHOWN = 20
_SEED = 4074
_GENERATED = 400
# What a key Python leaves off reads as, so a missing key differs from None.
_ABSENT = "<absent>"
# The labels the engine's rows carry.
_LABELS = frozenset(
    {
        cs.NodeLabel.MODULE,
        cs.NodeLabel.FUNCTION,
        cs.NodeLabel.METHOD,
        cs.NodeLabel.CLASS,
        cs.NodeLabel.INTERFACE,
        cs.NodeLabel.ENUM,
        cs.NodeLabel.TYPE,
    }
)
# The passes of pass 2 the engine extracts: the Module node, the functions,
# the classes with their members, and the module extras.
_COVERED_PASSES = (
    "_ingest_module_node",
    "_ingest_all_functions",
    "_ingest_classes_and_methods",
    "_ingest_js_ts_module_extras",
)
# The relationships the covered passes write that the engine's tables hold:
# what an invoked direct export calls at load, and the prototype links.
_COVERED_RELATIONSHIPS = frozenset(
    {cs.RelationshipType.CALLS, cs.RelationshipType.INHERITS}
)
# The keys the engine leaves to Python, as they are the file's or the run's:
# its paths, and a Module's flow and generator marks.
_RUN_KEYS = frozenset(
    {
        cs.KEY_PATH,
        cs.KEY_ABSOLUTE_PATH,
        cs.KEY_FLOW_COVERED,
        cs.KEY_GENERATED,
        cs.KEY_GENERATOR,
    }
)
_JS_TS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts")

# The corners of each rule, each a repository of its own.
CORNERS: dict[str, dict[str, str | bytes]] = {
    "declarations": {
        "a.ts": (
            "/** Module doc. */\n\n/** F doc */\n"
            "export function f(a: number, b?: string, ...rest: any[]): number "
            "{ return 1; }\nconst g = (x) => x * 2;\n"
            "export const h = async function named(y: string): Promise<void> {};\n"
            "function* gen() { yield 1; }\n"
            "class A extends B implements I {\n  /** m doc */\n"
            '  static async m(p: T): string { return ""; }\n'
            "  private x = () => 1;\n  get y() { return 1; }\n"
            "  constructor(public a: number) { super(); function inner() {} }\n}\n"
            "export default class { run() {} }\n"
            "interface I { foo(a: number): void; bar: string; }\n"
            "enum E { A, B }\ntype T = { a: number };\n"
            "namespace NS { export function nf() {} export class NC { mm() {} } }\n"
            'declare module "mod" { function df(): void; }\n'
            "const obj = { meth() {}, arrow: () => 1, fe: function() {} };\n"
            "abstract class Abs { abstract am(): void; concrete() {} }\n"
            "function overload(a: string): void;\n"
            "function overload(a: number): void;\nfunction overload(a: any) {}\n"
            "@dec class Decorated { @dec2 meth() {} }\n"
        ),
    },
    "nesting": {
        "b.js": (
            "function outer() {\n  class Inner { m() { const z = () => 1; } }\n"
            "  const arrow = () => { function deep() {} };\n"
            "  return function () {};\n}\n"
            "const X = class { k() {} };\nconst Y = class Named { k2() {} };\n"
            "let o = { a: function () {}, b() { function nb() {} } };\n"
            "module.exports = { outer };\nexports.q = function qq() {};\n"
            "setTimeout(function cb() {}, 1);\n(function iife() {})();\n"
        ),
    },
    "members_and_spaces": {
        "a.ts": (
            "#!/usr/bin/env node\n/** The module. */\n\n/** Touching. */\n"
            'export class Box { [Symbol.iterator]() {} "quoted"() {} 42() {} '
            "#priv() {} private hide = () => 1; static get s() { return 1; } "
            "static set s(v) {} *gen() {} }\n"
            "interface Box { extra(): void }\nenum Color { Red }\n"
            "namespace Color { export function parse() {} }\n"
            "type Fn = () => void;\nfunction Fn() {}\n"
            "namespace A.B { export function deep() {} export const arrow = () => 1; "
            "namespace C { class D { m() {} } } }\n"
            "class Over {\n  /** first signature doc */\n  m(a: string): void;\n"
            "  m(a: number): void;\n  m(a: any) {}\n  @dec\n  @other()\n"
            "  decorated() {}\n}\n"
            "function withThis(this: Window, a: number, b?: string, ...c: number[]) {}\n"
            "const a = () => 1, b = () => 2; function a() {}\n"
            "function dup() {} function dup() {}\nexport = Box;\n"
        ),
        "i.ts": (
            "function f() {} function f() {}\nfunction f() {}\n"
            "class C {} interface C {}\n"
            "const v = 1; type v = number; interface v {}\n"
            "namespace N {} namespace N { function inN() {} }\n"
        ),
    },
    "scripts_and_objects": {
        "b.js": (
            "function globalScript() {}\nclass GlobalClass { m() {} }\n"
            "var obj = { meth() {}, ...spread, meth2() {} };\n"
            "let re = { r() {} }; re = null;\nconst fixed = { f() {}, f() {} };\n"
            "const comp = { [k]() {}, c() {} };\n"
            "(function () { function insideIife() {} })();\n"
            "foo(class { method() {} });\nexport default class { run() {} }\n"
        ),
        "s.js": "function onPage() {}\nvar api = { call() {} };\n",
    },
    "exports": {
        "g.ts": (
            "export { helper as h, other };\nfunction helper() {}\n"
            "function other() {}\nfunction notExported() {}\n"
            "export default notExported2;\nfunction notExported2() {}\n"
            "const x = class { m() {} };\n"
            "module.exports = class Cjs { k() {} };\n"
            "declare function amb(a: string): void;\n"
            "declare function amb(a: number): void;\n"
            "export declare class Decl { d(): void; }\n"
            "abstract class Abs { abstract a(): void; abstract a(x: number): void; "
            "protected abstract b(): string; }\n"
        ),
        "h.js": (
            "/**\n * Not the module's: touches the function.\n */\n"
            "function first() {}\nexports.named = function named() {};\n"
            "const viaVar = function inner() {};\n"
            "const same = function same() {};\n"
            "const nested = () => { const deeper = () => { function deepest() {} }; };\n"
            "class Outer { static Proxy = class { pm() { const cb = () => 1; } }; "
            "field = function () {}; arrow = () => { function inArrow() {} }; }\n"
        ),
    },
    "typescript_heads": {
        "j.ts": (
            "export abstract class Base<T> implements I<T> {\n"
            "  protected constructor(private readonly x: T) {}\n"
            "  public async override run?(): Promise<void>;\n"
            "  static readonly k = 1;\n  declare d: string;\n}\n"
            "export async function* agen<T extends object>(a: T, { b, c }: "
            "{ b: number; c: string } = defaults): AsyncGenerator<T> {}\n"
            "let lazy = async x => x;\nconst typed = <T,>(v: T): T => v;\n"
        ),
        "f.tsx": (
            "/** A component. */\n"
            "export const App = ({ items }: Props) => {\n"
            "  const render = () => <div onClick={() => go()}>"
            "{items.map((i) => <Item key={i} />)}</div>;\n  return render();\n};\n"
            "export default function Page() { return <App items={[]} />; }\n"
            "class Widget extends React.Component { render() { return <span />; } }\n"
        ),
    },
    "object_methods": {
        "o.js": (
            "const api = { list() {}, get: function () {}, put: () => 1 };\n"
            "function make() { return { build() {}, run: function named() {} }; }\n"
            "class Shop { open() { return { serve() {}, keep: function () {} }; } }\n"
            "export default { start() {} };\n"
        ),
    },
    "exported_strings": {
        "x.js": 'export default "./absent";\nfunction kept() {}\n',
        "y.ts": 'export = "./absent";\nfunction kept() {}\n',
        "z.ts": (
            'export * from "./absent";\nexport { a } from "./x";\n'
            'export default "./x";\nfunction kept() {}\n'
        ),
    },
    "mixins": {
        "m.ts": (
            "class Base {}\nfunction Mix(B) { return class extends B {}; }\n"
            "class One extends Mix(Base) {}\n"
            "class Two extends Mix(Mix(Base))<T> implements I {}\n"
            "class Three extends Mix(Base, ns.Other) {}\nclass Four extends Mix() {}\n"
        ),
        "m.js": (
            "class Base {}\nfunction Mix(B) { return class extends B {}; }\n"
            "class One extends Mix(Base) {}\n"
        ),
    },
    "recovered": {
        "c.ts": (
            "function broken( {\n  const x = ;\n}\nclass { m() {} }\n"
            "function ok() {}\nconst = () => 1;\nclass K extends { q() {} }\n"
        ),
        "d.js": (
            b"// caf\xc3\xa9\n/** Doc \xff\xfe. */\nfunction f\xc3\xa9() {}\n"
            b'const s = "\xff";\nfunction g(a\xff) {}\n'
        ),
        "e.ts": codecs.BOM_UTF16_LE
        + (
            "/** Wide. */\nexport function w\u00e9(a: number) {}\nclass Q { m() {} }\n"
        ).encode("utf-16-le"),
        "w.ts": (
            "/** Carriage\r\n * returns. */\r\nexport function cr(a: number) {}\r\n"
            "class R {\r\n  m() {}\r\n}\r\n"
        ),
    },
}


def _typed(value: PropertyValue) -> tuple[str, PropertyValue]:
    # `True == 1` in Python: the type is part of what the row writes.
    return type(value).__name__, value


type _Relationship = tuple[str, str, str, str, str, tuple[tuple[str, int], ...]]


class _CoveredStore(_StatefulIngestor):
    """The graph store, which also keeps, for each node the covered passes
    write, what they wrote, merged as the store merges it, and the load
    calls and prototype links they write."""

    def __init__(self) -> None:
        super().__init__()
        self.covering = False
        self.covered: dict[tuple[str, str], PropertyDict] = {}
        self.relationships: list[_Relationship] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        if self.covering and label in _LABELS:
            node = (str(label), str(properties[cs.KEY_QUALIFIED_NAME]))
            self.covered.setdefault(node, {}).update(properties)
        super().ensure_node_batch(label, properties)

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        if self.covering and rel_type in _COVERED_RELATIONSHIPS:
            self.relationships.append(
                (
                    str(from_spec[0]),
                    str(from_spec[2]),
                    str(rel_type),
                    str(to_spec[0]),
                    str(to_spec[2]),
                    tuple(
                        sorted(
                            (key, value)
                            for key, value in (properties or {}).items()
                            if isinstance(value, int)
                        )
                    ),
                )
            )
        super().ensure_relationship_batch(from_spec, rel_type, to_spec, properties)


class _ClassRecord(NamedTuple):
    """What the class pass read of one class's parents: its label, whether
    they append to a twin's, each parent's name and site, and each parent
    class's name as written, as its resolver was handed it."""

    label: str
    append: bool
    extends: list[tuple[str, tuple[int, int, int, int] | None]]
    implements: list[tuple[str, tuple[int, int, int, int] | None]]
    extends_written: list[str]


type _Sited = list[tuple[str, tuple[int, int, int, int] | None]]


class _ParentRecorder:
    """Each JS/TS class's parents as `create_class_relationships` read them,
    by class, in the order the class pass reads them."""

    def __init__(self) -> None:
        self.classes: dict[str, list[_ClassRecord]] = {}
        self._read: dict[str, _Sited] = {}
        self._heard: list[str] = []
        self._written: dict[str, list[str]] = {}

    def hearing(
        self,
        original: Callable[[str, str, ImportProcessor, Callable[[str, str], str]], str],
    ) -> Callable[[str, str, ImportProcessor, Callable[[str, str], str]], str]:
        """`resolve_js_ts_parent_class`, noting each name it is handed."""

        def run(
            parent_name: str,
            module_qn: str,
            import_processor: ImportProcessor,
            resolve_to_qn: Callable[[str, str], str],
        ) -> str:
            self._heard.append(parent_name)
            return original(parent_name, module_qn, import_processor, resolve_to_qn)

        return run

    def keep(self, kind: str) -> Callable[[_Sited], None]:
        def keeping(found: _Sited) -> None:
            self._read[kind] = found
            self._written[kind], self._heard = self._heard, []

        return keeping

    def recording[**P](self, original: Callable[P, None]) -> Callable[P, None]:
        """`create_class_relationships`, recording what it read of a JS/TS
        class and whether the class's parents append to its twin's."""
        signature = inspect.signature(original)

        def run(*args: P.args, **kwargs: P.kwargs) -> None:
            bound = signature.bind(*args, **kwargs).arguments
            class_qn = bound["class_qn"]
            registry = bound["function_registry"]
            append = registry.type_kind(class_qn) != registry.get(class_qn)
            self._read = {}
            self._heard, self._written = [], {}
            original(*args, **kwargs)
            if bound["language"] in cs.JS_TS_LANGUAGES:
                self.classes.setdefault(class_qn, []).append(
                    _ClassRecord(
                        str(bound["node_type"]),
                        append,
                        self._read.get(_EXTENDS, []),
                        self._read.get(_IMPLEMENTS, []),
                        self._written.get(_EXTENDS, []),
                    )
                )

        return run

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        for name, kind in (
            ("extract_parent_classes_with_sites", _EXTENDS),
            ("extract_implemented_interfaces_with_sites", _IMPLEMENTS),
        ):
            patch.setattr(
                parent_extraction,
                name,
                _keeping(getattr(parent_extraction, name), self.keep(kind)),
            )
        patch.setattr(
            parent_extraction,
            "resolve_js_ts_parent_class",
            self.hearing(parent_extraction.resolve_js_ts_parent_class),
        )
        patch.setattr(
            relationships,
            "create_class_relationships",
            self.recording(relationships.create_class_relationships),
        )


_EXTENDS = "extends"
_IMPLEMENTS = "implements"


def _keeping[**P, R](
    original: Callable[P, R], keep: Callable[[R], None]
) -> Callable[P, R]:
    """`original`, handing what it returns to `keep`."""

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        found = original(*args, **kwargs)
        keep(found)
        return found

    return run


def _marking[**P, R](store: _CoveredStore, original: Callable[P, R]) -> Callable[P, R]:
    """`original`, marking what it writes as the covered passes'."""

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        store.covering = True
        try:
            return original(*args, **kwargs)
        finally:
            store.covering = False

    return run


class _ImportRecorder:
    """Each JS/TS module's import tables as `parse_imports` left them, and
    the IMPORTS edges the missing patterns deferred after it."""

    def __init__(self) -> None:
        self.tables: dict[str, JsTsImports] = {}
        self.missing: dict[str, list[str]] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        parse = ImportProcessor.parse_imports
        missing = DefinitionProcessor._ingest_missing_import_patterns

        def parse_imports(
            processor: ImportProcessor,
            root_node: Node,
            module_qn: str,
            language: cs.SupportedLanguage,
            queries: Mapping[cs.SupportedLanguage, LanguageQueries],
            pre_captures: dict[str, list[Node]] | None = None,
            *,
            defer_edges: bool = True,
        ) -> None:
            parse(
                processor,
                root_node,
                module_qn,
                language,
                queries,
                pre_captures,
                defer_edges=defer_edges,
            )
            if language in cs.JS_TS_LANGUAGES:
                self.tables[module_qn] = _tables_of(processor, module_qn)

        def ingest_missing(
            processor: DefinitionProcessor,
            root_node: Node,
            module_qn: str,
            language: cs.SupportedLanguage,
            queries: Mapping[cs.SupportedLanguage, LanguageQueries],
        ) -> None:
            edges = processor.import_processor.deferred_import_edges
            before = len(edges)
            missing(processor, root_node, module_qn, language, queries)
            self.missing[module_qn] = [edge.full_name for edge in edges[before:]]

        patch.setattr(ImportProcessor, "parse_imports", parse_imports)
        patch.setattr(
            DefinitionProcessor, "_ingest_missing_import_patterns", ingest_missing
        )


def _tables_of(processor: ImportProcessor, module_qn: str) -> JsTsImports:
    return JsTsImports(
        dict(processor.import_mapping.get(module_qn, {})),
        {
            local: dict(site)
            for local, site in processor._import_sites.get(module_qn, {}).items()
        },
        frozenset(processor.js_ts_bare_imports.get(module_qn, ())),
        frozenset(processor.js_ts_package_imports.get(module_qn, ())),
        [
            (target, dict(site))
            for target, site in processor._js_side_effect_imports.get(module_qn, [])
        ],
        sorted(processor.unresolved_specifiers.get(module_qn, ())),
        [],
    )


@contextmanager
def _covering(
    store: _CoveredStore, parents: _ParentRecorder, imports: _ImportRecorder
) -> Generator[None]:
    """Mark what the covered passes write, and record what the class pass
    reads of each class's parents and the imports pass leaves, while the
    block runs."""
    with pytest.MonkeyPatch.context() as patch:
        for name in _COVERED_PASSES:
            patch.setattr(
                DefinitionProcessor,
                name,
                _marking(store, getattr(DefinitionProcessor, name)),
            )
        parents.patch(patch)
        imports.patch(patch)
        yield


def _is_js_ts(props: Mapping[str, PropertyValue]) -> bool:
    return str(props.get(cs.KEY_PATH, "")).endswith(_JS_TS_SUFFIXES)


class Read:
    """A repository Python indexed, with JS/TS on Python: what its covered
    passes wrote on each JS/TS node, what the whole run left there, and the
    files the engine reads, in the order the run parsed them, under the
    module names it gave them."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        store = _CoveredStore()
        recorder = _ParentRecorder()
        imported = _ImportRecorder()
        updater = GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=scratch / "state",
            index_engine=parse_index_engine(L.PYTHON),
        )
        with _covering(store, recorder, imported):
            updater.run(force=True)
        self.python = {
            node: props for node, props in store.covered.items() if _is_js_ts(props)
        }
        self.relationships = sorted(store.relationships)
        self.class_parents = recorder.classes
        self.import_processor = updater.factory.import_processor
        self.direct_exports = dict(self.import_processor.commonjs_direct_exports)
        self.default_exports = dict(self.import_processor.esm_default_exports)
        self.imports = {
            module_qn: tables._replace(missing=imported.missing.get(module_qn, []))
            for module_qn, tables in imported.tables.items()
        }
        self.final = {
            (label, str(props[cs.KEY_QUALIFIED_NAME])): props
            for (label, _uid), props in store.nodes.items()
            if (label, str(props.get(cs.KEY_QUALIFIED_NAME))) in self.python
        }
        modules = {
            path: module_qn
            for module_qn, path in updater.factory.definition_processor.module_qn_to_file_path.items()
        }
        self.claims = [
            JsTsClaim(
                cached_relative_path(path, repo).as_posix(), language, modules[path]
            )
            for path, language in updater._parsed_files
            if language in cs.JS_TS_LANGUAGES and path in modules
        ]
        self.repo = repo

    def files(self) -> list[JsTsDefinitionFile | None]:
        return js_ts_engine.js_ts_read(self.repo, self.claims, self.import_processor)

    def engine(self) -> dict[tuple[str, str], PropertyDict]:
        return {
            (str(row.label), row.qualified_name): row.properties
            for file in self.files()
            if file is not None
            for row in file.rows
        }

    def modules(self) -> list[tuple[str, JsTsDefinitionFile]]:
        """Each file the engine read, with the module it read it as."""
        return [
            (claim.module_qn, file)
            for claim, file in zip(self.claims, self.files(), strict=True)
            if file is not None
        ]


def _differences(
    python: Mapping[tuple[str, str], PropertyDict],
    engine: Mapping[tuple[str, str], PropertyDict],
) -> list[str]:
    differences = [f"-{node}" for node in sorted(set(python) - set(engine))]
    differences += [f"+{node}" for node in sorted(set(engine) - set(python))]
    for node in sorted(set(python) & set(engine)):
        written, read = python[node], engine[node]
        if carried := set(read) & _RUN_KEYS:
            differences.append(f"{node} carries the run's {sorted(carried)}")
        for key in sorted((set(written) | set(read)) - _RUN_KEYS):
            expected = _typed(written.get(key, _ABSENT))
            found = _typed(read.get(key, _ABSENT))
            if expected != found:
                differences.append(f"{node} {key}: - {expected!r} + {found!r}")
    return differences


def _table_differences(read: Read) -> list[str]:
    """The module extras' tables and the class pass's parents, the engine's
    against what Python's run recorded."""
    modules = read.modules()
    differences: list[str] = []
    for name, python, engine in (
        (
            "direct export",
            read.direct_exports,
            {
                module_qn: file.extras.direct_export
                for module_qn, file in modules
                if file.extras.direct_export is not None
            },
        ),
        (
            "default export",
            read.default_exports,
            {
                module_qn: file.extras.default_export
                for module_qn, file in modules
                if file.extras.default_export is not None
            },
        ),
    ):
        js_ts = {module_qn for module_qn, _ in modules}
        python = {key: value for key, value in python.items() if key in js_ts}
        differences += [
            f"{name} of {module_qn}: - {python.get(module_qn)!r} + {engine.get(module_qn)!r}"
            for module_qn in sorted(set(python) | set(engine))
            if python.get(module_qn) != engine.get(module_qn)
        ]
    relationships = sorted(_engine_relationships(modules))
    if relationships != read.relationships:
        missing = sorted(set(read.relationships) - set(relationships))
        extra = sorted(set(relationships) - set(read.relationships))
        differences += [f"- {row}" for row in missing] + [f"+ {row}" for row in extra]
    return differences + _parent_differences(read, modules)


def _engine_relationships(
    modules: list[tuple[str, JsTsDefinitionFile]],
) -> Iterator[_Relationship]:
    for module_qn, file in modules:
        for label, qualified_name in file.extras.load_calls:
            yield (
                str(cs.NodeLabel.MODULE),
                module_qn,
                str(cs.RelationshipType.CALLS),
                label,
                qualified_name,
                (),
            )
        for link in file.extras.prototype_links:
            line, col, end_line, end_col = link.site
            yield (
                str(cs.NodeLabel.FUNCTION),
                link.child,
                str(cs.RelationshipType.INHERITS),
                str(cs.NodeLabel.FUNCTION),
                link.parent,
                (
                    (cs.KEY_COL, col),
                    (cs.KEY_END_COL, end_col),
                    (cs.KEY_END_LINE, end_line),
                    (cs.KEY_LINE, line),
                ),
            )


def _parent_differences(
    read: Read, modules: list[tuple[str, JsTsDefinitionFile]]
) -> list[str]:
    """Each class's parents, read in the class pass's order: the label, the
    append rule, where each parent is written, and, for one the module's
    imports bind, what Python resolved it to; any other the class pass
    resolved against the registry as the walk stood, which the fold does."""
    engine: dict[str, list[tuple[JsTsClassParents, Mapping[str, str]]]] = {}
    for module_qn, file in modules:
        tables = read.imports.get(module_qn)
        bound = {} if tables is None else tables.mapping
        for found in file.classes:
            engine.setdefault(found.qualified_name, []).append((found, bound))
    differences = []
    for class_qn in sorted(set(read.class_parents) | set(engine)):
        python = read.class_parents.get(class_qn, [])
        ours = engine.get(class_qn, [])
        theirs: list[_ClassRecord | None] = [*python, *[None] * len(ours)]
        if [_python_parents(found) for found in python] != [
            _engine_parents(found, bound, their)
            for (found, bound), their in zip(ours, theirs)
        ]:
            read_parents = [found for found, _bound in ours]
            differences.append(
                f"parents of {class_qn}: - {python!r} + {read_parents!r}"
            )
    return differences


type _Site = tuple[int, int, int, int] | None
type _Resolved = list[tuple[str | None, _Site]]
type _Parents = tuple[str, bool, _Resolved, _Resolved]


def _python_parents(found: _ClassRecord) -> _Parents:
    return (
        found.label,
        found.append,
        [(qn, site) for qn, site in found.extends],
        [(qn, site) for qn, site in found.implements],
    )


def _resolved(
    parents: Sequence[JsTsParentRef],
    bound: Mapping[str, str],
    theirs: _Sited,
    written: Sequence[str] = (),
) -> _Resolved:
    """The engine's parents with what the imports bind them to, and, for
    one they do not bind (`bound`, the module's import map), the name
    Python resolved, which only the fold can check. One they bind carries
    its target itself, so a read that lost it differs. So does an unbound
    one the engine spells otherwise than Python's resolver was handed it
    (`written`, as the class pass met them): `React` read for
    `React.Component` would resolve as Python's does only by chance (#3990
    review)."""
    names: list[str | None] = [qn for qn, _site in theirs] + [None] * len(parents)
    spelled: list[str | None] = [*written] + [None] * len(parents)
    return [
        (
            _unbound(parent, name, spelling)
            if parent.imported is None and parent.written not in bound
            else parent.imported,
            parent.site,
        )
        for parent, name, spelling in zip(parents, names, spelled)
    ]


def _unbound(
    parent: JsTsParentRef, name: str | None, spelling: str | None
) -> str | None:
    if spelling is None or parent.written == spelling:
        return name
    return f"{parent.written!r}, which Python read as {spelling!r}"


def _engine_parents(
    found: JsTsClassParents, bound: Mapping[str, str], python: _ClassRecord | None
) -> _Parents:
    return (
        found.label,
        found.append,
        _resolved(
            found.extends,
            bound,
            python.extends if python else [],
            python.extends_written if python else [],
        ),
        _resolved(found.implements, bound, python.implements if python else []),
    )


def _import_differences(read: Read) -> list[str]:
    """Each module's import tables, the engine's (its read, resolved through
    Python's import processor) against what Python's imports pass left."""
    differences: list[str] = []
    for module_qn, file in read.modules():
        python = read.imports.get(module_qn)
        engine = file.imports
        if python is None or engine is None:
            differences.append(f"imports of {module_qn}: - {python!r} + {engine!r}")
            continue
        for field in JsTsImports._fields:
            expected, found = getattr(python, field), getattr(engine, field)
            if expected != found:
                differences.append(
                    f"{field} of {module_qn}: - {expected!r} + {found!r}"
                )
    return differences


def _assert_same(read: Read) -> int:
    engine = read.engine()
    differences = (
        _differences(read.python, engine)
        + _table_differences(read)
        + _import_differences(read)
    )
    assert not differences, (
        f"{len(differences)} differences, - Python's, + the engine's:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return len(engine)


def _repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_bytes(data.encode(cs.ENCODING_UTF8))
    return root


def _corpus_files(rng: random.Random) -> Iterator[tuple[str, str]]:
    for index, (extension, text) in enumerate(written_snippets()):
        yield f"s{index:04d}/s{extension}", text
    for index, (extension, text) in enumerate(
        generated_definition_sources(rng, _GENERATED)
    ):
        yield f"g{index:04d}/g{extension}", text


class TestTheEnginesDefinitionsArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", CORNERS[corner])

        assert _assert_same(Read(repo, tmp_path)) > len(CORNERS[corner])

    def test_a_parent_the_imports_bind_carries_their_target(
        self, tmp_path: Path
    ) -> None:
        repo = _repo(
            tmp_path / "repo",
            {
                "base.ts": "export class Base {}\n",
                "child.ts": (
                    "import { Base } from './base';\nclass Child extends Base {}\n"
                ),
            },
        )
        child, target = f"{_PROJECT}.child.Child", f"{_PROJECT}.base.Base"

        read = Read(repo, tmp_path)

        python = read.class_parents[child][0]
        engine = next(
            parents
            for _module_qn, file in read.modules()
            for parents in file.classes
            if parents.qualified_name == child
        )
        bound = read.imports[f"{_PROJECT}.child"].mapping
        assert bound == {"Base": target}
        assert [qn for qn, _site in python.extends] == [target]
        assert [parent.imported for parent in engine.extends] == [target]
        # A read that lost the target differs; Python's name stands in only
        # for a parent no import binds.
        lost = [parent._replace(imported=None) for parent in engine.extends]
        assert _resolved(lost, bound, python.extends) != python.extends
        assert _resolved(lost, {}, python.extends) == python.extends
        assert _assert_same(read) > 2

    def test_an_unbound_parent_carries_its_written_spelling(
        self, tmp_path: Path
    ) -> None:
        # No import binds `React`, so the comparison takes Python's resolved
        # name; the engine's spelling must still be the one Python's resolver
        # was handed, or `React` read for `React.Component` would pass
        # (#3990 review).
        repo = _repo(
            tmp_path / "repo", {"w.ts": "class Widget extends React.Component {}\n"}
        )
        widget = f"{_PROJECT}.w.Widget"

        read = Read(repo, tmp_path)

        python = read.class_parents[widget][0]
        engine = next(
            parents
            for _module_qn, file in read.modules()
            for parents in file.classes
            if parents.qualified_name == widget
        )
        assert python.extends_written == ["React.Component"]
        assert [parent.written for parent in engine.extends] == ["React.Component"]
        right = _resolved(engine.extends, {}, python.extends, python.extends_written)
        short = [parent._replace(written="React") for parent in engine.extends]
        wrong = _resolved(short, {}, python.extends, python.extends_written)
        assert right == python.extends
        assert wrong != python.extends

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        snippets = written_snippets()
        repo = _repo(
            tmp_path / "repo",
            {
                f"s{index:04d}/s{extension}": text
                for index, (extension, text) in enumerate(snippets)
            },
        )

        rows = _assert_same(Read(repo, tmp_path))

        # The corpus must not shrink unnoticed. #3958's consolidation of the
        # suite left 1,026 sources and 5,349 rows; the floors sit some 13%
        # under them.
        assert len(snippets) > 900
        assert rows > 4500

    def test_on_generated_files(self, tmp_path: Path) -> None:
        rng = random.Random(_SEED)
        repo = _repo(
            tmp_path / "repo",
            {
                f"g{index:04d}/g{extension}": text
                for index, (extension, text) in enumerate(
                    generated_definition_sources(rng, _GENERATED)
                )
            },
        )

        assert _assert_same(Read(repo, tmp_path)) > 2000


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Read:
    root = tmp_path_factory.mktemp("js_ts_props")
    rng = random.Random(_SEED)
    files: dict[str, str | bytes] = dict(_corpus_files(rng))
    files.update(
        (f"c_{corner}/{rel}", data)
        for corner, corner_files in CORNERS.items()
        for rel, data in corner_files.items()
    )
    return Read(_repo(root / "repo", files), root)


def _files_on(read: Read, threads: int) -> list[JsTsDefinitionFile | None]:
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        return read.files()


class TestTheReadIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, corpus: Read) -> None:
        one = _files_on(corpus, 1)

        # 7,784 rows since #3958's consolidation of the suite.
        assert sum(len(file.rows) for file in one if file is not None) > 6800
        assert _files_on(corpus, 2) == one
        assert _files_on(corpus, 0) == one

    def test_each_file_carries_the_md5_of_the_bytes_read(self, corpus: Read) -> None:
        for claim, file in zip(corpus.claims, corpus.files(), strict=True):
            assert file is not None
            data = (corpus.repo / claim.path).read_bytes()
            assert (file.path, file.digest) == (
                claim.path,
                hashlib.md5(data, usedforsecurity=False).hexdigest(),
            )

    def test_a_file_that_cannot_be_read_reads_as_none(self, tmp_path: Path) -> None:
        repo = _repo(tmp_path / "repo", {"a.ts": "function f() {}\n"})
        claims = [
            JsTsClaim("a.ts", L.TS, f"{_PROJECT}.a"),
            JsTsClaim("gone.ts", L.TS, f"{_PROJECT}.gone"),
            JsTsClaim("a.ts", L.PYTHON, f"{_PROJECT}.a"),
        ]

        found = js_ts_engine.js_ts_read(repo, claims)

        assert [file is None for file in found] == [False, True, True]

    def test_later_passes_rewrite_only_what_the_next_slice_moves(
        self, corpus: Read
    ) -> None:
        # No pass after the covered ones writes again on a node they wrote:
        # the direct export's `is_exported`, the last such write, is the
        # module extras' own.
        rewritten = {
            (node, key)
            for node, written in corpus.python.items()
            for key, value in corpus.final[node].items()
            if key in written and _typed(written[key]) != _typed(value)
        }

        assert not rewritten


class TestTheRulesAreTheSameText:
    def test_the_modifiers_queries_are_the_ones_python_compiles(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine")
        _names, highlights = made.JS_TS_DEFINITION_NAMES
        # Python reads the modifiers from each grammar's own query file,
        # which a base install (no `treesitter-full` extra) does not ship:
        # there Python parses no JS/TS file, so it has no modifiers to hold
        # the engine's to.
        parsers, _queries = parser_loader.load_parsers()
        if any(language not in parsers for language in (L.JS, L.TS, L.TSX)):
            pytest.skip("the JS/TS grammars are not installed")

        assert dict(highlights) == {
            language: parser_loader._highlights_source(language)
            for language in (L.JS, L.TS, L.TSX)
        }

    def test_the_queries_are_the_ones_python_runs(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_QUERIES"):
            pytest.skip("the extension lacks the JS/TS engine's queries")
        texts = dict(made.JS_TS_QUERIES)
        imports = texts.pop("imports")
        spec = LANGUAGE_SPECS[L.TS]
        inlined_literals = _python_js_ts_query_literals()

        for name, text in texts.items():
            if hasattr(cs, name):
                assert text == getattr(cs, name)
            else:
                assert text in inlined_literals
        assert imports == parser_loader._build_query_pattern(
            spec.import_node_types, cs.CAPTURE_IMPORT
        )
        assert spec.import_node_types == LANGUAGE_SPECS[L.JS].import_node_types

    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_DEFINITION_NAMES"):
            pytest.skip("the extension lacks the JS/TS engine")
        names, _highlights = made.JS_TS_DEFINITION_NAMES

        assert dict(names) == {name: getattr(cs, name) for name, _value in names}

    def test_every_node_kind_and_field_ast_js_names_is_the_engines(self) -> None:
        # Each value `constants/ast_js.py` names that a JS/TS grammar has as
        # a named node kind or a field, and each `TS_` one it has as a
        # token, is one of the engine's constants.
        made = engine_frame.engine()
        if made is None or not hasattr(made, "JS_TS_NODE_KINDS"):
            pytest.skip("the extension lacks the JS/TS engine")
        javascript = pytest.importorskip("tree_sitter_javascript")
        typescript = pytest.importorskip("tree_sitter_typescript")
        grammars = [
            Language(javascript.language()),
            Language(typescript.language_typescript()),
            Language(typescript.language_tsx()),
        ]
        kinds, tokens, fields = set(), set(), set()
        for name in _module_names():
            for value in _string_values(name):
                if any(grammar.id_for_node_kind(value, True) for grammar in grammars):
                    kinds.add(value)
                elif name.startswith("TS_") and any(
                    grammar.id_for_node_kind(value, False) for grammar in grammars
                ):
                    tokens.add(value)
                if any(grammar.field_id_for_name(value) for grammar in grammars):
                    fields.add(value)

        assert len(kinds) > 80
        assert tokens
        assert len(fields) > 10
        assert kinds <= set(made.JS_TS_NODE_KINDS)
        assert tokens <= set(made.JS_TS_TOKENS)
        assert fields <= set(made.JS_TS_FIELDS)


def _module_names() -> list[str]:
    """The names `constants/ast_js.py` assigns, its imports left out."""
    tree = ast.parse(Path(ast_js.__file__).read_text(encoding=cs.ENCODING_UTF8))
    return [
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    ]


def _python_js_ts_query_literals() -> set[str]:
    """String literals in the JS/TS parser modules holding inlined queries."""
    modules = (ingest, module_system, import_processor)
    literals: set[str] = set()
    for module in modules:
        tree = ast.parse(Path(module.__file__).read_text(encoding=cs.ENCODING_UTF8))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.add(node.value)
    return literals


def _string_values(name: str) -> list[str]:
    """The strings `ast_js` binds `name` to: itself, or a collection's."""
    value = getattr(ast_js, name)
    if isinstance(value, str):
        return [value]
    if isinstance(value, frozenset | set | tuple | list):
        return [item for item in value if isinstance(item, str)]
    return []


def _index(
    repo: Path, scratch: Path, selection: str
) -> tuple[GraphUpdater, _StatefulIngestor]:
    parsers, queries = load_parsers()
    if not cs.JS_TS_LANGUAGES <= set(parsers):
        pytest.skip("the JS/TS parsers are not available")
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_PROJECT,
        skip_embeddings=True,
        state_dir=scratch,
        index_engine=parse_index_engine(selection),
    )
    updater.run(force=True)
    return updater, store


def _nodes(store: _StatefulIngestor) -> dict[tuple[str, str], PropertyDict]:
    """The store's nodes but the time each run synced at."""
    return {
        (label, str(uid)): {
            key: value for key, value in props.items() if key != cs.KEY_LAST_SYNCED_AT
        }
        for (label, uid), props in store.nodes.items()
    }


class TestThePreviewReadsBesidePass2:
    def test_a_run_under_the_preview_keeps_the_engines_read_and_writes_pythons(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = {
            f"c_{corner}/{rel}": data
            for corner, corner_files in CORNERS.items()
            for rel, data in corner_files.items()
        }
        repo = _repo(tmp_path / "repo", files)
        python_run, python_store = _index(repo, tmp_path / "python", L.PYTHON)
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        preview_run, preview_store = _index(repo, tmp_path / "preview", selection)

        assert python_run.js_ts_engine_files is None
        read = preview_run.js_ts_engine_files
        assert read is not None
        assert len(read) == len(files)
        assert all(file is not None for file in read)
        assert _nodes(preview_store) == _nodes(python_store)
        assert preview_store.edge_props == python_store.edge_props
        assert preview_store.keyed_edges == python_store.keyed_edges

    def test_a_file_made_before_the_read_leaves_pythons_resolution_as_it_was(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `./fmt.js` names no file when pass 2 reads it, only `fmt/index.js`,
        # and the import pass marks it so. A `fmt.js` made before the
        # engine's read resolves the specifier again must leave the mark,
        # and what call resolution makes of it, as Python's run left them.
        repo = _repo(
            tmp_path / "repo",
            {
                "fmt/index.js": "export function trim(s) { return s.trim(); }\n",
                "a.js": (
                    "import { trim } from './fmt.js';\n"
                    "export function run(s) { return trim(s); }\n"
                ),
            },
        )
        made = repo / "fmt.js"
        hand_back = GraphUpdater._hand_back_go_index

        def making(updater: GraphUpdater) -> None:
            made.write_bytes(b"export const other = 1;\n")
            hand_back(updater)

        monkeypatch.setattr(GraphUpdater, "_hand_back_go_index", making)
        python_run, python_store = _index(repo, tmp_path / "python", L.PYTHON)
        made.unlink()
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        preview_run, preview_store = _index(repo, tmp_path / "preview", selection)

        assert preview_run.js_ts_engine_files is not None
        missing = {f"{_PROJECT}.fmt"}
        assert python_run.factory.import_processor._js_missing_file_modules == missing
        assert preview_run.factory.import_processor._js_missing_file_modules == missing
        assert _nodes(preview_store) == _nodes(python_store)
        assert preview_store.edge_props == python_store.edge_props
        assert preview_store.keyed_edges == python_store.keyed_edges

    def test_a_reingest_reads_the_files_it_re_parses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A retained updater keeps every file an earlier run parsed in
        # `_parsed_files`; a one-file re-ingest hands the engine that file,
        # not the repository again (#3989 review).
        repo = _repo(
            tmp_path / "repo",
            {
                "a.js": "export function a() {}\n",
                "b.js": "export function b() {}\n",
                "c.ts": "export const c = 1;\n",
            },
        )
        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )
        updater, _store = _index(repo, tmp_path / "state", selection)
        assert updater.js_ts_engine_files is not None
        assert len(updater.js_ts_engine_files) == 3
        read = js_ts_engine.js_ts_read
        claimed: list[list[str]] = []

        def spy(
            repo_path: Path,
            claims: Sequence[JsTsClaim],
            imports: ImportProcessor | None = None,
        ) -> list[JsTsDefinitionFile | None]:
            claimed.append(sorted(claim.path for claim in claims))
            return read(repo_path, claims, imports)

        monkeypatch.setattr(js_ts_engine, "js_ts_read", spy)
        (repo / "a.js").write_text(
            "export function a() { return 1; }\n", encoding="utf-8"
        )

        updater.reingest([repo / "a.js"])

        # Under `--engine-mode both` a fresh replica re-ingests the same file
        # for the comparison, so the engine may be asked more than once, each
        # time for that file alone.
        assert claimed
        assert all(paths == ["a.js"] for paths in claimed), claimed
        files = updater.js_ts_engine_files
        assert files is not None
        assert [file.path for file in files if file is not None] == ["a.js"]

    def test_a_workspace_miss_the_preview_meets_is_not_kept(
        self, tmp_path: Path, no_engine_preview: None
    ) -> None:
        # The preview reads files after pass 2 did, so it can look up a
        # workspace specifier pass 2 never met. Its miss must not stay in the
        # import pass's cache: once the file is made, the next run of the
        # same updater binds the name to it (#3990 review).
        repo = _repo(
            tmp_path / "repo",
            {
                "packages/pkg/package.json": '{"name": "@demo/pkg"}',
                "packages/pkg/index.js": "export const index = 1;\n",
                "app.js": "export const app = 1;\n",
            },
        )
        updater, _store = _index(repo, tmp_path / "state", L.PYTHON)
        imports = updater.factory.import_processor
        importer = f"{_PROJECT}.app"

        [(preview_target, _package, _missing)] = js_ts_engine._resolve(
            imports, [(importer, "@demo/pkg/sub", False)]
        )
        (repo / "packages/pkg/sub.js").write_text(
            "export const x = 1;\n", encoding="utf-8"
        )
        target = imports._resolve_js_import_target("@demo/pkg/sub", importer)

        assert preview_target == "@demo.pkg.sub"
        assert target.module_qn == f"{_PROJECT}.packages.pkg.sub"

    def test_a_run_without_it_reads_nothing(
        self, tmp_path: Path, no_engine_preview: None
    ) -> None:
        repo = _repo(tmp_path / "repo", CORNERS["declarations"])
        selection = ",".join(
            f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES)
        )

        updater, _store = _index(repo, tmp_path / "state", selection)

        assert updater.js_ts_engine_files is None
