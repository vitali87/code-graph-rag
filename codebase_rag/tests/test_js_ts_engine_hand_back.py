"""What a run's own tables hold of JavaScript, TypeScript and TSX once the
Rust engine reads the files and Python's pass 2 parses none
(`js_ts_hand_back.py`, docs/reports/PHASE4_JSTS.md, steps 4d and 8c).

The rows the engine writes are held to Python's in
`test_js_ts_engine_definition_rows.py`, the lists the passes after stage 6
read in `test_js_ts_engine_definition_facts.py` and the calls in
`test_js_ts_engine_call_pass.py`. These tests hold the rest: every table of
the run's registry, its definition processor and its import processor, as
stage 6 leaves them, is the one the same run on Python leaves, on the corners
of each rule, on generated files, on every snippet the tests write, and
beside files of other languages that take the names a JS/TS file would.
They hold too that a definition the fold names otherwise than the file's
place in pass 2 did takes its place in all of them, and that a run parses and
re-reads no more than it has to.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence, Set
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import exceptions as ex
from codebase_rag import js_ts_engine, js_ts_hand_back
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import needs_binding_permissions
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.js_ts_calls_harness import SELECTION, written_repo
from codebase_rag.tests.js_ts_engine_corpus import (
    generated_definition_sources,
    written_snippets,
)
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
    _assert_same,
)
from codebase_rag.tests.test_js_ts_engine_definition_props import CORNERS, FOLD_CORNERS
from codebase_rag.tests.test_js_ts_engine_exports import REPOSITORIES
from codebase_rag.types_defs import (
    EngineDefinition,
    GoFileProps,
    JsTsFileRows,
    JsTsIndexParts,
    NodeType,
    PropertyDict,
    PropertyValue,
    ResultRow,
)
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "demo"
_PYTHON = cs.IndexEngine.PYTHON.value
_SEED = 4801
_GENERATED = 200


def _notebook(language: str, *cells: str) -> str:
    return json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": cell,
                    "metadata": {},
                    "outputs": [],
                    "execution_count": None,
                }
                for cell in cells
            ],
            "metadata": {"kernelspec": {"language": language, "name": language}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )


_TWO_FUNCTIONS_AND_A_CLASS = (
    "export function f() { return g(); }\nfunction g() {}\nexport class C { m() {} }\n"
)
# Files of other languages under the name a JS/TS file has, which move its
# module or a definition of it.
SHARED_NAMES: dict[str, dict[str, str]] = {
    "a_python_module": {
        "p/a.js": _TWO_FUNCTIONS_AND_A_CLASS,
        "p/a.py": "def f():\n    pass\n\n\nclass C:\n    def m(self):\n        pass\n",
        "p/a.ts": "export function f() {}\n",
        "p/user.js": "import { f } from './a.js';\nexport const run = () => f();\n",
    },
    "a_python_notebook": {
        "p/a.ipynb": _notebook(
            "python", "def f():\n    return 1\n", "class C:\n    def m(self): pass\n"
        ),
        "p/a.js": _TWO_FUNCTIONS_AND_A_CLASS,
        "p/b.js": "import { f } from './a';\nexport function r() { f(); }\n",
    },
    "a_notebook_no_grammar_reads": {
        "p/a.ipynb": _notebook("R", "f <- 1"),
        "p/a.js": _TWO_FUNCTIONS_AND_A_CLASS,
    },
    "a_go_file": {
        "go.mod": "module example.com/x\n\ngo 1.22\n",
        "p/a.go": "package p\n\nfunc F() {}\n\nfunc G() {}\n",
        "p/a.js": "export function F() {}\nexport function G() { F(); }\n",
    },
    # The module `p.a.b` takes the name of the class `b` of `p/a.js`, and
    # with it the names under the class.
    "a_module_named_as_a_class": {
        "p/a.js": "export class b { c() { function d() {} } }\n",
        "p/a/b.js": "export function c() {}\n",
        "p/a/b.py": "def c():\n    def d():\n        pass\n",
        "p/a/b/c.py": "def d():\n    pass\n",
    },
    "types_and_values_of_one_name": {
        "a.py": "class X:\n    pass\n\n\nclass Y:\n    pass\n",
        "a.ts": (
            "export class X {}\nexport interface X { a: number }\n"
            "export type Y = X;\nexport const Y = () => 1;\n"
            "function f() {}\nfunction f() {}\n"
        ),
    },
    # Indexed by the interpreter their first line names, and JS/TS classes
    # whose bases a script and a notebook of Python declare.
    "scripts_without_an_extension": {
        "p/a.js": _TWO_FUNCTIONS_AND_A_CLASS,
        "p/tool": (
            "#!/usr/bin/env node\nconst { f, C } = require('./a');\n"
            "class Mine extends C { m() { super.m(); } }\n"
            "class InScript extends Shared {}\nclass InBook extends Booked {}\n"
            "function go() { f(); new Mine().m(); }\n"
        ),
        "p/run": "#!/usr/bin/env python3\nclass Shared:\n    def m(self): pass\n",
        "p/n.ipynb": _notebook("python", "class Booked:\n    def m(self): pass\n"),
    },
}
_REPOSITORIES: dict[str, Mapping[str, str | bytes]] = {
    **{f"corner_{name}": files for name, files in CORNERS.items()},
    **{f"fold_{name}": files for name, files in FOLD_CORNERS.items()},
    **{
        f"exports_{name}": files
        for name, files in REPOSITORIES.items()
        if not name.startswith("fold_")
    },
    **{f"shared_{name}": files for name, files in SHARED_NAMES.items()},
}
# What a parse no run is to make raises.
_PARSED = "a JS/TS file was parsed"
# What a run on Python fills as it parses a file or resolves an import, and
# what it works out again, when it is asked, from a table held here.
_CACHES = frozenset(
    {
        "_ending_with_cache",
        "_ending_with_tails",
        "_func_class_captures_cache",
        "_js_workspace_manifests",
        "_js_workspace_packages",
        "_tsconfig_rules",
    }
)

type _Table = dict[object, _Table] | list[_Table] | Set[object] | object
type _Tables = dict[str, _Table]


def _copied(table: _Table) -> _Table:
    match table:
        case dict():
            # A set that lost its last entry reads as one never made.
            return {
                key: _copied(value)
                for key, value in table.items()
                if value or not isinstance(value, set)
            }
        case list():
            return [_copied(value) for value in table]
        case set() | frozenset():
            return frozenset(table)
        case _:
            return table


def _attributes(owner: object) -> dict[str, object]:
    slots = {
        name: getattr(owner, name)
        for kind in type(owner).__mro__
        for name in getattr(kind, "__slots__", ())
        if hasattr(owner, name)
    }
    return {**slots, **getattr(owner, "__dict__", {})}


def _tables(updater: GraphUpdater) -> _Tables:
    """A copy of every table of the run's registry, its processors and the
    TypeScript compiler's answers, by the name of each."""
    imports = updater.factory.import_processor
    owners = (
        updater.function_registry,
        updater.factory.definition_processor,
        imports,
        imports.ts_bindings,
    )
    return {
        f"{type(owner).__name__}.{name}": _copied(table)
        for owner in owners
        for name, table in _attributes(owner).items()
        if name not in _CACHES and isinstance(table, dict | list | set | frozenset)
    }


class Run:
    """A repository indexed afresh, then synced as the test edits it, with
    the tables of its last run as stage 6 left them."""

    def __init__(
        self,
        repo: Path,
        scratch: Path,
        spec: str,
        before: Callable[[GraphUpdater], None] | None = None,
    ) -> None:
        self.repo = repo
        self.state = scratch / "state"
        self.spec = spec
        self.store = _StatefulIngestor()
        self.updater = self._new()
        self.tables: _Tables = {}
        self.index(before, force=True)

    def _new(self) -> GraphUpdater:
        parsers, queries = load_parsers()
        if not cs.JS_TS_LANGUAGES <= set(parsers):
            pytest.skip("the JS/TS parsers are not available")
        return GraphUpdater(
            ingestor=self.store,
            repo_path=self.repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=self.state,
            index_engine=parse_index_engine(self.spec),
        )

    def index(
        self,
        before: Callable[[GraphUpdater], None] | None = None,
        force: bool = False,
    ) -> None:
        """Index the repository, `before` called ahead of the hand-back."""
        # `--engine-mode both` indexes the repository twice more inside the
        # run, with updaters of its own.
        resolve = GraphUpdater._resolve_deferred_definitions
        hand_back = GraphUpdater._hand_back_js_ts_index

        def resolving(
            updater: GraphUpdater, rehydrate: bool, carried: Sequence[ResultRow] = ()
        ) -> dict[str, str]:
            paths = resolve(updater, rehydrate, carried)
            if updater is self.updater:
                self.tables = _tables(updater)
            return paths

        def handing_back(updater: GraphUpdater) -> None:
            if updater is self.updater and before is not None:
                before(updater)
            hand_back(updater)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(GraphUpdater, "_resolve_deferred_definitions", resolving)
            patch.setattr(GraphUpdater, "_hand_back_js_ts_index", handing_back)
            self.updater.run(force=force)


def _assert_same_tables(rust: _Tables, python: _Tables) -> None:
    assert rust.keys() == python.keys()
    assert python
    for name, table in python.items():
        assert rust[name] == table, name


def _assert_same_run(rust: Run, python: Run) -> None:
    _assert_same_tables(rust.tables, python.tables)
    assert rust.store.edge_props == python.store.edge_props
    assert rust.store.keyed_edges == python.store.keyed_edges


def _named_otherwise(updater: GraphUpdater) -> None:
    """Leave the run a JS/TS definition no file has, as a file edited since
    its place in pass 2 does: the fold's then replace every one."""
    registry = updater.function_registry
    name = f"{_PROJECT}.nowhere.gone"
    with registry.in_language(cs.SupportedLanguage.JS):
        registry.register_unique_qn(name, 1, 0)
        registry[name] = NodeType.FUNCTION
    updater.simple_name_lookup["gone"].add(name)


def _numbered(sources: Sequence[tuple[str, str]]) -> dict[str, str]:
    return {
        f"d{at % 7}/m{at}{extension}": text
        for at, (extension, text) in enumerate(sources)
    }


class TestTheRunsTablesArePythons:
    @pytest.mark.parametrize(
        "before", [None, _named_otherwise], ids=["as_placed", "named_otherwise"]
    )
    @pytest.mark.parametrize("name", sorted(_REPOSITORIES))
    def test_on_each_repository(
        self,
        name: str,
        before: Callable[[GraphUpdater], None] | None,
        tmp_path: Path,
    ) -> None:
        repo = written_repo(tmp_path / "repo", _REPOSITORIES[name])

        python = Run(repo, tmp_path / "python", _PYTHON)
        rust = Run(repo, tmp_path / "rust", SELECTION, before)

        _assert_same_run(rust, python)
        assert rust.updater.js_ts_engine_files is not None

    @pytest.mark.parametrize(
        "before", [None, _named_otherwise], ids=["as_placed", "named_otherwise"]
    )
    def test_on_generated_files(
        self,
        before: Callable[[GraphUpdater], None] | None,
        tmp_path: Path,
    ) -> None:
        sources = generated_definition_sources(random.Random(_SEED), _GENERATED)
        repo = written_repo(tmp_path / "repo", _numbered(sources))

        python = Run(repo, tmp_path / "python", _PYTHON)
        rust = Run(repo, tmp_path / "rust", SELECTION, before)

        _assert_same_run(rust, python)

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        sources = written_snippets()
        assert len(sources) > _GENERATED
        repo = written_repo(tmp_path / "repo", _numbered(sources))

        python = Run(repo, tmp_path / "python", _PYTHON)
        rust = Run(repo, tmp_path / "rust", SELECTION)

        _assert_same_run(rust, python)


class _NoParser:
    """Stands for a grammar's parser where no file of its language is to be
    parsed."""

    def parse(self, *args: object, **kwargs: object) -> None:
        raise AssertionError(_PARSED)


class _Unparsed(Synced):
    """A repository whose runs can parse no JS/TS file."""

    def _new(self, ingestor: MemgraphIngestor) -> GraphUpdater:
        made = super()._new(ingestor)
        # `--engine-mode both` indexes the repository beside it with replicas,
        # Python's among them, which parse it.
        made.replica = super()._new(ingestor).replica
        stand_in = _NoParser()
        made.parsers = {
            language: stand_in if language in cs.JS_TS_LANGUAGES else parser
            for language, parser in self.parsers.items()
        }
        made.queries = {
            language: {**held, cs.KEY_PARSER: stand_in}
            if language in cs.JS_TS_LANGUAGES
            else held
            for language, held in self.queries.items()
        }
        return made


def _with_parsers(patch: pytest.MonkeyPatch, method: str) -> None:
    """Have the updater's `method` find every parser, whichever its runs
    stand without."""
    real = getattr(GraphUpdater, method)
    _parsers, queries = load_parsers()

    def asked[**P, R](updater: GraphUpdater, *args: P.args, **kwargs: P.kwargs) -> R:
        with pytest.MonkeyPatch.context() as own:
            own.setattr(updater, "queries", queries)
            return real(updater, *args, **kwargs)

    patch.setattr(GraphUpdater, method, asked)


# A barrel, a base class two files away and a callback handed on, beside a
# file of another language.
_SYNCED = {
    "a/base.ts": "export class Base { go() {} }\n",
    "a/index.ts": "export { Base } from './base';\n",
    "a/child.ts": (
        "import { Base } from './index';\n"
        "export class Child extends Base { stop() { this.go(); } }\n"
        "export const run = (cb: () => void) => cb();\n"
    ),
    "b/user.js": (
        "const { run, Child } = require('../a/child');\n"
        "function done() {}\n"
        "module.exports = () => { run(done); new Child().stop(); };\n"
    ),
    "c/other.py": "def f():\n    return 1\n",
    "tools/cli": (
        "#!/usr/bin/env node\nconst { run } = require('../a/child');\n"
        "function each() {}\nrun(each);\n"
    ),
}
_EDITS = {
    "a/base.ts": "export class Base { stop() {} go() {} }\n",
    "a/child.ts": f"function first() {{}}\n{_SYNCED['a/child.ts']}",
    "c/other.py": "def g():\n    return 2\n",
    "tools/cli": (
        "#!/usr/bin/env node\nconst { Child } = require('../a/child');\n"
        "function each() { new Child().stop(); }\neach();\n"
    ),
}
# What pass 2 queues of the files a run re-parses, for the passes after stage
# 6 of that run alone.
_QUEUED = frozenset(
    {
        "DefinitionProcessor.pending_type_facts",
        "ImportProcessor._deferred_import_edges",
        "ImportProcessor._python_deferred_modules",
    }
)


def _kept(tables: _Tables) -> _Tables:
    """What `tables` hold of JS/TS for as long as the updater lives."""
    kept = {name: table for name, table in tables.items() if name not in _QUEUED}
    # Python's functions are placed for the files a run re-parses alone.
    name = "DefinitionProcessor.function_locations"
    placed = kept[name]
    assert isinstance(placed, dict)
    kept[name] = {
        place: held
        for place, held in placed.items()
        if place[0] != f"{_PROJECT}.c.other"
    }
    return kept


class TestARunAfterAnEdit:
    @pytest.mark.parametrize("edited", sorted(_EDITS))
    def test_a_sync_holds_what_a_fresh_index_does(
        self, edited: str, tmp_path: Path
    ) -> None:
        # The engine reads every JS/TS file on every run, so what a sync holds
        # of one no edit reached is no less than of one it re-parsed.
        repo = written_repo(tmp_path / "repo", _SYNCED)
        rust = Run(repo, tmp_path / "rust", SELECTION)
        written_repo(repo, {edited: _EDITS[edited]})
        rust.index()
        fresh = Run(repo, tmp_path / "fresh", _PYTHON)

        _assert_same_tables(_kept(rust.tables), _kept(fresh.tables))

    def test_no_pass_parses_a_js_ts_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Read by the engine alone, on a full build, a sync and a re-ingest.
        # What a sync asks of a file to choose what it re-parses (an edited
        # one's interface, an importer's module instances) is Python's until
        # phase 5.
        for name in ("_source_interface_fingerprint", "_holds_module_instance"):
            _with_parsers(monkeypatch, name)
        repo = written_repo(tmp_path / "repo", _SYNCED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=_PYTHON)
            rust = _Unparsed(repo, tmp_path / "rust", held_open, spec=SELECTION)
            _assert_engines_agree(python, rust, fresh=True)
            for rel, text in _EDITS.items():
                written_repo(repo, {rel: text})
                for run in (python, rust):
                    run.run()
                _assert_same(python.graph, rust.graph, f"graph after {rel}")
                written_repo(repo, {rel: _SYNCED[rel]})
                for run in (python, rust):
                    run.reingest([rel], [])
                _assert_same(python.graph, rust.graph, f"graph with {rel} back")

    def test_a_reingest_leaves_out_a_file_no_run_has_indexed(
        self, tmp_path: Path
    ) -> None:
        # `a/late.ts` is on the disk, and neither named to the re-ingest nor
        # in the graph: the import that names it reaches no module, on either
        # engine, until a run indexes it.
        repo = written_repo(tmp_path / "repo", _SYNCED)
        with ExitStack() as held_open:
            python = Synced(repo, tmp_path / "python", held_open, spec=_PYTHON)
            rust = Synced(repo, tmp_path / "rust", held_open, spec=SELECTION)
            late = f"{_PROJECT}.a.late"
            written_repo(
                repo,
                {
                    "a/late.ts": "export function late() {}\n",
                    "b/user.js": (
                        "import { late } from '../a/late';\n"
                        "export const use = () => late();\n"
                    ),
                },
            )
            for run in (python, rust):
                run.reingest(["b/user.js"], [])
            _assert_same(python.graph, rust.graph, "graph after the re-ingest")
            assert rust.held is not None
            modules = rust.held.factory.definition_processor.module_qn_to_file_path
            assert late not in modules

            for run in (python, rust):
                run.run()
            _assert_same(python.graph, rust.graph, "graph after the run")
            assert late in modules

    @needs_binding_permissions
    @pytest.mark.parametrize("base", ["Base", "__Base"])
    def test_an_importer_keeps_the_base_of_a_file_that_cannot_be_read(
        self, base: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The run keeps what it holds of such a file, whatever its classes
        # are named, so an importer it parses again still finds them.
        importer = (
            f"import {{ {base} }} from './base';\n"
            f"export class Kept extends {base} {{}}\n"
        )
        repo = written_repo(
            tmp_path / "repo",
            {"base.ts": f"export class {base} {{}}\n", "kept.ts": importer},
        )
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open, spec=SELECTION)
            (inherits,) = _edges(rust.graph, cs.RelationshipType.INHERITS)
            written_repo(repo, {"kept.ts": importer + "export const added = 1;\n"})
            read_ahead = GraphUpdater._read_js_ts_ahead

            def denied(updater: GraphUpdater, *args: object) -> None:
                (repo / "base.ts").chmod(0)
                try:
                    read_ahead(updater, *args)
                finally:
                    (repo / "base.ts").chmod(0o644)

            monkeypatch.setattr(GraphUpdater, "_read_js_ts_ahead", denied)
            rust.run()

            assert _edges(rust.graph, cs.RelationshipType.INHERITS) == [inherits]


def _edges(graph: Sequence[str], kind: cs.RelationshipType) -> list[str]:
    return [line for line in graph if line.startswith(f"E\t{kind.value}\t")]


def test_a_fold_not_asked_for_the_calls_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What it reads of each file's tables comes with the calls' index.
    repo = written_repo(tmp_path / "repo", _SYNCED)
    handed: list[JsTsIndexParts] = []
    hand_back = js_ts_hand_back.hand_back

    def recorded(
        parts: JsTsIndexParts,
        reparsed: Collection[str],
        into: js_ts_hand_back.JsTsTables,
    ) -> None:
        handed.append(parts)
        hand_back(parts, reparsed, into)

    with monkeypatch.context() as patch:
        patch.setattr(js_ts_hand_back, "hand_back", recorded)
        updater = Run(repo, tmp_path / "rust", SELECTION).updater
    parts = handed[-1]
    into = js_ts_hand_back.JsTsTables(
        repo_path=repo,
        registry=updater.function_registry,
        definitions=updater.factory.definition_processor,
        imports=updater.factory.import_processor,
        held=(),
    )
    before = _tables(updater)
    unlinked = parts._replace(linked=None)

    with pytest.raises(ValueError, match=re.escape(ex.JS_TS_HAND_BACK_NEEDS_CALLS)):
        js_ts_hand_back.hand_back(unlinked, (), into)

    assert _tables(updater) == before


@pytest.mark.parametrize("how", ["sync", "reingest"])
def test_a_caller_of_what_the_store_refused_is_read_again(
    how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `make.ts` changes in nothing its caller could see, so the run keeps the
    # caller's edge and puts it back once the file is written. The store
    # refuses `make`, so the edge has nothing to hang on and is lost: the next
    # run must read the caller again, which nothing changed.
    source = (
        "function log(n: number): void {}\nexport function make(): void { log(1); }\n"
    )
    repo = written_repo(
        tmp_path / "repo",
        {
            "make.ts": source,
            "use.ts": (
                "import { make } from './make';\n"
                "export function use(): void { make(); }\n"
            ),
        },
    )
    refused = f"{_PROJECT}.make.make"
    write = js_ts_engine.write_definition_rows

    class Refusing:
        def __init__(self, inner: IngestorProtocol) -> None:
            self._inner = inner

        def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
            if properties.get(cs.KEY_QUALIFIED_NAME) == refused:
                raise RuntimeError("store refused")
            self._inner.ensure_node_batch(label, properties)

        def ensure_relationship_batch(
            self,
            start: tuple[str, str, PropertyValue],
            rel_type: str,
            end: tuple[str, str, PropertyValue],
            properties: PropertyDict | None = None,
        ) -> None:
            self._inner.ensure_relationship_batch(
                start, rel_type, end, properties=properties
            )

    def refusing(
        found: Sequence[JsTsFileRows],
        file_props: Mapping[str, GoFileProps],
        sink: IngestorProtocol,
    ) -> None:
        write(found, file_props, Refusing(sink))

    def calls(run: Synced) -> list[str]:
        return [line for line in run.graph if refused in line and "CALLS" in line]

    with not_compared():
        rust = Synced(repo, tmp_path / "rust", spec=SELECTION)
        called = calls(rust)
        assert called
        (repo / "make.ts").write_text(
            source.replace("log(1)", "log(2)"), encoding=cs.ENCODING_UTF8
        )
        with monkeypatch.context() as patch:
            patch.setattr(js_ts_engine, "write_definition_rows", refusing)
            again = (
                rust.run if how == "sync" else partial(rust.reingest, ["make.ts"], [])
            )
            with pytest.raises(RuntimeError, match="store refused"):
                again()

        rust.run()

        assert calls(rust) == called


def test_a_type_of_another_language_keeps_the_name_a_function_takes(
    tmp_path: Path,
) -> None:
    # A Go interface and a TypeScript function of one full name hold it both,
    # the function its entry. Handing TypeScript's definitions back leaves the
    # name Go's in a type's place too.
    simple_names: defaultdict[str, set[str]] = defaultdict(set)
    registry = FunctionRegistryTrie(simple_name_lookup=simple_names)
    with registry.in_language(cs.SupportedLanguage.GO):
        registry["p.api.Shape"] = NodeType.INTERFACE
        registry["p.api.Gone"] = NodeType.INTERFACE
    own = ["p.api.Shape", "p.api.Gone", "p.api.old"]
    with registry.in_language(cs.SupportedLanguage.TS):
        for name in own:
            registry.claim_other_space(name, NodeType.FUNCTION)
            registry[name] = NodeType.FUNCTION
    adopted = [
        EngineDefinition(
            f"p.api.{name}", f"p.api.{name}", NodeType.FUNCTION, name, line, 0, None
        )
        for line, name in enumerate(("Shape", "new"), 1)
    ]

    registry.replace_definitions(
        own, adopted, languages=[cs.SupportedLanguage.TS] * len(adopted)
    )

    assert registry.get("p.api.Shape") == NodeType.FUNCTION
    assert registry.type_kind("p.api.Shape") == NodeType.INTERFACE
    # The interface alone holds a name no function has any more.
    assert registry.get("p.api.Gone") == NodeType.INTERFACE
    assert registry.language_of("p.api.Gone") == cs.SupportedLanguage.GO
    assert simple_names["Gone"] == {"p.api.Gone"}
    assert "p.api.old" not in registry
    assert registry.get("p.api.new") == NodeType.FUNCTION
