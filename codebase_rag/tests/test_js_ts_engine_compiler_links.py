"""The Rust engine's fold with the TypeScript compiler's answers on imports
and base classes, held to Python's (docs/reports/PHASE4_JSTS.md, section 2,
"The compiler's facts").

No compiler runs here: the frontend is stood in for by facts written out, or
invented from a seed over the corpora the fold's own tests read. Whatever a
compiler says, true or not, both engines must make the same of it: the same
import tables, class parents, export tables, IMPORTS entries and `index.txt`
(`test_js_ts_engine_definition_props._assert_same`)."""

import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
from tree_sitter import Node, Parser

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.frontends import FRONTENDS
from codebase_rag.parsers.frontends.protocol import ResolvedCallSite, SemanticFacts
from codebase_rag.parsers.ts_frontend.bindings import TsBindings
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.tests.js_ts_calls_harness import Compiled
from codebase_rag.tests.test_js_ts_engine_definition_props import (
    FOLD_CORNERS,
    Read,
    _assert_same,
    _corpus_files,
    _repo,
)
from codebase_rag.types_defs import JsTsCompilerLinks
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "demo"
_SEEDS = (3, 11, 42)
# At least how many imports and bases of the corpus are answered for.
_IMPORTS = 1000
_ANSWERED = 150
_DECLARATIONS = frozenset(
    {
        "class_declaration",
        "abstract_class_declaration",
        "interface_declaration",
        "function_declaration",
        "class",
    }
)
_HERITAGE = frozenset({"class_heritage", "extends_type_clause"})
_BASES = frozenset(
    {
        "identifier",
        "type_identifier",
        "member_expression",
        "nested_type_identifier",
    }
)
# Files an answer may name besides the repository's own.
_ELSEWHERE = ("gone.ts", "types/gone.d.ts", "Card.vue", "tool")
_BARREL = "export { Emitter } from 'events';\nexport * from './late';\n"


class _Point(NamedTuple):
    """Where a name is written: its file, line and byte column."""

    path: str
    line: int
    column: int


def _at(files: Mapping[str, str], path: str, text: str, name: str) -> _Point:
    """Where `name` stands in the first `text` of the file at `path`."""
    source = files[path]
    offset = source.index(text) + text.index(name)
    before = source[:offset]
    return _Point(path, before.count("\n") + 1, offset - (before.rfind("\n") + 1))


def _declared(point: _Point) -> ResolvedCallSite:
    return ResolvedCallSite("", *point)


def _facts(
    files: Mapping[str, str],
    imports: Mapping[tuple[str, str, bool], str | None] | None = None,
    bases: Mapping[_Point, tuple[_Point, ...]] | None = None,
) -> SemanticFacts:
    return SemanticFacts(
        checked_files=frozenset(files),
        module_resolutions=dict(imports or {}),
        base_targets={
            tuple(point): tuple(map(_declared, targets))
            for point, targets in (bases or {}).items()
        },
    )


def _answering(monkeypatch: pytest.MonkeyPatch, facts: SemanticFacts) -> None:
    """The compiler stood in for: every run of it answers `facts`."""
    monkeypatch.setattr(settings, "TS_FRONTEND", cs.TsFrontend.AUTO)
    monkeypatch.setattr(
        FRONTENDS[cs.SupportedLanguage.TS], "run", lambda *_args, **_kwargs: facts
    )


def _read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: Mapping[str, str | bytes],
    facts: SemanticFacts,
) -> Read:
    """`files` indexed with `facts` for the compiler's answers."""
    _answering(monkeypatch, facts)
    return Read(_repo(tmp_path / "repo", files), tmp_path)


def _parents(read: Read, name: str) -> list[str]:
    return list(read.index.parents[f"{_PROJECT}.{name}"])


def _bound(read: Read, module: str) -> Mapping[str, str]:
    imports = next(
        folded.file.imports
        for folded in read.index.files
        if folded.module_qn == f"{_PROJECT}.{module}"
    )
    assert imports is not None
    return imports.mapping


def _imported(
    files: Mapping[str, str], imports: Mapping[tuple[str, str, bool], str | None]
) -> Compiled:
    return Compiled(files, lambda: _facts(files, imports))


# What a compiler says of the modules some imports name.
IMPORTS: dict[str, Compiled] = {
    "the_module_it_resolved": _imported(
        {
            "app.ts": (
                "import { run } from './device';\n"
                "import { save } from 'store/core';\n"
                "import { local } from './local';\n"
                "import { none } from './none';\n"
                "const kit = require('kit');\n"
                "export { stop } from './device';\n"
            ),
            "device.ts": "export function run() {}\nexport function stop() {}\n",
            "device.web.ts": "export function run() {}\nexport function stop() {}\n",
            "local.ts": "export function local() {}\n",
            "kit/index.ts": "export function make() {}\n",
        },
        {
            # `moduleSuffixes` picks `device.web.ts`, which no rule of the
            # engine's own resolution knows.
            ("app.ts", "./device", False): "device.web.ts",
            ("app.ts", "store/core", False): None,
            # No file of the project: a relative one is read as written.
            ("app.ts", "./none", False): None,
            ("app.ts", "kit", True): "kit/index.ts",
            ("app.ts", "kit", False): None,
        },
    ),
    "a_file_that_is_not_there": _imported(
        {
            "app.ts": (
                "import { a } from './soon';\n"
                "import { b } from './folder.js';\n"
                "import { c } from 'pkg';\n"
            ),
            "folder/index.ts": "export function b() {}\n",
        },
        {
            ("app.ts", "./soon", False): "types/soon.d.ts",
            ("app.ts", "./folder.js", False): "folder/index.ts",
            ("app.ts", "pkg", False): "types/pkg.d.ts",
        },
    ),
    "two_files_of_one_stem": _imported(
        {
            "app.js": "import { run } from './lib.mjs';\nrun();\n",
            "lib.js": "exports.run = function run() {};\n",
            "lib.mjs": "export function run() {}\n",
        },
        {("app.js", "./lib.mjs", False): "lib.mjs"},
    ),
}


class TestAnImport:
    def test_names_the_module_the_compiler_resolved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, facts = IMPORTS["the_module_it_resolved"]

        read = _read(tmp_path, monkeypatch, files, facts())

        assert _bound(read, "app") == {
            "run": "demo.device.web.run",
            "save": "store.core.save",
            "local": "demo.local.local",
            "none": "demo.none.none",
            "kit": "demo.kit.index",
            "stop": "demo.device.web.stop",
        }
        exported = next(f for f in read.index.files if f.module_qn == "demo.app")
        assert exported.exports["stop"].target == "demo.device.web.stop"
        _assert_same(read)

    def test_still_waits_for_a_file_that_is_not_there(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, facts = IMPORTS["a_file_that_is_not_there"]

        read = _read(tmp_path, monkeypatch, files, facts())

        imports = read.updater.factory.import_processor
        assert _bound(read, "app") == {
            "a": "demo.types.soon.a",
            "b": "demo.folder.index.b",
            "c": "demo.types.pkg.c",
        }
        # The disk says which file the import waits for, not the compiler.
        assert imports.unresolved_specifiers["demo.app"] == {"./soon"}
        _assert_same(read)

    def test_is_named_alike_by_a_clean_index_and_a_sync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Two files share a stem, so one's module takes a longer name, which a
        # run learns once every module is named. A sync in the same process
        # read it from the graph, and named the import otherwise.
        files, facts = IMPORTS["two_files_of_one_stem"]
        _answering(monkeypatch, facts())
        repo = _repo(tmp_path / _PROJECT, files)

        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=_StatefulIngestor(),
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
        )

        updater.run(force=True)

        modules = updater.factory.definition_processor.module_qn_to_file_path
        assert set(modules) == {"demo.app", "demo.lib", "demo.lib.mjs"}
        mapping = updater.factory.import_processor.import_mapping
        clean = dict(mapping["demo.app"])
        app = repo / "app.js"
        app.write_text(app.read_text() + "run();\n")
        updater.run()
        assert dict(mapping["demo.app"]) == clean


_BASES_FILES = {
    "a.ts": "export class Base {}\nexport class Event {}\n",
    "b.ts": "export class Base {}\n",
    "late.ts": "export class Late {}\n",
    "barrel.ts": _BARREL,
    "c.ts": (
        "import { Emitter } from './barrel';\n"
        "import { Late } from './barrel';\n"
        "class Guess extends Base {}\n"
        "class Told extends Base {}\n"
        "class Mixed extends Base {}\n"
        "class Dom extends Event {}\n"
        "class Bus extends Emitter {}\n"
        "class Own extends Late {}\n"
        "class Lost extends Base {}\n"
        "class Late2 extends Late {}\n"
    ),
}


def _base(class_name: str, base: str) -> _Point:
    return _at(_BASES_FILES, "c.ts", f"class {class_name} extends {base}", base)


def _bases_told() -> SemanticFacts:
    in_a = _at(_BASES_FILES, "a.ts", "class Base", "class")
    in_b = _at(_BASES_FILES, "b.ts", "class Base", "class")
    itself = _at(_BASES_FILES, "c.ts", "class Own", "class")
    return _facts(
        _BASES_FILES,
        bases={
            _base("Told", "Base"): (in_b,),
            # An intersection of mixins: the last one stands.
            _base("Mixed", "Base"): (in_b, in_a, in_b),
            _base("Dom", "Event"): (),
            _base("Bus", "Emitter"): (),
            # Its own declaration is no base of a class.
            _base("Own", "Late"): (itself,),
            # A place that holds no definition of the graph.
            _base("Lost", "Base"): (_Point("a.ts", 9, 9),),
        },
    )


BASES = Compiled(_BASES_FILES, _bases_told)


class TestABase:
    def test_is_the_definition_the_compiler_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        read = _read(tmp_path, monkeypatch, BASES.files, BASES.facts())

        assert _parents(read, "c.Guess") == ["demo.a.Base"]
        assert _parents(read, "c.Told") == ["demo.b.Base"]
        assert _parents(read, "c.Mixed") == ["demo.a.Base"]
        assert _parents(read, "c.Own") == ["demo.late.Late"]
        assert _parents(read, "c.Lost") == ["demo.a.Base"]
        assert _parents(read, "c.Late2") == ["demo.late.Late"]
        _assert_same(read)

    def test_outside_the_project_keeps_no_name_of_the_projects(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The DOM's `Event` beside a class of the project named so, which the
        class pass had taken it for, and a library's class a barrel passes
        on, which it had named after the barrel."""
        read = _read(tmp_path, monkeypatch, BASES.files, BASES.facts())

        assert _parents(read, "c.Dom") == ["builtin.Event"]
        assert _parents(read, "c.Bus") == ["events.Emitter"]
        _assert_same(read)

    def test_outside_the_project_is_an_external_module(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sink = MagicMock()
        _answering(monkeypatch, BASES.facts())

        run_updater(_repo(tmp_path / _PROJECT, BASES.files), sink)

        ends = {
            call.args[0][2]: (str(call.args[2][0]), call.args[2][2])
            for call in get_relationships(sink, cs.RelationshipType.INHERITS)
        }
        external = str(cs.NodeLabel.EXTERNAL_MODULE)
        assert ends["demo.c.Dom"] == (external, "builtin.Event")
        assert ends["demo.c.Bus"] == (external, "events.Emitter")
        assert ends["demo.c.Told"] == (str(cs.NodeLabel.CLASS), "demo.b.Base")


def _nodes(root: Node) -> Iterator[tuple[Node, bool]]:
    """Every node of a tree, with whether it stands in a heritage clause."""
    pending = [(root, False)]
    while pending:
        node, inherits = pending.pop()
        yield node, inherits
        inherits = inherits or node.type in _HERITAGE
        pending.extend((child, inherits) for child in node.children)


def _invented(
    files: Mapping[str, str], parsers: Mapping[cs.SupportedLanguage, Parser], seed: int
) -> SemanticFacts:
    """Answers a compiler could give of `files`: what each string is resolved
    to as a specifier, and what each name in a heritage clause declares, any
    file and any declaration of the project, a file that is not there or a
    place that declares nothing, nothing outside, or no answer."""
    rng = random.Random(seed)
    grammars = {
        ".ts": cs.SupportedLanguage.TS,
        ".tsx": cs.SupportedLanguage.TSX,
        ".js": cs.SupportedLanguage.JS,
        ".jsx": cs.SupportedLanguage.JS,
    }
    specifiers: list[tuple[str, str]] = []
    declared: list[_Point] = []
    bases: list[_Point] = []
    for path, text in files.items():
        language = grammars.get(Path(path).suffix)
        if language is None:
            continue
        tree = parsers[language].parse(text.encode())
        for node, inherits in _nodes(tree.root_node):
            point = _Point(path, node.start_point.row + 1, node.start_point.column)
            if node.type == "string_fragment" and node.text:
                specifiers.append((path, node.text.decode()))
            elif node.type in _DECLARATIONS:
                declared.append(point)
            elif inherits and node.type in _BASES:
                bases.append(point)
    paths = [*files, *_ELSEWHERE]
    imports = {
        (path, specifier, require): rng.choice([None, *rng.choices(paths, k=3)])
        for path, specifier in specifiers
        for require in (False, True)
        if rng.random() < 0.6
    }
    nowhere = _Point("gone.ts", 1, 0)
    answered = {
        point: tuple(rng.choices([*declared, nowhere], k=rng.choice([0, 1, 1, 2, 3])))
        for point in bases
        if rng.random() < 0.7
    }
    return _facts(files, imports, answered)


class TestWhateverTheCompilerSays:
    @pytest.mark.parametrize("corner", sorted(FOLD_CORNERS))
    def test_on_each_corner_of_the_fold(
        self, corner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = FOLD_CORNERS[corner]
        parsers, _queries = load_parsers()
        texts = {path: text for path, text in files.items() if isinstance(text, str)}

        facts = _invented(texts, parsers, _SEEDS[0])

        assert _assert_same(_read(tmp_path, monkeypatch, files, facts)) > 0

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_the_sources_the_tests_write(
        self, seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = dict(_corpus_files(random.Random(seed)))
        parsers, _queries = load_parsers()
        facts = _invented(files, parsers, seed)
        kept: list[JsTsCompilerLinks] = []
        links = TsBindings.links

        def keeping(bindings: TsBindings) -> JsTsCompilerLinks | None:
            found = links(bindings)
            if found is not None:
                kept.append(found)
            return found

        monkeypatch.setattr(TsBindings, "links", keeping)

        assert _assert_same(_read(tmp_path, monkeypatch, files, facts)) > len(files)

        assert kept
        assert len(kept[0].imports) > _IMPORTS
        assert len(kept[0].bases) > _ANSWERED


def test_a_copy_of_the_import_state_copies_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What names a module of a file the run did not list is a method of the
    # whole run: copied, it took the graph and every parser along, or failed.
    files = {"a.ts": "import { b } from './b';\n", "b.ts": "export const b = 1;\n"}
    facts = _facts(files, {("a.ts", "./b", False): "b.ts"})
    imports = _read(tmp_path, monkeypatch, files, facts).import_processor

    detached = imports.detached_copy()

    assert detached.ts_bindings is not imports.ts_bindings
    assert detached.ts_bindings.recorded is not None
    assert detached.ts_bindings.recorded is imports.ts_bindings.recorded
    detached.import_mapping.clear()
    assert dict(imports.import_mapping["demo.a"]) == {"b": "demo.b.b"}


def test_without_the_compiler_the_fold_is_asked_nothing_more(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"a.ts": "export class A {}\n"})

    read = Read(repo, tmp_path)

    assert read.import_processor.ts_bindings.links() is None
