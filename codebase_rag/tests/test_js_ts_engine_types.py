"""The types of a JS/TS caller's variables on the Rust engine against
Python's call pass.

docs/reports/PHASE4_JSTS.md, step 7, part 1: before the call pass resolves a
caller's calls, it types the variables the calls are made on
(`CallProcessor._caller_local_types`): the caller's own and those it reads
from the functions around it, one class each, and the stretches of source
where a variable holds another class, or none. The engine answers the same
of its own index and trees (`js_ts_engine.js_ts_local_types`).

These tests index a repository on Python under the preview, so the engine
folds the same files beside it, record what the call pass typed for every
caller of every JS/TS file, then ask the engine for the same callers and hold
its answers to Python's: the same class for each variable, and the same
stretches in the same order. They do so on corners of each rule (`CORNERS`,
each with some of the answers written out, so a corner both sides lost
fails), on every JS/TS source the JS/TS tests write, whole and damaged, and
on generated files of nested functions that bind, write, narrow and read
variables of a small library's classes (`js_ts_types_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag import engine_frame, index_engine, js_ts_engine
from codebase_rag import exceptions as ex
from codebase_rag.engine_frame import JsTsLinkedHandle, RawJsTsCaller
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.ts_frontend.bindings import TsBindings
from codebase_rag.tests.js_ts_engine_corpus import written_snippets
from codebase_rag.tests.js_ts_types_corpus import (
    TYPES_LIBRARY,
    generated_typed_sources,
)
from codebase_rag.types_defs import JsTsIndexParts, JsTsLocalTypes
from evals.cgr_graph import _StatefulIngestor

_PROJECT = "demo"
_SELECTION = ",".join(f"{language}=rust" for language in sorted(cs.JS_TS_LANGUAGES))
_SHOWN = 10
_SEEDS = (4101, 4102, 4103)
_GENERATED = 90
_DAMAGED = 260

# What the call pass answers of a caller, as Python hands it to the caller's
# calls: its variables' types and its spans.
type _Answer = tuple[dict[str, str], list[tuple[int, int, str, str]]]


class Corner(NamedTuple):
    """Files, and the class some receivers of theirs have where a caller
    reads them: by the caller's qualified name, each `variable.member` its
    source holds once, with the variable's class there, None for one
    unknown."""

    files: Mapping[str, str | bytes]
    reads: Mapping[str, Mapping[str, str | None]]


_LID, _BOX = f"{_PROJECT}.a.Lid", f"{_PROJECT}.a.Box"
_CLASSES = "class Lid { seal() {} }\nclass Box { lid() { return new Lid(); } }\n"
_FACTORIES = """\
export class Lid {}
export class Box {
  static it: Box;
  self() { return this; }
  static create(): Box { return new Box(); }
  static cached() { if (!Box.it) { Box.it = new Box(); } return Box.it; }
  static make() { const made = new Box(); return made; }
  either(k: number) { if (k) { return new Lid(); } return new Box(); }
  static called() { return (() => { return new Lid(); })(); }
}
export default class Shelf {}
export function boxed(): Box { return new Box(); }
export const lidded = () => new Lid();
"""
_OF_LIB = f"{_PROJECT}.lib."


def _corner(source: str, reads: Mapping[str, str | None], name: str = "a.ts") -> Corner:
    """A corner of one file, its one function `f` reading the variables."""
    return Corner({name: _CLASSES + source}, {f"{_PROJECT}.a.f": reads})


CORNERS: dict[str, Corner] = {
    # A declared interface types a parameter; a declared class only a variable.
    "an_annotation": _corner(
        "interface Opener { open(): Lid }\n"
        "function f(a: Opener, b: Opener | null, c: Lid) {\n"
        "  let g: Lid; const h: Array<Box> = [], i: Map<string, Lid> = new Map();\n"
        "  a.x(); b.x(); c.x(); g.x(); i.x();\n"
        "  for (const j of h) j.x();\n}\n",
        {
            "a.x": f"{_PROJECT}.a.Opener",
            "b.x": f"{_PROJECT}.a.Opener",
            "c.x": None,
            "g.x": _LID,
            "j.x": _BOX,
        },
    ),
    # A call of a plain name is held as that name, whose callable the call
    # pass follows; of a class's static method, as the class it hands back.
    "a_factory_of_another_file": Corner(
        {
            "lib.ts": _FACTORIES,
            "a.ts": (
                "import Shelf, { Box, boxed, lidded, Lid } from './lib';\n"
                "function f(k: number) {\n"
                "  const a = boxed(), b = lidded(), c = new Shelf();\n"
                "  const d = Box.create(), e = Box.cached(), g = Box.make();\n"
                "  a.x(); b.x(); c.x(); d.x(); e.x(); g.x();\n"
                "  let h = new Lid();\n  h = boxed();\n  h.x();\n"
                "  let i = new Lid();\n  const j = new Box();\n  i = j.self();\n  i.x();\n"
                "  i = j.either(k);\n  i.y();\n  const l = Box.called();\n  l.x();\n}\n"
            ),
        },
        {
            f"{_PROJECT}.a.f": {
                "a.x": "boxed",
                "b.x": "lidded",
                "c.x": f"{_OF_LIB}Shelf",
                "d.x": f"{_OF_LIB}Box",
                "e.x": f"{_OF_LIB}Box",
                "g.x": f"{_OF_LIB}Box",
                "h.x": f"{_OF_LIB}Box",
                "i.x": f"{_OF_LIB}Box",
                "i.y": None,
                "l.x": f"{_OF_LIB}Lid",
            }
        },
    ),
    "a_name_bound_through_other_modules": Corner(
        {
            "lib.ts": _FACTORIES,
            "barrel.ts": (
                "export * from './lib';\nexport { boxed as made } from './lib';\n"
                "export { default as Rack } from './lib';\n"
            ),
            "common.js": "class Tin {}\nmodule.exports = { Tin };\n",
            "a.ts": (
                "import { Box as Crate, made, Rack } from './barrel';\n"
                "import * as ns from './lib';\n"
                "const { Tin } = require('./common');\n"
                "function f() {\n"
                "  const a = new Crate(), b = new Rack(), c = new ns.Box();\n"
                "  const d = new Tin(), e = made();\n"
                "  a.x(); b.x(); c.x(); d.x(); e.x();\n}\n"
            ),
        },
        {
            f"{_PROJECT}.a.f": {
                "a.x": f"{_OF_LIB}Box",
                "b.x": f"{_OF_LIB}Shelf",
                "c.x": f"{_OF_LIB}Box",
                "d.x": f"{_PROJECT}.common.Tin",
                "e.x": "made",
            }
        },
    ),
    "a_block": _corner(
        "function f(k) {\n"
        "  switch (k) {\n"
        "    case 1: { const a = new Box(); a.one(); break; }\n"
        "    case 2: { const a = new Lid(); a.two(); }\n  }\n"
        "  if (k) { var b = new Box(); b.one(); }\n  b.two();\n"
        "  let c = new Box();\n  { let c = new Lid(); c.one(); }\n  c.two();\n"
        "  for (let d = new Box(); k; k--) { const d = new Lid(); d.one(); }\n}\n",
        {
            "a.one": _BOX,
            "a.two": _LID,
            "b.one": _BOX,
            "b.two": _BOX,
            "c.one": _LID,
            "c.two": _BOX,
            "d.one": _LID,
        },
    ),
    "a_write_that_may_be_skipped": _corner(
        "function f(k: number) {\n"
        "  let a = new Box();\n  a.one();\n"
        "  if (k) { a = new Lid(); a.two(); }\n  a.three();\n"
        "  let b = new Box();\n  b = new Lid();\n  b.one();\n"
        "  let c = new Box();\n  k && (c = new Lid());\n  c.one();\n"
        "  let d = new Box();\n"
        "  switch (k) { case 1: d = new Lid(); d.one(); break; case 2: d.two(); }\n"
        "  let e = new Box();\n"
        "  try { e = new Lid(); } catch { e = new Box(); }\n  e.one();\n"
        "  let g = new Box();\n  while (k) { g.one(); g = new Lid(); g.two(); }\n"
        "  let h = new Box();\n  h = unknown();\n  h.one();\n}\n",
        {
            "a.one": _BOX,
            "a.two": _LID,
            "a.three": None,
            "b.one": _LID,
            "c.one": None,
            "d.one": _LID,
            "d.two": _BOX,
            "e.one": None,
            "g.two": _LID,
            "h.one": None,
        },
    ),
    "a_loop": _corner(
        "function f(held) {\n"
        "  const boxes = [new Box()], lids = new Set([new Lid()]);\n"
        "  for (const a of boxes) { a.one(); }\n"
        "  for (const a of lids) { a.two(); }\n"
        "  for (const [b] of boxes) { b.one(); }\n"
        "  for (const c in boxes) { c.one(); }\n"
        "  for (const d of held) { d.one(); }\n"
        "  for (const e of [new Lid()]) { e.one(); }\n}\n",
        {
            "a.one": None,
            "a.two": None,
            "b.one": None,
            "c.one": None,
            "d.one": None,
            "e.one": _LID,
        },
    ),
    "a_test_that_narrows": _corner(
        "function f(a, b, c, d, e) {\n"
        "  if (a instanceof Box) { a.one(); } else { a.two(); }\n  a.three();\n"
        "  if (!(b instanceof Box)) { b.one(); return; }\n  b.two();\n"
        "  c instanceof Lid && c.one();\n"
        "  const g = d instanceof Lid ? d.one() : d.two();\n"
        "  if (e instanceof Box) { e = new Lid(); e.one(); }\n}\n",
        {
            "a.one": _BOX,
            "a.two": None,
            "a.three": None,
            "b.one": None,
            "b.two": _BOX,
            "c.one": _LID,
            "d.one": _LID,
            "d.two": None,
        },
    ),
    "a_name_read_from_around": Corner(
        {
            "a.js": _CLASSES
            + (
                "function outer(k) {\n"
                "  const a = new Box(), b = new Box(), c = new Lid();\n"
                "  let d = new Box();\n  d = new Lid();\n"
                "  if (k) { const e = new Box(); }\n"
                "  function inner(b) {\n"
                "    a.x(); b.x(); d.x(); e.x();\n"
                "    return () => { c.x(); };\n  }\n"
                "  class Tin { static { var a = k; } m() { a.z(); c.z(); } }\n}\n"
            )
        },
        {
            f"{_PROJECT}.a.outer.inner": {
                "a.x": _BOX,
                "b.x": None,
                "d.x": None,
                "e.x": None,
                "c.x": _LID,
            },
            f"{_PROJECT}.a.outer.Tin.m": {"a.z": _BOX, "c.z": _LID},
        },
    ),
    "a_destructured_or_caught_name": _corner(
        "function f(k) {\n"
        "  let a = new Box();\n  a = new Lid();\n"
        "  { const { a } = k; a.one(); }\n"
        "  { const [a] = k; a.two(); }\n"
        "  try { k(); } catch (a) { a.three(); }\n  a.four();\n}\n",
        {"a.one": None, "a.two": None, "a.three": None, "a.four": _LID},
    ),
    "a_callable_a_variable_holds": _corner(
        "function f(k) {\n"
        "  const make = () => new Box();\n  const a = make();\n  a.one();\n"
        "  let other = function () { return new Box(); };\n  let b;\n  b = other();\n"
        "  b.one();\n  other = () => new Lid();\n  b = other();\n  b.two();\n"
        "  function made() { return new Lid(); }\n  let c;\n  c = made();\n"
        "  c.one();\n  c = k();\n  c.two();\n}\n",
        {
            "a.one": "make",
            "b.one": _BOX,
            "b.two": _LID,
            "c.one": _LID,
            "c.two": None,
        },
        "a.js",
    ),
    "a_class_two_files_hold": Corner(
        {
            "foo.ts": "export class bar { baz() { return new bar(); } }\n",
            "foo/bar.ts": (
                "export class baz { m() { return this; } }\n"
                "export function f() {\n  let a = new baz();\n  a.x();\n"
                "}\n"
            ),
        },
        {
            f"{_PROJECT}.foo.bar.f": {
                "a.x": "baz",
            }
        },
    ),
    "a_file_of_no_plain_text": Corner(
        {
            "bom.js": b"\xef\xbb\xbf"
            + (_CLASSES + "function f() { const a = new Box(); a.x(); }\n").encode(),
            "wide.js": (
                _CLASSES + "function f() { const a = new Lid(); a.x(); }\n"
            ).encode("utf-16"),
            "latin.js": (
                _CLASSES + "function f() { const \u00e9 = new Box(); /* \u00e9 */ }\n"
            ).encode("latin-1"),
            "lines.js": (
                _CLASSES + "function f() {\n  const a = new Box();\n  a.x();\n}\n"
            )
            .replace("\n", "\r\n")
            .encode(),
        },
        {
            f"{_PROJECT}.bom.f": {"a.x": f"{_PROJECT}.bom.Box"},
            f"{_PROJECT}.lines.f": {"a.x": f"{_PROJECT}.lines.Box"},
        },
    ),
    "a_component": Corner(
        {
            "Card.vue": (
                '<template><p>a.x</p></template>\n<script setup lang="ts">\n'
                + _CLASSES
                + "function f() { const a = new Box(); a.lid(); }\n</script>\n"
            ),
            "Page.svelte": (
                "<script>\n"
                + _CLASSES
                + "function f() { const b = new Lid(); b.seal(); }\n</script>\n<p/>\n"
            ),
        },
        {
            f"{_PROJECT}.Card.vue.f": {"a.lid": f"{_PROJECT}.Card.vue.Box"},
            f"{_PROJECT}.Page.svelte.f": {"b.seal": f"{_PROJECT}.Page.svelte.Lid"},
        },
    ),
    "an_import_of_no_file": Corner(
        {
            "lib.ts": "export { Gone } from './gone';\nexport class Lid {}\n",
            "a.ts": (
                "import { Gone, Lid } from './lib';\nimport { Far } from './far';\n"
                "function f() {\n  const a = new Gone(), b = new Far(), c = new Lid();\n"
                "  a.x(); b.x(); c.x();\n}\n"
            ),
        },
        {f"{_PROJECT}.a.f": {"c.x": f"{_OF_LIB}Lid"}},
    ),
}


class _Recorder:
    """What `updater`'s call pass typed for each JS/TS caller, by module, and
    each expression's class the TypeScript compiler gave it."""

    def __init__(self, updater: GraphUpdater) -> None:
        self.updater = updater
        self.callers: dict[str, list[tuple[RawJsTsCaller, str]]] = {}
        self.answers: dict[str, list[_Answer]] = {}
        self.expression_types: dict[tuple[str, int, int], str] = {}

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        typed = CallProcessor._caller_local_types
        expression_type = TsBindings.expression_type

        def recorded(
            processor: CallProcessor,
            caller_node: Node,
            caller_qn: str,
            module_qn: str,
            language: cs.SupportedLanguage,
            class_context: str | None,
        ) -> tuple[
            dict[str, str] | None,
            list[tuple[int, int, str, str]],
            list[tuple[int, int, str, str]],
        ]:
            found = typed(
                processor, caller_node, caller_qn, module_qn, language, class_context
            )
            if (
                processor is self.updater.factory.call_processor
                and language in cs.JS_TS_LANGUAGES
            ):
                node = caller_node.start_byte, caller_node.end_byte, caller_node.type
                self.callers.setdefault(module_qn, []).append((node, caller_qn))
                self.answers.setdefault(module_qn, []).append(
                    (dict(found[0] or {}), list(found[1]))
                )
            return found

        def checked(bindings: TsBindings, module: str, node: Node) -> str | None:
            found = expression_type(bindings, module, node)
            if found and (file := bindings._key(module)):
                row, column = node.start_point
                self.expression_types[file, row + 1, column] = found
            return found

        def linking[**P](
            original: Callable[P, JsTsIndexParts],
        ) -> Callable[P, JsTsIndexParts]:
            def run(*args: P.args, **kwargs: P.kwargs) -> JsTsIndexParts:
                kwargs["calls"] = True
                return original(*args, **kwargs)

            return run

        patch.setattr(CallProcessor, "_caller_local_types", recorded)
        patch.setattr(TsBindings, "expression_type", checked)
        patch.setattr(js_ts_engine, "js_ts_index", linking(js_ts_engine.js_ts_index))


class Typed:
    """A repository Python indexed, with what its call pass typed for each
    JS/TS caller and what the engine's fold of the same files left for the
    call pass."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.repo = repo
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
            parsers, queries = load_parsers()
            if not cs.JS_TS_LANGUAGES <= set(parsers):
                pytest.skip("the JS/TS parsers are not available")
            updater = GraphUpdater(
                ingestor=_StatefulIngestor(),
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
                index_engine=parse_index_engine(_SELECTION),
            )
            self.python = _Recorder(updater)
            self.python.patch(patch)
            updater.run(force=True)
        parts = updater.js_ts_engine_index
        assert parts is not None, "the preview did not fold the JS/TS files"
        assert parts.linked is not None
        self.linked: JsTsLinkedHandle = parts.linked
        self.paths = {folded.module_qn: folded.file.path for folded in parts.files}

    def asked(self) -> dict[str, list[RawJsTsCaller]]:
        return {
            module_qn: [node for node, _qn in callers]
            for module_qn, callers in self.python.callers.items()
        }

    def engine(self) -> dict[str, list[JsTsLocalTypes | None]]:
        return js_ts_engine.js_ts_local_types(
            self.linked, self.asked(), self.python.expression_types
        )

    def of(self, caller_qn: str) -> _Answer:
        """What Python typed for the one caller of a qualified name."""
        module_qn, at = next(
            (module_qn, at)
            for module_qn, callers in self.python.callers.items()
            for at, (_node, qn) in enumerate(callers)
            if qn == caller_qn
        )
        return self.python.answers[module_qn][at]

    def source(self, caller_qn: str) -> bytes:
        """The bytes of the file a caller is in."""
        module_qn = max(
            (qn for qn in self.paths if caller_qn.startswith(f"{qn}.")), key=len
        )
        return (self.repo / self.paths[module_qn]).read_bytes()


class Size(NamedTuple):
    """How many callers were compared, and how many had types and spans."""

    callers: int
    typed: int
    spanned: int


def _assert_same(read: Typed) -> Size:
    engine = read.engine()
    differences: list[str] = []
    typed = spanned = 0
    for module_qn, callers in read.python.callers.items():
        for (node, qn), python, found in zip(
            callers, read.python.answers[module_qn], engine[module_qn], strict=True
        ):
            typed += bool(python[0])
            spanned += bool(python[1])
            answer = None if found is None else (found.types, list(found.spans))
            if answer != python:
                differences.append(
                    f"{read.paths.get(module_qn)} {qn} {node}\n"
                    f"  - {python!r}\n  + {answer!r}"
                )
    assert not differences, (
        f"{len(differences)} callers are typed otherwise, Python's as - and the "
        f"engine's as +; the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    callers = sum(map(len, read.python.callers.values()))
    return Size(callers, typed, spanned)


def _repo(root: Path, files: Mapping[str, str | bytes]) -> Path:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return root


def _class_at(answer: _Answer, source: bytes, read: str) -> str | None:
    """The class of the variable of `variable.member` where `source` holds
    it: the innermost span's around it, else the caller's one type."""
    types, spans = answer
    assert source.count(read.encode()) == 1, f"{read} is not written once"
    at = source.index(read.encode())
    name = read.partition(".")[0]
    held = [
        (end - start, found)
        for start, end, variable, found in spans
        if variable == name and start <= at < end
    ]
    return (min(held)[1] if held else types.get(name)) or None


def _damaged(rng: random.Random, source: str) -> str:
    """`source` with a few of its words lost, repeated, swapped or put in,
    so its tree holds what the parser recovers."""
    words = re.findall(r"\s+|\w+|.", source, re.DOTALL)
    for _ in range(1 + rng.randrange(5)):
        at, other = rng.randrange(len(words)), rng.randrange(len(words))
        match rng.randrange(4):
            case 0:
                words[at] = ""
            case 1:
                words[at] += words[other]
            case 2:
                words[at], words[other] = words[other], words[at]
            case _:
                words[at] += rng.choice(("{", "}", "(", ")", "=>", "class ", "`"))
    return "".join(words)


class TestTheTypesArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, reads = CORNERS[corner]
        read = Typed(_repo(tmp_path / "repo", files), tmp_path)

        found = {
            caller: {
                name: _class_at(read.of(caller), read.source(caller), name)
                for name in expected
            }
            for caller, expected in reads.items()
        }

        assert found == reads
        size = _assert_same(read)
        assert size.typed or size.spanned

    def test_on_every_js_ts_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s{extension}": text
            for index, (extension, text) in enumerate(written_snippets())
        }

        size = _assert_same(Typed(_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed: it held 6,105 callers when this
        # was written, 627 of them with types and 39 with spans.
        assert size.callers > 5300
        assert size.typed > 540
        assert size.spanned > 33

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_functions(self, seed: int, tmp_path: Path) -> None:
        sources = generated_typed_sources(random.Random(seed), _GENERATED)
        files = {
            f"g{index:04d}{extension}": text
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Typed(_repo(tmp_path / "repo", TYPES_LIBRARY | files), tmp_path)
        )
        # 900 callers or more for each seed, 354 with types and 123 with spans.
        assert size.callers > 780
        assert size.typed > 305
        assert size.spanned > 105

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = rng.sample(written_snippets(), _DAMAGED)
        sources += generated_typed_sources(rng, _DAMAGED // 4)
        files = {
            f"d{index:04d}{extension}": _damaged(rng, text)
            for index, (extension, text) in enumerate(sources)
        }

        size = _assert_same(
            Typed(_repo(tmp_path / "repo", TYPES_LIBRARY | files), tmp_path)
        )
        # 348 callers with types and 124 with spans.
        assert size.typed > 300
        assert size.spanned > 105


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Typed:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("typed")
    sources = generated_typed_sources(random.Random(_SEEDS[0]), 40)
    files = {
        f"g{index:04d}{extension}": text
        for index, (extension, text) in enumerate(sources)
    }
    return Typed(_repo(root / "repo", TYPES_LIBRARY | files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Typed) -> None:
        def on(threads: int) -> dict[str, list[JsTsLocalTypes | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_a_caller_its_file_does_not_hold_has_no_answer(
        self, generated: Typed
    ) -> None:
        module_qn, callers = next(iter(generated.asked().items()))
        start, end, kind = callers[0]

        found = js_ts_engine.js_ts_local_types(
            generated.linked,
            {
                module_qn: [(start, end + 1, kind), (start, end, "class"), callers[0]],
                f"{_PROJECT}.gone": [callers[0]],
            },
        )

        assert found[module_qn][:2] == [None, None]
        assert found[module_qn][2] is not None
        assert found[f"{_PROJECT}.gone"] == [None]

    def test_a_file_gone_since_the_fold_has_no_answer(self, tmp_path: Path) -> None:
        read = Typed(_repo(tmp_path / "repo", {"a.js": "function f() {}\n"}), tmp_path)
        (read.repo / "a.js").unlink()

        assert set(read.engine()[f"{_PROJECT}.a"]) == {None}

    def test_the_compilers_class_of_an_expression_comes_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The source alone tells nothing of what `k()` hands back.
        source = _CLASSES + "function f(k) {\n  const a = k();\n  a.x();\n}\n"
        monkeypatch.setattr(
            TsBindings,
            "expression_type",
            lambda _bindings, _module, node: _LID if node.text == b"k()" else None,
        )
        monkeypatch.setattr(TsBindings, "_key", lambda _bindings, _module: "a.ts")

        read = Typed(_repo(tmp_path / "repo", {"a.ts": source}), tmp_path)

        assert read.python.expression_types == {("a.ts", 4, 12): _LID}
        assert read.of(f"{_PROJECT}.a.f")[0] == {"a": _LID}
        assert _assert_same(read).typed
        read.python.expression_types.clear()
        assert [found and found.types for found in read.engine()[f"{_PROJECT}.a"]] != [
            types for types, _spans in read.python.answers[f"{_PROJECT}.a"]
        ]

    def test_the_fold_leaves_nothing_for_the_calls_unasked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[dict[str, object]] = []
        real = engine_frame.engine()
        assert real is not None

        class Asked:
            def __getattr__(self, name: str) -> object:
                return getattr(real, name)

            def js_ts_index(self, *args: object, **kwargs: object) -> object:
                asked.append(kwargs)
                return real.js_ts_index(*args, **kwargs)

        class Frame:
            """The engine's frame as the JS/TS engine sees it: the rest of the
            run asks the real engine, whose class a comparison reads."""

            engine = Asked

            def __getattr__(self, name: str) -> object:
                return getattr(engine_frame, name)

        monkeypatch.setattr(index_engine, "PREVIEW", cs.JS_TS_LANGUAGES)
        monkeypatch.setattr(js_ts_engine, "engine_frame", Frame())
        parsers, queries = load_parsers()
        updater = GraphUpdater(
            ingestor=_StatefulIngestor(),
            repo_path=_repo(tmp_path / "repo", {"a.js": "function f() {}\n"}),
            parsers=parsers,
            queries=queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=tmp_path / "state",
            index_engine=parse_index_engine(_SELECTION),
        )

        updater.run(force=True)

        assert updater.js_ts_engine_index is not None
        assert updater.js_ts_engine_index.linked is None
        # An extension from before step 7 knows no such argument. Comparing the
        # engines indexes twice.
        assert asked
        assert not any(cs.EG_RUST_JS_TS_CALLS in kwargs for kwargs in asked)

    def test_an_extension_without_it_is_named(
        self, generated: Typed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.JS_TS_ENGINE_MISSING)):
            js_ts_engine.js_ts_local_types(generated.linked, {})

    def test_the_calls_need_the_index(self, generated: Typed) -> None:
        imports = generated.python.updater.factory.import_processor

        with pytest.raises(ValueError, match="calls needs index"):
            js_ts_engine.js_ts_index(
                generated.repo,
                _PROJECT,
                [],
                None,
                None,
                [],
                imports,
                lambda _names: [],
                index=False,
                calls=True,
            )
