"""The types of a Python caller's variables on the Rust engine against
Python's call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 1: before the call pass resolves a
caller's calls, it types the variables the calls are made on
(`PythonTypeInferenceEngine.build_local_variable_type_map`), from its
annotations and from what the functions it calls return, in whichever file
those are. The engine answers the same of its own index and trees
(`python_engine.python_local_types`).

These tests index a repository on Python with the engine's fold of the same
files beside it, record what the call pass typed for every caller, then ask
the engine for the same callers and hold its answers to Python's. They do so
on corners of each rule (`CORNERS`, each with some of the answers written out,
so a corner both sides lost fails), on every Python source the tests write,
whole and damaged, and on generated files that bind, unpack, narrow and read
variables of a small library's classes, pytest's fixtures among them
(`python_types_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pytest
from codebase_rag.engine_frame import PythonLinkedHandle, RawPythonCaller
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.py.type_inference import PythonTypeInferenceEngine
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import notebook, written_snippets
from codebase_rag.tests.python_types_corpus import (
    TYPES_LIBRARY,
    generated_typed_sources,
)
from evals.cgr_graph import _StatefulIngestor
from tree_sitter import Node

from codebase_rag import engine_frame, python_engine
from codebase_rag import exceptions as ex

PROJECT = "demo"
_LID, _BOX = f"{PROJECT}.shapes.Lid", f"{PROJECT}.shapes.Box"
_SHOWN = 10
_SEEDS = (7101, 7102, 7103)
_GENERATED = 120
_DAMAGED = 260

type Files = Mapping[str, str | bytes]
type _Types = dict[str, str]


class Corner(NamedTuple):
    """Files, and the types some callers' variables have: by the caller's name
    in its module, by its own where it is the only one of that name."""

    files: Files
    types: Mapping[str, _Types]


class Typed:
    """An indexed repository with the types of each Python caller's variables,
    Python's and the engine's."""

    def __init__(self, repo: Path, scratch: Path, project: str = PROJECT) -> None:
        self.repo = repo
        self.answers: dict[str, dict[RawPythonCaller, _Types]] = {}
        self._callers: dict[str, list[_Types]] = {}
        parsers, queries = load_parsers()
        with pytest.MonkeyPatch.context() as patch:
            # Before the updater is made, which takes its languages' engines.
            fold_beside_pass_2(patch)
            updater = GraphUpdater(
                ingestor=_StatefulIngestor(),
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=project,
                skip_embeddings=True,
                state_dir=scratch / "state",
            )
            self._record(patch)
            updater.run(force=True)
        index = updater.python_engine_index
        assert index is not None, "the run did not reach stage 6"
        self.linked: PythonLinkedHandle = index.linked

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        typed = PythonTypeInferenceEngine.build_local_variable_type_map

        def recorded(
            engine: PythonTypeInferenceEngine,
            caller_node: Node,
            module_qn: str,
            class_context: str | None = None,
        ) -> _Types:
            found = typed(engine, caller_node, module_qn, class_context)
            # One built to answer a question of a circle knows only what the
            # rounds have found so far.
            if not engine._answers._open:
                caller = (
                    caller_node.start_byte,
                    caller_node.end_byte,
                    caller_node.type,
                    class_context,
                )
                self.answers.setdefault(module_qn, {})[caller] = dict(found)
                name = caller_node.child_by_field_name("name")
                if name is not None and name.text is not None:
                    of_name = self._callers.setdefault(name.text.decode(), [])
                    of_name.append(dict(found))
            return found

        patch.setattr(
            PythonTypeInferenceEngine, "build_local_variable_type_map", recorded
        )

    def asked(self) -> dict[str, list[RawPythonCaller]]:
        return {module_qn: list(held) for module_qn, held in self.answers.items()}

    def engine(self) -> dict[str, list[_Types | None]]:
        return python_engine.python_local_types(self.linked, self.asked())

    def of(self, caller: str) -> _Types:
        """What Python typed for the one caller of a name."""
        (types, *others) = self._callers[caller]
        assert all(other == types for other in others), caller
        return types


class Size(NamedTuple):
    """How many callers were compared, and how many types they have."""

    callers: int
    types: int


def _assert_same(read: Typed) -> Size:
    engine = read.engine()
    differences: list[str] = []
    types = 0
    for module_qn, held in read.answers.items():
        for (caller, python), found in zip(
            held.items(), engine[module_qn], strict=True
        ):
            types += len(python)
            if found != python:
                apart = {
                    name: (python.get(name), (found or {}).get(name))
                    for name in sorted({*python, *(found or {})})
                    if found is None or python.get(name) != found.get(name)
                }
                differences.append(f"{module_qn} {caller}: {apart}")
    assert not differences, (
        f"{len(differences)} callers are typed otherwise, each name's type on "
        f"Python and on the engine; the first {_SHOWN}:\n"
        + "\n".join(differences[:_SHOWN])
    )
    return Size(sum(map(len, read.answers.values())), types)


def _generated(rng: random.Random, count: int) -> Files:
    return TYPES_LIBRARY | generated_typed_sources(rng, count)


_SHAPES = """\
class Lid:
    def seal(self): ...


class Box:
    def lid(self) -> Lid:
        return Lid()
"""
_USES = "from shapes import Box, Lid\n"
CORNERS: dict[str, Corner] = {
    # A parameter keeps what it is annotated with, a local of a class of the
    # project gets the class's name.
    "an_annotation": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from typing import Annotated, Optional\n"
                "def f(a: Box, b: 'Box', c: Optional[Box], d: list['Box'], e: Annotated[Box, 1],"
                " g: Box | Lid, h: 'Box | None' = None, *i: Box, **j: Lid):\n"
                "    k: Lid = None\n    m: 'Lid'\n    k.seal()\n"
            ),
        },
        {
            "f": {
                "a": "Box",
                "b": "Box",
                "c": "Box",
                "d": "list[Box]",
                "e": "Box",
                "g": "Box | Lid",
                "h": "Box",
                "k": "Lid",
                "m": "Lid",
            }
        },
    ),
    # An annotation that names nothing gives the parameter an empty type, and
    # the attribute it is given to none.
    "an_annotation_without_a_name": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from typing import Optional\n"
                "class Held:\n"
                "    def __init__(self, a: 'Optional[ ]' = None, b: Box = None):\n"
                "        self.a = a\n        self.b = b\n"
                "    def f(self):\n        return self.a.seal()\n"
            ),
        },
        {
            "__init__": {"a": "", "b": "Box", "self.b": "Box"},
            "f": {"self.b": f"{PROJECT}.shapes.Box"},
        },
    ),
    "a_factory_of_another_file": Corner(
        {
            "shapes.py": _SHAPES,
            "makers.py": (
                "from shapes import Box, Lid\n"
                "def said() -> Box: ...\ndef made():\n    return Box()\n"
                "def through():\n    held = made()\n    return held\n"
                "def either(k):\n    if k:\n        return Box()\n    return Lid()\n"
                "def pair() -> tuple[Box, Lid]: ...\n"
                "def spelled():\n    return Box(), Lid()\n"
                "class Maker:\n    @classmethod\n    def box(cls):\n        return Box()\n"
            ),
            "pkg/__init__.py": "from makers import *\nfrom makers import made as built\n",
            "a.py": (
                "import makers as m\nfrom pkg import built, said\nfrom makers import *\n"
                "def f():\n    a, b, c = said(), built(), m.through()\n    d = either(1)\n"
                "    e, g = pair()\n    h = spelled()\n    j = Maker.box().lid()\n"
                "    k = Maker().box()\n"
            ),
        },
        {"f": {"j": _LID, "a": _BOX, "b": _BOX, "c": _BOX}},
    ),
    "functions_that_return_each_other": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "def one(k):\n    if k:\n        return two(k)\n    return Box()\n"
                "def two(k):\n    made = one(k)\n    return made\n"
                "def none():\n    return none()\n"
                "def f():\n    a, b, c = one(1), two(1), none()\n"
            ),
        },
        {"f": {"a": _BOX, "b": _BOX}},
    ),
    "the_attributes_of_an_instance": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "class Own:\n    top: Lid\n    low = Box()\n"
                "    def __init__(self, box: Box):\n        self.box = box\n"
                "        self.made = None\n        self.both = Box()\n"
                "    def fill(self):\n        self.made = Lid()\n        self.both = Lid()\n"
                "        return self\n"
                "    def use(self):\n        a = self.box\n        b = self.fill()\n"
                "def f():\n    own = Own(1)\n    a = own.box.lid()\n"
            ),
        },
        {
            "use": {
                "b": f"{PROJECT}.a.Own",
                "self.box": _BOX,
                "self.made": _LID,
                "self.top": "Lid",
                "a": _BOX,
                "b.top": _LID,
                "b.box": _BOX,
                "b.made": _LID,
            },
            "f": {"own": "Own", "own.top": _LID, "own.box": _BOX, "own.made": _LID},
        },
    ),
    "a_property": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from functools import cached_property\nclass Own:\n"
                "    @property\n    def said(self) -> Box: ...\n"
                "    @cached_property\n    def made(self):\n        return Lid()\n"
                "    def plain(self) -> Box: ...\n"
                "def f(own: Own):\n    a = own.said\n    b = own.made\n    c = own.plain\n"
                "    d = own.said.lid()\n"
            ),
        },
        {"f": {"own": "Own", "own.said": _BOX, "a": _BOX}},
    ),
    "what_a_with_binds": Corner(
        {
            "shapes.py": _SHAPES,
            "open/__init__.py": "from .one import *\nfrom .two import *\n",
            "open/one.py": (
                "from contextlib import contextmanager\nfrom shapes import Box\n"
                "@contextmanager\ndef opened():\n    yield Box()\n"
            ),
            "open/two.py": (
                "from contextlib import contextmanager\nfrom shapes import Lid\n"
                "@contextmanager\ndef opened():\n    yield Lid()\n"
            ),
            "a.py": _USES
            + (
                "from open import opened\nclass Own:\n"
                "    def __enter__(self) -> Box: ...\n    def __exit__(self, *a): ...\n"
                "class Same:\n    def __enter__(self):\n        return self\n"
                "def f():\n    with opened() as a, Own() as b, Same() as c:\n        pass\n"
            ),
        },
        {"f": {"a": _LID, "b": _BOX, "c": "Same"}},
    ),
    "what_a_loop_binds": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from typing import Iterator\n"
                "def every() -> Iterator[Box]: ...\ndef named() -> dict[str, Lid]: ...\n"
                "def f(held: list[Box]):\n    for a in held:\n        pass\n"
                "    for b in every():\n        pass\n"
                "    for c, d in named().items():\n        pass\n"
                "    for e, g in enumerate(held):\n        pass\n"
                "    for h, i in zip(every(), named().values()):\n        pass\n"
                "    for j in (Lid(), Lid()):\n        pass\n"
                "    k = [x.lid() for x in held]\n    m = k[0]\n"
            ),
        },
        {"f": {"held": "list[Box]", "x": "Box", "a": "Box", "b": "Box", "j": "Lid"}},
    ),
    "a_name_a_test_narrows": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "def f(a, b, c, d):\n    if isinstance(a, Box):\n        a.lid()\n"
                "    assert isinstance(b, (Box, Lid))\n"
                "    if not isinstance(c, Lid):\n        return\n"
                "    match d:\n        case Box() as e:\n            pass\n"
                "        case Lid() | Box() as g:\n            pass\n"
                "        case [h, *i]:\n            pass\n"
            ),
        },
        {"f": {"e": _BOX}},
    ),
    "a_name_bound_more_than_once": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "def f(k):\n    a = Box()\n    a = Lid()\n    b = Box()\n"
                "    if k:\n        b = Lid()\n    c = Box()\n    c = 1\n"
                "    d = Box()\n    d = other(d)\n    e = None\n    e = e or Box()\n"
                "    (g := Box()).lid()\n    def inner():\n        h = Box()\n        b = Box()\n"
                "    del a\n"
            ),
        },
        {
            "f": {
                "a": "Lid",
                "b": "Lid",
                "c": "Box",
                "d": "Box",
                "g": "Box",
                "e": "Box",
            },
            "inner": {"h": "Box", "b": "Box"},
        },
    ),
    "names_of_a_type": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from typing import NewType, TypeVar, Union\n"
                "T = TypeVar('T', bound=Box)\nN = NewType('N', Box)\nAlias = Box\n"
                "Both = Union[Box, Lid]\nMany = list[Lid]\n"
                "def same(x: T) -> T: ...\ndef some() -> Alias: ...\ndef many() -> Many: ...\n"
                "def f(a: T, b: N, c: Alias, d: Both, e: Many):\n"
                "    g, h, i = same(Lid()), some(), N(Box())\n"
                "    for j in many():\n        pass\n"
            ),
        },
        {
            "f": {
                "a": _BOX,
                "b": "N",
                "c": "Alias",
                "d": "Both",
                "e": "Many",
                "g": "T",
                "h": "Alias",
                "i": "N",
            }
        },
    ),
    # A name of its own that a function calls `T` too leaves the module's alone.
    "a_type_variable_beside_a_nonlocal": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from typing import TypeVar\nT = TypeVar('T', bound=Box)\n"
                "def f(a: T):\n    T = 1\n"
                "    def inner():\n        nonlocal T\n        T = 2\n"
            ),
        },
        {"f": {"a": _BOX, "T": "int"}},
    ),
    # A comma too many leaves an error of no nodes beside the parameters, which
    # once made Python give the whole function up.
    "a_comma_too_many_in_type_parameters": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES + "def f[T: Box,,](a: T, b: Box):\n    pass\n",
        },
        {"f": {"a": _BOX, "b": "Box"}},
    ),
    "an_operator": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "class Sum:\n    def __add__(self, other) -> Box: ...\n"
                "    def __or__(self, other):\n        return self\n"
                "    def __getitem__(self, key) -> Lid: ...\n"
                "def f(s: Sum):\n    a = s + 1\n    b = s | 2\n    c = s['k']\n    d = s * 3\n"
            ),
        },
        {"f": {"s": "Sum", "b": f"{PROJECT}.a.Sum", "a": _BOX}},
    ),
    "a_method_of_the_class_itself": Corner(
        {
            "shapes.py": _SHAPES,
            "a.py": _USES
            + (
                "from typing import Self\nclass Top:\n    @classmethod\n    def new(cls):\n"
                "        return cls()\n    def me(self) -> Self: ...\n"
                "    @staticmethod\n    def spare(box: Box):\n        return box\n"
                "class Low(Top):\n    def go(self):\n        a = self.new()\n"
                "        b = self.me()\n        c = super().me()\n"
                "    @classmethod\n    def went(cls):\n        d = cls.new()\n        e = cls()\n"
                "def f():\n    g, h, i = Low.new(), Low().me(), Top.spare(1)\n"
            ),
        },
        {
            "go": {"a": f"{PROJECT}.a.Low", "b": f"{PROJECT}.a.Low"},
            "went": {"d": f"{PROJECT}.a.Low"},
            "f": {"g": f"{PROJECT}.a.Low", "h": f"{PROJECT}.a.Low", "i": _BOX},
        },
    ),
    "a_fixture": Corner(
        {
            "shapes.py": _SHAPES,
            "conftest.py": (
                "import pytest\nfrom shapes import Box, Lid\n"
                "@pytest.fixture\ndef box():\n    return Box()\n"
                "@pytest.fixture(name='lid')\ndef made(box):\n    yield box\n"
            ),
            "near/conftest.py": (
                "import pytest\nfrom shapes import Lid\n"
                "@pytest.fixture\ndef box(box):\n    return Lid()\n"
            ),
            "near/test_a.py": (
                "import pytest\n@pytest.fixture\ndef own(box):\n    return box\n"
                "def test_it(box, lid, own, other):\n    box.x()\n"
                "class TestIt:\n    @pytest.fixture\n    def lid(self):\n        return 1\n"
                "    def test_in(self, lid, box):\n        self.held = box\n"
            ),
            "test_b.py": "def test_far(box, lid):\n    held = lid\n",
        },
        {
            "test_it": {"box": _LID, "lid": _LID, "own": _LID},
            "test_in": {"box": _LID, "self.held": _LID},
            "test_far": {"box": _BOX, "lid": _BOX, "held": _BOX},
        },
    ),
    "a_class_of_another_language": Corner(
        {
            "shapes.py": _SHAPES,
            "box.ts": "export class Tin {}\nexport class Box {}\n",
            "a.py": "def f(tin, a: 'Tin'):\n    b = Tin()\n    c = Box()\n",
        },
        {"f": {"a": "Tin", "b": "Tin", "c": "Box"}},
    ),
    "a_notebook": Corner(
        {
            "shapes.py": _SHAPES,
            "n.ipynb": notebook(
                "from shapes import Box\n",
                "def f(a: Box):\n    b = a.lid()\n",
                "%magic\n",
            ),
        },
        {"f": {"a": "Box", "b": _LID}},
    ),
    "a_byte_that_is_no_utf_8": Corner(
        {
            "a.py": (
                b"class Box:\n    @wr\xe9p\n    def go(self):\n        self.a = Box()\n"
                b"        b = self.a\n\n    def b\xe9(self, \xe9) -> 'Box':\n        pass\n"
            ),
        },
        {
            "go": {
                "self.a": "Box",
                "b": "Box",
                "self.a.a": f"{PROJECT}.a.Box",
                "b.a": f"{PROJECT}.a.Box",
                "self.a.a.a": f"{PROJECT}.a.Box",
                "b.a.a": f"{PROJECT}.a.Box",
                "self.a.a.a.a": f"{PROJECT}.a.Box",
                "b.a.a.a": f"{PROJECT}.a.Box",
                "self.a.a.a.a.a": f"{PROJECT}.a.Box",
                "b.a.a.a.a": f"{PROJECT}.a.Box",
            }
        },
    ),
}

# Enough files for the engine to share them among its threads.
_POOLED = 16
_LEVELS = 1500


def _nested(before: str, inside: str, after: str, levels: int = _LEVELS) -> str:
    return f"{before * levels}{inside}{after * levels}"


_DEEP = {
    "a_chain_of_calls": f"def f(a: Box):\n    b = {_nested('', 'a', '.lid()')}\n",
    "a_chain_of_operands": f"def f(a: Box):\n    b = {_nested('', 'a', ' or a')}\n",
    "an_annotation": f"def f(a: {_nested('Optional[', 'Box', ']', 500)}):\n    b = a\n",
    "a_pattern": f"def f(a: Box):\n    {_nested('(', 'b', ',)')} = a\n",
    "branches": "def f(a: Box):\n    b = "
    + _nested("a if a else ", "a", "")
    + "\n    if a:\n        c = a\n"
    + "    elif b:\n        c = b\n" * 100,
    "functions_that_return_the_next": "".join(
        f"def g{at}():\n    return g{at + 1}()\n" for at in range(200)
    )
    + "def g200():\n    return Box()\ndef f():\n    a = g0()\n",
}


class TestTheTypesArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, types = CORNERS[corner]
        read = Typed(written_repo(tmp_path / "repo", files), tmp_path)

        assert {caller: read.of(caller) for caller in types} == types
        _assert_same(read)

    @pytest.mark.parametrize("deep", sorted(_DEEP))
    def test_on_code_nested_deeper_than_a_stack(
        self, deep: str, tmp_path: Path
    ) -> None:
        """The engine walks each on a worker's own stack, which is smaller
        than the one Python runs on."""
        files = {
            f"d{index:02d}.py": f"from shapes import Box, Lid\n{_DEEP[deep]}"
            for index in range(_POOLED)
        }
        repo = written_repo(tmp_path / "repo", {"shapes.py": _SHAPES} | files)

        assert _assert_same(Typed(repo, tmp_path)).types >= _POOLED

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s.py": text for index, text in enumerate(written_snippets())
        }

        size = _assert_same(Typed(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed: it held 9,018 callers with
        # 2,241 types when this was written.
        assert size.callers > 7800
        assert size.types > 1900

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_functions(self, seed: int, tmp_path: Path) -> None:
        files = _generated(random.Random(seed), _GENERATED)

        size = _assert_same(Typed(written_repo(tmp_path / "repo", files), tmp_path))
        # 1,010 callers or more for each seed, with 297,000 types, most of them
        # of attributes of attributes.
        assert size.callers > 880
        assert size.types > 250_000

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = {
            f"d{index:04d}/s.py": text
            for index, text in enumerate(rng.sample(written_snippets(), _DAMAGED))
        }
        sources |= generated_typed_sources(rng, _DAMAGED // 4)
        files = {path: damaged(rng, text) for path, text in sources.items()}

        size = _assert_same(
            Typed(written_repo(tmp_path / "repo", TYPES_LIBRARY | files), tmp_path)
        )
        # 1,168 callers with 168,000 types.
        assert size.callers > 1000
        assert size.types > 140_000


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Typed:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("typed")
    return Typed(written_repo(root / "repo", _generated(random.Random(1), 40)), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Typed) -> None:
        def on(threads: int) -> dict[str, list[_Types | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        assert one == generated.engine()
        assert on(2) == one

    def test_in_another_order(self, generated: Typed) -> None:
        """What is known of a file answers the next one's questions, so an
        answer that leaned on who asked first would show."""
        answered = generated.engine()
        asked = {
            module_qn: list(reversed(callers))
            for module_qn, callers in reversed(generated.asked().items())
        }

        found = python_engine.python_local_types(generated.linked, asked)

        assert {name: list(reversed(held)) for name, held in found.items()} == answered

    def test_a_caller_its_file_does_not_hold_has_no_answer(
        self, generated: Typed
    ) -> None:
        module_qn, callers = next(iter(generated.asked().items()))
        start, end, kind, class_qn = callers[0]

        found = python_engine.python_local_types(
            generated.linked,
            {
                module_qn: [
                    (start, end + 1, kind, class_qn),
                    (start, end, "class", class_qn),
                    callers[0],
                ],
                f"{PROJECT}.gone": [callers[0]],
            },
        )

        assert found[module_qn][:2] == [None, None]
        assert found[module_qn][2] is not None
        assert found[f"{PROJECT}.gone"] == [None]

    def test_a_file_gone_since_the_fold_has_no_answer(self, tmp_path: Path) -> None:
        files = {"a.py": "def f(a: int):\n    pass\n"}
        read = Typed(written_repo(tmp_path / "repo", files), tmp_path)
        module_qn = f"{PROJECT}.a"
        types = read.engine()[module_qn]
        assert {"a": "int"} in types

        (read.repo / "a.py").unlink()

        assert read.engine() == {module_qn: [None] * len(types)}

    def test_an_extension_without_it_is_named(
        self, generated: Typed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.PYTHON_ENGINE_MISSING)):
            python_engine.python_local_types(generated.linked, {})
