"""What a whole Python file writes, on the Rust engine against Python's call
pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 6: the call pass takes a file's
functions, then what the module does when it is loaded, its classes' methods
and last the module itself (`CallProcessor.process_calls_in_file`). It decides
which function is a caller and by which name, whose body each call is in, and
what the variables of the functions around it lend a caller. A module runs its
bare decorators and refers to what its tables hold and to the methods that a
class names again. The engine does the same of its own trees
(`python_engine.python_file_edges`), where part 5 (`test_python_engine_edges.py`)
was asked caller by caller.

These tests index a repository on Python with the engine's fold of the same
files beside it, and hold what each file writes to Python's, with every edge's
caller and its properties: on corners of each rule (`CORNERS`, each with the
edges written out), on every Python source the tests write, whole and damaged,
and on generated files. What follows from the functions that one file hands to
another is held to Python's with them; its corners are in
`test_python_engine_callbacks.py`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag import engine_frame
from codebase_rag import exceptions as ex
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_calls_corpus import (
    CALLS_LIBRARY,
    generated_calling_sources,
)
from codebase_rag.tests.python_calls_harness import PROJECT
from codebase_rag.tests.python_edges_harness import Corner
from codebase_rag.tests.python_engine_corpus import written_snippets
from codebase_rag.tests.python_files_harness import (
    EngineFiles,
    WrittenFiles,
    assert_file_corner,
    assert_same_files,
    engine_files,
)

_SEEDS = (10401, 10402, 10403)
_GENERATED = 80
_DAMAGED = 260

_LIB = """\
import typing
def act(): ...
def other(): ...
def deco(made): return made
class Made:
    def __init__(self, made=None): ...
    def run(self): ...
    def deco(self, made): return made
class Plain:
    def run(self): ...
if typing.TYPE_CHECKING:
    def either(made): ...
else:
    def either(made): ...
"""


def _corner(text: str, writes: Mapping[str, str], **others: str) -> Corner:
    files = {f"{module}.py": source for module, source in others.items()}
    return Corner({"one.py": _LIB, **files, "a.py": text}, writes)


CORNERS: dict[str, Corner] = {
    "whose_call_it_is": _corner(
        """\
from one import act
act()  # of_the_module
class Shop:
    act()  # of_a_class
    kept = [act() for one in ()]  # of_a_class_in_a_list
    def run(self, one=act()):  # in_a_default
        act()  # of_a_method
        def inner(two=act()):  # in_an_inner_default
            act()  # of_an_inner
            class Local:
                act()  # of_an_inner_class
                def go(self):
                    act()  # of_an_inner_method
        lambda: act()  # in_a_lambda
def outer(one: act()) -> act():  # in_an_annotation
    act()  # of_a_function
if act():  # under_an_if
    def under():
        act()  # of_one_under_an_if
@act()  # in_a_decorator
def decorated():
    @act()  # in_an_inner_decorator
    def inner(): ...
""",
        {
            "of_the_module": "one.act",
            "of_a_class": "one.act",
            "of_a_class_in_a_list": "one.act",
            "in_a_default": "one.act",
            "of_a_method": "Shop.run> one.act",
            "in_an_inner_default": "Shop.run> one.act",
            "of_an_inner": "Shop.run.inner> one.act",
            "of_an_inner_class": "Shop.run.inner> one.act",
            "of_an_inner_method": "Shop.run.inner.Local.go> one.act",
            "in_a_lambda": "Shop.run> one.act",
            "in_an_annotation": "one.act, one.act",
            "of_a_function": "outer> one.act",
            "under_an_if": "one.act",
            "of_one_under_an_if": "under> one.act",
            "in_a_decorator": "one.act",
            "in_an_inner_decorator": "decorated> one.act",
        },
    ),
    # An annotation of a function's variable never runs.
    "a_call_in_an_annotation": _corner(
        """\
from one import act
here: act() = None  # of_the_module
class Shop:
    here: act() = None  # of_a_class
    def run(self):
        here: act() = None  # of_a_method
        here: act()  # alone
        self.here: act(act()) = act()  # of_an_attribute
        class Local:
            here: act() = None  # of_an_inner_class
""",
        {
            "of_the_module": "one.act",
            "of_a_class": "one.act",
            "of_a_method": "",
            "alone": "",
            "of_an_attribute": "Shop.run> one.act",
            "of_an_inner_class": "Shop.run> one.act",
        },
    ),
    "a_function_defined_twice": _corner(
        """\
import sys
from one import act, other
if sys.platform:
    def run():
        act()  # first
else:
    def run():
        other()  # second
class Shop:
    def go(self):
        act()  # first_method
    def go(self):
        other()  # second_method
""",
        {
            "first": "run> one.act",
            "second": "run@7> one.other",
            "first_method": "Shop.go> one.act",
            "second_method": "Shop.go@12> one.other",
        },
    ),
    "what_the_functions_around_lend": _corner(
        """\
from one import Made, Plain
def outer(given: Made, hidden: Made, twice: Made):
    made = Made()  # made
    twice = Plain()
    later = Made()
    def inner(hidden):
        made.run()  # lent
        given.run()  # a_parameter
        hidden.run()  # hidden
        twice.run()  # bound_twice
        def innermost():
            made.run()  # lent_twice
            hidden.run()  # hidden_between
            later = Plain()
            later.run()  # its_own
            nonlocal given
            given.run()  # declared
        class Local:
            def go(self):
                made.run()  # through_a_class
    lambda: made.run()  # in_a_lambda
class Shop:
    def run(self):
        made = Made()
        here = self
        def inner():
            made.run()  # of_a_method
            self.stop()  # its_self
            here.stop()  # its_self_again
    def stop(self): ...
""",
        {
            "made": "outer> new one.Made, outer> one.Made.__init__",
            "lent": "outer.inner> one.Made.run",
            "a_parameter": "outer.inner> one.Made.run",
            "hidden": "",
            "bound_twice": "",
            "lent_twice": "outer.inner.innermost> one.Made.run",
            "hidden_between": "",
            "its_own": "outer.inner.innermost> one.Plain.run",
            "declared": "",
            "through_a_class": "outer.inner.Local.go> one.Made.run",
            "in_a_lambda": "outer> one.Made.run",
            "of_a_method": "Shop.run.inner> one.Made.run",
            "its_self": "Shop.run.inner> a.Shop.stop, Shop.run.inner> a.Shop.stop",
            "its_self_again": "Shop.run.inner> a.Shop.stop",
        },
    ),
    "a_class_in_a_function": _corner(
        """\
from one import Made, act
def outer():
    class Local:
        def run(self):
            self.stop()  # itself
            def inner():
                self.stop()  # from_an_inner
            inner()  # inner
        def stop(self):
            act()  # act
    one = Local()  # made
    one.run()  # run
    def inner(two: Local):
        two.stop()  # annotated
        one.stop()  # lent
        class Local:
            def only(self): ...
        three = Local()  # its_own
        three.only()  # its_own_method
def another(one: "Local"):
    one.run()  # out_of_reach
class Shop:
    class Inner:
        def run(self):
            self.stop()  # of_an_inner_class
        def stop(self): ...
    def go(self, one: Inner):
        one.run()  # an_inner_type
""",
        {
            "itself": "outer.Local.run> a.outer.Local.stop, outer.Local.run> a.outer.Local.stop",
            "from_an_inner": "outer.Local.run.inner> a.outer.Local.stop, outer.Local.run.inner> a.outer.Local.stop",
            "inner": "outer.Local.run> a.outer.Local.run.inner",
            "act": "outer.Local.stop> one.act",
            "made": "outer> new a.outer.Local",
            "run": "outer> a.outer.Local.run",
            "annotated": "outer.inner> a.outer.Local.stop",
            "lent": "outer.inner> a.outer.Local.stop",
            "its_own": "outer.inner> new a.outer.inner.Local",
            "its_own_method": "outer.inner> a.outer.inner.Local.only",
            "out_of_reach": "another> a.outer.Local.run",
            "of_an_inner_class": "Shop.Inner.run> a.Shop.Inner.stop, Shop.Inner.run> a.Shop.Inner.stop",
            "an_inner_type": "Shop.go> a.Shop.Inner.run",
        },
    ),
    "a_bare_decorator": _corner(
        """\
import one
from one import Made, deco, either
from gone import act, wraps
alias = deco
made = Made()
@deco  # a_function
def run(): ...
@one.deco  # dotted
@deco  # second
def run_again(): ...
@Made  # a_class
def built(): ...
@either  # one_of_two
def one_of_two(): ...
@alias  # an_alias
def aliased(): ...
@made.deco  # a_method
def by_a_method(): ...
@act  # of_another_project
def foreign(): ...
@unknown.run  # a_guess
def guessed(): ...
@deco()  # called
def called(): ...
@deco  # on_a_class
class Shop:
    @deco  # on_a_method
    def run(self): ...
    def deco(self): ...
    @deco  # of_its_class
    def again(self): ...
def outer():
    @deco  # in_a_function
    def inner(): ...
""",
        {
            "a_function": "one.deco",
            "dotted": "one.deco",
            "second": "one.deco",
            "a_class": "new one.Made, one.Made.__init__",
            "one_of_two": "one.either+, one.either@14+",
            "an_alias": "one.deco",
            "a_method": "",
            "of_another_project": "",
            "a_guess": "",
            "called": "one.deco",
            "on_a_class": "one.deco",
            "on_a_method": "one.deco",
            "of_its_class": "a.Shop.deco?",
            "in_a_function": "",
        },
    ),
    "what_a_module_holds": _corner(
        """\
from one import Made, Plain, act, deco, other
TABLE = {"act": act, "more": [other]}  # a_table
LIST = [act, (other, Made)]  # a_list
handler = act  # a_name
class Shop:
    table = {"act": act}  # of_a_class
    handler = act  # a_name_of_a_class
@deco
class Decorated:
    table = [other]  # of_a_decorated_class
    class Inner:
        table = (act,)  # of_an_inner_class
    def run(self):
        return [act]  # of_a_method
def outer():
    return [act]  # of_a_function
def register(table={"act": act}): ...  # of_a_default
""",
        {
            "a_table": "ref one.act, ref one.other",
            "a_list": "ref one.Made.__init__, ref one.act, ref one.other",
            "a_name": "ref one.act, ref one.act",
            "of_a_class": "ref one.act",
            "a_name_of_a_class": "",
            "of_a_decorated_class": "ref one.other",
            "of_an_inner_class": "ref one.act",
            "of_a_method": "Decorated.run> ref one.act",
            "of_a_function": "outer> ref one.act",
            "of_a_default": "register> ref one.act",
        },
    ),
    "a_method_by_another_name": _corner(
        """\
class Shop:
    def run(self): ...
    def stop(self): ...
    go = run  # again
    halt = end = stop  # twice
    either = run if go else stop  # either
    handlers = [run]  # in_a_list
def outer():
    class Local:
        def run(self): ...
        go = run  # in_a_function
class Another:
    class Inner:
        def run(self): ...
        go = run  # in_a_class
""",
        {
            "again": "ref a.Shop.run",
            "twice": "ref a.Shop.stop",
            "either": "ref a.Shop.run, ref a.Shop.stop",
            "in_a_list": "ref a.Shop.run?",
            "in_a_function": "outer> ref a.outer.Local.run",
            "in_a_class": "ref a.Another.Inner.run",
        },
    ),
    "a_fixture": Corner(
        {
            "one.py": _LIB,
            "conftest.py": (
                "import pytest\n"
                "@pytest.fixture\n"
                "def shop(): ...\n"
                "@pytest.fixture\n"
                "def open_shop(shop): ...\n"
            ),
            "a.py": """\
import pytest
@pytest.fixture
def own(shop):
    shop.run()
""",
        },
        {},
    ),
    "a_file_without_a_call": _corner(
        """\
from one import act
def run():
    return act  # of_a_function
class Shop:
    def run(self):
        return act  # of_a_method
    def give(self):
        return self.run  # its_own
    def __add__(self, one): ...
    def add(self, one: "Shop"):
        return one + self  # an_operator
""",
        {
            "of_a_function": "run> ref one.act",
            "of_a_method": "Shop.run> ref one.act",
            "its_own": "Shop.give> ref a.Shop.run",
            "an_operator": "Shop.add> a.Shop.__add__",
        },
    ),
    # The grammar leaves `run` in `Shop` and out of its body.
    "a_class_with_an_unclosed_bracket": _corner(
        """\
from one import act
class Shop:
    def run(self):
        act()  # of_the_first
        self.stop()  # its_own
    def go(self, one: list[act"]):
        act()  # of_the_second
    def stop(self):
        act()  # of_the_last
""",
        {
            "of_the_first": "Shop.run> one.act",
            "its_own": "Shop.run> a.Shop.stop, Shop.run> a.Shop.stop",
            "of_the_second": "Shop.go> one.act",
            "of_the_last": "Shop.stop> one.act",
        },
    ),
    "a_long_chain": _corner(
        "class Chain:\n"
        "    def go(self) -> 'Chain': ...\n"
        f"Chain(){'.go()' * 63}  # as_long_as_is_read\n"
        f"Chain(){'.go()' * 65}  # too_long\n",
        {
            "as_long_as_is_read": ", ".join(["a.Chain.go"] * 63 + ["new a.Chain"]),
            "too_long": ", ".join(["a.Chain.go"] * 63 + ["new a.Chain"]),
        },
    ),
}


class TestTheEngineWritesAsPython:
    @pytest.mark.parametrize("name", CORNERS)
    def test_on_a_corner(self, name: str, tmp_path: Path) -> None:
        assert_file_corner(CORNERS[name], tmp_path)

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s.py": text for index, text in enumerate(written_snippets())
        }

        size = assert_same_files(
            WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)
        )

        assert size.edges > 2300

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        files = CALLS_LIBRARY | generated_calling_sources(
            random.Random(seed), _GENERATED
        )

        size = assert_same_files(
            WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)
        )

        assert size.edges > 750

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = {
            f"d{index:04d}/s.py": text
            for index, text in enumerate(rng.sample(written_snippets(), _DAMAGED))
        }
        sources |= generated_calling_sources(rng, _DAMAGED // 4)
        files = {path: damaged(rng, text) for path, text in sources.items()}
        repo = written_repo(tmp_path / "repo", CALLS_LIBRARY | files)

        size = assert_same_files(WrittenFiles(repo, tmp_path))

        assert size.edges > 600


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> WrittenFiles:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("files")
    files = CALLS_LIBRARY | generated_calling_sources(random.Random(3), 40)
    return WrittenFiles(written_repo(root / "repo", files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: WrittenFiles) -> None:
        def on(threads: int) -> EngineFiles:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine()

        one = on(1)

        for other in (generated.engine(), on(2)):
            assert other.files == one.files
            assert other.followed == one.followed

    def test_about_what_a_type_checker_says(self, tmp_path: Path) -> None:
        """A call that leaves the project writes nothing, and one whose
        definition is known leads there, whatever its name says."""
        text = "from one import act\nact()\nact(1)\nact(1, 2)\n"
        files = {"one.py": _LIB, "a.py": text}
        read = WrittenFiles(written_repo(tmp_path / "repo", files), tmp_path)
        module_qn = f"{PROJECT}.a"
        calls = [match.span() for match in re.finditer(r"act\(.*\)", text)]
        told = {calls[0]: f"{PROJECT}.one.other", calls[1]: ""}

        written = engine_files(read.linked, {}, {module_qn: told}).files[module_qn]

        assert written is not None
        assert [edge.target for edge in written["Module", module_qn]] == [
            f"{PROJECT}.one.other",
            f"{PROJECT}.one.act",
        ]

    def test_about_a_module_that_is_not_there(self, generated: WrittenFiles) -> None:
        gone = f"{PROJECT}.gone"

        found = engine_files(generated.linked, {}, {gone: {}})

        assert found.files == {gone: None}

    def test_an_extension_without_it_is_named(
        self, generated: WrittenFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.PYTHON_ENGINE_MISSING)):
            engine_files(generated.linked, {}, {})
