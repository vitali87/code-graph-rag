"""What a name means where a Python call stands, on the Rust engine against
Python's call pass.

docs/reports/PHASE4_PYTHON.md, step 7, part 2: an import binds its name where
it stands, for the code that runs after it in the same scope or looks the name
up from a scope within. The call pass therefore asks of each bare name which
import it is there (`CallResolver._py_scope_visible_import`), which definitions
it may be where that is not sure (`_py_possible_import_targets`), and where an
imported name leads (`_resolve_python_direct_target`). The engine answers the
same of its own index and trees (`python_engine.python_imports`).

These tests index a repository on Python with the engine's fold of the same
files beside it and hold the engine's answers to Python's for every name the
call pass asked about, and for names drawn at random places. They do so on
corners of each rule (`CORNERS`, each with the answers written out, so a corner
both sides lost fails), on every Python source the tests write, whole and
damaged, and on generated files whose few names are imported, bound and dropped
over and over (`python_imports_corpus.py`).
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

import pytest
import tree_sitter_python
from tree_sitter import Language, Node, Parser

from codebase_rag import constants as cs
from codebase_rag import engine_frame, python_engine
from codebase_rag import exceptions as ex
from codebase_rag.engine_frame import PythonLinkedHandle
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_resolver import CallResolver
from codebase_rag.python_engine import PythonNameAsked, PythonNameMeaning
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_engine_beside import fold_beside_pass_2
from codebase_rag.tests.python_engine_corpus import notebook, written_snippets
from codebase_rag.tests.python_imports_corpus import (
    IMPORTS_LIBRARY,
    generated_importing_sources,
)
from evals.cgr_graph import _StatefulIngestor

PROJECT = "demo"
_SHOWN = 10
_SEEDS = (8101, 8102, 8103)
_GENERATED = 80
_DRAWN = 4
_DAMAGED = 260
_PARSER = Parser(Language(tree_sitter_python.language()))

type Files = Mapping[str, str | bytes]
# What a name means: the definition one import gives it, the definitions it may
# be, or None where no import has a say.
type Means = str | tuple[str, ...] | None


class Corner(NamedTuple):
    """Files, and what the first name on each marked line of `a.py` means."""

    files: Files
    means: Mapping[str, Means]


class Named:
    """An indexed repository, with what the call pass asked and was told."""

    def __init__(self, repo: Path, scratch: Path, project: str = PROJECT) -> None:
        self.repo = repo
        # The run's own answers: the questions of `_py_scope_visible_import`
        # and the imported names of `_resolve_python_direct_target`.
        self.meanings: dict[PythonNameAsked, tuple[str, str | None]] = {}
        self.targets: dict[str, str | None] = {}
        self._asked: dict[PythonNameAsked, None] = {}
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
        self.resolver = updater.factory.call_processor._resolver
        self.paths = updater.factory.definition_processor.module_qn_to_file_path

    def _record(self, patch: pytest.MonkeyPatch) -> None:
        visible = CallResolver._py_scope_visible_import
        depends = CallResolver._python_call_is_position_dependent
        direct = CallResolver._resolve_python_direct_target

        def asked(
            resolver: CallResolver,
            module_qn: str,
            name: str,
            caller_qn: str | None,
            point: int | None,
        ) -> PythonNameAsked:
            local = resolver.python_local_names.get(caller_qn or "", ())
            is_local = name in local or name.partition(".")[0] in local
            found = PythonNameAsked(module_qn, name, caller_qn, point, is_local)
            self._asked[found] = None
            return found

        def meant(
            resolver: CallResolver,
            module_qn: str,
            call_name: str,
            caller_qn: str | None,
            call_point: int | None = None,
        ) -> tuple[str, str | None]:
            found = visible(resolver, module_qn, call_name, caller_qn, call_point)
            question = asked(resolver, module_qn, call_name, caller_qn, call_point)
            assert self.meanings.setdefault(question, found) == found, question
            return found

        def dependent(
            resolver: CallResolver,
            module_qn: str,
            caller_qn: str | None,
            call_name: str,
        ) -> bool:
            asked(resolver, module_qn, call_name, caller_qn, None)
            return depends(resolver, module_qn, caller_qn, call_name)

        def followed(
            resolver: CallResolver, imported_qn: str, call_name: str
        ) -> tuple[str, str] | None:
            found = direct(resolver, imported_qn, call_name)
            self.targets[imported_qn] = None if found is None else found[1]
            return found

        patch.setattr(CallResolver, "_py_scope_visible_import", meant)
        patch.setattr(CallResolver, "_python_call_is_position_dependent", dependent)
        patch.setattr(CallResolver, "_resolve_python_direct_target", followed)

    @property
    def asked(self) -> list[PythonNameAsked]:
        """What the call pass asked of the project's own modules."""
        return [asked for asked in self._asked if asked.module_qn in self.paths]

    def python(self, asked: PythonNameAsked) -> PythonNameMeaning:
        """What the call pass says to all the questions of a name."""
        resolver = self.resolver
        module_qn, name, caller_qn, point, is_local = asked
        local = frozenset({name, name.partition(".")[0]}) if is_local else frozenset()
        resolver.python_local_names = {caller_qn or "": local}
        kind, target = resolver._py_scope_visible_import(
            module_qn, name, caller_qn, point
        )
        return PythonNameMeaning(
            kind,
            target,
            None
            if "." in name
            else resolver._py_possible_import_targets(
                name, module_qn, caller_qn, point
            ),
            resolver.python_import_at(module_qn, name, caller_qn, point),
            resolver.python_class_at(module_qn, name, caller_qn, point),
            resolver._python_call_is_position_dependent(module_qn, caller_qn, name),
        )

    def engine(
        self, asked: Iterable[PythonNameAsked], imported: Iterable[str] = ()
    ) -> tuple[list[PythonNameMeaning], list[str | None]]:
        return python_engine.python_imports(self.linked, list(asked), list(imported))

    def source(self, module_qn: str) -> bytes:
        """The Python of a module, a notebook's cells as one; nothing for one
        of another language."""
        path = self.paths[module_qn]
        return self.resolver._python_view(module_qn, path) or b""

    def drawn(self, rng: random.Random, each: int) -> list[PythonNameAsked]:
        """`each` names of every caller, at places drawn from its module."""
        found: list[PythonNameAsked] = []
        registry = self.resolver.function_registry
        for module_qn in sorted(self.paths):
            names = _names(self.source(module_qn))
            callers = (qn for qn, _ in registry.find_with_prefix(module_qn))
            for caller_qn in (module_qn, *sorted(callers)) if names else ():
                for name, _ in rng.choices(names, k=each):
                    _, point = rng.choice(names)
                    is_local = rng.random() < 0.5
                    found.append(
                        PythonNameAsked(module_qn, name, caller_qn, point, is_local)
                    )
        return found


def _names(source: bytes) -> list[tuple[str, int]]:
    """Each name in `source`, `b.c` of an `a = b.c` among them, and its byte."""
    found: list[tuple[str, int]] = []
    pending: list[Node] = [_PARSER.parse(source).root_node]
    while pending:
        node = pending.pop()
        pending.extend(node.children)
        text = node.text or b""
        is_name = node.type == cs.TS_PY_IDENTIFIER
        if is_name or (node.type == cs.TS_PY_ATTRIBUTE and b"(" not in text):
            found.append((text.decode(errors="replace"), node.start_byte))
    return found


def _spelled(answer: PythonNameMeaning) -> Means:
    def own(name: str) -> str:
        return name.removeprefix(f"{PROJECT}.")

    if answer.possible is not None:
        return tuple(map(own, answer.possible))
    return None if answer.target is None else own(answer.target)


class Size(NamedTuple):
    """How many names were asked about, how many of them some import has, how
    many may be more than one definition, and how many imported names were
    followed."""

    asked: int
    bound: int
    unsure: int
    followed: int


def _assert_same(read: Named, others: Iterable[PythonNameAsked] = ()) -> Size:
    asked = [*read.asked, *others]
    python = [read.python(name) for name in asked]
    engine, targets = read.engine(asked, read.targets)
    differences = [
        f"{name}:\n  Python {ours}\n  engine {theirs}"
        for name, ours, theirs in zip(asked, python, engine, strict=True)
        if ours != theirs
    ]
    differences += [
        f"{name}:\n  Python {ours}\n  engine {theirs}"
        for (name, ours), theirs in zip(read.targets.items(), targets, strict=True)
        if ours != theirs
    ]
    assert not differences, (
        f"{len(differences)} names mean something else on the engine; "
        f"the first {_SHOWN}:\n" + "\n".join(differences[:_SHOWN])
    )
    for name, ours in zip(asked, python, strict=True):
        during = read.meanings.get(name)
        assert during in (None, (ours.kind, ours.target)), name
    return Size(
        len(asked),
        sum(meaning.target is not None for meaning in python),
        sum(len(meaning.possible or ()) > 1 for meaning in python),
        len(targets),
    )


_LIB: Files = {
    "one.py": "def run(): ...\ndef stop(): ...\nclass Job:\n    def run(self): ...\n",
    "two.py": "def run(): ...\ndef stop(): ...\nclass Job: ...\n",
}


def _corner(text: str, means: Mapping[str, Means], **others: str) -> Corner:
    files = {f"{module}.py": source for module, source in others.items()}
    return Corner({**_LIB, **files, "a.py": text}, means)


CORNERS: dict[str, Corner] = {
    # An import holds from where it stands, in its own function only.
    "a_function_s_own": _corner(
        """\
from one import run
def go():
    run()  # before
    from two import run
    run()  # after
def back():
    run()  # beside
run()  # module
""",
        {
            "before": None,
            "after": "two.run",
            "beside": "one.run",
            "module": "one.run",
        },
    ),
    # A parameter, a lambda's too, takes the name from the module's import; a
    # comprehension's own name is its alone.
    "a_parameter": _corner(
        """\
from one import run
def go(run):
    run()  # parameter
def back():
    return (lambda run:
        run())  # lambda
""",
        {"parameter": None, "lambda": None},
    ),
    # What `as` binds is the function's own, also where the grammar puts the `as`
    # into the last part of what stands before it.
    "bound_by_as": _corner(
        """\
from one import run
def go():
    with (open("a") as run):
        run()  # parentheses
def back():
    with lambda: 0 as run:
        run()  # lambda
def again():
    with 1 if go else 2 as run:
        run()  # choice
def last():
    try: go()
    except 1 if go else 2 as run:
        run()  # except
""",
        {"parentheses": None, "lambda": None, "choice": None, "except": None},
    ),
    # Either branch may have run.
    "two_branches": _corner(
        """\
try:
    from one import run
except ImportError:
    from two import run
run()  # module
def go():
    run()  # function
""",
        {"module": ("one.run", "two.run"), "function": ("one.run", "two.run")},
    ),
    # A function called before the second import reads the first.
    "called_before_it_is_bound_again": _corner(
        """\
from one import run
def go():
    run()  # called
go()
from two import run
run()  # last
""",
        {"called": ("one.run", "two.run"), "last": "two.run"},
    ),
    # Never called before the second import, it reads that one.
    "bound_twice": _corner(
        """\
from one import run
from two import run
def go():
    run()  # function
""",
        {"function": "two.run"},
    ),
    # Another function may have written the module's name.
    "a_global_written_elsewhere": _corner(
        """\
from one import run
def swap():
    global run
    from two import run
def go():
    run()  # reader
""",
        {"reader": ("one.run", "two.run")},
    ),
    # `nonlocal` writes the name of the function around it.
    "a_nonlocal": _corner(
        """\
def go():
    from one import run
    def swap():
        nonlocal run
        from two import run
    swap()
    run()  # outer
""",
        {"outer": ("one.run", "two.run")},
    ),
    # A class body's import is the body's own: its methods do not see it.
    "a_class_body": _corner(
        """\
from one import run
class Kept:
    from two import run
    run()  # body
    def go(self):
        run()  # method
""",
        {"body": "two.run", "method": "one.run"},
    ),
    # A star brings a name unless what comes later takes it.
    "a_star": _corner(
        """\
from one import *
run()  # star
def stop(): ...
def go():
    stop()  # own
""",
        {"star": "one.run", "own": None},
    ),
    # `__all__` says what a star brings.
    "a_star_that_names_its_own": _corner(
        """\
from one import run, stop
from three import *
run()  # listed
stop()  # left
""",
        {"listed": "three.run", "left": "one.stop"},
        three="__all__ = ['run']\ndef run(): ...\ndef stop(): ...\n",
    ),
    # Stars in a circle lead to what each brought before it.
    "a_circle_of_stars": _corner(
        """\
from left import *
run()  # circle
""",
        {"circle": ("one.run",)},
        left="from right import *\n",
        right="from left import *\nfrom one import run\n",
    ),
    # A name that is dropped is not there any more.
    "deleted": _corner(
        """\
from one import run
run()  # there
del run
run()  # gone
""",
        {"there": "one.run", "gone": None},
    ),
    # An outer function defined twice: no definition is named after the inner
    # one alone, so what the inner one binds says whose the name is.
    "an_outer_function_defined_twice": _corner(
        """\
from one import run
from two import run
def outer(): ...
def outer():
    def inner(run):
        run()  # inner
""",
        {"inner": None},
    ),
    # A notebook's cells are one module.
    "a_notebook": Corner(
        {
            **_LIB,
            "a.ipynb": notebook(
                "from one import run\n",
                "def go():\n    from two import run\n    run()  # function\n",
                "run()  # module\n",
            ),
        },
        {"function": "two.run", "module": "one.run"},
    ),
    # Python 2 and half-edited files are read by cgr's own grammar.
    "python_2": _corner(
        """\
from one import run
def go():
    from two import run
    print "x"
    run()  # function
run()  # module
""",
        {"function": "two.run", "module": "one.run"},
    ),
    # A byte order mark and letters of more than one byte move no column.
    "beyond_ascii": _corner(
        """\
\ufefffrom one import run
if 'é' and run():  # module
    été = 'ü'; from two import run
été = 'é', run()  # after
""",
        {"module": "one.run", "after": ("one.run", "two.run")},
    ),
}
# What a worker's stack is too small for, if a walk took a frame for each level,
# and how many files hold it, so that a worker reads one.
_LEVELS = 1500
_POOLED = 2
# Python's walk from one module to the next is a call within a call.
_HANDED_ON = 100


def _nested(before: str, after: str, levels: int = _LEVELS) -> str:
    return f"{before * levels}run(){after * levels}\n"


def _functions(levels: int) -> str:
    lines = [f"{'  ' * at}def f{at}(stop=run()):\n" for at in range(levels)]
    pad = "  " * levels
    return f"{''.join(lines)}{pad}from two import run\n{pad}run()\n"


_DEEP = {
    "a_chain_of_calls": _nested("", ".run()"),
    "a_chain_of_operands": _nested("", " or stop"),
    "parentheses": _nested("(", ")"),
    "parentheses_python_reads": _nested("(", ")", 90),
    "lambdas": _nested("lambda stop: ", "", 300),
    "choices": _nested("stop if run else ", ""),
    "branches": "if run():\n    from two import run\n"
    + "elif run():\n    from one import run\n" * 300
    + "run()\n",
    "functions": _functions(60),
    "functions_python_cannot_read": _functions(110),
}
_MARKED = re.compile(rb"(?P<name>run|stop|Job)\(.*# (?P<label>\w+)$", re.MULTILINE)


class TestTheMeaningsArePythons:
    @pytest.mark.parametrize("corner", sorted(CORNERS))
    def test_on_each_corner(self, corner: str, tmp_path: Path) -> None:
        files, means = CORNERS[corner]
        read = Named(written_repo(tmp_path / "repo", files), tmp_path)
        (module_qn,) = (qn for qn, path in read.paths.items() if path.stem == "a")
        called = {
            (asked.name, asked.call_point): asked
            for asked in read.asked
            if asked.module_qn == module_qn
        }
        asked = {
            mark["label"].decode(): called[mark["name"].decode(), mark.start()]
            for mark in _MARKED.finditer(read.source(module_qn))
        }

        answers, _ = read.engine(asked[label] for label in means)

        assert {
            label: _spelled(answer)
            for label, answer in zip(means, answers, strict=True)
        } == dict(means)
        _assert_same(read, read.drawn(random.Random(1), _DRAWN))

    @pytest.mark.parametrize("deep", sorted(_DEEP))
    def test_on_code_nested_deeper_than_a_stack(
        self, deep: str, tmp_path: Path
    ) -> None:
        """The engine reads each on a worker's own stack, which is smaller
        than the one Python runs on."""
        files = {
            f"d{index:02d}.py": f"from one import run, stop\n{_DEEP[deep]}"
            for index in range(_POOLED)
        }
        repo = written_repo(tmp_path / "repo", {**_LIB, **files})

        assert _assert_same(Named(repo, tmp_path)).bound >= _POOLED

    @pytest.mark.parametrize("brought", ["run", "*"])
    def test_on_a_name_handed_on_by_many_modules(
        self, brought: str, tmp_path: Path
    ) -> None:
        files = {
            f"m{at:03d}.py": f"from m{at + 1:03d} import {brought}\n"
            for at in range(_HANDED_ON)
        }
        files |= {
            f"m{_HANDED_ON}.py": "def run(): ...\n",
            "a.py": "from m000 import run\nrun()\n",
        }
        read = Named(written_repo(tmp_path / "repo", files), tmp_path)

        _assert_same(read)
        assert read.targets[f"{PROJECT}.m000.run"] == f"{PROJECT}.m{_HANDED_ON}.run"

    def test_on_every_python_source_the_tests_write(self, tmp_path: Path) -> None:
        files = {
            f"s{index:04d}/s.py": text for index, text in enumerate(written_snippets())
        }

        size = _assert_same(Named(written_repo(tmp_path / "repo", files), tmp_path))
        # The corpus must not shrink unnoticed: of 9,945 names 1,998 were an
        # import's when this was written.
        assert size.asked > 8500
        assert size.bound > 1700
        assert size.followed > 350

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_on_generated_files(self, seed: int, tmp_path: Path) -> None:
        rng = random.Random(seed)
        files = IMPORTS_LIBRARY | generated_importing_sources(rng, _GENERATED)
        read = Named(written_repo(tmp_path / "repo", files), tmp_path)

        size = _assert_same(read, read.drawn(rng, _DRAWN))
        # 5,600 names or more for each seed, 300 of them an import's for sure
        # and 712 one of several definitions.
        assert size.asked > 5000
        assert size.bound > 250
        assert size.unsure > 600

    def test_on_damaged_sources(self, tmp_path: Path) -> None:
        rng = random.Random(_SEEDS[0])
        sources = {
            f"d{index:04d}/s.py": text
            for index, text in enumerate(rng.sample(written_snippets(), _DAMAGED))
        }
        sources |= generated_importing_sources(rng, _DAMAGED // 4)
        files = {path: damaged(rng, text) for path, text in sources.items()}
        repo = written_repo(tmp_path / "repo", IMPORTS_LIBRARY | files)
        read = Named(repo, tmp_path)

        size = _assert_same(read, read.drawn(rng, _DRAWN))
        # 8,363 names, 511 of them an import's and 701 one of several.
        assert size.asked > 7000
        assert size.bound > 400
        assert size.unsure > 550


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Named:
    """One generated repository, for the tests that ask the engine again."""
    root = tmp_path_factory.mktemp("named")
    files = IMPORTS_LIBRARY | generated_importing_sources(random.Random(1), 40)
    return Named(written_repo(root / "repo", files), root)


class TestTheEngineIsAsked:
    def test_on_one_thread_two_and_every_core(self, generated: Named) -> None:
        def on(threads: int) -> tuple[list[PythonNameMeaning], list[str | None]]:
            made = engine_frame.new_engine(threads)
            assert made is not None, "the extension lacks the engine; rebuild it"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda: made)
                return generated.engine(generated.asked, generated.targets)

        one = on(1)

        assert one == generated.engine(generated.asked, generated.targets)
        assert on(2) == one

    def test_in_another_order(self, generated: Named) -> None:
        """What is known of a name answers the next one's questions, so an
        answer that leaned on who asked first would show."""
        names, imported = generated.asked, list(generated.targets)
        meanings, targets = generated.engine(names, imported)

        again = generated.engine(reversed(names), reversed(imported))

        assert again == (meanings[::-1], targets[::-1])

    def test_a_module_the_project_does_not_have_is_another_s(
        self, generated: Named
    ) -> None:
        gone = PythonNameAsked(f"{PROJECT}.gone", "run", None, None)

        (meaning,), (target,) = generated.engine([gone], [f"{PROJECT}.gone.run"])

        assert meaning == generated.python(gone)
        assert meaning.kind == "fallback"
        assert target is None

    def test_a_file_gone_since_the_fold_says_nothing(self, tmp_path: Path) -> None:
        files = {**_LIB, "a.py": "from one import run\nrun()\n"}
        read = Named(written_repo(tmp_path / "repo", files), tmp_path)
        (asked,) = (name for name in read.asked if name.call_point is not None)
        assert read.engine([asked])[0][0].target == f"{PROJECT}.one.run"

        (read.repo / "a.py").unlink()

        assert read.engine([asked])[0][0].kind == "none"

    def test_an_extension_without_it_is_named(
        self, generated: Named, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_frame, "engine", object)

        with pytest.raises(RuntimeError, match=re.escape(ex.PYTHON_ENGINE_MISSING)):
            python_engine.python_imports(generated.linked, [], [])
