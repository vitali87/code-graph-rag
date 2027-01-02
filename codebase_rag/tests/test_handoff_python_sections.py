"""Python's own sections of the project index hand-off, format version 4.

docs/reports/PHASE4_PYTHON.md, sections 7 and 11 (step 2). The index Python
writes holds, beside the sections every language fills and Go's and JS/TS's,
the tables Python's analysis keeps: `__all__`, the order imports bind their
names, the names two imports bind, the imports that do not run at load, what
a module's namespace holds once it has run, the folded overload stubs, a class
body's aliases and values, the source roots and the skipped stubs. The Rust
engine writes the same from its index, so a difference names the stage at
which the two part. These tests read the sections Python writes for small
projects, each line exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import force_mtime_after_cache
from codebase_rag.tests.test_graph_updater_index_engine import LANGUAGE_FIXTURES, _write
from codebase_rag.tests.test_handoff_js_sections import (
    _embedded_graph,
    _index,
    _lines_of,
    _updater,
    _written,
)

_PY_KINDS = tuple(f"{kind}\t" for kind in cs.HandoffKind if kind.startswith("py_"))

# Star imports from a module that lists what it exports, one that lists
# nothing, one that computes its list and one without a list; a name imported
# twice, which binds last where it is written last.
STAR_IMPORT = {
    "shapes/__init__.py": (
        "import os\n"
        "from shapes.round import *\n"
        "from shapes.hidden import *\n"
        "from shapes.computed import *\n"
        "from shapes.flat import *\n"
        "import os\n"
    ),
    "shapes/round.py": (
        '__all__ = ["circle"]\n\n\ndef circle():\n    return 1\n\n\n'
        "def oval():\n    return 2\n"
    ),
    "shapes/hidden.py": "__all__ = []\n\n\ndef ghost():\n    return 3\n",
    "shapes/computed.py": (
        "__all__ = [name for name in dir()]\n\n\ndef cube():\n    return 4\n"
    ),
    "shapes/flat.py": "def square():\n    return 5\n",
}
# A parser from the standard library or, where that one is missing, from a
# package; the two bind one name.
REBIND = {
    "reader.py": (
        "try:\n    import tomllib\nexcept ImportError:\n"
        "    import tomli as tomllib\n\n\n"
        "def read(text):\n    return tomllib.loads(text)\n"
    ),
}
# Imports that do not run when the module is loaded, beside one that does.
LATE_IMPORTS = {
    "app.py": (
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n    from model import User\n\n\n"
        'def show(user: "User"):\n    from view import render\n\n'
        "    return render(user)\n"
    ),
    "model.py": "class User:\n    pass\n",
    "view.py": "def render(user):\n    return user\n",
}
# A `src` folder with a package, and one with a child of a namespace package.
SOURCE_ROOTS = {
    "src/acme/__init__.py": "",
    "src/acme/work.py": "def run():\n    return 1\n",
    "plugins/src/tools/cutter/__init__.py": "def cut():\n    return 2\n",
    "tests/test_work.py": (
        "from acme.work import run\nfrom tools.cutter import cut\n\n\n"
        "def test_run():\n    assert run() < cut()\n"
    ),
}
# Two stubs folded into the function below them, and a Protocol's, which has
# no implementation to fold into.
OVERLOADS = {
    "parse.py": (
        "from typing import Protocol, overload\n\n\n"
        "@overload\ndef parse(value: int) -> int: ...\n"
        "@overload\ndef parse(value: str) -> str: ...\n"
        "def parse(value):\n    return value\n\n\n"
        "class Reader(Protocol):\n"
        "    @overload\n    def read(self, size: int) -> bytes: ...\n"
        "    @overload\n    def read(self) -> bytes: ...\n"
    ),
}
# Stubs of a module and of a package, each beside its implementation, and one
# that stands alone and is read.
STUBS = {
    "fast.py": "def go():\n    return 1\n",
    "fast.pyi": "def go() -> int: ...\n",
    "deep/__init__.py": "def dive():\n    return 2\n",
    "deep.pyi": "def dive() -> int: ...\n",
    "deep/__init__.pyi": "def dive() -> int: ...\n",
    "native.pyi": "def call() -> int: ...\n",
}
# A class body that gives a method a second name, binds another name to one of
# two methods, and two names to values.
CLASS_BODY = {
    "engine.py": (
        "class Engine:\n    limit = 3\n    stop = None\n\n"
        "    def _run(self):\n        return self.limit\n\n"
        "    def _walk(self):\n        return 1\n\n"
        "    run = _run\n"
        "    if limit:\n        go = _walk\n    else:\n        go = _run\n"
    ),
}
# What a namespace holds after a branch, and aliases of names a star import
# may have replaced: one read from another, and an attribute of a module.
NAMESPACE = {
    "names.py": (
        "import sys\n"
        "from fast import go\n"
        "from other import *\n\n"
        "run = go\n"
        "again = run\n"
        "leave = sys.exit\n\n"
        "if sys.argv:\n    from left import pick\nelse:\n    from right import pick\n"
    ),
    "fast.py": "def go():\n    return 1\n",
    "other.py": "def go():\n    return 2\n",
    "left.py": "def pick():\n    return 3\n",
    "right.py": "def pick():\n    return 4\n",
}
PYTHON_SECTION_FIXTURES = {
    "star_import": STAR_IMPORT,
    "rebind": REBIND,
    "late_imports": LATE_IMPORTS,
    "source_roots": SOURCE_ROOTS,
    "overloads": OVERLOADS,
    "stubs": STUBS,
    "class_body": CLASS_BODY,
    "namespace": NAMESPACE,
}


def _py_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith(_PY_KINDS)]


def _values_of(lines: list[str], kind: cs.HandoffKind, module: str) -> list[str]:
    """The values of the `kind` lines of one module, class or path."""
    prefix = f"{kind}\t{module}\t"
    return [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]


class TestThePythonSections:
    def test_star_imports_and_the_lists_they_read(self, tmp_path: Path) -> None:
        lines = _index(STAR_IMPORT, tmp_path)

        assert lines[0] == "# cgr handoff index.txt 4"
        # `hidden` exports nothing, which is a fact. `computed`'s list is
        # only known once it runs, so it has no line, as `flat` has none.
        assert _lines_of(lines, cs.HandoffKind.PY_ALL) == [
            "py_all\tdemo.shapes.hidden\t[]",
            'py_all\tdemo.shapes.round\t["circle"]',
        ]
        # The second `import os` binds `os` after the star imports.
        assert _lines_of(lines, cs.HandoffKind.PY_BINDING_ORDER) == [
            "py_binding_order\tdemo.shapes\t"
            '["*demo.shapes.round","*demo.shapes.hidden",'
            '"*demo.shapes.computed","*demo.shapes.flat","os"]'
        ]

    def test_a_name_two_imports_bind(self, tmp_path: Path) -> None:
        lines = _index(REBIND, tmp_path)

        assert _lines_of(lines, cs.HandoffKind.PY_REBIND) == [
            'py_rebind\tdemo.reader\t{"name":"tomllib","targets":["tomli","tomllib"]}'
        ]
        assert _lines_of(lines, cs.HandoffKind.PY_CONDITIONAL) == [
            'py_conditional\tdemo.reader\t["tomllib"]'
        ]

    def test_imports_that_do_not_run_at_load(self, tmp_path: Path) -> None:
        lines = _index(LATE_IMPORTS, tmp_path)

        assert _lines_of(lines, cs.HandoffKind.PY_IMPORT_SCOPE) == [
            'py_import_scope\tdemo.app\t{"name":"User","scope":"type_checking"}',
            'py_import_scope\tdemo.app\t{"name":"render","scope":"function"}',
        ]
        assert _lines_of(lines, cs.HandoffKind.PY_CONDITIONAL) == [
            'py_conditional\tdemo.app\t["User"]'
        ]
        # Neither is in the namespace the module leaves.
        assert _values_of(lines, cs.HandoffKind.PY_RUNTIME, "demo.app") == [
            '{"paths":[[["TYPE_CHECKING","typing.TYPE_CHECKING"],["show",null]]]}'
        ]

    def test_source_roots(self, tmp_path: Path) -> None:
        lines = _index(SOURCE_ROOTS, tmp_path)

        # `tools` has no `__init__.py`: it is a namespace package, and its
        # child answers for its own name too.
        assert _lines_of(lines, cs.HandoffKind.PY_SOURCE_ROOT) == [
            'py_source_root\tacme\t[["acme","src.acme"]]',
            'py_source_root\tcutter\t[["cutter","plugins.src.tools.cutter"]]',
            'py_source_root\ttools\t[["tools","plugins.src.tools"]]',
        ]
        assert _values_of(lines, cs.HandoffKind.IMPORTS, "demo.tests.test_work") == [
            '{"cut":"demo.plugins.src.tools.cutter.cut","run":"demo.src.acme.work.run"}'
        ]

    def test_folded_overloads(self, tmp_path: Path) -> None:
        lines = _index(OVERLOADS, tmp_path)

        # Of the file as written, which on Windows has CRLF line ends.
        source = (tmp_path / "repo" / "parse.py").read_bytes()
        starts = [
            source.index(b"def parse(value: int)"),
            source.index(b"def parse(value: str)"),
        ]
        # The Protocol's stubs have nothing to fold into, and stay.
        assert _lines_of(lines, cs.HandoffKind.PY_OVERLOAD) == [
            f"py_overload\tdemo.parse\t[{starts[0]},{starts[1]}]"
        ]

    def test_stubs_beside_their_implementations(self, tmp_path: Path) -> None:
        lines = _index(STUBS, tmp_path)

        # `native.pyi` stands alone: it is a module like any other.
        assert _lines_of(lines, cs.HandoffKind.PY_STUB) == [
            'py_stub\tdeep.pyi\t{"implementation":"deep/__init__.py"}',
            'py_stub\tdeep/__init__.pyi\t{"implementation":"deep/__init__.py"}',
            'py_stub\tfast.pyi\t{"implementation":"fast.py"}',
        ]
        assert _values_of(lines, cs.HandoffKind.MODULE, "demo.native") == [
            '{"language":"python","path":"native.pyi"}'
        ]

    def test_what_a_class_body_binds(self, tmp_path: Path) -> None:
        lines = _index(CLASS_BODY, tmp_path)

        assert _lines_of(lines, cs.HandoffKind.PY_CLASS_ALIAS) == [
            "py_class_alias\tdemo.engine.Engine\t"
            '{"alias":"go","members":["demo.engine.Engine._run",'
            '"demo.engine.Engine._walk"]}',
            "py_class_alias\tdemo.engine.Engine\t"
            '{"alias":"run","members":["demo.engine.Engine._run"]}',
        ]
        assert _lines_of(lines, cs.HandoffKind.PY_NON_METHOD) == [
            'py_non_method\tdemo.engine.Engine\t["limit","stop"]'
        ]

    def test_the_namespace_a_module_leaves(self, tmp_path: Path) -> None:
        lines = _index(NAMESPACE, tmp_path)

        # `other` may bind `go` and `sys` anew, so `run` and `leave` are read
        # late, each among the bindings it saw. `again` reads `run`, which is
        # no star import's, so it is the same read. The two `pick`s disagree.
        assert _values_of(lines, cs.HandoffKind.PY_RUNTIME, "demo.names") == [
            '{"late":[{"among":[["go","demo.fast.go"],["*demo.other","demo.other"]],'
            '"name":"go"},{"among":[["sys","sys"],["*demo.other","demo.other"]],'
            '"attribute":"exit","name":"sys"}],"paths":[[["go","demo.fast.go"],'
            '["sys","sys"],["*demo.other","demo.other"],["again",0],["leave",1],'
            '["pick",null],["run",0]]]}'
        ]

    def test_a_chain_of_late_reads_grows_with_its_length(self, tmp_path: Path) -> None:
        # Each alias is read below a star import of its own, so each holds the
        # one before it. Written in place, the last would nest them all.
        count = 400
        sources = {f"m{number}.py": "x = 1\n" for number in range(count)}
        chain = "".join(
            f"from m{number} import *\na{number + 1} = a{number}\n"
            for number in range(count)
        )
        lines = _index(sources | {"names.py": f"import a0\n{chain}"}, tmp_path)

        (value,) = _values_of(lines, cs.HandoffKind.PY_RUNTIME, "demo.names")
        runtime = json.loads(value)
        assert [row["name"] for row in runtime["late"]] == [
            f"a{number}" for number in range(count)
        ]
        # Each row reads the one before it, by its number.
        assert runtime["late"][-1]["among"][0] == [f"a{count - 1}", count - 2]
        assert len(value) < 200 * count

    @pytest.mark.parametrize(
        "language", [cs.SupportedLanguage.GO, cs.SupportedLanguage.TS]
    )
    def test_a_repository_without_python_has_none(
        self, language: cs.SupportedLanguage, tmp_path: Path
    ) -> None:
        lines = _index(LANGUAGE_FIXTURES[language], tmp_path)

        assert _lines_of(lines, cs.HandoffKind.MODULE)
        assert _py_lines(lines) == []


# A module of its own beside each project, which nothing there imports.
_LONELY = ("lonely.py", "def alone():\n    return 1\n")


class TestAfterAnEdit:
    # A sync parses the edited file and what reaches it, and no other module
    # here. A new updater, as `cgr` runs one, has parsed none of them: the
    # hand-off reads their imports and their overloads off their trees, and
    # the registry has their classes from the graph. A held one, as the
    # watcher keeps, has all of it from its first run.
    @pytest.mark.parametrize("held", [False, True], ids=["new", "held"])
    @pytest.mark.parametrize("name", sorted(PYTHON_SECTION_FIXTURES))
    def test_the_sections_are_a_fresh_index_s(
        self, name: str, held: bool, tmp_path: Path
    ) -> None:
        rel, text = _LONELY
        repo = _write(tmp_path / "repo", PYTHON_SECTION_FIXTURES[name] | {rel: text})
        synced = tmp_path / "synced"
        with _embedded_graph(tmp_path / "synced.sqlite") as ingestor:
            updater = _updater(repo, ingestor, synced, own_state=True)
            updater.run()
            (repo / rel).write_text(text.replace("1", "2"), encoding="utf-8")
            force_mtime_after_cache(repo, repo / rel)
            if not held:
                updater = _updater(repo, ingestor, synced, own_state=True)
            updater.run()
        plan = (synced / "handoffs" / "files.txt").read_text(encoding="utf-8")
        fresh = tmp_path / "fresh"
        with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
            _updater(repo, ingestor, fresh).run()

        # Incremental: a full build names no file it re-parses.
        assert plan.count("\nreparse\t") == 1
        assert _py_lines(_written(synced)) == _py_lines(_written(fresh))


class TestAfterADeletion:
    # A held updater after a file is deleted: its tables leave the index with
    # its module, and a stub whose implementation is gone is read.
    @pytest.mark.parametrize(
        ("files", "deleted"),
        [
            (STAR_IMPORT, "shapes/round.py"),
            (REBIND | {"other.py": "x = 1\n"}, "reader.py"),
            (LATE_IMPORTS, "app.py"),
            (OVERLOADS | {"other.py": "x = 1\n"}, "parse.py"),
            (STUBS, "fast.py"),
            (CLASS_BODY | {"other.py": "x = 1\n"}, "engine.py"),
            (NAMESPACE, "left.py"),
            (SOURCE_ROOTS, "src/acme/__init__.py"),
        ],
        ids=lambda value: value if isinstance(value, str) else "",
    )
    def test_the_hand_off_is_a_fresh_index_s(
        self, files: dict[str, str], deleted: str, tmp_path: Path
    ) -> None:
        repo = _write(tmp_path / "repo", files)
        reused = tmp_path / "reused"
        with _embedded_graph(tmp_path / "reused.sqlite") as ingestor:
            updater = _updater(repo, ingestor, reused)
            updater.run()
            (repo / deleted).unlink()
            updater.run()
        fresh = tmp_path / "fresh"
        with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
            _updater(repo, ingestor, fresh).run()

        assert _py_lines(_written(reused)) == _py_lines(_written(fresh))
