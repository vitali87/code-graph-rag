"""Python's standard library as the graph knows it: from a table, whatever
interpreter cgr runs in and whatever is installed beside it."""

from __future__ import annotations

import gc
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import parser_fingerprint
from codebase_rag.parsers import py_stdlib
from codebase_rag.parsers.import_processor import ImportProcessor
from codebase_rag.parsers.py import external_class_may_bind
from codebase_rag.parsers.py_stdlib import (
    names_stdlib_module,
    stdlib_class_members,
    stdlib_table,
)
from codebase_rag.parsers.stdlib_extractor import StdlibExtractor
from codebase_rag.tests.conftest import get_relationships, run_updater
from scripts import generate_python_stdlib as generator

# Read from Windows' installer alone.
_WINDOWS_ONLY = "msilib"


@pytest.fixture(scope="module")
def running() -> generator.Library:
    """The library of the Python running the suite, read as the table was."""
    return generator.library_of(sys.executable)


def test_the_table_holds_every_module_of_the_running_python(
    running: generator.Library,
) -> None:
    table = stdlib_table()
    missing = {
        name
        for name in running["modules"]
        if name not in table.modules and name.partition(".")[0] != _WINDOWS_ONLY
    }
    assert missing == set()
    assert set(running["bound"]) <= table.bound


@pytest.mark.skipif(
    sys.platform != "linux", reason="the table holds the classes as Linux has them"
)
def test_the_table_holds_the_classes_of_the_running_python(
    running: generator.Library,
) -> None:
    classes = running["classes"]

    def members(name: str) -> Iterator[str]:
        yield from classes[name]["names"]
        for base in classes[name]["bases"]:
            yield from members(base)

    paths = {name: name for name in classes} | running["aliases"]
    # A patch release or a build may bind a name of its own in a class or two.
    apart = {
        path: sorted(lost)
        for path, name in paths.items()
        if not name.startswith(cs.PY_BUILTINS_PREFIX)
        and (
            lost := {
                member
                for member in members(name)
                if not member.startswith("_") and not member.isupper()
            }
            - (stdlib_class_members(path) or frozenset())
        )
    }
    assert len(apart) <= len(paths) // 20, apart


def test_the_committed_table_is_what_its_generator_renders() -> None:
    # Of one release, so that no other interpreter is needed.
    library = generator.Library(
        release="3.14.0",
        modules=["os", "os.path", "unittest", "unittest.main"],
        bound=["unittest.main"],
        classes={
            "object": generator.ClassEntry(bases=[], names=["__init__"]),
            "abc.ABC": generator.ClassEntry(bases=["object"], names=["_abc_impl"]),
        },
        aliases={"typing.ABC": "abc.ABC"},
    )
    assert generator.rendered(library).splitlines()[3:] == [
        "releases\t3.14.0",
        "modules\t\tos unittest",
        "modules\tos\tpath",
        "modules\tunittest\tmain",
        "bound\tunittest\tmain",
        "class\tabc.ABC\tobject\t_abc_impl",
        "class\tobject\t\t__init__",
        "alias\ttyping.ABC\tabc.ABC",
    ]


@pytest.mark.parametrize("body", ["raise SystemExit(1)", "raise ImportError", "1 / 0"])
def test_a_module_that_ends_the_program_is_passed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    # `idlelib.pyshell` does where the interpreter was built without Tk.
    (tmp_path / "leaves_early.py").write_text(f"{body}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    assert generator._imported("leaves_early") is None


def test_a_class_keeps_what_any_release_binds_and_the_newest_bases() -> None:
    def release(name: str, base: str, *names: str) -> generator.Library:
        return generator.Library(
            release=name,
            modules=["ast", f"only_{name.replace('.', '_')}"],
            bound=[],
            classes={"ast.V": generator.ClassEntry(bases=[base], names=[*names])},
            aliases={},
        )

    both = generator.merged(
        [release("3.14.0", "new", "visit"), release("3.9.1", "old", "visit_Constant")]
    )

    assert both["release"] == "3.9.1 3.14.0"
    assert both["modules"] == ["ast", "only_3_14_0", "only_3_9_1"]
    assert both["classes"]["ast.V"] == {
        "bases": ["new"],
        "names": ["visit", "visit_Constant"],
    }


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("os", "os"),
        ("os.getcwd", "os"),
        # A module of its own that no file holds.
        ("os.path", "os.path"),
        ("os.path.join", "os.path"),
        ("collections.abc", "collections.abc"),
        ("collections.abc.Mapping", "collections.abc"),
        # A capitalised module, which is no class.
        ("xml.etree.ElementTree", "xml.etree.ElementTree"),
        ("xml.etree.ElementTree.parse", "xml.etree.ElementTree"),
        ("concurrent.futures.thread", "concurrent.futures.thread"),
        # The package binds the name of its submodule to a class.
        ("unittest.main", "unittest"),
        ("unittest.mock", "unittest.mock"),
        # C modules, and names made while a module runs.
        ("socket.gethostname", "socket"),
        ("decimal.localcontext", "decimal"),
        ("multiprocessing.get_context", "multiprocessing"),
        ("hashlib.sha256", "hashlib"),
        # Of 3.12 alone, and of 3.14 alone.
        ("telnetlib.Telnet", "telnetlib"),
        ("cgi.escape", "cgi"),
        ("annotationlib.get_annotations", "annotationlib"),
        ("compression.zstd", "compression.zstd"),
        # Of Windows alone.
        ("winreg.OpenKey", "winreg"),
        ("os.startfile", "os"),
        # Importing it opens a browser.
        ("antigravity.geohash", "antigravity"),
        # Of no release: a third-party name, installed or not.
        ("loguru.logger", "loguru.logger"),
        ("loguru.Logger", "loguru"),
        ("pytest.fixture", "pytest.fixture"),
        ("asyncore.dispatcher", "asyncore.dispatcher"),
    ],
)
def test_what_a_path_names_is_the_same_on_every_python(path: str, module: str) -> None:
    assert StdlibExtractor().extract_module_path(path) == module


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("platform.tools", "platform.tools"),
        ("platform.tools.reader", "platform.tools.reader"),
        ("platform.tools.reader.read", "platform.tools.reader"),
        ("platform.Widgets", "platform.Widgets"),
        # No file of the repository, so the library's.
        ("platform.system", "platform"),
    ],
)
def test_a_repository_named_like_a_library_module_keeps_its_modules(
    path: str, module: str, tmp_path: Path
) -> None:
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "__init__.py").touch()
    (tmp_path / "tools" / "reader.py").touch()
    (tmp_path / "Widgets.py").touch()
    extractor = StdlibExtractor(repo_path=tmp_path, project_name="platform")

    assert extractor.extract_module_path(path) == module


def test_the_interpreter_is_not_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    stdlib_table.cache_clear()
    stdlib_class_members.cache_clear()
    never = MagicMock(side_effect=AssertionError("a module was imported"))
    monkeypatch.setattr("importlib.import_module", never)
    monkeypatch.setattr(sys, "stdlib_module_names", frozenset())

    assert names_stdlib_module("urllib.parse")
    assert external_class_may_bind("textwrap.TextWrapper", "_wrap_chunks")
    assert not external_class_may_bind("textwrap.TextWrapper", "no_such")


def test_nothing_is_kept_for_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An earlier cgr shared what it had read with every other process of the
    # user, and wrote it from a destructor.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)

    processor = ImportProcessor(repo_path=tmp_path, project_name="project")
    assert processor.stdlib_extractor.extract_module_path("json.loads") == "json"
    del processor
    gc.collect()

    assert not hasattr(ImportProcessor, "__del__")
    assert list(home.iterdir()) == []


def test_a_class_has_its_bases_members_by_each_of_its_paths() -> None:
    by_package = stdlib_class_members("unittest.TestCase")
    assert by_package is not None
    assert by_package == stdlib_class_members("unittest.case.TestCase")
    assert {"setUp", "assertEqual", "__eq__", "__dict__"} <= by_package

    # Bound by the class under the one with its name.
    token = stdlib_class_members("tokenize.TokenInfo")
    assert token is not None
    assert {"exact_type", "start", "_replace"} <= token

    # 3.14 left the method out; a visitor of 3.12 still overrides it.
    visitor = stdlib_class_members("ast.NodeVisitor")
    assert visitor is not None
    assert "visit_Constant" in visitor


def test_a_private_class_of_a_public_module_is_listed() -> None:
    # argparse calls it to list a parser's commands, so a project's override
    # of it has a caller (chatgpt-codex-connector, PR #4422).
    assert external_class_may_bind("argparse._SubParsersAction", "_get_subactions")
    assert external_class_may_bind("argparse._SubParsersAction", "format_usage")
    assert not external_class_may_bind("argparse._SubParsersAction", "of_its_own")


@pytest.mark.parametrize(
    ("path", "member"),
    [
        ("concurrent.futures.ThreadPoolExecutor", "submit"),
        ("concurrent.futures.ProcessPoolExecutor", "submit"),
        ("unittest.IsolatedAsyncioTestCase", "asyncSetUp"),
    ],
)
def test_a_class_its_module_binds_when_asked_is_listed(path: str, member: str) -> None:
    # Bound by the module's `__getattr__` (CodeRabbit, PR #4422).
    assert external_class_may_bind(path, member)
    assert not external_class_may_bind(path, "of_its_own")


def test_a_class_is_listed_as_it_was_before_a_later_module_changed_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `tkinter.tix` adds a base to `tkinter.Widget` when it is imported, and
    # 155 classes of 3.12's library had its members (CodeRabbit, PR #4422).
    (tmp_path / "shapes_home.py").write_text(
        "class Plain: pass\nclass Widget(Plain): pass\n", encoding="utf-8"
    )
    (tmp_path / "shapes_tix.py").write_text(
        "import shapes_home\n"
        "class Form:\n    def check(self): pass\n"
        "shapes_home.Widget.__bases__ += (Form,)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(tmp_path)
    homes = {"shapes_home", "shapes_tix"}
    monkeypatch.setattr(generator, "_library_modules", lambda: set(homes))
    try:
        classes = generator.dump()["classes"]
    finally:
        for name in homes:
            sys.modules.pop(name, None)

    assert classes["shapes_home.Widget"]["bases"] == ["shapes_home.Plain"]
    assert classes["shapes_tix.Form"]["names"] == ["check"]


def test_no_package_without_classes_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Importing `idlelib.idle` opens IDLE's window and waits for it to close.
    never = MagicMock(side_effect=AssertionError("a module was imported"))
    monkeypatch.setattr("importlib.import_module", never)

    assert generator._imported("idlelib.idle") is None
    assert generator._imported("turtledemo") is None


def test_a_builtin_class_goes_by_its_bare_name_too() -> None:
    assert stdlib_class_members("dict") == stdlib_class_members("builtins.dict")
    assert external_class_may_bind("Exception", "add_note")
    # The class of a function is no name a program can write.
    assert stdlib_class_members("function") is None


def test_of_any_other_class_nothing_is_known() -> None:
    assert stdlib_class_members("requests.Session") is None
    assert external_class_may_bind("requests.Session", "anything")


def test_a_new_table_makes_a_graph_stale() -> None:
    package = Path(parser_fingerprint.__file__).parent
    assert py_stdlib._TABLE in parser_fingerprint._fingerprint_sources(package)


_IMPORTER = """\
import telnetlib
import xml.etree.ElementTree as ET
from annotationlib import get_annotations
from os.path import join
from acme import top_fn
from acme.plugins import codec
"""


def _imports_of(root: Path) -> set[str]:
    repo = root / "project"
    repo.mkdir(parents=True)
    (repo / "app.py").write_text(_IMPORTER, encoding="utf-8")
    graph = MagicMock()
    run_updater(repo, graph)
    return {
        call.args[2][2]
        for call in get_relationships(graph, cs.RelationshipType.IMPORTS)
    }


def test_a_package_installed_beside_cgr_changes_no_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = _imports_of(tmp_path / "alone")

    site = tmp_path / "site-packages"
    (site / "acme" / "plugins").mkdir(parents=True)
    (site / "acme" / "__init__.py").write_text("def top_fn(): ...\n", encoding="utf-8")
    (site / "acme" / "plugins" / "codec.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr("site.getsitepackages", lambda: [str(site)])

    assert _imports_of(tmp_path / "beside") == alone
    assert alone == {
        # Of 3.12 alone, and of 3.14 alone.
        "telnetlib",
        "annotationlib",
        "xml.etree.ElementTree",
        "os.path",
        "acme.top_fn",
        "acme.plugins",
    }
