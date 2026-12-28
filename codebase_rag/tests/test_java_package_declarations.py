"""A package can span source roots, file names and directories (#3086)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_reingest import _clean_index, _snapshot, _updater
from codebase_rag.tests.test_rename_op import _index, _write
from evals.cgr_graph import _StatefulIngestor


def _calls(project: Path, mock: MagicMock) -> set[tuple[str, str, str]]:
    graph = _index(project, mock)
    return {
        (
            source.rsplit(".", 1)[-1],
            target.removeprefix(f"{graph.project}."),
            str(props[cs.KEY_RESOLUTION]),
        )
        for source, rel, target, props in graph.edges
        if rel == cs.RelationshipType.CALLS
    }


@pytest.mark.parametrize("module", ["", "moduleA/"])
def test_static_calls_use_the_declared_package(
    temp_repo: Path, mock_ingestor: MagicMock, module: str
) -> None:
    main = f"{module}src/main/java/com/acme/"
    _write(
        temp_repo,
        main + "Helper.java",
        "package com.acme; public class Helper { static int size() {return 1;} }",
    )
    _write(
        temp_repo,
        main + "Level.java",
        "package com.acme; public enum Level { L; static Level parse() {return L;} }",
    )
    _write(
        temp_repo,
        main + "App.java",
        "package com.acme; class App {int run(){ Level.parse(); return Helper.size(); }}",
    )
    _write(
        temp_repo,
        main + "More.java",
        """package com.acme;
interface Tag { static int id() {return 0;} }
record Model(int n) { static Model make() {return new Model(1);} }
""",
    )
    _write(
        temp_repo,
        f"{module}src/test/java/com/acme/HelperTest.java",
        """package com.acme;
class HelperTest {
   int testStatic() { Level.parse(); return Helper.size(); }
   int testMore() { Model.make(); return Tag.id(); }
}
""",
    )
    prefix = main.replace("/", ".")
    assert _calls(temp_repo, mock_ingestor) == {
        (src, prefix + dst, cs.EdgeResolution.EXACT)
        for src, dst in (
            ("run()", "Helper.Helper.size()"),
            ("run()", "Level.Level.parse()"),
            ("testStatic()", "Helper.Helper.size()"),
            ("testStatic()", "Level.Level.parse()"),
            ("testMore()", "More.Model.make()"),
            ("testMore()", "More.Tag.id()"),
        )
    }


def test_secondary_type_beats_a_matching_filename_but_not_an_import(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        "production/Models.java",
        """package acme;
public class Models {}
class User { void save() {} }
class Order { void save() {} }
""",
    )
    _write(
        temp_repo,
        "tests/User.java",
        "package other; public class User { public void save() {} }",
    )
    _write(
        temp_repo,
        "tests/Use.java",
        """package acme;
class Use {
    void local() { User u = new User(); u.save(); }
    void param(User u) { u.save(); }
}
""",
    )
    _write(
        temp_repo,
        "tests/Imported.java",
        """package acme;
import other.User;
class Imported { void explicit(User u) {u.save();} }
""",
    )
    assert _calls(temp_repo, mock_ingestor) == {
        ("local()", "production.Models.User.save()", cs.EdgeResolution.EXACT),
        ("param(User)", "production.Models.User.save()", cs.EdgeResolution.EXACT),
        ("explicit(User)", "tests.User.User.save()", cs.EdgeResolution.EXACT),
    }


def test_different_package_in_same_directory_and_ambiguous_types_do_not_bind(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        "flat/Other.java",
        "package other; public class Other { public static void run() {} }",
    )
    for folder in ("first", "second"):
        _write(
            temp_repo,
            folder + "/Tool.java",
            "package acme; public class Tool { public static void work() {} }",
        )
    _write(
        temp_repo,
        "flat/App.java",
        "package acme; class App {void use() { Other.run(); Tool.work(); }}",
    )
    assert not _calls(temp_repo, mock_ingestor)


def test_reingest_follows_a_change_of_package_without_any_renames(
    tmp_path: Path,
) -> None:
    helper = "main/Helper.java"
    source = "package acme; public class Helper {public static void work() {}}"
    _write(tmp_path, helper, source)
    _write(
        tmp_path,
        "tests/Client.java",
        "package acme; class Client {void test() {Helper.work();}}",
    )
    store = _StatefulIngestor()
    updater = _updater(store, tmp_path)
    updater.run(force=True)
    original = _snapshot(store)
    assert any(edge[4].endswith(".Helper.work()") for edge in original[1])
    for package in ("other", "acme"):
        _write(tmp_path, helper, source.replace("acme", package))
        updater.reingest([helper])
        assert _snapshot(store) == _clean_index(tmp_path)
    assert _snapshot(store) == original


def test_reingest_follows_a_class_out_of_and_into_the_default_package(
    tmp_path: Path,
) -> None:
    helper = "main/Helper.java"
    source = "public class Helper {public static void work() {}}"
    _write(tmp_path, helper, f"package other; {source}")
    _write(
        tmp_path,
        "tests/Client.java",
        "class Client {void test() {Helper.work();}}",
    )
    store = _StatefulIngestor()
    updater = _updater(store, tmp_path)
    updater.run(force=True)
    apart = _snapshot(store)
    for package, bound in (("", True), ("package other; ", False)):
        _write(tmp_path, helper, package + source)
        updater.reingest([helper])
        assert _snapshot(store) == _clean_index(tmp_path)
        assert (_snapshot(store) != apart) is bound


def test_another_languages_namesake_is_no_package_member(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(temp_repo, "App.java", "class App {void use() {Helper.work();}}")
    _write(temp_repo, "Helper.java", "class Helper {static void work() {}}")
    _write(temp_repo, "tools/helper.py", "class Helper:\n    def work(self): pass\n")
    assert _calls(temp_repo, mock_ingestor) == {
        ("use()", "Helper.Helper.work()", cs.EdgeResolution.EXACT)
    }


def test_a_package_two_libraries_share_binds_to_the_callers_own(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Thrift keeps `org.apache.thrift` for Java SE and for Java ME.
    for library in ("java/src/main/java", "javame/src"):
        _write(
            temp_repo,
            f"{library}/o/Base.java",
            "package o; public class Base { public int left() { return 1; } }\n",
        )
    for folder, name in (("java/src/test/java", "se"), ("javame/src", "me")):
        _write(
            temp_repo,
            f"{folder}/o/{name.title()}.java",
            f"package o; class {name.title()} {{ int {name}(Base b) {{ return b.left(); }} }}\n",
        )
    exact = cs.EdgeResolution.EXACT
    assert _calls(temp_repo, mock_ingestor) == {
        ("se(Base)", "java.src.main.java.o.Base.Base.left()", exact),
        ("me(Base)", "javame.src.o.Base.Base.left()", exact),
    }
