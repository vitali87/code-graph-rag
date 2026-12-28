"""Contract, fallback and real PHP toolchain checks for issue #1185."""

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.constants import PhpNameKind as Kind
from codebase_rag.parsers.frontends import FRONTENDS, LanguageFrontend
from codebase_rag.parsers.php_frontend import frontend as php
from codebase_rag.tests.conftest import get_relationships, run_updater

_TOOLS = FRONTENDS[cs.SupportedLanguage.PHP]
_SOURCE = r"""<?php
namespace Vendor\Tools;
interface Reader {}
trait Helper { public function read() {} }
class Service { public static function run() {} }
class Other { public function read() {} public static function run() {} }
function format($x) { return $x; }
"""
_APP = r"""<?php
namespace App;
use Vendor\Tools\{Reader, Helper, Service as Base, function format as f};
class Client extends Base implements Reader { use Helper; }
/** @return Client */
function factory() { return new Client(); }
function consume($x) {
    $s = "猫"; f($s); Base::run(); \Foreign\Service::run();
    $r = factory(); $r->read();
    return $x instanceof Base;
}
"""


def _repo(root: Path) -> list[Path]:
    root.mkdir()
    files = [root / "app.php", root / "tools.php"]
    for path, text in zip(files, (_APP, _SOURCE), strict=True):
        path.write_bytes(text.encode())
    return files


def _pairs(sink: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {(c.args[0][2], c.args[2][2]) for c in get_relationships(sink, rel)}


def test_parser_facts_distinguish_external_from_duplicate_or_partial() -> None:
    calls = [
        php._Site(1, 0, Kind.FUNCTION, "f", ("A\\f", "f")),
        php._Site(1, 6, Kind.FUNCTION, "g", ("A\\g", "g")),
        php._Site(1, 9, Kind.METHOD, "open", ("A\\Local",)),
        php._Site(2, 8, Kind.NEW, "Box", ("External\\Box",)),
    ]
    sources: list[php._Source] = [
        ("use.php", [], calls),
        ("one.php", [(Kind.FUNCTION, "A\\f", 2, 1), (Kind.FUNCTION, "G", 5, 3)], []),
        (
            "two.php",
            [(Kind.FUNCTION, "A\\F", 4, 1), (Kind.CLASS, "A\\Local", 6, 1)],
            [],
        ),
    ]
    facts = php._facts(sources, complete=True)
    assert not facts.is_empty()
    assert facts.php_names["use.php", 1, 0] == ("A.f", "f")
    assert set(facts.resolved_call_sites) == {("use.php", 1, 6, "g")}
    assert facts.resolved_call_sites["use.php", 1, 6, "g"].target_file == "one.php"
    assert facts.external_sites == {("use.php", 2, 8, "Box")}
    assert not php._facts(sources, complete=False).external_sites


def test_missing_or_failed_tools_keep_tree_sitter_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(_TOOLS, LanguageFrontend)
    root = tmp_path / "proj"
    files = _repo(root)
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    monkeypatch.setattr(settings, "PHP_FRONTEND", cs.PhpFrontend.PHPSTAN)
    assert php.resolve_php_frontend() == cs.PhpFrontend.TREESITTER
    assert _TOOLS.run(root, files).is_empty()
    monkeypatch.setattr(php, "php_frontend_available", lambda: True)
    monkeypatch.setattr(php, "program_on_path", lambda executable: "/test/php")
    monkeypatch.setattr(
        php, "_names", MagicMock(side_effect=subprocess.TimeoutExpired("php", 2))
    )
    assert php.resolve_php_frontend() == cs.PhpFrontend.PHP_PARSER
    sink = MagicMock()
    run_updater(root, sink, skip_if_missing="php")
    assert ("proj.app.consume", "proj.tools.Service.run") in _pairs(sink, "CALLS")


def test_selection_and_conflicting_receiver_types(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    files = _repo(root)
    outside = tmp_path / "outside.php"
    outside.write_text(_APP, encoding="utf-8")
    link = root / "link.php"
    link.symlink_to(outside)
    paths = php._sources(root, [*files, outside, link, root / "missing.php"])
    assert set(paths) == {"app.php", "tools.php"}
    sources: list[php._Source] = [("app.php", [], [])]
    php._add_receivers(
        sources,
        [
            (paths["app.php"], 3, 4, "get", "One"),
            (paths["app.php"], 3, 4, "get", "Two"),
            (str(outside), 3, 5, "get", "One"),
        ],
        paths,
    )
    assert not sources[0][2]


@pytest.mark.parametrize("mode", [cs.PhpFrontend.PHP_PARSER, cs.PhpFrontend.PHPSTAN])
def test_real_php_names_and_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: cs.PhpFrontend
) -> None:
    if not (home := os.environ.get("CGR_TEST_PHP_HOME")):
        pytest.skip("Set CGR_TEST_PHP_HOME to the home holding php/vendor")
    monkeypatch.setattr(settings, "CGR_HOME", Path(home))
    monkeypatch.setattr(settings, "PHP_FRONTEND", mode)
    assert php.resolve_php_frontend() == mode
    root = tmp_path / "proj"
    files = _repo(root)
    vendor = root / "vendor"
    vendor.mkdir()
    marker = tmp_path / "executed"
    (vendor / "autoload.php").write_text(f"<?php touch('{marker}');", encoding="utf-8")
    facts = _TOOLS.run(root, files)
    assert facts.checked_files == {"app.php", "tools.php"}
    row = _APP.splitlines()[7].encode()
    assert facts.php_names["app.php", 8, row.index(b"f($s)")] == (
        "Vendor.Tools.format",
    )
    method = facts.resolved_call_sites["app.php", 8, row.index(b"run"), "run"]
    assert (method.target_file, method.target_line) == ("tools.php", 5)
    assert ("app.php", 8, row.rindex(b"run"), "run") in facts.external_sites
    sink = MagicMock()
    run_updater(root, sink, skip_if_missing="php")
    assert not marker.exists()
    calls = _pairs(sink, "CALLS")
    assert ("proj.app.consume", "proj.tools.format") in calls
    assert ("proj.app.consume", "proj.tools.Service.run") in calls
    assert ("proj.app.consume", "proj.tools.Other.run") not in calls
    assert ("proj.app.factory", "proj.app.Client") in _pairs(sink, "INSTANTIATES")
    assert ("proj.app.consume", "proj.tools.Service") in _pairs(sink, "REFERENCES")
    assert ("proj.app.Client", "proj.tools.Reader") in _pairs(sink, "IMPLEMENTS")
    assert {
        ("proj.app.Client", "proj.tools.Helper"),
        ("proj.app.Client", "proj.tools.Service"),
    } <= _pairs(sink, "INHERITS")
    if mode == cs.PhpFrontend.PHPSTAN:
        assert facts.php_names["app.php", 9, _APP.splitlines()[8].index("read")] == (
            "App.Client",
        )
        assert ("proj.app.consume", "proj.tools.Helper.read") in calls
        assert ("proj.app.consume", "proj.tools.Other.read") not in calls


def test_calls_inside_an_anonymous_class_keep_their_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (home := os.environ.get("CGR_TEST_PHP_HOME")):
        pytest.skip("Set CGR_TEST_PHP_HOME to the home holding php/vendor")
    monkeypatch.setattr(settings, "CGR_HOME", Path(home))
    monkeypatch.setattr(settings, "PHP_FRONTEND", cs.PhpFrontend.PHPSTAN)
    root = tmp_path / "proj"
    root.mkdir()
    source = r"""<?php
namespace App;
abstract class Base { protected function shared() { return 1; } }
class Counter { public function count() { return 2; } }
function build() {
    $made = new class extends Base {
        public function own() { return $this->shared(); }
    };
    $list = new class extends \ArrayObject {
        public function size() { return $this->count(); }
    };
    $list->count();
    return $made->own();
}
"""
    path = root / "app.php"
    path.write_text(source, encoding="utf-8")
    facts = _TOOLS.run(root, [path])
    lines = source.splitlines()
    site = "app.php", 7, lines[6].index("shared()"), "shared"
    assert facts.resolved_call_sites[site].name == "App.Base::shared"
    # The project cannot name `own` by class, which proves nothing external.
    own = "app.php", 13, lines[12].index("own()"), "own"
    assert own not in facts.external_sites
    assert own not in facts.resolved_call_sites
    # `ArrayObject::count` is PHP's own, never the project's `Counter::count`.
    assert ("app.php", 10, lines[9].index("count()"), "count") in facts.external_sites
    assert ("app.php", 12, lines[11].index("count()"), "count") in facts.external_sites
    sink = MagicMock()
    run_updater(root, sink, skip_if_missing="php")
    targets = {target for _, target in _pairs(sink, "CALLS")}
    assert "proj.app.Base.shared" in targets
    assert "proj.app.Counter.count" not in targets
