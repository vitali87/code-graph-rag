"""PHP namespace lookup keeps class, function and constant imports separate."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _index,
    _materialise,
    _snapshot,
)
from evals.cgr_graph import _StatefulIngestor


def _project(tmp_path: Path, sink: MagicMock, files: dict[str, str]) -> None:
    root = tmp_path / "app"
    root.mkdir()
    for name, source in files.items():
        (root / name).write_text("<?php\n" + source, encoding="utf-8")
    run_updater(root, sink, skip_if_missing="php")


def _calls(mock: MagicMock) -> set[tuple[str, str]]:
    return {(c.args[0][2], c.args[2][2]) for c in get_relationships(mock, "CALLS")}


def test_unqualified_calls_try_current_namespace_then_global_only(
    tmp_path: Path,
) -> None:
    sink = MagicMock()
    _project(
        tmp_path,
        sink,
        {
            "global.php": "function format() {} function ping() {}",
            "provider.php": r"namespace App\Text; function format() {}",
            "decoy.php": r"namespace Other; function unknown() {} function ping() {}",
            "caller.php": r"""namespace App\Text;
function run() { FORMAT(); ping(); unknown(); }
function absolute() { \format(); }
function relative() { namespace\format(); }
""",
        },
    )
    assert _calls(sink) == {
        ("app.caller.run", "app.provider.format"),
        ("app.caller.run", "app.global.ping"),
        ("app.caller.absolute", "app.global.format"),
        ("app.caller.relative", "app.provider.format"),
    }


def test_aliases_and_import_sites_belong_to_their_own_block(tmp_path: Path) -> None:
    sink = MagicMock()
    _project(
        tmp_path,
        sink,
        {
            "first.php": r"namespace V\One; function read() {}",
            "second.php": r"namespace V\Two; function read() {}",
            "box.php": r"namespace V\One; class Box { static function open() {} }",
            "caller.php": r"""namespace A {
    use V\One\{Box as R, function read as R};
    function run() { r(); R::open(); }
}
namespace B {
    use function V\Two\read as R;
    use V\One as P;
    function run() { R(); P\read(); }
}
""",
        },
    )
    assert _calls(sink) == {
        ("app.caller.A.run", "app.first.read"),
        ("app.caller.A.run", "app.box.Box.open"),
        ("app.caller.B.run", "app.second.read"),
        ("app.caller.B.run", "app.first.read"),
    }
    imports = {
        (
            call.args[2][2],
            call.kwargs["properties"]["alias"],
            call.kwargs["properties"]["line"],
        )
        for call in get_relationships(sink, "IMPORTS")
        if call.args[2][0] == "Module"
    }
    assert {
        ("app.box", "R", 3),
        ("app.first", "R", 3),
        ("app.second", "R", 7),
    } <= imports


def test_identical_names_in_one_file_do_not_fan_out(tmp_path: Path) -> None:
    sink = MagicMock()
    _project(
        tmp_path,
        sink,
        {
            "both.php": r"""namespace One;
function hello() {}
namespace Two;
function hello() {}
function own() { hello(); }
function first() { \One\hello(); }
""",
        },
    )
    assert _calls(sink) == {
        ("app.both.own", "app.both.hello@5"),
        ("app.both.first", "app.both.hello"),
    }


def test_imported_external_function_never_uses_a_namesake(tmp_path: Path) -> None:
    sink = MagicMock()
    _project(
        tmp_path,
        sink,
        {
            "global.php": "function read() {}",
            "caller.php": r"namespace App; use function External\read; function run() { read(); }",
        },
    )
    assert not _calls(sink)


def test_adding_local_function_replaces_global_fallback_on_incremental_update(
    tmp_path: Path,
) -> None:
    root = tmp_path / "app"
    _materialise(
        root,
        {
            "caller.php": "<?php namespace Here; function start() { PICK(); }",
            "local.php": "<?php namespace Elsewhere; function pick() {}",
            "global.php": "<?php function pick() {}",
        },
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.PHP, force=True)
    before = _snapshot(store)[1]
    assert (
        "Function",
        "proj.caller.start",
        "CALLS",
        "Function",
        "proj.global.pick",
    ) in before
    (root / "local.php").write_text(
        "<?php namespace Here; function pick() {}", encoding="utf-8"
    )
    _index(store, root, cs.SupportedLanguage.PHP, force=False)
    after = _snapshot(store)[1]
    assert (
        "Function",
        "proj.caller.start",
        "CALLS",
        "Function",
        "proj.local.pick",
    ) in after
    assert (
        "Function",
        "proj.caller.start",
        "CALLS",
        "Function",
        "proj.global.pick",
    ) not in after


def test_global_alias_and_duplicate_declarations(tmp_path: Path) -> None:
    sink = MagicMock()
    _project(
        tmp_path,
        sink,
        {
            "global.php": "function work() {}",
            "first.php": "namespace App; function work() {}",
            "second.php": "namespace App; function WORK() {}",
            "caller.php": r"namespace App; use function work as real; function run() { real(); } function ambiguous() { work(); }",
        },
    )
    assert _calls(sink) == {("app.caller.run", "app.global.work")}
    assert any(c.args[2][2] == "app.global" for c in get_relationships(sink, "IMPORTS"))


def test_instanceof_references_type_and_member_is_never_a_function(
    tmp_path: Path,
) -> None:
    sink = MagicMock()
    _project(
        tmp_path,
        sink,
        {
            "source.php": r"namespace Vendor; interface Reader {}",
            "unrelated.php": "namespace Decoy; function fetch() {}",
            "caller.php": r"""namespace App;
use Vendor\Reader as Source;
function read($x) { if ($x instanceof Source) $x->fetch(); }
""",
        },
    )
    assert not _calls(sink)
    assert {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(sink, "REFERENCES")
    } == {("app.caller.read", "app.source.Reader")}


def _updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.PHP not in parsers:
        pytest.skip("php parser not available")
    return GraphUpdater(store, root, parsers, queries, project_name="proj")


_CALLER = r"""<?php namespace Site;
use function Vendor\work;
use Vendor\Thing;
class Child extends Thing implements \Vendor\Face {}
function start($x, Thing $typed) {
    work();
    \Vendor\other();
    $x instanceof Thing;
    $typed->go();
    (new Thing())->go();
    Thing::go();
}
"""
_LIBRARY = r"""<?php namespace Vendor;
function work() {}
function OTHER() {}
interface Face {}
class Thing { public static function go() {} public function __construct() {} }
"""


@pytest.mark.parametrize("scoped", [False, True], ids=["sync", "reingest"])
@pytest.mark.parametrize(
    ("before", "after"),
    [
        # PR #4234 review: each of these left the caller as it was.
        pytest.param({}, {"lib.php": _LIBRARY}, id="declared later"),
        pytest.param(
            {"lib.php": _LIBRARY}, {"copy.php": _LIBRARY}, id="declared twice"
        ),
        pytest.param(
            {"lib.php": _LIBRARY, "copy.php": _LIBRARY},
            {"copy.php": None},
            id="second declaration deleted",
        ),
        pytest.param(
            {"lib.php": _LIBRARY, "copy.php": _LIBRARY},
            {"copy.php": _LIBRARY.replace("Vendor", "Else")},
            id="second declaration moved to another namespace",
        ),
        pytest.param(
            {"lib.php": _LIBRARY.replace("namespace Vendor;", "")},
            {"lib.php": _LIBRARY},
            id="declaration moved into the namespace",
        ),
    ],
)
def test_a_moved_declaration_rechecks_the_files_that_name_it(
    tmp_path: Path,
    before: dict[str, str],
    after: dict[str, str | None],
    scoped: bool,
) -> None:
    root = tmp_path / "app"
    _materialise(root, {"caller.php": _CALLER, **before})
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.PHP, force=True)
    for name, text in after.items():
        if text is None:
            (root / name).unlink()
        else:
            (root / name).write_text(text, encoding="utf-8")
    if scoped:
        _updater(store, root).reingest(
            [name for name, text in after.items() if text is not None],
            deleted=[name for name, text in after.items() if text is None],
        )
    else:
        _index(store, root, cs.SupportedLanguage.PHP, force=False)
    clean = _StatefulIngestor()
    _index(clean, root, cs.SupportedLanguage.PHP, force=True)
    assert _snapshot(store) == _snapshot(clean)


def test_an_edit_that_keeps_every_declared_name_rechecks_no_waiting_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "app"
    _materialise(
        root, {"caller.php": _CALLER, "lib.php": _LIBRARY, "copy.php": _LIBRARY}
    )
    store = _StatefulIngestor()
    _index(store, root, cs.SupportedLanguage.PHP, force=True)
    (root / "lib.php").write_text(
        _LIBRARY.replace("function work() {}", "function work() { return 1; }"),
        encoding="utf-8",
    )
    updater = _updater(store, root)
    updater.run()
    assert updater._reparsed_file_keys == {"lib.php"}
