"""A sync binds pytest fixtures as a clean index does (review of #4129)."""

from pathlib import Path

import pytest

from codebase_rag.tests import test_incremental_interface_skip as sync
from evals.cgr_graph import _StatefulIngestor

_FIXTURE = "import pytest\nfrom app import {cls}\n\n\n@pytest.fixture{options}\n"
_OUTER = (
    _FIXTURE.format(cls="Store", options="")
    + "def store():\n    return Store()\n\n\n"
    + "@pytest.fixture\ndef filled(store):\n    return store\n"
)
_NEARER = (
    _FIXTURE.format(cls="Cache", options="") + "def store():\n    return Cache()\n"
)
_AUTOUSE = "import pytest\n\n\n@pytest.fixture(autouse=True)\ndef clean():\n    pass\n"
_TEST = "def test_{name}({fixture}):\n    {fixture}.get()\n"
FILES = {
    "app.py": (
        "class Store:\n    def get(self):\n        pass\n\n\n"
        "class Cache:\n    def get(self):\n        pass\n"
    ),
    "tests/conftest.py": _OUTER,
    "tests/test_top.py": _TEST.format(name="top", fixture="store"),
    "tests/sub/test_direct.py": _TEST.format(name="direct", fixture="store"),
    "tests/sub/test_through.py": _TEST.format(name="through", fixture="filled"),
    "tests/sub/test_waiting.py": _TEST.format(name="waiting", fixture="later"),
    "tests/sub/test_plain.py": "def test_plain():\n    pass\n",
}
_CONFTEST = "tests/sub/conftest.py"
_SUB = "tests/sub/test_"


@pytest.mark.parametrize("mode", ["sync", "reingest"])
@pytest.mark.parametrize(
    ("before", "edits", "reread"),
    [
        pytest.param(
            {},
            {_CONFTEST: _NEARER},
            {f"{_SUB}direct.py", f"{_SUB}through.py"},
            id="a new conftest.py overrides an outer fixture",
        ),
        pytest.param(
            {},
            {_CONFTEST: _NEARER.replace("def store", "def later")},
            {f"{_SUB}waiting.py"},
            id="a new conftest.py defines a missing fixture",
        ),
        pytest.param(
            {_CONFTEST: "import pytest\n"},
            {_CONFTEST: _NEARER},
            {f"{_SUB}direct.py", f"{_SUB}through.py"},
            id="a conftest.py gains an override",
        ),
        pytest.param(
            {},
            {_CONFTEST: _AUTOUSE},
            {f"{_SUB}{name}.py" for name in ("direct", "through", "waiting", "plain")},
            id="a new conftest.py holds an autouse fixture",
        ),
        pytest.param(
            {
                "tests/sub/plugin.py": "import pytest\n",
                _CONFTEST: "from tests.sub.plugin import *\n",
            },
            {"tests/sub/plugin.py": _NEARER},
            {f"{_SUB}direct.py", f"{_SUB}through.py"},
            id="a module a conftest.py imports from gains an override",
        ),
        pytest.param(
            {},
            {f"{_SUB}direct.py": "\n" + FILES[f"{_SUB}direct.py"]},
            set(),
            id="only a test changes",
        ),
        pytest.param(
            {_CONFTEST: _NEARER},
            {_CONFTEST: _NEARER + "# note\n"},
            set(),
            id="a conftest.py changes nothing a test sees",
        ),
    ],
)
def test_a_sync_binds_fixtures_as_a_clean_index_does(
    tmp_path: Path,
    before: dict[str, str],
    edits: dict[str, str],
    reread: set[str],
    mode: str,
) -> None:
    root = tmp_path / sync.PROJECT
    sync._materialise(root, FILES | before)
    store = _StatefulIngestor()
    sync._updater(store, root).run(force=True)
    sync._edit_after_cache(root, edits)
    updater = sync._updater(store, root)
    if mode == "sync":
        updater.run()
        # A test the edit cannot reach is not read again.
        assert {key for key in updater._reparsed_file_keys if "/test_" in key} - set(
            edits
        ) == reread
    else:
        updater.reingest(sorted(edits))
    actual, expected = sync._snapshot(store), sync._clean(root)
    assert actual == expected, sync._diff(actual, expected)


def test_a_deleted_conftest_gives_its_tests_the_outer_fixture(tmp_path: Path) -> None:
    root = tmp_path / sync.PROJECT
    sync._materialise(root, FILES | {_CONFTEST: _NEARER})
    store = _StatefulIngestor()
    sync._updater(store, root).run(force=True)
    (root / _CONFTEST).unlink()
    sync._updater(store, root).run()
    actual, expected = sync._snapshot(store), sync._clean(root)
    assert actual == expected, sync._diff(actual, expected)
    direct = f"{sync.PROJECT}.tests.sub.test_direct.test_direct"
    assert sync._calls(actual, direct) == {
        f"{sync.PROJECT}.app.Store.get",
        f"{sync.PROJECT}.tests.conftest.store",
    }
