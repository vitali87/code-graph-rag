# move (issue #1534) review findings from PR #2907: each test is a move that
# used to commit while changing what the program does -- a name rebound, a
# constant lost, an optional import made required, an export dropped, or a
# concurrent edit overwritten.

from __future__ import annotations

import importlib
import shutil
import subprocess
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.move import MoveRefused
from codebase_rag.editing.transaction import load_history
from codebase_rag.tests.test_move_op import (
    FIXTURE,
    PROJECT,
    _index,
    _materialise,
    _write,
)
from codebase_rag.tests.test_move_safety import OTHER, _move, _python

move_mod = importlib.import_module("codebase_rag.editing.move")


# --- the transaction's baseline is what the move was planned from ----------------


def _edit_after_planning(
    monkeypatch: pytest.MonkeyPatch, path: Path, text: str
) -> None:
    """Write `text` to `path` once `plan` has read the tree, before staging."""
    plan = move_mod.Mover.plan

    def plan_then_edit(self, *args, **kwargs):
        planned = plan(self, *args, **kwargs)
        path.write_text(text)
        return planned

    monkeypatch.setattr(move_mod.Mover, "plan", plan_then_edit)


def test_an_edit_made_after_planning_refuses_the_move(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`stage` records the CURRENT bytes as the baseline, so a file edited
    between planning and staging was overwritten with content built from
    the bytes the plan read, and the edit was lost without a conflict."""
    root = _materialise(temp_repo, FIXTURE)
    store, updater = _index(root)
    edited = FIXTURE["pkg/a.py"] + "\n\ndef later():\n    return 'kept'\n"
    _edit_after_planning(monkeypatch, root / "pkg/a.py", edited)
    with pytest.raises(MoveRefused, match="pkg/a.py changed on disk"):
        _move(root, store, updater)
    assert (root / "pkg/a.py").read_text() == edited
    assert (root / "pkg/util.py").read_text() == FIXTURE["pkg/util.py"]
    assert not (root / "pkg/core.py").exists()
    assert load_history(root) == []


# --- imports stay in the scope they were written in -------------------------------


def test_an_import_inside_the_moved_function_is_not_copied_to_the_top(
    temp_repo: Path,
) -> None:
    """The import table holds function-local imports too, and every one
    whose name the moved text mentions was copied to the destination's top
    level: an import the function ran only when asked became one the
    module ran on load."""
    fixture = dict(FIXTURE)
    fixture["pkg/util.py"] = (
        "def helper(enabled):\n"
        "    if enabled:\n"
        "        import optional_backend\n\n"
        "        return optional_backend.run()\n"
        "    return 'off'\n" + OTHER
    )
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    report = _move(root, store, updater)
    assert report.applied, report.message
    assert report.copied_imports == ()
    core = (root / "pkg/core.py").read_text()
    assert core.startswith("def helper(enabled):\n")
    assert "        import optional_backend\n" in core
    probe = _python(root, "from pkg.core import helper; print(helper(False))")
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "off"


# --- names bound under module-level control flow ----------------------------------


@pytest.mark.parametrize(
    ("prelude", "call", "expected"),
    [
        pytest.param(
            "import sys\n\nif sys.maxsize > 0:\n    SEP = '-'\nelse:\n    SEP = '+'\n",
            "helper(['a', 'b'])",
            "a-b",
            id="if-else",
        ),
        pytest.param(
            "try:\n    import optional_backend as SEP\n"
            "except ImportError:\n    SEP = '-'\n",
            "helper(['a', 'b'])",
            "a-b",
            id="try-except-import",
        ),
    ],
)
def test_a_name_bound_in_both_branches_travels_with_the_function(
    temp_repo: Path, prelude: str, call: str, expected: str
) -> None:
    """Only top-level simple statements counted as module bindings, so a
    constant set in both branches of an `if` (or by a `try` and its handler)
    was left behind and the moved helper died with a NameError. The `try`
    form also copied its guarded import unconditionally."""
    fixture = dict(FIXTURE)
    fixture["pkg/util.py"] = (
        prelude + "\n\ndef helper(a):\n    return SEP.join(a)\n" + OTHER
    )
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    report = _move(root, store, updater)
    assert report.applied, report.message
    assert report.copied_imports == ()
    assert "from pkg.util import SEP\n" in (root / "pkg/core.py").read_text()
    probe = _python(root, f"from pkg.core import helper; print({call})")
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == expected


@pytest.mark.parametrize(
    "prelude",
    [
        pytest.param(
            "import os\n\nif os.environ.get('UNSET'):\n    SEP = '-'\n", id="if"
        ),
        pytest.param("for SEP in ['-']:\n    pass\n", id="for"),
        pytest.param(
            "try:\n    import optional_backend as SEP\nexcept ImportError:\n    pass\n",
            id="try",
        ),
    ],
)
def test_a_name_that_may_be_unbound_refuses_the_move(
    temp_repo: Path, prelude: str
) -> None:
    """`from pkg.util import SEP` at the destination would fail on load
    wherever the old module left SEP unbound, where before only a call
    reaching it failed: the move cannot carry it, so it refuses."""
    fixture = dict(FIXTURE)
    fixture["pkg/util.py"] = (
        prelude + "\n\ndef helper(a):\n    return SEP.join(a)\n" + OTHER
    )
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    with pytest.raises(MoveRefused, match="SEP"):
        _move(root, store, updater)
    assert (root / "pkg/util.py").read_text() == fixture["pkg/util.py"]
    assert not (root / "pkg/core.py").exists()


# --- what the move adds must not rebind a destination name ------------------------

RATE_CORE = "RATE = 0.1\n\n\ndef rate():\n    return RATE\n"
RATE_HELPER = "\n\ndef helper(a):\n    return a * RATE\n" + OTHER


@pytest.mark.parametrize(
    ("util", "core", "extra"),
    [
        pytest.param(
            "RATE = 0.5\n" + RATE_HELPER, RATE_CORE, {}, id="old-module-constant"
        ),
        pytest.param(
            "from pkg.cfg import RATE\n" + RATE_HELPER,
            RATE_CORE,
            {"pkg/cfg.py": "RATE = 0.5\n"},
            id="copied-import",
        ),
        pytest.param(
            "RATE = 0.5\n" + RATE_HELPER,
            "from pkg.cfg import RATE\n\n\ndef rate():\n    return RATE\n",
            {"pkg/cfg.py": "RATE = 0.1\n"},
            id="destination-import",
        ),
    ],
)
def test_an_import_that_would_rebind_a_destination_name_refuses_the_move(
    temp_repo: Path, util: str, core: str, extra: dict[str, str]
) -> None:
    """Only the moved name was checked against the destination, so the
    `from pkg.util import RATE` pasted for the helper silently replaced the
    destination's own RATE, and its `rate()` started answering 0.5."""
    fixture = {**FIXTURE, "pkg/util.py": util, "pkg/core.py": core, **extra}
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    with pytest.raises(MoveRefused, match="already binds RATE"):
        _move(root, store, updater)
    assert (root / "pkg/core.py").read_text() == core
    assert (root / "pkg/util.py").read_text() == util
    probe = _python(root, "from pkg.core import rate; print(rate())")
    assert probe.stdout.strip() == "0.1", probe.stderr


# --- JavaScript: the moved name stays exported where it was -----------------------

NODE = shutil.which("node")
# The move writes extensionless specifiers (`./core`), as a bundler takes
# them; this hook resolves them the same way so plain node can load them.
RESOLVE_HOOK = """export async function resolve(specifier, context, next) {
  try {
    return await next(specifier, context);
  } catch (error) {
    if (!specifier.startsWith('.')) throw error;
    return next(`${specifier}.js`, context);
  }
}
"""
REGISTER_HOOK = (
    "import { register } from 'node:module';\n"
    "register('./hooks.mjs', import.meta.url);\n"
)
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _node(root: Path, hooks: Path, code: str) -> subprocess.CompletedProcess[str]:
    assert NODE is not None
    (root / "package.json").write_text('{"type": "module"}\n')
    (hooks / "hooks.mjs").write_text(RESOLVE_HOOK)
    (hooks / "register.mjs").write_text(REGISTER_HOOK)
    (root / "probe.mjs").write_text(code)
    return subprocess.run(
        [NODE, "--import", (hooks / "register.mjs").as_uri(), "probe.mjs"],
        cwd=root,
        check=False,
        capture_output=True,
        encoding=cs.ENCODING_UTF8,
    )


@needs_node
def test_keep_alias_still_exports_a_js_name_the_old_module_uses(
    temp_repo: Path, tmp_path: Path
) -> None:
    """With the old module still calling the name, `keep_alias` wrote only
    the local `import { helper }`, so the old path stopped exporting it."""
    root = temp_repo / PROJECT
    _write(
        root,
        "pkg/util.js",
        "export function helper(a) {\n  return a + 1;\n}\n\n"
        "export function run() {\n  return helper(1);\n}\n",
    )
    store, updater = _index(root)
    report = _move(root, store, updater, target="pkg/core.js", keep_alias=True)
    assert report.applied, report.message
    probe = _node(
        root,
        tmp_path,
        "import { helper, run } from './pkg/util.js';\nconsole.log(helper(2), run());\n",
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "3 2"


# --- the cut takes the definition, not the code sharing its lines -----------------


# --- imports for type checkers only stay guarded ----------------------------------

# A module only a type checker may import: loading it at runtime fails.
HEAVY = (
    "raise ImportError('pkg.heavy is for type checkers only')\n\n\n"
    "class Model:\n    pass\n\n\nclass Other:\n    pass\n"
)
GUARDED_HELPER = "\n\ndef helper(m: Model) -> str:\n    return 'ok'\n" + OTHER


def test_a_type_checking_import_merges_into_the_destinations_guard(
    temp_repo: Path,
) -> None:
    fixture = dict(FIXTURE)
    fixture["pkg/heavy.py"] = HEAVY
    fixture["pkg/util.py"] = (
        "from __future__ import annotations\n\nfrom typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n    from pkg.heavy import Model\n" + GUARDED_HELPER
    )
    fixture["pkg/core.py"] = (
        "from __future__ import annotations\n\nfrom typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n    from pkg.heavy import Other\n\n\n"
        "def existing(o: Other) -> int:\n    return 1\n"
    )
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    report = _move(root, store, updater)
    assert report.applied, report.message
    core = (root / "pkg/core.py").read_text()
    assert core.count("TYPE_CHECKING") == 2
    assert (
        "if TYPE_CHECKING:\n"
        "    from pkg.heavy import Other\n"
        "    from pkg.heavy import Model\n"
    ) in core
    probe = _python(
        root,
        "from pkg.core import existing, helper; print(existing(None), helper(None))",
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "1 ok"


# --- removing the export takes the export, not its line ---------------------------


# --- relative imports inside the moved code keep their target ---------------------

NESTED = {
    "pkg/__init__.py": "",
    "pkg/deps.py": "X = 'pkg.deps'\n",
    "pkg/sub/__init__.py": "NAME = 'pkg.sub'\n",
    "pkg/sub/deps.py": "X = 'pkg.sub.deps'\n",
    "pkg/sub/inner/__init__.py": "",
    "pkg/sub/inner/mod.py": "X = 'pkg.sub.inner.mod'\n",
}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param("from .deps import X\n    return X", "pkg.sub.deps", id="sibling"),
        pytest.param("from . import deps\n    return deps.X", "pkg.sub.deps", id="dot"),
        pytest.param("from .. import deps\n    return deps.X", "pkg.deps", id="dotdot"),
        pytest.param(
            "from .inner.mod import X\n    return X", "pkg.sub.inner.mod", id="deep"
        ),
        pytest.param("from . import NAME\n    return NAME", "pkg.sub", id="package"),
    ],
)
def test_a_relative_import_inside_the_moved_function_keeps_its_target(
    temp_repo: Path, body: str, expected: str
) -> None:
    """The function-local import travelled verbatim, and its dots now
    counted from the destination's package: `from .deps import X` moved
    from pkg/sub/util.py to pkg/core.py silently read `pkg.deps`."""
    fixture = {
        **NESTED,
        "pkg/sub/util.py": f"def helper():\n    {body}\n" + OTHER,
    }
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    report = _move(root, store, updater, qn=f"{PROJECT}.pkg.sub.util.helper")
    assert report.applied, report.message
    probe = _python(root, "from pkg.core import helper; print(helper())")
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == expected


# --- module state the moved code rebinds stays one variable -----------------------


@pytest.mark.parametrize(
    ("util", "probe"),
    [
        pytest.param(
            "COUNT = 0\n\n\ndef helper():\n    global COUNT\n    COUNT += 1\n"
            "    return COUNT\n" + OTHER,
            "import pkg.util\nfrom pkg.util import helper\n"
            "helper()\nprint(pkg.util.COUNT)\n",
            id="moved-writes",
        ),
        pytest.param(
            "COUNT = 0\n\n\ndef bump():\n    global COUNT\n    COUNT += 1\n\n\n"
            "def helper():\n    return COUNT\n" + OTHER,
            "from pkg.util import bump, helper\nbump()\nprint(helper())\n",
            id="old-module-writes",
        ),
    ],
)
def test_a_global_the_move_would_split_refuses_the_move(
    temp_repo: Path, util: str, probe: str
) -> None:
    """The destination imported COUNT by value, so `global COUNT` then
    rebound the destination's own copy: the moved helper counted in one
    module while every reader of `pkg.util.COUNT` saw the other."""
    fixture = {**FIXTURE, "pkg/util.py": util}
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    with pytest.raises(MoveRefused, match="COUNT"):
        _move(root, store, updater)
    assert (root / "pkg/util.py").read_text() == util
    assert not (root / "pkg/core.py").exists()
    result = _python(root, probe)
    assert result.stdout.strip() == "1", result.stderr


# --- a wildcard importer still reaches the moved name -----------------------------


@pytest.mark.parametrize(
    "util",
    [
        pytest.param("def helper(a):\n    return a + 1\n", id="last-definition"),
        pytest.param("def helper(a):\n    return a + 1\n" + OTHER, id="with-sibling"),
        pytest.param(
            "def helper(a):\n    return a + 1\n"
            + OTHER
            + "\n\n__all__ = [n for n in dir() if not n.startswith('_')]\n",
            id="computed-all",
        ),
    ],
)
def test_a_wildcard_reexport_of_the_moved_name_refuses_the_move(
    temp_repo: Path, util: str
) -> None:
    """`from pkg.util import *` is recorded with the name `*`, which neither
    the move rewrote nor the contract counted as reaching `helper`: the
    move passed, and `from pkg.api import helper` raised ImportError."""
    fixture = {
        "pkg/__init__.py": "",
        "pkg/util.py": util,
        "pkg/api.py": "from pkg.util import *  # noqa: F403\n",
    }
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    with pytest.raises(MoveRefused, match="pkg/api.py"):
        _move(root, store, updater)
    assert (root / "pkg/util.py").read_text() == util
    probe = _python(root, "from pkg.api import helper; print(helper(1))")
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "2"


# --- code that reads its own module's location stays put ---------------------------


@pytest.mark.parametrize(
    ("body", "names"),
    [
        pytest.param(
            "    return (Path(__file__).parent / name).read_text()\n",
            "__file__",
            id="file",
        ),
        pytest.param(
            "    return importlib.resources.files(__package__).joinpath(name)\n",
            "__package__",
            id="package",
        ),
    ],
)
def test_a_definition_reading_its_module_location_is_refused(
    temp_repo: Path, body: str, names: str
) -> None:
    """Moved to another package, `Path(__file__).parent / "data.json"`
    resolved beside the destination: the move passed its contract and the
    function then read another file, or raised FileNotFoundError
    (Greptile)."""
    fixture = dict(FIXTURE)
    fixture["pkg/util.py"] = (
        "import importlib.resources\nfrom pathlib import Path\n\n\n"
        "def helper(name):\n" + body + OTHER
    )
    root = _materialise(temp_repo, fixture)
    store, updater = _index(root)
    message = cs.MOVE_READS_OWN_LOCATION.format(
        qn=f"{PROJECT}.pkg.util.helper",
        names=names,
        path="pkg/util.py",
        new_path="other/core.py",
    )
    with pytest.raises(MoveRefused) as refused:
        _move(root, store, updater, target="other.core")
    assert str(refused.value) == message
    assert (root / "pkg/util.py").read_text() == fixture["pkg/util.py"]
    assert not (root / "other/core.py").exists()
    assert load_history(root) == []
