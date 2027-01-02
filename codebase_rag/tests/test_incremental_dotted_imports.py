"""A sync follows `import pkg.app` to what `pkg/app.py` itself imports.

The statement binds `pkg` alone, so a file's import map holds `pkg` and not the
module it names. A new updater holds no map of an unchanged file, read only
`pkg`'s again, and lost the call `pkg.app.helper()` when `app.py` imports
`helper` from elsewhere. The fuzz target `fuzz_incremental_update` found it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_incremental_js_resolution_config import (
    _MODES,
    _ConfigChange,
    _sync_and_index_fresh,
)

_CALLS = cs.RelationshipType.CALLS.value
_UNCHANGED = {
    "pkg/__init__.py": "",
    "pkg/util.py": "def helper():\n    return 1\n\n\ndef other():\n    return 2\n",
    "pkg/app.py": "from pkg.util import helper\n",
    "pkg/sub/__init__.py": "",
    "pkg/sub/deep.py": "from pkg.util import other\n",
    "pkg/mid/__init__.py": "from pkg.util import helper\n",
    "pkg/mid/low/__init__.py": "from pkg.util import other\n",
    "pkg/mid/low/end.py": "",
}


def _caller(imports: str, call: str) -> str:
    return f"{imports}\n\n\ndef caller():\n    return {call}()\n"


# The new text of `main.py`, by what it writes, and the function it calls.
_CALLERS = {
    "one-module": (_caller("import pkg.app", "pkg.app.helper"), "helper"),
    "a-module-further-down": (
        _caller("import pkg.sub.deep", "pkg.sub.deep.other"),
        "other",
    ),
    "two-modules-in-one-statement": (
        _caller("import pkg.app, pkg.sub.deep", "pkg.sub.deep.other"),
        "other",
    ),
    "a-second-module-of-the-package": (
        _caller("import pkg.sub.deep\nimport pkg.app", "pkg.app.helper"),
        "helper",
    ),
    "a-package-on-the-way-to-the-module": (
        _caller("import pkg.mid.low.end", "pkg.mid.helper"),
        "helper",
    ),
    "the-package-right-above-the-module": (
        _caller("import pkg.mid.low.end", "pkg.mid.low.other"),
        "other",
    ),
    "inside-the-function": (
        "def caller():\n    import pkg.app\n\n    return pkg.app.helper()\n",
        "helper",
    ),
}


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize("before", [None, "x = 1\n"], ids=["new", "edited"])
@pytest.mark.parametrize(("text", "callee"), _CALLERS.values(), ids=list(_CALLERS))
def test_a_sync_follows_a_dotted_import_as_a_fresh_index_does(
    temp_repo: Path,
    text: str,
    callee: str,
    before: str | None,
    updater_kind: str,
    mode: str,
) -> None:
    change = _ConfigChange(_UNCHANGED, "main.py", before, text)
    _, synced, fresh = _sync_and_index_fresh(temp_repo, change, updater_kind, mode)
    called = {edge[2:] for edge in fresh[1] if edge[1] == "proj.main.caller"}
    assert (_CALLS, cs.NodeLabel.FUNCTION.value, f"proj.pkg.util.{callee}") in called
    assert synced == fresh, sorted(synced[1] ^ fresh[1])
