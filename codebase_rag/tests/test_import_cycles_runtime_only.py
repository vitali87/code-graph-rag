"""Issue #2685: only imports that run at module import time make a cycle.

A function-local import runs when its function is called, and one under
`if TYPE_CHECKING:` never runs; they are the standard fixes for a circular
import. `cgr check` built its cycle graph from every Module-IMPORTS->Module
edge, so adding either reported a "new import cycle" and failed
`--fail-on-found`, although both modules import fine.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.contract import measure
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.structural_delta import snapshot
from codebase_rag.types_defs import PropertyParams, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "cycleproj"
DB = "from app.models import User\n\n\ndef save(u):\n    return User(u)\n"
MODELS = "class User:\n    def __init__(self, name):\n        self.name = name\n"

LAZY = (
    MODELS
    + "\n    def persist(self):\n        from app.db import save\n        return save(self)\n"
)
TYPE_CHECKING_IMPORT = (
    "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    from app.db import save\n\n"
    + MODELS
)
TYPING_TYPE_CHECKING = (
    "import typing\n\nif typing.TYPE_CHECKING:\n    from app.db import save\n\n"
    + MODELS
)
TOP_LEVEL = "from app.db import save\n\n" + MODELS
ELSE_BRANCH = (
    "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    pass\nelse:\n"
    "    from app.db import save\n\n" + MODELS
)
# Bot review on PR #2728: a deferred import of a name an import-time import
# also binds keeps the import-time edge, and only `typing`'s TYPE_CHECKING
# (under any alias) guards an import.
EAGER_THEN_LAZY = TOP_LEVEL + (
    "\n    def persist(self):\n        from app.db import save\n        return save(self)\n"
)
OTHER_TYPE_CHECKING = (
    "import settings\n\nif settings.TYPE_CHECKING:\n    from app.db import save\n\n"
    + MODELS
)
ALIASED_TYPING = (
    "import typing as t\n\nif t.TYPE_CHECKING:\n    from app.db import save\n\n"
    + MODELS
)
# The guard's alias names the module its last import before the guard bound.
REBOUND_ALIAS = (
    "import typing as t\nimport settings as t\n\nif t.TYPE_CHECKING:\n"
    "    from app.db import save\n\n" + MODELS
)
# A class body runs in its own namespace, and a top-level `try` binds the
# module's names too.
CLASS_ALIAS = (
    "class User:\n    import typing as t\n\n    if t.TYPE_CHECKING:\n"
    "        from app.db import save\n\n"
    "    def __init__(self, name):\n        self.name = name\n"
)
TRY_ALIAS = (
    "try:\n    import typing as t\nexcept ImportError:\n    pass\n\n"
    "if t.TYPE_CHECKING:\n    from app.db import save\n\n" + MODELS
)
# A bare guard is typing's only when the module's binding of the name is.
TRUE_TYPE_CHECKING = (
    "TYPE_CHECKING = True\n\nif TYPE_CHECKING:\n    from app.db import save\n\n"
    + MODELS
)
FALSE_TYPE_CHECKING = (
    "TYPE_CHECKING = False\n\nif TYPE_CHECKING:\n    from app.db import save\n\n"
    + MODELS
)
# Every binding that may be active at the guard counts: a class of the
# name replaces the alias, and a rebinding under a branch may not run.
CLASS_SHADOW = (
    "import typing as t\n\n\nclass t:\n    TYPE_CHECKING = True\n\n\n"
    "if t.TYPE_CHECKING:\n    from app.db import save\n\n" + MODELS
)
CONDITIONAL_REBIND = (
    "import settings as t\n\nif False:\n    import typing as t\n\n"
    "if t.TYPE_CHECKING:\n    from app.db import save\n\n" + MODELS
)
TRY_EITHER = (
    "try:\n    import typing as t\nexcept ImportError:\n"
    "    import typing_extensions as t\n\n"
    "if t.TYPE_CHECKING:\n    from app.db import save\n\n" + MODELS
)
# Bot review on PR #2728: a deferred import of another symbol of the same
# module under an import-time name leaves the module loaded at import time,
# and an unpacking rebinds a guard as a plain assignment does.
EAGER_THEN_LAZY_OTHER = TOP_LEVEL + (
    "\n    def persist(self):\n        from app.db import User as save\n"
    "        return save(self)\n"
)
# Negative: a lazy import of a sibling module under an eager module's name
# loads the sibling only when called.
SIBLING_THEN_LAZY = (
    "import app.other as dep\n\n"
    + MODELS
    + "\n    def persist(self):\n        import app.db as dep\n"
    "        return dep.save(self)\n"
)
UNPACKED_TYPE_CHECKING = (
    "from typing import TYPE_CHECKING\n\nTYPE_CHECKING, DEBUG = True, False\n\n"
    "if TYPE_CHECKING:\n    from app.db import save\n\n" + MODELS
)
CLASS_BODY = "class User:\n    from app.db import save\n\n    def __init__(self, name):\n        self.name = name\n"


class _Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        for rel, text in {
            "app/__init__.py": "",
            "app/db.py": DB,
            "app/models.py": MODELS,
        }.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        parsers, queries = load_parsers()
        self.store = _StatefulIngestor()
        self.updater = GraphUpdater(
            ingestor=self.store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name=PROJECT,
        )
        self.updater.run(force=True)

    def fetch_all(self, query: str, params: PropertyParams | None) -> list[ResultRow]:
        return self.store.fetch_all(query, None if params is None else dict(params))

    def edit_models(self, text: str) -> list[list[str]]:
        (self.root / "app/models.py").write_text(text, encoding="utf-8")
        delta = measure(
            self.fetch_all,
            PROJECT,
            self.root,
            ["app/models.py"],
            self.updater.reingest,
        )
        return delta["new_import_cycles"]

    def import_scopes(self) -> set[str | None]:
        return {
            None
            if (scope := self.store.props_for(edge).get(cs.KEY_IMPORT_SCOPE)) is None
            else str(scope)
            for edge in self.store.keyed_edges
            if edge[1] == f"{PROJECT}.app.models"
            and edge[2] == cs.RelationshipType.IMPORTS.value
            and edge[4] == f"{PROJECT}.app.db"
        }


CYCLE = [[f"{PROJECT}.app.db", f"{PROJECT}.app.models"]]


@pytest.fixture
def repo(tmp_path: Path) -> _Repo:
    return _Repo(tmp_path / PROJECT)


@pytest.mark.parametrize(
    ("text", "scope"),
    [
        pytest.param(LAZY, cs.ImportScope.FUNCTION, id="lazy"),
        pytest.param(
            TYPE_CHECKING_IMPORT, cs.ImportScope.TYPE_CHECKING_BLOCK, id="type-checking"
        ),
        pytest.param(
            TYPING_TYPE_CHECKING,
            cs.ImportScope.TYPE_CHECKING_BLOCK,
            id="typing.type-checking",
        ),
        pytest.param(
            ALIASED_TYPING,
            cs.ImportScope.TYPE_CHECKING_BLOCK,
            id="aliased-typing.type-checking",
        ),
        pytest.param(
            CLASS_ALIAS, cs.ImportScope.TYPE_CHECKING_BLOCK, id="class-local-alias"
        ),
        pytest.param(
            TRY_ALIAS, cs.ImportScope.TYPE_CHECKING_BLOCK, id="alias-bound-in-a-try"
        ),
        pytest.param(
            FALSE_TYPE_CHECKING,
            cs.ImportScope.TYPE_CHECKING_BLOCK,
            id="a-module-false-type-checking",
        ),
        pytest.param(
            TRY_EITHER,
            cs.ImportScope.TYPE_CHECKING_BLOCK,
            id="typing-or-typing-extensions",
        ),
        pytest.param(
            SIBLING_THEN_LAZY,
            cs.ImportScope.FUNCTION,
            id="a-lazy-import-of-a-sibling-under-an-eager-name",
        ),
    ],
)
def test_an_import_that_does_not_run_at_import_time_makes_no_cycle(
    repo: _Repo, text: str, scope: cs.ImportScope
) -> None:
    assert repo.edit_models(text) == []
    assert repo.import_scopes() == {scope.value}


# Negative: what must not change.


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(TOP_LEVEL, id="top-level"),
        pytest.param(ELSE_BRANCH, id="else-of-type-checking"),
        pytest.param(CLASS_BODY, id="class-body"),
    ],
)
def test_an_import_that_runs_at_import_time_still_makes_a_cycle(
    repo: _Repo, text: str
) -> None:
    assert repo.edit_models(text) == CYCLE
    assert repo.import_scopes() == {None}


@pytest.mark.parametrize(
    ("text", "scopes"),
    [
        pytest.param(
            EAGER_THEN_LAZY,
            {None, cs.ImportScope.FUNCTION.value},
            id="a-lazy-import-of-an-eager-name",
        ),
        pytest.param(OTHER_TYPE_CHECKING, {None}, id="another-modules-type-checking"),
        pytest.param(REBOUND_ALIAS, {None}, id="an-alias-rebound-to-another-module"),
        pytest.param(TRUE_TYPE_CHECKING, {None}, id="a-module-true-type-checking"),
        pytest.param(CLASS_SHADOW, {None}, id="a-class-replaces-the-alias"),
        pytest.param(CONDITIONAL_REBIND, {None}, id="a-rebinding-that-may-not-run"),
        pytest.param(
            EAGER_THEN_LAZY_OTHER,
            {None},
            id="a-lazy-import-of-another-symbol-under-an-eager-name",
        ),
        pytest.param(
            UNPACKED_TYPE_CHECKING, {None}, id="an-unpacking-rebinds-the-guard"
        ),
    ],
)
def test_an_import_time_import_beside_a_deferred_look_alike_makes_a_cycle(
    repo: _Repo, text: str, scopes: set[str | None]
) -> None:
    assert repo.edit_models(text) == CYCLE
    assert repo.import_scopes() == scopes


def test_a_lazy_import_is_still_an_import_edge(repo: _Repo) -> None:
    repo.edit_models(LAZY)

    after = snapshot(repo.fetch_all, PROJECT, ["app/models.py"])

    assert f"{PROJECT}.app.db" in after.imports[f"{PROJECT}.app.models"]


@pytest.mark.parametrize(
    ("text", "expected_cycles", "expected_scopes"),
    [
        pytest.param(
            "from typing import TYPE_CHECKING as TC\n"
            "class User:\n"
            "    TC = True\n"
            "    if TC:\n"
            "        from app.db import save\n",
            CYCLE,
            {None},
            id="class-local-flag-rebind",
        ),
        pytest.param(
            "import typing as t\n"
            "class User:\n"
            "    import settings as t\n"
            "    if t.TYPE_CHECKING:\n"
            "        from app.db import save\n",
            CYCLE,
            {None},
            id="class-local-module-rebind",
        ),
        pytest.param(
            "from typing import TYPE_CHECKING as TC\n"
            "class User:\n"
            "    if TC:\n"
            "        from app.db import save\n",
            [],
            {cs.ImportScope.TYPE_CHECKING_BLOCK.value},
            id="class-inherits-module-flag",
        ),
        pytest.param(
            "import typing as t\n"
            "class User:\n"
            "    if t.TYPE_CHECKING:\n"
            "        from app.db import save\n",
            [],
            {cs.ImportScope.TYPE_CHECKING_BLOCK.value},
            id="class-inherits-module-typing",
        ),
    ],
)
def test_class_local_rebind_of_module_typing_alias_makes_a_cycle(
    repo: _Repo,
    text: str,
    expected_cycles: list[list[str]],
    expected_scopes: set[str | None],
) -> None:
    assert repo.edit_models(text) == expected_cycles
    assert repo.import_scopes() == expected_scopes
