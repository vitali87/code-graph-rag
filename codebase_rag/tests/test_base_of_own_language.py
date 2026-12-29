"""A base is a class of the subclass's own language (issue #4322).

Two languages can derive one qualified name: `class x: class Greeter` of
`util.py` and `class Greeter` of `util/x.ts` are both `proj.util.x.Greeter`.
The first to register holds the name plain and the other takes an `@line`
variant, so a base found by its plain name could be the other language's
class. What the graph says is a function of the tree: a sync that reads one of
the files again answers as a fresh index does.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_same_stem_other_language import (
    _BufferingStore,
    _bump,
    _clean,
    _edges,
    _index,
    _snapshot,
    _StatefulIngestor,
    _write,
)

_PY = "class x:\n    class Greeter:\n        pass\n"
_TS = "export class Greeter {}\nexport class Loud extends Greeter {}\n"
_TS_APP = "import { Greeter } from './util/x';\nexport class Far extends Greeter {}\n"
_GREETER = "proj.util.x.Greeter"

type _Inherits = set[tuple[str, str]]

# The files of each tree and the INHERITS edges they hold.
_TREES: dict[str, tuple[dict[str, str], _Inherits]] = {
    "typescript_beside_python": (
        {"util.py": _PY, "util/x.ts": _TS, "app.ts": _TS_APP},
        {
            ("util/x.ts:proj.util.x.Loud", f"util/x.ts:{_GREETER}@1"),
            ("app.ts:proj.app.Far", f"util/x.ts:{_GREETER}@1"),
        },
    ),
    "python_beside_typescript": (
        {
            "util.ts": "export namespace x {\n  export class Greeter {}\n}\n",
            "util/x.py": "class Greeter:\n    pass\n\n\nclass Loud(Greeter):\n    pass\n",
            "app.py": (
                "from util.x import Greeter\n\n\nclass Far(Greeter):\n    pass\n"
            ),
        },
        {
            ("util/x.py:proj.util.x.Loud", f"util/x.py:{_GREETER}@1"),
            ("app.py:proj.app.Far", f"util/x.py:{_GREETER}@1"),
        },
    ),
    "constructor_beside_a_python_method": (
        {
            "util.py": "class x:\n    def Base(self):\n        pass\n",
            "util/x.js": (
                "function Base() {}\nclass Loud extends Base {}\n"
                "module.exports = { Base };\n"
            ),
        },
        {("util/x.js:proj.util.x.Loud", "util/x.js:proj.util.x.Base@1")},
    ),
}


@pytest.mark.parametrize("tree", sorted(_TREES))
def test_a_base_is_the_class_of_the_subclass_language(
    tree: str, tmp_path: Path
) -> None:
    files, inherits = _TREES[tree]
    root = tmp_path / "proj"
    _write(root, files)
    store = _StatefulIngestor()

    _index(store, root, force=True)

    assert _edges(store, cs.RelationshipType.INHERITS) == inherits


@pytest.mark.parametrize("tree", sorted(_TREES))
def test_a_sync_of_any_file_names_the_same_base(tree: str, tmp_path: Path) -> None:
    files, inherits = _TREES[tree]
    clean = _clean(tmp_path, files)
    root = tmp_path / "proj"
    _write(root, files)
    store = _BufferingStore()
    _index(store, root, force=True)

    for rel, text in files.items():
        comment = "#" if rel.endswith(cs.EXT_PY) else "//"
        (root / rel).write_text(f"{text}{comment} edited\n", encoding="utf-8")
        _bump(root, rel)
        _index(store, root, force=False)

        assert _edges(store, cs.RelationshipType.INHERITS) == inherits, rel
        assert _snapshot(store, root) == clean, rel


def test_a_class_only_another_language_holds_is_no_base(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write(
        root,
        {
            "util/x.py": "class Greeter:\n    pass\n",
            "app.ts": (
                "import { Greeter } from './util/x';\n"
                "export class Loud extends Greeter {}\n"
            ),
        },
    )
    store = _StatefulIngestor()

    _index(store, root, force=True)

    assert not [
        base
        for _child, base in _edges(store, cs.RelationshipType.INHERITS)
        if base.startswith("util/x.py:")
    ]
