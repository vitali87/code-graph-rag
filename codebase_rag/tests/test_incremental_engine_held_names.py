"""A sync names a definition only the Rust engine reads as a fresh index does,
beside another file's definition that holds its name.

`function bar` of `foo.js` is `proj.foo.bar`, and so is the module `foo/bar.js`.
What `bar.prototype.baz = ...` declares is then `proj.foo.bar.baz`, the name of
that module's own `baz`, which a fresh index gives its `@line`. A sync has to
know this before it parses, so it asks which names the edited files will take.
Python's passes read no prototype, so an answer from them left `foo/bar.js` out
and the two functions became one node.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.test_incremental_interface_skip import (
    _clean,
    _diff,
    _edit_after_cache,
    _materialise,
    _snapshot,
    _updater,
)
from evals.cgr_graph import _StatefulIngestor

_HOLDER = "export function baz(){}\nexport function use(){ baz(); }\n"
_OWNER = "function bar(){}\n"
_TAKERS = {
    "member": "bar.prototype.baz = function(){};\n",
    "object": "bar.prototype = { baz(){}, other: function(){} };\n",
}


@pytest.mark.parametrize("reingest", [False, True], ids=["run", "reingest"])
@pytest.mark.parametrize("taker", list(_TAKERS.values()), ids=list(_TAKERS))
def test_a_prototype_member_moves_the_holder_of_its_name(
    temp_repo: Path, taker: str, reingest: bool
) -> None:
    root = temp_repo / "proj"
    _materialise(root, {"foo.js": _OWNER, "foo/bar.js": _HOLDER})
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    _edit_after_cache(root, {"foo.js": _OWNER + taker})

    updater = _updater(store, root)
    if reingest:
        updater.reingest([root / "foo.js"])
    else:
        updater.run()

    assert (cs.NodeLabel.FUNCTION.value, "proj.foo.bar.baz@1") in store.nodes
    synced, fresh = _snapshot(store), _clean(root)
    assert synced == fresh, _diff(synced, fresh)
