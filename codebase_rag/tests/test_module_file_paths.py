"""`ModuleFilePaths`: the module map that knows the qns each file holds.

Clearing a re-parsed file's state asks which module qns the file holds, and
read every entry of the map for it, twice for each file a sync re-parses
(issue #3781). The map keeps an index through every way it is written, and
answers from the map itself, so its answer is always the scan's.
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path

from codebase_rag.types_defs import ModuleFilePaths

_A, _B, _C = Path("/repo/a.py"), Path("/repo/b.py"), Path("/repo/c.py")


def _scanned(module_map: ModuleFilePaths, path: Path) -> set[str]:
    return {qn for qn, held in module_map.items() if held == path}


def test_every_write_reaches_the_index() -> None:
    module_map = ModuleFilePaths({"p.a": _A})
    module_map["p.b"] = _B
    module_map |= {"p.a2": _A}
    module_map.update({"p.a3": _A}, a4=_A)
    module_map.setdefault("p.a5", _A)
    module_map.setdefault("p.b", _A)

    for path in (_A, _B, _C):
        assert module_map.qns_at(path) == _scanned(module_map, path)
    assert module_map.qns_at(_A) == {"p.a", "p.a2", "p.a3", "a4", "p.a5"}


def test_a_moved_or_removed_qn_leaves_its_old_file() -> None:
    module_map = ModuleFilePaths({"p.a": _A, "p.b": _A, "p.c": _A})
    module_map["p.a"] = _B
    del module_map["p.b"]
    module_map.pop("p.c")

    assert module_map.qns_at(_A) == set()
    assert module_map.qns_at(_B) == {"p.a"}


def test_an_equal_path_finds_the_qns_of_another_path_object() -> None:
    module_map = ModuleFilePaths({"p.a": _A})

    assert module_map.qns_at(Path("/repo") / "a.py") == {"p.a"}


def test_a_cleared_map_holds_nothing() -> None:
    module_map = ModuleFilePaths({"p.a": _A})
    module_map.clear()
    module_map["p.b"] = _B

    assert module_map.qns_at(_A) == set()
    assert module_map.qns_at(_B) == {"p.b"}


def test_a_copy_and_a_pickle_keep_the_index() -> None:
    module_map = ModuleFilePaths({"p.a": _A, "p.b": _B})

    for made in (
        copy.copy(module_map),
        copy.deepcopy(module_map),
        pickle.loads(pickle.dumps(module_map)),
    ):
        assert isinstance(made, ModuleFilePaths)
        assert made == module_map
        assert made.qns_at(_A) == {"p.a"}
