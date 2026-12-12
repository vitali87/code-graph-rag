"""Deleting `a.py` must not sweep `a/b.py`'s registry entries (issue #1773).

A directory can share a sibling FILE's stem, and then the module qns nest:
`proj/a.py` records `proj.a` while `proj/a/b.py` records `proj.a.b`.
`remove_file_from_state` sweeps `function_registry` by module-qn prefix, so
deleting `a.py` matched `proj.a.` and took `b.py`'s definitions with it --
though `b.py` still exists and the deletion event does not re-parse it, so
nothing restores them. Calls into those definitions then stop resolving, and
a later re-parse can land a `@line` DUP_QN variant beside the row that was
never removed (the #1719 shape).

`foreign_qns` does not save them. It is built from function SPAN records, so
it protects `proj.a.b.Nested.deep` while leaving the CLASS `proj.a.b.Nested`,
which records no span. The issue measured that asymmetry on `A.cs` beside
`A/B.cs`; it reproduces identically here on `a.py` beside `a/b.py`, because
the sweep is language-agnostic.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

_A_PY = "def top():\n    return 1\n"
_B_PY = (
    "class Nested:\n"
    "    def deep(self):\n"
    "        return 2\n"
    "\n\n"
    "def sibling():\n"
    "    return 3\n"
)


def _build(tmp_path: Path, files: dict[str, str]) -> GraphUpdater:
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=tmp_path, parsers=parsers, queries=queries
    )
    updater.run()
    return updater


def _qns(updater: GraphUpdater) -> set[str]:
    return set(updater.function_registry.keys())


def test_python_sibling_stem_and_depth_deletions(tmp_path: Path) -> None:
    # 1. Deleting a.py keeps a/b.py's class & method while removing a.py's own entries.
    r1 = tmp_path / "stem_del"
    updater = _build(r1, {"a.py": _A_PY, "a/__init__.py": "", "a/b.py": _B_PY})
    p1 = r1.name
    survivors = {qn for qn in _qns(updater) if f"{p1}.a.b" in qn}
    assert survivors
    assert f"{p1}.a.top" in _qns(updater)
    (r1 / "a.py").unlink()
    updater.remove_file_from_state(r1 / "a.py")
    after = _qns(updater)
    assert not (survivors - after)
    assert f"{p1}.a.b.Nested" in after
    assert f"{p1}.a.b.Nested.deep" in after
    assert f"{p1}.a.top" not in after

    # 2. Plain deletion with no stem collision removes everything under solo.
    r2 = tmp_path / "plain_del"
    u2 = _build(r2, {"solo.py": "class Gone:\n    def m(self):\n        return 1\n"})
    p2 = r2.name
    assert f"{p2}.solo.Gone" in _qns(u2)
    (r2 / "solo.py").unlink()
    u2.remove_file_from_state(r2 / "solo.py")
    assert not {qn for qn in _qns(u2) if qn.startswith(f"{p2}.solo")}

    # 3. Deleting nested a/b.py preserves shorter module a.py.
    r3 = tmp_path / "nested_del"
    u3 = _build(r3, {"a.py": _A_PY, "a/__init__.py": "", "a/b.py": _B_PY})
    p3 = r3.name
    (r3 / "a" / "b.py").unlink()
    u3.remove_file_from_state(r3 / "a" / "b.py")
    after3 = _qns(u3)
    assert f"{p3}.a.top" in after3
    assert f"{p3}.a.b.Nested" not in after3
    assert f"{p3}.a.b.sibling" not in after3

    # 4. Deeper stem collisions (depth 2 and 3) also preserve nested survivors.
    for depth in (2, 3):
        rd = tmp_path / f"depth_{depth}"
        files = {"a/__init__.py": "", "a/b.py": _A_PY, "a/b/__init__.py": ""}
        nested = "a/" + "/".join(["b"] * (depth - 1)) + "/c.py"
        files[nested] = _B_PY
        ud = _build(rd, files)
        pd = rd.name
        nested_mod = f"{pd}." + nested[: -len(".py")].replace("/", ".")
        deep_survivors = {
            qn for qn in _qns(ud) if qn == nested_mod or qn.startswith(f"{nested_mod}.")
        }
        assert deep_survivors
        target = rd / "a" / "b.py"
        target.unlink()
        ud.remove_file_from_state(target)
        assert not (deep_survivors - _qns(ud))


_CS_CORE = (
    "namespace Util\n{\n    public class Helper\n    {\n"
    "        public int Go() { return 1; }\n    }\n}\n"
)
_CS_SIBLING = (
    "namespace Other\n{\n    public class Sibling\n    {\n"
    "        public int Go() { return 2; }\n    }\n}\n"
)


def test_csharp_sibling_stem_deletion_uses_owner_record(tmp_path: Path) -> None:
    updater = _build(tmp_path, {"Core.cs": _CS_CORE, "Core/Util.cs": _CS_SIBLING})
    project = tmp_path.name
    deleted_cls = f"{project}.Core.Util.Helper"
    surviving_cls = f"{project}.Core.Util.Other.Sibling"
    assert deleted_cls in _qns(updater)
    assert surviving_cls in _qns(updater)

    (tmp_path / "Core.cs").unlink()
    updater.remove_file_from_state(tmp_path / "Core.cs")

    after = _qns(updater)
    assert deleted_cls not in after
    assert surviving_cls in after


def test_rehydrated_sibling_stem_deletion(tmp_path: Path) -> None:
    # Surviving rehydrated sibling class is kept while deleted file's own defs go.
    r1 = tmp_path / "rehyd_keep"
    u1 = _build(r1, {"a.py": _A_PY, "a/__init__.py": "", "a/b.py": _B_PY})
    p1 = r1.name
    proc1 = u1.factory.definition_processor
    survivor = f"{p1}.a.b.Nested"
    proc1.class_owner_module.pop(survivor, None)
    proc1.rehydrated_definition_paths[survivor] = "a/b.py"
    assert survivor not in proc1.class_owner_module

    (r1 / "a.py").unlink()
    u1.remove_file_from_state(r1 / "a.py")
    after1 = _qns(u1)
    assert survivor in after1
    assert f"{p1}.a.top" not in after1

    # Rehydrated class belonging to the deleted file still gets removed.
    r2 = tmp_path / "rehyd_drop"
    u2 = _build(
        r2,
        {
            "a.py": _A_PY + "\n\nclass Doomed:\n    pass\n",
            "a/__init__.py": "",
            "a/b.py": _B_PY,
        },
    )
    p2 = r2.name
    proc2 = u2.factory.definition_processor
    doomed = f"{p2}.a.Doomed"
    assert doomed in _qns(u2)
    proc2.class_owner_module.pop(doomed, None)
    proc2.rehydrated_definition_paths[doomed] = "a.py"

    (r2 / "a.py").unlink()
    u2.remove_file_from_state(r2 / "a.py")
    assert doomed not in _qns(u2)
