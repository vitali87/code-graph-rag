"""A shared base must not be linearised once per path to it."""

from codebase_rag.parsers.class_ingest.utils import bfs_mro
from codebase_rag.parsers.py.variable_analyzer import PythonVariableAnalyzerMixin


class _Analyzer(PythonVariableAnalyzerMixin):
    def __init__(self, parents: dict[str, list[str]]) -> None:
        self.class_inheritance = parents


class _Hierarchy(dict[str, list[str]]):
    reads = 0

    def get(self, key: str, default: list[str]) -> list[str]:
        self.reads += 1
        return super().get(key, default)


def _diamonds(depth: int) -> _Hierarchy:
    parents = _Hierarchy()
    for level in range(depth):
        parents[f"C{level}"] = [f"L{level}", f"R{level}"]
        for side in ("L", "R"):
            parents[f"{side}{level}"] = [f"C{level + 1}"]
    return parents


def test_inference_reuses_shared_bases_without_reusing_a_stale_order() -> None:
    parents = _diamonds(8)
    inference = _Analyzer(parents)
    order = [f"{side}{i}" for i in range(8) for side in ("C", "L", "R")]
    assert inference._get_mro("C0") == [*order, "C8"]
    assert parents.reads == len(order) + 1
    parents["C8"] = ["NewBase"]
    assert inference._get_mro("C0") == [*order, "C8", "NewBase"]
    parents["C8"].append("C0")
    assert inference._get_mro("C0") == bfs_mro("C0", parents)


def test_a_short_path_cannot_hide_an_over_depth_path_to_the_same_base() -> None:
    parents = {f"C{i}": [f"C{i + 1}"] for i in range(32)}
    parents["Root"] = ["B", "C0"]
    parents["B"] = ["C31"]
    inference = _Analyzer(parents)
    assert inference._get_mro("Root") == bfs_mro("Root", parents)
