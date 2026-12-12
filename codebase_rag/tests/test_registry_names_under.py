"""The registry's qns under a module, as the re-parse sweep reads them.

Clearing a re-parsed file's state deregistered its definitions by reading
every qn the project registered, once per file: a sync of golang/tools that
re-parsed 1,170 files read 16,000 qns for each (issue #3781). The sweep now
reads the qns under the file's module off the registry's trie
(`names_under`), which must name exactly the qns the prefix test matches,
a dunder part (`__init__`) included.
"""

from __future__ import annotations

import pytest

from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.types_defs import NodeType

_QNS = (
    "proj.pkg",
    "proj.pkg.helper",
    "proj.pkg.Widget",
    "proj.pkg.Widget.__init__",
    "proj.pkg.Widget.__call__.inner",
    "proj.pkg.__main__.run",
    "proj.pkg.ILog.Info(string)",
    "proj.pkg.ns.Method(System.String)",
    "proj.pkg.f@12",
    "proj.pkgs.other",
    "proj.pk",
    "proj.other.pkg.x",
)


def _registry() -> FunctionRegistryTrie:
    trie = FunctionRegistryTrie()
    for qn in _QNS:
        trie[qn] = NodeType.FUNCTION
    return trie


@pytest.mark.parametrize(
    "prefix", ["proj.pkg", "proj.pkg.Widget", "proj", "proj.pk", "nowhere", ""]
)
def test_the_qns_under_a_prefix_are_those_the_prefix_test_matches(prefix: str) -> None:
    trie = _registry()

    found = trie.names_under(prefix)

    assert sorted(found) == sorted(
        qn
        for qn in trie.keys()
        if qn == prefix or qn.startswith(f"{prefix}.") or prefix == ""
    )
    assert len(found) == len(set(found))


def test_a_deregistered_qn_leaves_the_walk() -> None:
    trie = _registry()

    del trie["proj.pkg.Widget.__init__"]
    del trie["proj.pkg.helper"]

    assert "proj.pkg.Widget.__init__" not in trie.names_under("proj.pkg")
    assert "proj.pkg.helper" not in trie.names_under("proj.pkg")
    assert "proj.pkg.Widget" in trie.names_under("proj.pkg")
