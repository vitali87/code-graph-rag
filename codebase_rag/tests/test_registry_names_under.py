"""The registry's qns under a module, as the re-parse sweep reads them.

Clearing a re-parsed file's state deregistered its definitions by reading
every qn the project registered, once per file: a sync of golang/tools that
re-parsed 1,170 files read 16,000 qns for each (issue #3781). The sweep now
reads the qns under the file's module off the registry's trie
(`names_under`), which must name exactly the qns the prefix test matches,
a dunder part (`__init__`) included.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import NodeType
from evals.cgr_graph import _StatefulIngestor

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


def test_a_branch_under_a_dunder_part_survives_its_sibling_leaving() -> None:
    # `a.py` declares A and `a/__hidden__.py` declares B: removing A left the
    # `p.a` branch holding only a dunder-named part, which the trie counted
    # as no child and pruned, so B stayed registered but no walk found it.
    trie = FunctionRegistryTrie()
    trie["p.a.A"] = NodeType.CLASS
    trie["p.a.__hidden__.B"] = NodeType.CLASS

    del trie["p.a.A"]

    assert "p.a.__hidden__.B" in trie
    assert trie.names_under("p.a") == ["p.a.__hidden__.B"]
    assert trie.names_under("p.a.__hidden__") == ["p.a.__hidden__.B"]


def test_a_sync_deleting_both_files_deregisters_the_dunder_module_too(
    temp_repo: Path,
) -> None:
    # The sweep reads a cleared file's qns off the trie: deleting `a.py`
    # before `a/__hidden__.py` in one sync must still deregister B, which no
    # span record names (a class), as reading every qn did.
    root = temp_repo / "proj"
    (root / "a").mkdir(parents=True)
    (root / "a.py").write_text("class A:\n    pass\n", encoding="utf-8")
    (root / "a" / "__hidden__.py").write_text("class B:\n    pass\n", encoding="utf-8")
    (root / "use.py").write_text("def use():\n    return 1\n", encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(),
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        skip_embeddings=True,
    )
    updater.run(force=True)
    assert "proj.a.__hidden__.B" in updater.function_registry

    (root / "a.py").unlink()
    (root / "a" / "__hidden__.py").unlink()
    updater.run()

    assert "proj.a.A" not in updater.function_registry
    assert "proj.a.__hidden__.B" not in updater.function_registry
