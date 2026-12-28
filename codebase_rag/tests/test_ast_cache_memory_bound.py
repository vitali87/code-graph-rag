from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path

import pytest
from tree_sitter import Node, Parser

from codebase_rag import ast_cache as ast_cache_module
from codebase_rag import constants as cs
from codebase_rag.ast_cache import BoundedASTCache, tree_bytes
from codebase_rag.parser_loader import load_parsers


@pytest.fixture(scope="module")
def py_parser() -> Parser:
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.PYTHON not in parsers:
        pytest.skip("python parser not available")
    return parsers[cs.SupportedLanguage.PYTHON]


def _tree(parser: Parser, n_funcs: int) -> tuple[Node, cs.SupportedLanguage]:
    src = "".join(f"def f{i}():\n    return {i}\n\n" for i in range(n_funcs))
    return parser.parse(src.encode()).root_node, cs.SupportedLanguage.PYTHON


def _expected_total(cache: BoundedASTCache) -> int:
    return sum(tree_bytes(node) for node, _ in cache.cache.values())


def test_memory_cap_evicts_large_sources(py_parser: Parser) -> None:
    # Each tree takes 3 to 4 MB; a 30 MB cap must hold fewer than ten of
    # them. The old estimate (sys.getsizeof of the tuple, ~56 bytes) kept all 50.
    cache = BoundedASTCache(max_entries=1000, max_memory_mb=30)
    big = _tree(py_parser, 3000)
    assert big[0].end_byte > 50_000
    for i in range(50):
        cache[Path(f"m{i}.py")] = big

    assert 5 < len(cache.cache) < 10
    assert cache.total_bytes <= cache.max_memory_bytes
    # LRU order: the newest files survive, the oldest were evicted.
    assert Path("m49.py") in cache
    assert Path("m0.py") not in cache


def test_memory_cap_respects_lru_access(py_parser: Parser) -> None:
    entry = _tree(py_parser, 50)
    cache = BoundedASTCache(max_entries=1000)
    cache.max_memory_bytes = tree_bytes(entry[0]) * 3
    for name in ("a", "b", "c"):
        cache[Path(name)] = entry
    _ = cache[Path("a")]  # refresh "a" so "b" is now least recently used
    cache[Path("d")] = entry

    assert Path("b") not in cache
    assert all(Path(n) in cache for n in ("a", "c", "d"))


def test_oversized_single_entry_is_kept(py_parser: Parser) -> None:
    # The caller is about to use the tree it just inserted; dropping it would
    # only force load() to re-parse it.
    cache = BoundedASTCache(max_entries=10)
    cache.max_memory_bytes = 1
    cache[Path("x")] = _tree(py_parser, 10)
    assert Path("x") in cache


def test_running_total_consistent_across_replace_evict_delete_clear(
    py_parser: Parser,
) -> None:
    small, medium, large = (_tree(py_parser, n) for n in (5, 50, 500))
    cache = BoundedASTCache(max_entries=3, max_memory_mb=100)

    cache[Path("a")] = small
    cache[Path("b")] = medium
    assert cache.total_bytes == _expected_total(cache)

    cache[Path("a")] = large  # replace must drop the old size, not add to it
    assert cache.total_bytes == _expected_total(cache)
    assert cache.total_bytes == tree_bytes(medium[0]) + tree_bytes(large[0])

    cache[Path("c")] = small
    cache[Path("d")] = small  # count cap evicts "b"
    assert Path("b") not in cache
    assert cache.total_bytes == _expected_total(cache)

    del cache[Path("a")]
    del cache[Path("missing")]  # absent key is a no-op, total unchanged
    assert cache.total_bytes == _expected_total(cache)

    cache.clear()
    assert cache.total_bytes == 0
    assert not cache.cache
    cache[Path("e")] = medium
    assert cache.total_bytes == tree_bytes(medium[0])


def test_insert_sizes_only_the_new_entry(
    py_parser: Parser, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sizing happens once per insert; re-summing every entry made each insert
    # O(n) in the cache size.
    calls: list[int] = []
    real = ast_cache_module.tree_bytes

    def counting(root: Node) -> int:
        calls.append(1)
        return real(root)

    monkeypatch.setattr(ast_cache_module, "tree_bytes", counting)
    entry = _tree(py_parser, 5)
    cache = BoundedASTCache(max_entries=1000, max_memory_mb=100)
    for i in range(200):
        cache[Path(f"m{i}.py")] = entry

    assert len(calls) == 200
    assert cache.total_bytes == 200 * real(entry[0])


def _held_by(parser: Parser, source: bytes) -> tuple[int, Node]:
    """What a tree of `source` really holds, its source included."""
    parser.parse(b"")
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        root = parser.parse(source).root_node
        after, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return after - before + len(source), root


@pytest.mark.parametrize(
    "source",
    [
        "data = [" + "1, " * 20_000 + "]\n",
        "data = {" + "'a': 'b', " * 10_000 + "}\n",
        "def f(value):\n    return value.name(1)\n\n\n" * 2_000,
    ],
    ids=["list", "dict", "functions"],
)
def test_a_tree_counts_for_about_what_it_holds(py_parser: Parser, source: str) -> None:
    # Data is the case that matters: 30 bytes of tree for each byte of it, so
    # a cap on source let 1.3 GB of trees through on symfony's data files.
    held, root = _held_by(py_parser, source.encode())

    assert held / 2 < tree_bytes(root) < held * 2


def test_a_comment_counts_for_its_text_alone(py_parser: Parser) -> None:
    source = b"#" * 1_000_000 + b"\n"

    assert tree_bytes(py_parser.parse(source).root_node) < len(source) * 1.01


def _walk(root: Node) -> int:
    """What reading every node below `root` leaves behind it."""
    gc.collect()
    tracemalloc.start()
    try:
        stack = [root]
        while stack:
            stack.extend(stack.pop().children)
        return tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()


def test_released_nodes_are_made_again_when_read_again(py_parser: Parser) -> None:
    # A node keeps each child it hands out, so the cached root keeps a Python
    # object for every node a walk from it has read.
    path = Path("a.py")
    cache = BoundedASTCache(max_entries=10)
    cache[path] = _tree(py_parser, 300)
    first = _walk(cache.cache[path][0])
    assert _walk(cache.cache[path][0]) < first / 100

    cache.release_nodes(path)

    assert _walk(cache.cache[path][0]) > first / 2


def test_a_release_keeps_the_tree_its_size_and_its_turn(py_parser: Parser) -> None:
    cache = BoundedASTCache(max_entries=2)
    oldest, newest = Path("a.py"), Path("b.py")
    source = b"\n\n  # indented\ndef f():\n    return 1\n"
    root = py_parser.parse(source).root_node
    cache[oldest] = (root, cs.SupportedLanguage.PYTHON)
    cache[newest] = _tree(py_parser, 5)
    total = cache.total_bytes

    cache.release_nodes(oldest)

    kept, language = cache.cache[oldest]
    assert kept is not root
    assert kept == root
    assert kept.text == root.text
    assert (kept.start_byte, kept.end_byte) == (root.start_byte, root.end_byte)
    assert language == cs.SupportedLanguage.PYTHON
    assert cache.total_bytes == total
    cache[Path("c.py")] = _tree(py_parser, 5)
    assert oldest not in cache
    assert newest in cache


def test_a_release_leaves_an_empty_or_unknown_file_alone(py_parser: Parser) -> None:
    empty = Path("empty.py")
    cache = BoundedASTCache(max_entries=10)
    root = py_parser.parse(b"").root_node
    cache[empty] = (root, cs.SupportedLanguage.PYTHON)

    cache.release_nodes(empty)
    cache.release_nodes(Path("never_cached.py"))

    assert list(cache.cache) == [empty]
    assert cache.cache[empty][0] == root
