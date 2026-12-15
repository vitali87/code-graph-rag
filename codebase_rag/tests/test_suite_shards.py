"""`--shard I/N` splits the unit suite into disjoint, balanced, whole-file parts."""

from __future__ import annotations

import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.suite_shards import assign_files, parse_shard, split_items

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_SIZES = {f"tests/test_{i:03d}.py": 1 + (i * 37) % 23 for i in range(120)}


@dataclass(frozen=True)
class _Item:
    nodeid: str


def _suite(sizes: dict[str, int]) -> list[_Item]:
    return [
        _Item(f"{path}::test_{n}") for path, size in sizes.items() for n in range(size)
    ]


def test_parse_shard_and_split_items_invariants() -> None:
    for spec, expected in [("1/1", (0, 1)), ("1/2", (0, 2)), ("2/2", (1, 2))]:
        assert parse_shard(spec) == expected
    for bad in ("", "2", "0/2", "3/2", "1/0", "a/2", "1/2/3"):
        with pytest.raises(ValueError, match="--shard expects"):
            parse_shard(bad)

    items = _suite(SUITE_SIZES)
    for count in (1, 2, 3, 5):
        shards = [split_items(items, i, count)[0] for i in range(count)]
        ran = [item for shard in shards for item in shard]
        assert sorted(ran, key=lambda i: i.nodeid) == sorted(
            items, key=lambda i: i.nodeid
        )
        assert len(set(ran)) == len(items)

    # Disjointness, whole-file ownership, collection order, balance, order-independence, and excess shards.
    kept, dropped = split_items(items, 0, 2)
    assert set(kept).isdisjoint(dropped)
    assert set(kept) | set(dropped) == set(items)

    owner: dict[str, int] = {}
    for idx in range(3):
        for item in split_items(items, idx, 3)[0]:
            path = item.nodeid.partition("::")[0]
            assert owner.setdefault(path, idx) == idx

    kept1, _ = split_items(items, 1, 2)
    assert [items.index(i) for i in kept1] == sorted(items.index(i) for i in kept1)

    loads = [len(split_items(items, i, 2)[0]) for i in range(2)]
    assert max(loads) - min(loads) <= max(SUITE_SIZES.values())

    shuffled = items[:]
    random.Random(7).shuffle(shuffled)
    assert set(split_items(items, 0, 2)[0]) == set(split_items(shuffled, 0, 2)[0])

    small = {"a.py": 2, "b.py": 1}
    assert sorted(assign_files(small, 3).values()) == [0, 1]
    assert split_items(_suite(small), 2, 3) == ([], _suite(small))


def test_pytest_shard_option_partitions_real_collection_and_rejects_malformed() -> None:
    def _collect(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                *args,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            timeout=300,
            check=False,
        )

    files = [
        "codebase_rag/tests/test_suite_shards.py",
        "codebase_rag/tests/test_public_surface.py",
    ]
    all_res = _collect(*files)
    assert all_res.returncode == 0, all_res.stdout + all_res.stderr
    everything = {line for line in all_res.stdout.splitlines() if "::" in line}

    first_res = _collect(*files, "--shard", "1/2")
    second_res = _collect(*files, "--shard", "2/2")
    assert first_res.returncode == 0
    assert second_res.returncode == 0
    first = {line for line in first_res.stdout.splitlines() if "::" in line}
    second = {line for line in second_res.stdout.splitlines() if "::" in line}
    assert first
    assert second
    assert first.isdisjoint(second)
    assert (first | second) == everything

    bad = _collect(files[0], "--shard", "3/2")
    assert bad.returncode == pytest.ExitCode.USAGE_ERROR
    assert "--shard expects" in bad.stderr
