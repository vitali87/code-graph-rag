"""The context slice's printed output stays within its token budget, fast.

`context` counted only each piece's source against the budget, listed every
candidate that did not fit in `omitted`, fetched every reaching test's
definition before budgeting, and trimmed an oversized target one line and
one full re-encode at a time. A 2-line function reached by 2,000 tests
printed 163,019 tokens for a 4,000 budget after 21 s, and a 9,000-line class
took 87 s to trim (issue #3243).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import context_slice
from codebase_rag import cypher_queries as cq
from codebase_rag.context_slice import context
from codebase_rag.graph_query import DefinitionRow, QueryFn
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyParams, ResultRow
from codebase_rag.utils.token_utils import count_tokens
from evals.cgr_graph import _StatefulIngestor

PROJECT = "ctxb"
TEST_FILES = 6
TESTS_PER_FILE = 50
# The slice's own fields beside its pieces: target, resolved, the counts and
# a capped sample of what was left out.
ENVELOPE = 400


def _repo(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return store


def _central(root: Path) -> _StatefulIngestor:
    files = {"app.py": "def core(x):\n    return x + 1\n", "tests/__init__.py": ""}
    for f in range(TEST_FILES):
        body = "from app import core\n\n\n" + "".join(
            f"def test_{f}_{i}():\n    assert core({i}) == {i + 1}\n\n\n"
            for i in range(TESTS_PER_FILE)
        )
        files[f"tests/test_{f}.py"] = body
    return _repo(root, files)


def _printed(slice_: context_slice.ContextSlice) -> int:
    return count_tokens(json.dumps(slice_, indent=cs.MCP_JSON_INDENT))


@pytest.mark.parametrize("budget", [20_000, 10_000, 4000, 1000, 300])
def test_the_printed_slice_fits_the_budget(temp_repo: Path, budget: int) -> None:
    store = _central(temp_repo)

    slice_ = context(store.fetch_all, PROJECT, f"{PROJECT}.app.core", budget, temp_repo)

    total = TEST_FILES * TESTS_PER_FILE
    assert slice_["used_tokens"] <= budget
    assert slice_["used_tokens"] == sum(p["tokens"] for p in slice_["pieces"])
    assert _printed(slice_) <= budget + ENVELOPE, _printed(slice_)
    # What was left out is counted, and named only in a short sample.
    assert len(slice_["omitted"]) <= cs.CONTEXT_OMITTED_SAMPLE
    assert slice_["omitted_count"] > 0
    assert slice_["omitted_count"] + len(slice_["pieces"]) >= total


def test_each_quoted_file_is_read_once_and_no_test_is_fetched_by_name(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _central(temp_repo)
    reads: list[Path] = []
    real = context_slice.read_source_lines

    def counting(path: Path) -> list[str]:
        reads.append(path)
        return real(path)

    definitions: list[str] = []
    real_definition = context_slice.graph_query.definition

    def counting_definition(
        fetch_all: QueryFn, project: str, qualified_name: str, root: Path | None
    ) -> DefinitionRow:
        definitions.append(qualified_name)
        return real_definition(fetch_all, project, qualified_name, root)

    monkeypatch.setattr(context_slice, "read_source_lines", counting)
    monkeypatch.setattr(context_slice.graph_query, "definition", counting_definition)

    slice_ = context(store.fetch_all, PROJECT, f"{PROJECT}.app.core", 4000, temp_repo)

    # 300 tests and 300 call sites in six files reach `core`: each file is
    # decoded once, and only the target's definition comes from the graph.
    assert len(reads) == len(set(reads)) <= TEST_FILES, reads
    assert definitions == [f"{PROJECT}.app.core"]
    assert slice_["pieces"]


def test_nothing_is_read_once_the_budget_is_spent(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A budget the target fills leaves every caller and test unread.
    store = _central(temp_repo)
    full = context(store.fetch_all, PROJECT, f"{PROJECT}.app.core", 4000, temp_repo)
    target_tokens = full["pieces"][0]["tokens"]
    loads: list[tuple[str | None, int]] = []
    real = context_slice._lines

    def counting(root: Path | None, path: str | None, start: int, end: int) -> str:
        loads.append((path, start))
        return real(root, path, start, end)

    monkeypatch.setattr(context_slice, "_lines", counting)

    slice_ = context(
        store.fetch_all, PROJECT, f"{PROJECT}.app.core", target_tokens, temp_repo
    )

    assert [p["why_included"] for p in slice_["pieces"]] == [cs.CONTEXT_WHY_TARGET]
    assert loads == []
    assert slice_["omitted_count"] == 2 * TEST_FILES * TESTS_PER_FILE


def test_the_trim_keeps_the_most_whole_lines_that_fit(temp_repo: Path) -> None:
    # The bisected trim keeps exactly the lines a line-by-line trim kept.
    body = "class Big:\n" + "".join(
        f"    def m{i}(self, x):\n        return x * {i}\n\n" for i in range(60)
    )
    store = _repo(temp_repo, {"big.py": body})

    slice_ = context(store.fetch_all, PROJECT, f"{PROJECT}.big.Big", 300, temp_repo)

    (target,) = slice_["pieces"]
    lines = body.rstrip("\n").split("\n")
    kept = target["source"].split("\n")
    assert kept == lines[: len(kept)]
    one_more = "\n".join(lines[: len(kept) + 1])
    assert (
        context_slice._piece_tokens(
            f"{PROJECT}.big.Big",
            "big.py",
            [1, len(lines)],
            cs.CONTEXT_WHY_TARGET,
            one_more,
        )
        > 300
    )


_COLUMN = re.compile(r"\ba\.(\w+) AS (\w+)")


def _as_memgraph_answers(store: _StatefulIngestor) -> QueryFn:
    # The stand-in answers the reach walk's query with a fixed key set;
    # Memgraph answers with every column its RETURN names.
    def fetch(query: str, params: PropertyParams | None) -> list[ResultRow]:
        rows = store.fetch_all(query, dict(params) if params is not None else None)
        if query != cq.CYPHER_DELTA_CALLERS_OF:
            return rows
        columns = _COLUMN.findall(query)
        out: list[ResultRow] = []
        for row in rows:
            node = (str(row[cs.KEY_LABEL]), str(row[cs.KEY_QUALIFIED_NAME]))
            props = store.nodes[node]
            out.append(
                {key: row[key] for key in (cs.KEY_LABEL, cs.KEY_TO_QN)}
                | {alias: props.get(prop) for prop, alias in columns}
            )
        return out

    return fetch


def test_a_decorated_test_is_quoted_with_its_decorators(temp_repo: Path) -> None:
    # The reach index read the def line alone, so a decorated test lost its
    # decorators; it is quoted from the first one, as `definition()` quotes
    # a decorated def (issue #2428).
    store = _repo(
        temp_repo,
        {
            "app.py": "def core(x):\n    return x + 1\n",
            "tests/__init__.py": "",
            "tests/test_app.py": (
                "import pytest\n\nfrom app import core\n\n\n"
                "@pytest.mark.slow\n"
                "def test_core():\n    assert core(1) == 2\n"
            ),
        },
    )

    slice_ = context(
        _as_memgraph_answers(store), PROJECT, f"{PROJECT}.app.core", 4000, temp_repo
    )

    why = cs.CONTEXT_WHY_TEST.format(depth=1, through=f"{PROJECT}.app.core")
    (test,) = [p for p in slice_["pieces"] if p["why_included"] == why]
    assert test["span"] == [6, 8]
    assert test["source"] == (
        "@pytest.mark.slow\ndef test_core():\n    assert core(1) == 2"
    )
