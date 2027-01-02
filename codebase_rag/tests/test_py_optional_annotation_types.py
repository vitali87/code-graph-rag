"""Issues #2742 and #2646: an `Optional[T]`, `T | None`, `Union[T, None]` or
quoted `"T"` annotation types a Python value as `T`.

Parameter annotations were stored verbatim, and a class-level attribute
annotation was used only when it was a bare identifier. So
`self.repo.find(k)` on `repo: Optional[Repo] = None` (or on `self.repo =
repo` from an `Optional[Repo]` `__init__` parameter) fell through to the
bare-name fallback and bound to `Cache.find`, a class the module never
imports, and `s.get()` on an `Optional[Store]` parameter got no edge at all.
"""

from __future__ import annotations

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.py.forward_refs import unquote_forward_refs
from codebase_rag.parsers.py.utils import reduce_optional_annotation
from evals.cgr_graph import _StatefulIngestor

PROJECT = "pyopt"

MODELS = """class Cache:
    def find(self, k):
        return None


class Repo:
    def find(self, k):
        return k
"""

SERVICE = """import typing
from collections.abc import Sequence
from typing import Literal, Optional, Union
from pathlib import Path

from models import Cache, Repo


class ByAnnotation:
    repo: Optional[Repo] = None

    def lookup(self, k):
        return self.repo.find(k)


class ByPipe:
    repo: Repo | None = None

    def lookup(self, k):
        return self.repo.find(k)


class ByInit:
    def __init__(self, repo: Optional[Repo] = None):
        self.repo = repo

    def lookup(self, k):
        return self.repo.find(k)


class ByUnion:
    repo: Union[Repo, None] = None

    def lookup(self, k):
        return self.repo.find(k)


class ByTypingOptional:
    repo: typing.Optional[Repo] = None

    def lookup(self, k):
        return self.repo.find(k)


class ByQuoted:
    repo: "Repo"

    def lookup(self, k):
        return self.repo.find(k)


class ByQuotedInit:
    def __init__(self, repo: "Optional[Repo]" = None):
        self.repo = repo

    def lookup(self, k):
        return self.repo.find(k)


class Holder:
    repos: list[Repo]

    def lookup(self, k):
        for r in self.repos:
            r.find(k)


class SeqHolder:
    repos: "Sequence[Repo]"

    def lookup(self, k):
        for r in self.repos:
            r.find(k)


class Bare:
    repo: Repo

    def lookup(self, k):
        return self.repo.find(k)


class Either:
    store: Union[Repo, Cache]

    def lookup(self, k):
        return self.store.find(k)


def opt(s: Optional[Repo]):
    return s.find(1)


def typing_opt(s: typing.Optional[Repo]):
    return s.find(1)


def union(s: Union[Repo, None]):
    return s.find(1)


def union_none_first(s: Union[None, Repo] = None):
    return s.find(1)


def quoted(s: "Repo"):
    return s.find(1)


def quoted_opt(s: "Optional[Repo]" = None):
    return s.find(1)


def quoted_list(rs: list["Repo"]):
    for r in rs:
        r.find(1)


def literal_string(s: Literal["Repo"]):
    return s.find(1)


def plain(s: Repo):
    return s.find(1)


def pipe(s: Repo | None):
    return s.find(1)


def either(s: Union[Repo, Cache]):
    return s.find(1)
"""

REPO_FIND = f"{PROJECT}.models.Repo.find"
CACHE_FIND = f"{PROJECT}.models.Cache.find"


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root = tmp_path_factory.mktemp("repo") / PROJECT
    root.mkdir()
    (root / "models.py").write_text(MODELS, encoding="utf-8")
    (root / "service.py").write_text(SERVICE, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    out: dict[str, dict[str, str]] = {}
    for edge in store.keyed_edges:
        if edge[2] != cs.RelationshipType.CALLS.value:
            continue
        caller = str(edge[1]).removeprefix(f"{PROJECT}.service.")
        out.setdefault(caller, {})[str(edge[4])] = str(
            store.props_for(edge).get(cs.KEY_RESOLUTION)
        )
    return out


def _find_calls(calls: dict[str, dict[str, str]], caller: str) -> dict[str, str]:
    return {
        qn: res
        for qn, res in calls.get(caller, {}).items()
        if qn in (REPO_FIND, CACHE_FIND)
    }


def test_optional_and_quoted_attributes_bind_exactly(
    calls: dict[str, dict[str, str]],
) -> None:
    for owner in (
        "ByAnnotation",
        "ByPipe",
        "ByInit",
        "ByUnion",
        "ByTypingOptional",
        "ByQuoted",
        "ByQuotedInit",
        "Holder",
        "SeqHolder",
        "Bare",
    ):
        assert _find_calls(calls, f"{owner}.lookup") == {
            REPO_FIND: cs.EdgeResolution.EXACT.value
        }, owner


def test_optional_and_quoted_parameters_bind_exactly(
    calls: dict[str, dict[str, str]],
) -> None:
    for function in (
        "opt",
        "typing_opt",
        "union",
        "union_none_first",
        "quoted",
        "quoted_opt",
        "quoted_list",
        "plain",
        "pipe",
    ):
        assert _find_calls(calls, function) == {
            REPO_FIND: cs.EdgeResolution.EXACT.value
        }, function


def test_optional_and_forward_ref_reduction_rules() -> None:
    for annotation, reduced in (
        ("Optional[Repo]", "Repo"),
        ("typing.Optional[Repo]", "Repo"),
        ("Union[Repo, None]", "Repo"),
        ("Union[None, Repo]", "Repo"),
        ('"Optional[Repo]"', "Repo"),
        ('Optional["Repo"]', "Repo"),
        ("Optional[list[Repo]]", "list[Repo]"),
    ):
        assert reduce_optional_annotation(annotation) == reduced, annotation

    for unchanged in (
        "Repo",
        "list[Repo]",
        "Union[Repo, Cache]",
        "Repo | Cache | None",
        "dict[str, int | None]",
        "Callable[[Repo], None]",
        "None",
    ):
        assert reduce_optional_annotation(unchanged) == unchanged, unchanged

    assert unquote_forward_refs('Dict[str, "Node"]') == "Dict[str, Node]"
    assert unquote_forward_refs('Literal["Node"]') == 'Literal["Node"]'
    assert unquote_forward_refs('"a node"') == '"a node"'


@pytest.mark.parametrize(
    ("annotation", "read"),
    [
        ("\"Optional['Node']\"", "Optional[Node]"),
        ('"No" "de"', "Node"),
        ("\"\"\"\n    Node\n\"\"\"", "Node"),
        ('r"Node"', "Node"),
        (r'"N\x6fde"', "Node"),
        ('"Node  # the root"', "Node"),
        ('Dict[ str,"Node" ]', "Dict[ str,Node ]"),
        ('Annotated["Node", "doc"]', 'Annotated[Node, "doc"]'),
        ('typing.Annotated["Node", "doc"]', 'typing.Annotated[Node, "doc"]'),
        ('Callable[["Node"], "Leaf"]', "Callable[[Node], Leaf]"),
        ('"Node" | None', "Node | None"),
        ('List[Literal["a"] | "Node"]', 'List[Literal["a"] | Node]'),
        ('Dict["ключ", "Node"]', "Dict[ключ, Node]"),
    ],
)
def test_a_forward_reference_is_read_where_a_type_stands(
    annotation: str, read: str
) -> None:
    assert unquote_forward_refs(annotation) == read


@pytest.mark.parametrize(
    "annotation",
    [
        "typing.Literal['Node']",
        'f"Node"',
        'f"{x}" "Node"',
        'b"Node"',
        '""',
        '"# only a comment"',
        '"Node; Leaf"',
        '"Node = Leaf"',
        '"Node += Leaf"',
        '"(yield Node"',
        '"yield Node"',
        '"*Node"',
        '"Node := Leaf"',
        '"import node"',
        r'"\x6"',
        r'"\ud800"',
        'Dict[str, "Node"',
    ],
)
def test_a_string_that_spells_no_type_stays_as_it_is(annotation: str) -> None:
    assert unquote_forward_refs(annotation) == annotation


def test_a_forward_reference_within_thousands_of_brackets_is_read() -> None:
    depth = 5_000
    annotation = "List[" * depth + '"Node"' + "]" * depth
    assert unquote_forward_refs(annotation) == annotation.replace('"', "")


def test_unions_and_literal_strings_do_not_bind_exactly(
    calls: dict[str, dict[str, str]],
) -> None:
    for caller in ("Either.lookup", "either", "literal_string"):
        exact = {
            qn
            for qn, res in _find_calls(calls, caller).items()
            if res == cs.EdgeResolution.EXACT.value
        }
        assert exact == set(), (caller, exact)
