"""Every member of an ExceptionGroup is parsed, explained, ranked, and served via MCP."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import traceback
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.crash_correlation import (
    CYPHER_CRASH_CALLS,
    ParsedTraceback,
    explain_traceback,
    parse_python_traceback,
    rank_root_causes,
)
from codebase_rag.cypher_queries import CYPHER_TRACE_CALLABLES
from codebase_rag.graph_query import QueryFn
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyDict, ResultRow
from codebase_rag.utils.path_utils import derive_project_name
from evals.cgr_graph import _StatefulIngestor

_CI_ROOT = "/home/runner/work/eg/eg"

APP = """\
def check_price(item):
    return item["price"] > 0


def check_name(item):
    if not item.get("name"):
        raise ValueError("item has no name")


def validate(item):
    errors = []
    for check in (check_price, check_name):
        try:
            check(item)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise ExceptionGroup("invalid item", errors)


if __name__ == "__main__":
    validate({"name": ""})
"""

TASKS = """\
import asyncio

async def total(items):
    return sum(i["price"] for i in items)

async def name(item):
    raise ValueError("item has no name")

async def main():
    async with asyncio.TaskGroup() as tg:
        tg.create_task(total([{}]))
        tg.create_task(name({}))

asyncio.run(main())
"""

NESTED = """\
def a():
    raise KeyError("a")

def b():
    raise ValueError("b")

def c():
    raise TypeError("c")

def collect(*fns):
    errors = []
    for fn in fns:
        try:
            fn()
        except Exception as exc:
            errors.append(exc)
    return errors

def inner():
    raise ExceptionGroup("inner", collect(a, b))

def outer():
    raise ExceptionGroup("outer", collect(inner, c))

outer()
"""

type _Outline = tuple[str, str, list[str], list[_Outline]]


def _run(root: Path, name: str, source: str) -> str:
    (root / name).write_text(source, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", name],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    assert result.returncode == 1, result
    return result.stderr


def _outline(parsed: ParsedTraceback) -> _Outline:
    return (
        parsed.exception_type,
        parsed.exception_message,
        [f.qualname for f in parsed.frames],
        [_outline(m) for m in parsed.members],
    )


def _format(exc: BaseException, **limits: int) -> str:
    return "".join(traceback.TracebackException.from_exception(exc, **limits).format())


def _raised(
    make: type[BaseException], *args: str | list[BaseException]
) -> BaseException:
    try:
        raise make(*args)
    except BaseException as exc:
        return exc


def _graph(root: Path) -> tuple[str, _StatefulIngestor]:
    project = derive_project_name(root)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
    ).run(force=True)
    return project, store


def _fetch_all(store: _StatefulIngestor) -> QueryFn:
    labels = {
        cs.NodeLabel.FUNCTION.value,
        cs.NodeLabel.METHOD.value,
        cs.NodeLabel.MODULE.value,
    }
    calls = cs.RelationshipType.CALLS.value

    def fetch_all(query: str, params: PropertyDict | None = None) -> list[ResultRow]:
        if query == CYPHER_TRACE_CALLABLES:
            return [
                {
                    cs.KEY_LABEL: label,
                    cs.KEY_QUALIFIED_NAME: props.get(cs.KEY_QUALIFIED_NAME),
                    cs.KEY_PATH: props.get(cs.KEY_PATH),
                    cs.KEY_START_LINE: props.get(cs.KEY_START_LINE),
                    cs.KEY_END_LINE: props.get(cs.KEY_END_LINE),
                }
                for (label, _key), props in store.nodes.items()
                if label in labels
            ]
        if query == CYPHER_CRASH_CALLS:
            return [
                {"from_qn": s, "to_qn": t}
                for (_sl, s, rel, _tl, t, _site) in store.edge_props
                if rel == calls
            ]
        return []

    return fetch_all


def _short(qn: str | None) -> str | None:
    return qn.rsplit(".", 1)[-1] if qn else qn


def _recorded_on_ci(text: str) -> str:
    printed = re.search(r'File "(.*)app\.py"', text)
    assert printed is not None
    return text.replace(printed.group(1), f"{_CI_ROOT}/")


def test_parse_exception_groups_task_groups_nesting_chains_and_limits(
    temp_repo: Path,
) -> None:
    # Basic group, TaskGroup, and nested group.
    parsed = parse_python_traceback(_run(temp_repo, "app.py", APP))
    assert _outline(parsed) == (
        "ExceptionGroup",
        "invalid item (2 sub-exceptions)",
        ["<module>", "validate"],
        [
            ("KeyError", "'price'", ["validate", "check_price"], []),
            ("ValueError", "item has no name", ["validate", "check_name"], []),
        ],
    )
    assert parsed.omitted_members == 0

    tg = parse_python_traceback(_run(temp_repo, "tasks.py", TASKS))
    assert tg.exception_type == "ExceptionGroup" and "main" in [
        f.qualname for f in tg.frames
    ]
    assert [_outline(m) for m in tg.members] == [
        ("KeyError", "'price'", ["total", "<genexpr>"], []),
        ("ValueError", "item has no name", ["name"], []),
    ]

    nested = parse_python_traceback(_run(temp_repo, "nested.py", NESTED))
    assert _outline(nested) == (
        "ExceptionGroup",
        "outer (2 sub-exceptions)",
        ["<module>", "outer"],
        [
            (
                "ExceptionGroup",
                "inner (2 sub-exceptions)",
                ["collect", "inner"],
                [
                    ("KeyError", "'a'", ["collect", "a"], []),
                    ("ValueError", "b", ["collect", "b"], []),
                ],
            ),
            ("TypeError", "c", ["collect", "c"], []),
        ],
    )

    # Width & depth truncation count omitted_members.
    wide = parse_python_traceback(
        _format(
            _raised(
                ExceptionGroup, "many", [_raised(ValueError, str(i)) for i in range(5)]
            ),
            max_group_width=3,
        )
    )
    assert [m.exception_message for m in wide.members] == [
        "0",
        "1",
        "2",
    ] and wide.omitted_members == 2

    deep = _raised(
        ExceptionGroup,
        "top",
        [
            _raised(
                ExceptionGroup,
                "middle",
                [
                    _raised(ExceptionGroup, "deepest", [_raised(KeyError, "k")]),
                    _raised(ValueError, "v"),
                ],
            )
        ],
    )
    deep_parsed = parse_python_traceback(_format(deep, max_group_depth=2))
    (shown,) = deep_parsed.members
    assert [m.exception_type for m in shown.members] == [
        "ValueError"
    ] and shown.omitted_members == 1

    # Chained member, group raised while handling another error, and logged group caused by another group.
    def _wrapped() -> BaseException:
        try:
            try:
                {}["missing"]
            except KeyError as cause:
                raise ValueError("wrapped") from cause
        except ValueError as exc:
            return exc
        raise AssertionError

    chained_m = parse_python_traceback(
        _format(_raised(ExceptionGroup, "one", [_wrapped(), _raised(TypeError, "t")]))
    )
    assert (
        chained_m.members[0].exception_type,
        chained_m.members[0].exception_message,
    ) == ("ValueError", "wrapped")

    try:
        try:
            {}["first"]
        except KeyError:
            raise ExceptionGroup("late", [_raised(ValueError, "v")]) from None
    except ExceptionGroup:
        late_grp = parse_python_traceback(traceback.format_exc())
    assert late_grp.exception_type == "ExceptionGroup" and [
        m.exception_type for m in late_grp.members
    ] == ["ValueError"]

    logged = ExceptionGroup("reported-batch", [_raised(TypeError, "new-check")])
    logged.__cause__ = _raised(
        ExceptionGroup, "original-batch", [_raised(ValueError, "old")]
    )
    assert _outline(parse_python_traceback(_format(logged))) == (
        "ExceptionGroup",
        "reported-batch (1 sub-exception)",
        [],
        [("TypeError", "new-check", ["_raised"], [])],
    )


def test_parse_exception_group_negative_and_edge_shapes(temp_repo: Path) -> None:
    # Plain error raised while handling a group has no members.
    try:
        try:
            raise ExceptionGroup("first", [_raised(ValueError, "v")])
        except ExceptionGroup:
            raise RuntimeError("cleanup failed")  # noqa: B904
    except RuntimeError:
        plain_after = parse_python_traceback(traceback.format_exc())
    assert (
        plain_after.exception_type,
        plain_after.members,
        plain_after.omitted_members,
    ) == ("RuntimeError", (), 0)

    # Single member pasted alone & orphan separator fragment.
    lines = _run(temp_repo, "app.py", APP).splitlines()
    first = lines.index("    +---------------- 2 ----------------") + 1
    last = lines.index("    +------------------------------------")
    assert _outline(parse_python_traceback("\n".join(lines[first:last]))) == (
        "ValueError",
        "item has no name",
        ["validate", "check_name"],
        [],
    )

    frag = parse_python_traceback(
        "    +---------------- 2 ----------------\n    | Traceback (most recent call last):\n"
        '    |   File "/app/a.py", line 7, in check_name\n    | ValueError: item has no name\n'
        "    +------------------------------------\n"
    )
    assert (frag.exception_type, frag.frames) == ("", ()) and frag.members[
        0
    ].exception_type == "ValueError"

    # Source line starting with `|`, note shaped like separator (alone & before a group), logged error with cause.
    bar = parse_python_traceback(
        'Traceback (most recent call last):\n  File "/app/flags.py", line 6, in flags\n    | c.missing\n'
        "      ^^^^^^^^^\nAttributeError: 'C' object has no attribute 'missing'\n"
    )
    assert bar.exception_type == "AttributeError" and [
        f.qualname for f in bar.frames
    ] == ["flags"]

    err_note = _raised(ValueError, "x")
    err_note.add_note("+---------------- 1 ----------------")
    p_note = parse_python_traceback(_format(err_note))
    assert (p_note.exception_type, p_note.members, p_note.omitted_members) == (
        "ValueError",
        (),
        0,
    )

    try:
        raise ExceptionGroup("late", [_raised(TypeError, "t")]) from err_note
    except ExceptionGroup as grp:
        p_after_note = parse_python_traceback(_format(grp))
    assert p_after_note.exception_type == "ExceptionGroup" and [
        m.exception_type for m in p_after_note.members
    ] == ["TypeError"]

    logged_err = RuntimeError("logged")
    logged_err.__cause__ = _raised(KeyError, "k")
    assert _outline(parse_python_traceback(_format(logged_err))) == (
        "RuntimeError",
        "logged",
        [],
        [],
    )


def test_explain_and_rank_exception_groups_local_ci_logged_and_omitted(
    temp_repo: Path,
) -> None:
    text = _run(temp_repo, "app.py", APP)
    project, store = _graph(temp_repo)
    fetch_all = _fetch_all(store)

    exp = explain_traceback(fetch_all, project, temp_repo, text)
    assert (exp.exception_type, [_short(f.qualified_name) for f in exp.frames]) == (
        "ExceptionGroup",
        ["app", "validate"],
    )
    assert [
        (
            m.exception_type,
            [_short(f.qualified_name) for f in m.frames],
            m.resolution.rate,
        )
        for m in exp.members
    ] == [
        ("KeyError", ["validate", "check_price"], 1.0),
        ("ValueError", ["validate", "check_name"], 1.0),
    ]
    assert (
        exp.note is not None
        and "2 sub-exceptions" in exp.note
        and all(m.note is None for m in exp.members)
    )

    ranked = rank_root_causes(fetch_all, project, temp_repo, text)
    assert (
        _short(ranked.failing) == "validate"
        and ranked.note is not None
        and "under members" in ranked.note
    )
    assert [
        (m.exception_type, _short(m.failing), m.anchor_is_crash_site)
        for m in ranked.members
    ] == [
        ("KeyError", "check_price", True),
        ("ValueError", "check_name", True),
    ]
    assert all(
        _short(m.candidates[0].qualified_name) == "validate" for m in ranked.members
    )

    # CI-rebased & logged-group CI-rebased resolve members under inferred root.
    ci_exp = explain_traceback(fetch_all, project, temp_repo, _recorded_on_ci(text))
    assert ci_exp.inferred_root == f"{_CI_ROOT}/" and [
        m.resolution.rate for m in ci_exp.members
    ] == [1.0, 1.0]

    logged_src = APP.replace(
        '        raise ExceptionGroup("invalid item", errors)',
        '        import sys, traceback\n        traceback.print_exception(ExceptionGroup("invalid item", errors))\n        sys.exit(1)',
    )
    logged_exp = explain_traceback(
        fetch_all,
        project,
        temp_repo,
        _recorded_on_ci(_run(temp_repo, "app.py", logged_src)),
    )
    assert logged_exp.exception_type == "ExceptionGroup" and logged_exp.frames == ()
    assert [m.resolution.rate for m in logged_exp.members] == [1.0, 1.0]

    # Omitted members reported in note (width & depth).
    wide_txt = _format(
        _raised(
            ExceptionGroup, "many", [_raised(ValueError, str(i)) for i in range(3)]
        ),
        max_group_width=1,
    )
    wide_rep = explain_traceback(lambda _q, _p=None: [], "p", temp_repo, wide_txt)
    assert (
        wide_rep.omitted_members == 2
        and wide_rep.note is not None
        and "left out 2 more" in wide_rep.note
    )

    cut_txt = _format(
        _raised(
            ExceptionGroup,
            "outer",
            [_raised(ExceptionGroup, "inner", [_raised(KeyError, "k")])],
        ),
        max_group_depth=1,
    )
    cut_rep = explain_traceback(lambda _q, _p=None: [], "p", temp_repo, cut_txt)
    assert (
        (cut_rep.members, cut_rep.omitted_members) == ((), 1)
        and cut_rep.note is not None
        and "left out 1 more" in cut_rep.note
    )

    # Plain traceback produces no members and no group note.
    plain_txt = _run(
        temp_repo, "app.py", APP.replace('validate({"name": ""})', "check_price({})")
    )
    plain_exp = explain_traceback(fetch_all, project, temp_repo, plain_txt)
    plain_rank = rank_root_causes(fetch_all, project, temp_repo, plain_txt)
    assert (plain_exp.exception_type, plain_exp.members, plain_exp.note) == (
        "KeyError",
        (),
        None,
    )
    assert (_short(plain_rank.failing), plain_rank.members) == ("check_price", ())


@pytest.mark.asyncio
async def test_mcp_explain_and_rank_exception_groups(temp_repo: Path) -> None:
    text = _run(temp_repo, "app.py", APP)
    project, store = _graph(temp_repo)
    ingestor = MagicMock()
    ingestor.fetch_all = _fetch_all(store)
    ingestor.list_projects.return_value = [project]
    registry = MCPToolsRegistry(
        project_root=str(temp_repo), ingestor=ingestor, cypher_gen=MagicMock()
    )

    explained = await registry.explain_traceback(text)
    json.dumps(explained)
    assert (
        explained["exception_type"] == "ExceptionGroup"
        and explained["omitted_members"] == 0
    )
    assert [
        (m["exception_type"], [f["name"] for f in m["frames"]])
        for m in explained["members"]
    ] == [
        ("KeyError", ["validate", "check_price"]),
        ("ValueError", ["validate", "check_name"]),
    ]

    ranked = await registry.rank_root_causes(text)
    json.dumps(ranked)
    assert [(m["exception_type"], _short(m["failing"])) for m in ranked["members"]] == [
        ("KeyError", "check_price"),
        ("ValueError", "check_name"),
    ]
    assert ranked["members"][0]["candidates"]
