"""Earlier Python errors stay visible and only explicit causes move the anchor."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.crash_correlation import (
    explain_traceback,
    parse_python_traceback,
    rank_root_causes,
)
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.tests.test_traceback_exception_groups import (
    _fetch_all,
    _format,
    _graph,
    _raised,
    _run,
    _short,
)

_APP = """def read_path(cfg):
    return cfg["path"]

def load(cfg):
    return read_path(cfg).strip()

def start(cfg):
    try:
        return load(cfg)
    except KeyError as exc:
        raise RuntimeError("bad config") from exc

start({})
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("link", "anchor"), [("cause", "read_path"), ("context", "start")]
)
async def test_mcp_traceback_chain(temp_repo: Path, link: str, anchor: str) -> None:
    source = _APP if link == "cause" else _APP.replace(" from exc", "")
    text = _run(temp_repo, "app.py", source)
    project, store = _graph(temp_repo)
    ingestor = MagicMock()
    ingestor.fetch_all = _fetch_all(store)
    ingestor.list_projects.return_value = [project]
    registry = MCPToolsRegistry(
        project_root=str(temp_repo), ingestor=ingestor, cypher_gen=MagicMock()
    )
    explained = await registry.explain_traceback(text)
    assert explained["exception_type"] == "RuntimeError"
    assert [f["name"] for f in explained["frames"]] == ["<module>", "start"]
    (earlier,) = explained["causes"]
    assert earlier["relation"] == link
    assert (earlier["exception_type"], earlier["exception_message"]) == (
        "KeyError",
        "'path'",
    )
    assert [f["name"] for f in earlier["frames"]] == ["start", "load", "read_path"]
    assert earlier["resolution"]["resolved"] == 3
    ranked = await registry.rank_root_causes(text)
    assert ranked["exception_type"] == "RuntimeError"
    assert _short(ranked["failing"]) == anchor
    assert ranked["anchor_is_crash_site"]
    assert ranked["causes"][0]["relation"] == link
    assert _short(ranked["causes"][0]["failing"]) == "read_path"
    candidates = [_short(c["qualified_name"]) for c in ranked["candidates"]]
    if link == "cause":
        assert "load" in candidates
        assert candidates.count("start") == 1
        assert "read_path" not in candidates
    else:
        assert "load" not in candidates


def test_mixed_chain_stops_at_context_and_preserves_group_boundaries(
    temp_repo: Path,
) -> None:
    source = _APP.replace(
        'raise RuntimeError("bad config") from exc',
        """try:
            cleanup()
        except ValueError as err:
            raise RuntimeError("wrapped") from err""",
    ).replace(
        "start({})", 'def cleanup():\n    raise ValueError("cleanup")\n\nstart({})'
    )
    text = _run(temp_repo, "app.py", source)
    project, store = _graph(temp_repo)
    ranked = rank_root_causes(
        MagicMock(side_effect=_fetch_all(store)), project, temp_repo, text
    )
    assert _short(ranked.failing) == "cleanup"
    assert [(c.relation, c.exception_type) for c in ranked.causes] == [
        ("context", "KeyError"),
        ("cause", "ValueError"),
    ]
    wrapped = _raised(RuntimeError, "bad")
    wrapped.__cause__ = _raised(KeyError, "key")
    group = _raised(ExceptionGroup, "many", [wrapped, _raised(ValueError, "other")])
    parsed = parse_python_traceback(_format(group))
    assert not parsed.causes
    assert parsed.members[0].causes[0].exception_type == "KeyError"
    assert not parsed.members[1].causes


def test_skipped_chain_section_is_reported(temp_repo: Path) -> None:
    text = """Traceback (most recent call last):
... truncated ...

The above exception was the direct cause of the following exception:

RuntimeError: final"""
    for tool in (explain_traceback, rank_root_causes):
        result = tool(lambda query, params=None: [], "p", temp_repo, text)
        assert result.exception_type == "RuntimeError"
        assert result.omitted_causes == 1
        assert result.note is not None
        assert "skipped 1" in result.note


def test_long_chain_and_nested_group_cause_stay_flat() -> None:
    link = (
        "\n\nThe above exception was the direct cause of the following exception:\n\n"
    )
    parsed = parse_python_traceback(link.join(f"ValueError: {i}" for i in range(1200)))
    assert len(parsed.causes) == 1199
    assert parsed.causes[0].exception_message == "0"
    assert parsed.causes[-1].exception_message == "1198"
    assert parsed.exception_message == "1199"
    assert not any(c.causes for c in parsed.causes)

    wrapper = RuntimeError("wrapper")
    wrapper.__cause__ = _raised(ExceptionGroup, "batch", [_raised(IndexError, "bad")])
    parsed = parse_python_traceback(_format(wrapper))
    assert parsed.exception_type == "RuntimeError"
    assert not parsed.members
    assert parsed.causes[0].members[0].exception_type == "IndexError"


def test_missing_section_breaks_an_explicit_chain(temp_repo: Path) -> None:
    source = _run(temp_repo, "app.py", _APP)
    link = "The above exception was the direct cause of the following exception:"
    broken = source.replace(link, f"{link}\n\n... truncated ...\n\n{link}")
    project, store = _graph(temp_repo)
    report = rank_root_causes(
        MagicMock(side_effect=_fetch_all(store)), project, temp_repo, broken
    )
    assert report.omitted_causes == 1
    assert _short(report.failing) == "start"
    assert _short(report.causes[0].failing) == "read_path"


def test_earlier_section_omissions_propagate_to_chain_report(temp_repo: Path) -> None:
    # Codex P2, PR #4086: two traceback blocks whose separator was truncated
    # away before a surviving explicit-cause link must surface omitted_causes
    # on the top-level report and keep the anchor on the final exception.
    source = _run(temp_repo, "app.py", _APP)
    prefixed = (
        "Traceback (most recent call last):\n"
        '  File "lost.py", line 1, in lost\n'
        "ValueError: lost\n\n" + source
    )
    project, store = _graph(temp_repo)
    explained = explain_traceback(
        MagicMock(side_effect=_fetch_all(store)), project, temp_repo, prefixed
    )
    assert explained.omitted_causes == 1
    assert explained.causes[0].omitted_causes == 0
    assert explained.note is not None
    assert "skipped 1" in explained.note
    ranked = rank_root_causes(
        MagicMock(side_effect=_fetch_all(store)), project, temp_repo, prefixed
    )
    assert ranked.omitted_causes == 1
    assert _short(ranked.failing) == "start"
    assert _short(ranked.causes[0].failing) == "read_path"
