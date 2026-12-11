"""Tracebacks and traces recorded under another checkout root (CI, container, Windows)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.crash_correlation import (
    CYPHER_CRASH_CALLS,
    CYPHER_CRASH_POSITIONAL_PARAMS,
    explain_traceback,
    rank_root_causes,
)
from codebase_rag.cypher_queries import (
    CYPHER_TRACE_CALLABLES,
)
from codebase_rag.flow_verdict import (
    CYPHER_FLOW_COVERAGE_GAPS,
    CYPHER_FLOW_EDGES,
    CYPHER_FLOW_REMOTE_EDGES,
)
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.trace import resolution
from codebase_rag.trace.ingest import ingest_trace
from codebase_rag.trace.records import (
    CallRecord,
    FramePoint,
    TraceHeader,
    write_trace_file,
)
from codebase_rag.trace.resolution import PathRebase
from codebase_rag.utils.path_utils import derive_project_name

_P = "tbdemo__cafe02"
_OUTSIDE = cs.TraceUnresolvedReason.OUTSIDE_REPO.value
_UNKNOWN = cs.TraceUnresolvedReason.UNKNOWN_PATH.value
_CI_ROOT = "/home/runner/work/tbdemo/tbdemo"
_DOCKER_ROOT = "/app"
_WINDOWS_ROOT = "C:\\Users\\dev\\tbdemo"
_WINDOWS_LOCAL_ROOT = "C:/Users/dev/tbdemo/"
_SITE_PACKAGES = "/usr/local/lib/python3.12/site-packages"


def _row(
    label: str, qn: str, path: str, start: int | None = None, end: int | None = None
) -> dict:
    return {
        cs.KEY_LABEL: label,
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_PATH: path,
        cs.KEY_START_LINE: start,
        cs.KEY_END_LINE: end,
    }


def _shop_nodes(project: str) -> list[dict]:
    return [
        _row(cs.NodeLabel.MODULE, f"{project}.shop.cli", "shop/cli.py"),
        _row(
            cs.NodeLabel.FUNCTION, f"{project}.shop.cli.checkout", "shop/cli.py", 12, 17
        ),
        _row(cs.NodeLabel.FUNCTION, f"{project}.shop.cli.main", "shop/cli.py", 20, 24),
        _row(cs.NodeLabel.MODULE, f"{project}.shop.pricing", "shop/pricing.py"),
        _row(
            cs.NodeLabel.FUNCTION,
            f"{project}.shop.pricing.load_rate",
            "shop/pricing.py",
            5,
            7,
        ),
        _row(
            cs.NodeLabel.FUNCTION,
            f"{project}.shop.pricing.apply_tax",
            "shop/pricing.py",
            9,
            11,
        ),
        _row(
            cs.NodeLabel.CLASS,
            f"{project}.shop.pricing.Cart",
            "shop/pricing.py",
            13,
            19,
        ),
        _row(
            cs.NodeLabel.METHOD,
            f"{project}.shop.pricing.Cart.total",
            "shop/pricing.py",
            17,
            19,
        ),
        _row(cs.NodeLabel.MODULE, f"{project}.utils", "utils.py"),
        _row(cs.NodeLabel.FUNCTION, f"{project}.utils.slugify", "utils.py", 1, 20),
        _row(cs.NodeLabel.MODULE, f"{project}.app.helpers", "app/helpers.py"),
        _row(
            cs.NodeLabel.FUNCTION, f"{project}.app.helpers.fmt", "app/helpers.py", 1, 9
        ),
        _row(cs.NodeLabel.MODULE, f"{project}.lib.helpers", "lib/helpers.py"),
        _row(
            cs.NodeLabel.FUNCTION, f"{project}.lib.helpers.fmt", "lib/helpers.py", 1, 9
        ),
        _row(cs.NodeLabel.MODULE, f"{project}.json.decoder", "json/decoder.py"),
        _row(
            cs.NodeLabel.FUNCTION,
            f"{project}.json.decoder.decode",
            "json/decoder.py",
            1,
            40,
        ),
    ]


def _fetch_all_for(project: str):
    nodes = _shop_nodes(project)
    pairs = [
        ("shop.cli.main", "shop.cli.checkout"),
        ("shop.cli.checkout", "shop.pricing.Cart.total"),
        ("shop.pricing.Cart.total", "shop.pricing.apply_tax"),
        ("shop.pricing.apply_tax", "shop.pricing.load_rate"),
    ]
    calls = [{"from_qn": f"{project}.{a}", "to_qn": f"{project}.{b}"} for a, b in pairs]

    def fetch_all(query: str, params: dict | None = None) -> list[dict]:
        if query == CYPHER_TRACE_CALLABLES:
            return nodes
        if query == CYPHER_CRASH_CALLS:
            return calls
        if query in (
            CYPHER_FLOW_EDGES,
            CYPHER_FLOW_REMOTE_EDGES,
            CYPHER_FLOW_COVERAGE_GAPS,
            CYPHER_CRASH_POSITIONAL_PARAMS,
        ):
            return []
        raise AssertionError(f"unexpected query: {query}")

    return fetch_all


def _shop_traceback(root: str, sep: str = "/") -> str:
    cli = sep.join((root, "shop", "cli.py"))
    pricing = sep.join((root, "shop", "pricing.py"))
    return (
        "Traceback (most recent call last):\n"
        '  File "<frozen runpy>", line 198, in _run_module_as_main\n'
        '  File "<frozen runpy>", line 88, in _run_code\n'
        f'  File "{cli}", line 27, in <module>\n    main()\n'
        f'  File "{cli}", line 23, in main\n    checkout(cart)\n'
        f'  File "{cli}", line 15, in checkout\n    return cart.total()\n'
        f'  File "{pricing}", line 18, in total\n    return apply_tax(self.subtotal)\n'
        f'  File "{pricing}", line 10, in apply_tax\n    return amount * (1 + load_rate())\n'
        f'  File "{pricing}", line 6, in load_rate\n    return float(os.environ.get("TAX_RATE", ""))\n'
        "ValueError: could not convert string to float: ''\n"
    )


def _resolved(project: str) -> list[str | None]:
    return [
        None,
        None,
        f"{project}.shop.cli",
        f"{project}.shop.cli.main",
        f"{project}.shop.cli.checkout",
        f"{project}.shop.pricing.Cart.total",
        f"{project}.shop.pricing.apply_tax",
        f"{project}.shop.pricing.load_rate",
    ]


class _IngestGraph:
    def __init__(self, project: str) -> None:
        self._prefix = f"{project}."
        self._rows = [
            r for r in _shop_nodes(project) if r[cs.KEY_PATH].startswith("shop/")
        ]
        self.edges: list[tuple[str, str]] = []

    def fetch_all(self, query, params=None):
        assert params == {cs.KEY_PREFIX: self._prefix}
        return self._rows if query == CYPHER_TRACE_CALLABLES else []

    def execute_write(self, query, params=None):
        raise AssertionError("no static edge exists to confirm")

    def ensure_relationship_batch(self, from_spec, rel_type, to_spec, properties=None):
        self.edges.append((from_spec[2], to_spec[2]))

    def flush_all(self):
        pass


def _write_trace(
    trace_path: Path, recorded_root: str, frames_root: str, package: str = "shop"
) -> None:
    def pt(rel: str, name: str, line: int) -> FramePoint:
        return FramePoint(
            path=f"{frames_root}/{rel.replace('shop/', f'{package}/', 1)}",
            qualname=name,
            line=line,
        )

    write_trace_file(
        trace_path,
        TraceHeader(
            version=cs.TRACE_FORMAT_VERSION,
            language=cs.TRACE_LANGUAGE_PYTHON,
            repo_root=recorded_root,
            tracer=cs.TRACE_TOOL_NAME,
        ),
        [
            CallRecord(
                pt("shop/pricing.py", "Cart.total", 17),
                pt("shop/pricing.py", "apply_tax", 9),
                2,
                ("t::ci",),
                (),
            ),
            CallRecord(
                pt("shop/pricing.py", "apply_tax", 9),
                pt("shop/pricing.py", "load_rate", 5),
                2,
                ("t::ci",),
                (),
            ),
        ],
    )


def test_foreign_checkout_inference_ranking_and_path_prefix_map(tmp_path: Path) -> None:
    fetch_all = _fetch_all_for(_P)
    for root, sep, expected_root in [
        (_CI_ROOT, "/", f"{_CI_ROOT}/"),
        (_DOCKER_ROOT, "/", f"{_DOCKER_ROOT}/"),
        (_WINDOWS_ROOT, "\\", _WINDOWS_LOCAL_ROOT),
    ]:
        report = explain_traceback(fetch_all, _P, tmp_path, _shop_traceback(root, sep))
        assert [f.qualified_name for f in report.frames] == _resolved(_P)
        assert (report.resolution.resolved, report.resolution.total) == (6, 8)
        assert report.inferred_root == expected_root

    ranked = rank_root_causes(fetch_all, _P, tmp_path, _shop_traceback(_DOCKER_ROOT))
    assert (
        ranked.failing == f"{_P}.shop.pricing.load_rate"
        and ranked.anchor_is_crash_site is True
    )
    assert ranked.note is None
    assert [c.qualified_name for c in ranked.candidates][:3] == [
        f"{_P}.shop.pricing.apply_tax",
        f"{_P}.shop.pricing.Cart.total",
        f"{_P}.shop.cli.checkout",
    ]

    # Empty ranking explains why nothing resolved.
    unmatched = rank_root_causes(
        fetch_all,
        _P,
        tmp_path,
        'Traceback (most recent call last):\n  File "/srv/billing/billing/api.py", line 5, in run\n'
        '  File "/srv/billing/billing/core.py", line 9, in step\nRuntimeError: nope\n',
    )
    assert unmatched.failing is None and (
        unmatched.resolution.resolved,
        unmatched.resolution.total,
    ) == (0, 2)
    assert unmatched.note is not None and "0 of 2" in unmatched.note
    assert (
        tmp_path.resolve().as_posix() in unmatched.note
        and cs.MCPParamName.PATH_PREFIX_MAP in unmatched.note
    )

    # Explicit path_prefix_map anchors site-packages, src-layout subdirs, and Windows case-insensitively, while blocking `..`.
    mapped = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        _shop_traceback(_SITE_PACKAGES),
        path_prefix_map={_SITE_PACKAGES: "."},
    )
    assert [f.qualified_name for f in mapped.frames] == _resolved(
        _P
    ) and mapped.inferred_root is None

    win_mapped = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        _shop_traceback(_WINDOWS_ROOT, "\\"),
        path_prefix_map={_WINDOWS_ROOT.lower(): "."},
    )
    assert [f.qualified_name for f in win_mapped.frames] == _resolved(
        _P
    ) and win_mapped.inferred_root is None

    src_nodes = [
        {**r, cs.KEY_PATH: f"src/{r[cs.KEY_PATH]}"}
        for r in _shop_nodes(_P)
        if r[cs.KEY_PATH].startswith("shop/")
    ]
    sub_mapped = explain_traceback(
        lambda q, _p=None: src_nodes if q == CYPHER_TRACE_CALLABLES else [],
        _P,
        tmp_path,
        _shop_traceback(_SITE_PACKAGES),
        path_prefix_map={_SITE_PACKAGES: "src"},
    )
    assert [f.qualified_name for f in sub_mapped.frames] == _resolved(_P)

    escaped = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        _shop_traceback(_DOCKER_ROOT),
        path_prefix_map={_DOCKER_ROOT: ".."},
    )
    assert escaped.resolution.resolved == 0


def test_inference_negative_guards_keep_foreign_and_ambiguous_frames_outside(
    tmp_path: Path,
) -> None:
    fetch_all = _fetch_all_for(_P)

    # Local traceback resolves without inference and ignores stdlib suffix collisions.
    local_rep = explain_traceback(
        fetch_all, _P, tmp_path, _shop_traceback(tmp_path.resolve().as_posix())
    )
    assert [f.qualified_name for f in local_rep.frames] == _resolved(_P)
    assert local_rep.inferred_root is None and local_rep.note is None
    assert [f.unresolved_reason for f in local_rep.frames][:2] == [_OUTSIDE, _OUTSIDE]

    local_stdlib = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        "Traceback (most recent call last):\n"
        f'  File "{(tmp_path.resolve() / "shop" / "pricing.py").as_posix()}", line 6, in load_rate\n'
        '  File "/usr/lib/python3.12/json/decoder.py", line 20, in decode\nValueError: boom\n',
    )
    assert [f.qualified_name for f in local_stdlib.frames] == [
        f"{_P}.shop.pricing.load_rate",
        None,
    ]
    assert [f.unresolved_reason for f in local_stdlib.frames] == [None, _OUTSIDE]

    # Foreign traceback keeps stdlib & site-packages outside; site-packages-only never infers.
    foreign_sp = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        "Traceback (most recent call last):\n"
        f'  File "{_DOCKER_ROOT}/shop/cli.py", line 23, in main\n'
        '  File "/usr/local/lib/python3.12/json/__init__.py", line 3, in loads\n'
        f'  File "{_SITE_PACKAGES}/shop/pricing.py", line 6, in load_rate\n'
        '  File "/app/.venv/lib/python3.12/site-packages/shop/pricing.py", line 6, in load_rate\nValueError: boom\n',
    )
    assert [f.qualified_name for f in foreign_sp.frames] == [
        f"{_P}.shop.cli.main",
        None,
        None,
        None,
    ]
    assert [f.unresolved_reason for f in foreign_sp.frames] == [
        None,
        _OUTSIDE,
        _OUTSIDE,
        _UNKNOWN,
    ]

    sp_only = explain_traceback(
        fetch_all, _P, tmp_path, _shop_traceback(_SITE_PACKAGES)
    )
    assert sp_only.resolution.resolved == 0 and sp_only.inferred_root is None

    # Wrong function in root-level file, shared basename, tied roots -> all OUTSIDE_REPO & no inferred_root.
    for text, count in [
        (
            'Traceback (most recent call last):\n  File "/home/dev/other/utils.py", line 12, in parse_config\nKeyError: "x"\n',
            1,
        ),
        (
            'Traceback (most recent call last):\n  File "/srv/proj/helpers.py", line 3, in fmt\nKeyError: "x"\n',
            1,
        ),
        (
            'Traceback (most recent call last):\n  File "/srv/a/shop/cli.py", line 23, in main\n'
            '  File "/opt/b/shop/pricing.py", line 6, in load_rate\nValueError: boom\n',
            2,
        ),
    ]:
        rep = explain_traceback(fetch_all, _P, tmp_path, text)
        assert [f.qualified_name for f in rep.frames] == [None] * count
        assert [f.unresolved_reason for f in rep.frames] == [
            _OUTSIDE
        ] * count and rep.inferred_root is None

    # Majority root wins; off-root frame stays OUTSIDE_REPO; missing file under inferred root is UNKNOWN_PATH.
    maj = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        "Traceback (most recent call last):\n"
        f'  File "{_CI_ROOT}/shop/cli.py", line 23, in main\n'
        f'  File "{_CI_ROOT}/shop/cli.py", line 15, in checkout\n'
        '  File "/opt/b/shop/pricing.py", line 6, in load_rate\nValueError: boom\n',
    )
    assert [f.qualified_name for f in maj.frames] == [
        f"{_P}.shop.cli.main",
        f"{_P}.shop.cli.checkout",
        None,
    ]
    assert maj.frames[2].unresolved_reason == _OUTSIDE

    missing = explain_traceback(
        fetch_all,
        _P,
        tmp_path,
        "Traceback (most recent call last):\n"
        f'  File "{_DOCKER_ROOT}/shop/cli.py", line 23, in main\n'
        f'  File "{_DOCKER_ROOT}/shop/new_module.py", line 6, in load_rate\nValueError: boom\n',
    )
    assert [f.qualified_name for f in missing.frames] == [f"{_P}.shop.cli.main", None]
    assert [f.unresolved_reason for f in missing.frames] == [None, _UNKNOWN]


def test_windows_case_insensitivity_and_posix_case_sensitivity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch_all = _fetch_all_for(_P)
    base_win = _shop_traceback(_WINDOWS_ROOT, "\\")

    # Partially recased, wholly recased, and mixed-case Windows root all resolve.
    for text in [
        base_win.replace("\\shop\\pricing.py", "\\SHOP\\pricing.py"),
        base_win.replace("\\shop\\cli.py", "\\Shop\\cli.py").replace(
            "\\shop\\pricing.py", "\\Shop\\pricing.py"
        ),
        base_win.replace(
            f"{_WINDOWS_ROOT}\\shop\\pricing.py",
            f"{_WINDOWS_ROOT.lower()}\\shop\\pricing.py",
        ),
    ]:
        rep = explain_traceback(fetch_all, _P, tmp_path, text)
        assert [f.qualified_name for f in rep.frames] == _resolved(_P)
        assert (
            rep.inferred_root is not None
            and rep.inferred_root.casefold() == _WINDOWS_LOCAL_ROOT.casefold()
        )

    # Local Windows checkout with recased directory resolves without inferred root.
    with monkeypatch.context() as mp:
        mp.setattr(resolution, "_repo_root_posix", lambda _r: _WINDOWS_LOCAL_ROOT)
        text = (
            base_win.replace("\\shop\\cli.py", "\\SHOP\\cli.py")
            .replace("\\shop\\pricing.py", "\\SHOP\\pricing.py")
            .replace("\\", "/")
        )
        rep = explain_traceback(fetch_all, _P, tmp_path, text)
        assert [f.qualified_name for f in rep.frames] == _resolved(
            _P
        ) and rep.inferred_root is None

    # Windows subdir prefix map respells only recorded suffix.
    src_nodes = [
        {**r, cs.KEY_PATH: f"src/{r[cs.KEY_PATH]}"}
        for r in _shop_nodes(_P)
        if r[cs.KEY_PATH].startswith("shop/")
    ]
    sub_rep = explain_traceback(
        lambda q, _p=None: src_nodes if q == CYPHER_TRACE_CALLABLES else [],
        _P,
        tmp_path,
        _shop_traceback("D:\\build", "\\").replace(
            "\\shop\\pricing.py", "\\SHOP\\pricing.py"
        ),
        path_prefix_map={"D:\\build": "src"},
    )
    assert [f.qualified_name for f in sub_rep.frames] == _resolved(_P)

    # POSIX recased dir & Windows unindexed dir stay UNKNOWN_PATH; ambiguous shop/Shop picks neither.
    for text in [
        _shop_traceback(_DOCKER_ROOT).replace("/shop/pricing.py", "/SHOP/pricing.py"),
        base_win.replace("\\shop\\pricing.py", "\\shop2\\pricing.py"),
    ]:
        rep = explain_traceback(fetch_all, _P, tmp_path, text)
        assert [f.qualified_name for f in rep.frames] == [
            *_resolved(_P)[:5],
            None,
            None,
            None,
        ]
        assert [f.unresolved_reason for f in rep.frames][5:] == [
            _UNKNOWN,
            _UNKNOWN,
            _UNKNOWN,
        ]

    ambig_nodes = [
        _row(cs.NodeLabel.MODULE, f"{_P}.shop.cli", "shop/cli.py"),
        _row(cs.NodeLabel.FUNCTION, f"{_P}.shop.cli.main", "shop/cli.py", 20, 24),
        _row(cs.NodeLabel.MODULE, f"{_P}.shop.util", "shop/util.py"),
        _row(cs.NodeLabel.FUNCTION, f"{_P}.shop.util.fmt", "shop/util.py", 1, 9),
        _row(cs.NodeLabel.MODULE, f"{_P}.Shop.util", "Shop/util.py"),
        _row(cs.NodeLabel.FUNCTION, f"{_P}.Shop.util.fmt", "Shop/util.py", 1, 9),
    ]
    ambig_rep = explain_traceback(
        lambda q, _p=None: ambig_nodes if q == CYPHER_TRACE_CALLABLES else [],
        _P,
        tmp_path,
        'Traceback (most recent call last):\n  File "C:\\work\\shop\\cli.py", line 23, in main\n'
        '  File "C:\\work\\SHOP\\util.py", line 3, in fmt\n  File "C:\\work\\Shop\\util.py", line 3, in fmt\nValueError: boom\n',
    )
    assert [f.qualified_name for f in ambig_rep.frames] == [
        f"{_P}.shop.cli.main",
        None,
        f"{_P}.Shop.util.fmt",
    ]
    assert ambig_rep.frames[1].unresolved_reason == _UNKNOWN

    # Different Windows roots and different-cased POSIX roots never merge.
    for text in [
        'Traceback (most recent call last):\n  File "C:\\Users\\dev\\tbdemo\\shop\\cli.py", line 23, in main\n'
        '  File "C:\\Users\\dev\\other\\shop\\pricing.py", line 6, in load_rate\nValueError: boom\n',
        'Traceback (most recent call last):\n  File "/srv/App/shop/cli.py", line 23, in main\n'
        '  File "/srv/app/shop/pricing.py", line 6, in load_rate\nValueError: boom\n',
    ]:
        rep = explain_traceback(fetch_all, _P, tmp_path, text)
        assert [f.qualified_name for f in rep.frames] == [
            None,
            None,
        ] and rep.inferred_root is None


def test_trace_ingest_foreign_roots_case_rules_and_path_rebase(tmp_path: Path) -> None:
    repo = tmp_path.resolve() / "repo"
    repo.mkdir()
    trace_path = tmp_path / "trace.jsonl"
    expected_edges = [
        (f"{_P}.shop.pricing.Cart.total", f"{_P}.shop.pricing.apply_tax"),
        (f"{_P}.shop.pricing.apply_tax", f"{_P}.shop.pricing.load_rate"),
    ]

    # Resolving cases: CI foreign root, local root, ancestor recorded root, Windows case-insensitive root & dir.
    for rec_root, frm_root, pkg in [
        (_CI_ROOT, _CI_ROOT, "shop"),
        (repo.as_posix(), repo.as_posix(), "shop"),
        (tmp_path.resolve().as_posix(), repo.as_posix(), "shop"),
        (_WINDOWS_ROOT, "c:\\users\\Dev\\tbdemo", "shop"),
        (_WINDOWS_ROOT, _WINDOWS_ROOT, "SHOP"),
    ]:
        _write_trace(trace_path, rec_root, frm_root, package=pkg)
        graph = _IngestGraph(_P)
        summary = ingest_trace(trace_path, graph, repo, _P)
        assert summary.unresolved == 0 and sorted(graph.edges) == expected_edges

    # Unresolved cases: frames outside recorded root, POSIX case-mismatched root, POSIX case-mismatched dir.
    for rec_root, frm_root, pkg, reason in [
        (_CI_ROOT, "/opt/elsewhere", "shop", _OUTSIDE),
        (_CI_ROOT.upper(), _CI_ROOT, "shop", _OUTSIDE),
        (_CI_ROOT, _CI_ROOT, "SHOP", _UNKNOWN),
    ]:
        _write_trace(trace_path, rec_root, frm_root, package=pkg)
        graph = _IngestGraph(_P)
        summary = ingest_trace(trace_path, graph, repo, _P)
        assert summary.edges == 0 and summary.resolution.unresolved == {reason: 2}

    rebase = PathRebase(
        local_root=_WINDOWS_LOCAL_ROOT,
        rules=(("C:/Users/", "C:/Users/dev/tbdemo/elsewhere/"),),
    )
    frame = FramePoint(
        path="c:\\users\\DEV\\tbdemo\\shop\\pricing.py", qualname="apply_tax", line=9
    )
    assert rebase.apply(
        frame
    ).path == "C:/Users/dev/tbdemo/shop/pricing.py" and not rebase.matches(frame)


@pytest.mark.asyncio
async def test_mcp_traceback_tools_schema_and_foreign_roots(tmp_path: Path) -> None:
    project = derive_project_name(tmp_path)
    ingestor = MagicMock()
    ingestor.fetch_all = _fetch_all_for(project)
    ingestor.list_projects.return_value = [project]
    registry = MCPToolsRegistry(
        project_root=str(tmp_path), ingestor=ingestor, cypher_gen=MagicMock()
    )

    for name in (cs.MCPToolName.EXPLAIN_TRACEBACK, cs.MCPToolName.RANK_ROOT_CAUSES):
        schema = registry._tools[name].input_schema
        prop = schema["properties"][cs.MCPParamName.PATH_PREFIX_MAP]
        assert prop["type"] == cs.MCPSchemaType.OBJECT
        assert prop["additionalProperties"] == {"type": cs.MCPSchemaType.STRING}
        assert schema["required"] == [cs.MCPParamName.TRACEBACK_TEXT]

    ci_res = await registry.explain_traceback(traceback_text=_shop_traceback(_CI_ROOT))
    assert [f["qualified_name"] for f in ci_res["frames"]] == _resolved(project)
    assert ci_res["inferred_checkout_root"] == f"{_CI_ROOT}/" and ci_res["note"] is None

    map_res = await registry.explain_traceback(
        traceback_text=_shop_traceback(_SITE_PACKAGES),
        path_prefix_map={_SITE_PACKAGES: "."},
    )
    assert [f["qualified_name"] for f in map_res["frames"]] == _resolved(project)

    win_rank = await registry.rank_root_causes(
        traceback_text=_shop_traceback(_WINDOWS_ROOT, "\\")
    )
    assert win_rank["failing"] == f"{project}.shop.pricing.load_rate"
    assert win_rank["candidates"] and win_rank["resolution"] == {
        "total": 8,
        "resolved": 6,
        "rate": 0.75,
    }

    empty_rank = await registry.rank_root_causes(
        traceback_text=_shop_traceback(_SITE_PACKAGES)
    )
    assert empty_rank["failing"] is None and empty_rank["candidates"] == []
    assert (
        "0 of 8" in empty_rank["note"]
        and cs.MCPParamName.PATH_PREFIX_MAP in empty_rank["note"]
    )
