"""Edge resolution confidence, dispatch site location, trace write-back, and dead-code floor (#1526)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag import dead_code as dead_code_module
from codebase_rag import graph_query
from codebase_rag.cli import app
from codebase_rag.cypher_queries import (
    CYPHER_TRACE_CALLABLES,
    CYPHER_TRACE_EXISTING_CALLS,
    build_trace_confirm_calls_query,
)
from codebase_rag.dead_code import (
    collect_dead_code,
    default_dead_code_config,
    resolution_at_least,
)
from codebase_rag.tests.conftest import _MockIngestor, create_and_run_updater
from codebase_rag.trace.dispatch_site import locate_dispatch_literal
from codebase_rag.trace.ingest import ingest_trace
from codebase_rag.trace.records import (
    CallRecord,
    FramePoint,
    TraceHeader,
    write_trace_file,
)
from codebase_rag.types_defs import RELATIONSHIP_PROPERTY_SCHEMAS, PropertyDict

PROJECT = "proj"

_CALLABLE_LABELS = ("Function", "Method", "Module")
_CONFIRM_QUERIES = {
    build_trace_confirm_calls_query(a, b)
    for a in _CALLABLE_LABELS
    for b in _CALLABLE_LABELS
}


def _edges(mock: MagicMock, rel: str) -> list[tuple[str, str, PropertyDict]]:
    out = []
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != rel:
            continue
        props = (
            c.kwargs.get("properties") or (c.args[3] if len(c.args) > 3 else {}) or {}
        )
        out.append((str(c.args[0][2]), str(c.args[2][2]), props))
    return out


def _resolutions(
    mock: MagicMock, caller_suffix: str, rel: str = "CALLS"
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for src, dst, props in _edges(mock, rel):
        if src.endswith(caller_suffix):
            found.setdefault(
                dst.rsplit(".", 1)[-1] if rel == "CALLS" else dst, set()
            ).add(str(props.get(cs.KEY_RESOLUTION)))
    return found


def _run_py(root: Path, files: dict[str, str]) -> _MockIngestor:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = _MockIngestor()
    create_and_run_updater(root, mock)
    return mock


class _Graph:
    def __init__(self, callables: list[dict], existing: list[dict]) -> None:
        self.callables = callables
        self.existing = existing
        self.edges: list[tuple] = []
        self.writes: list[tuple[str, dict]] = []

    def fetch_all(self, query: str, params: dict | None = None) -> list[dict]:
        if query == CYPHER_TRACE_CALLABLES:
            return self.callables
        if query == CYPHER_TRACE_EXISTING_CALLS:
            return self.existing
        raise AssertionError(query)

    def execute_write(self, query: str, params: dict | None = None) -> None:
        assert query in _CONFIRM_QUERIES, "only the in-place upgrade may write"
        self.writes.append((query, dict(params or {})))

    def ensure_node_batch(self, label: str, properties: dict) -> None:
        raise AssertionError("no nodes")

    def ensure_relationship_batch(
        self, from_spec, rel_type, to_spec, properties=None
    ) -> None:
        self.edges.append((from_spec[2], to_spec[2], dict(properties or {})))

    def flush_all(self) -> None:
        return None


def _callable(qn: str, path: str, start: int, end: int) -> dict:
    return {
        cs.KEY_LABEL: "Function",
        cs.KEY_QUALIFIED_NAME: qn,
        cs.KEY_PATH: path,
        cs.KEY_START_LINE: start,
        cs.KEY_END_LINE: end,
    }


def _trace(
    path: Path,
    repo: Path,
    calls: list[tuple[tuple[str, str, int], tuple[str, str, int]]],
) -> Path:
    header = TraceHeader(
        version=cs.TRACE_FORMAT_VERSION,
        language=cs.TRACE_LANGUAGE_PYTHON,
        repo_root=str(repo),
        tracer="t",
        sampled=False,
    )
    records = [
        CallRecord(
            caller=FramePoint(path=str(repo / c[0]), qualname=c[1], line=c[2]),
            callee=FramePoint(path=str(repo / d[0]), qualname=d[1], line=d[2]),
            count=1,
            workloads=("w",),
            receiver_types=(),
        )
        for c, d in calls
    ]
    write_trace_file(path, header, records)
    return path


def test_static_call_resolution_exact_heuristic_rebound_callbacks_and_overload(
    tmp_path: Path,
) -> None:
    # Exact vs heuristic, rebound local, dotted module import, and arg verdict isolation.
    m1 = _run_py(
        tmp_path / "basic",
        {
            "pkg/__init__.py": "",
            "pkg/util.py": (
                "def helper(f=None):\n    return 1\n\n\n"
                "def sorted(items, key=None):\n    return items\n"
            ),
            "pkg/more.py": "def lonely(x=None):\n    return 2\n",
            "pkg/app.py": (
                "from pkg.util import helper, sorted\nfrom pkg.more import *\n"
                "import pkg.util\n\n\n"
                "def direct():\n    helper()\n    lonely()\n\n\n"
                "def rebound(flag):\n    a = helper\n    if flag:\n        a = lonely\n    a()\n\n\n"
                "def dotted():\n    return pkg.util.helper()\n\n\n"
                "def with_arg():\n    helper(lonely)\n\n\n"
                "def with_cb(xs):\n    return sorted(xs, key=lonely)\n"
            ),
        },
    )
    assert _resolutions(m1, ".pkg.app.direct") == {
        "helper": {cs.EdgeResolution.EXACT},
        "lonely": {cs.EdgeResolution.HEURISTIC},
    }
    assert _resolutions(m1, ".pkg.app.rebound") == {
        "helper": {cs.EdgeResolution.EXACT},
        "lonely": {cs.EdgeResolution.HEURISTIC},
    }
    assert _resolutions(m1, ".pkg.app.dotted")["helper"] == {cs.EdgeResolution.EXACT}
    assert _resolutions(m1, ".pkg.app.with_arg")["helper"] == {cs.EdgeResolution.EXACT}
    cb = _resolutions(m1, ".pkg.app.with_cb")
    assert cb["sorted"] == {cs.EdgeResolution.EXACT}
    assert "lonely" not in cb
    refs = _resolutions(m1, ".pkg.app.with_cb", "REFERENCES")
    assert refs["basic.pkg.more.lonely"] == {cs.EdgeResolution.HEURISTIC}

    # Ambiguous direct call and callback fan-out both carry overload.
    m2 = _run_py(
        tmp_path / "overload",
        {
            "pkg/__init__.py": "",
            "pkg/util.py": (
                "def sorted(items, key=None):\n    return items\n\n\n"
                "def lonely(x):\n    return x\n\n\n"
                "def lonely(x):\n    return -x\n"
            ),
            "pkg/app.py": (
                "from pkg.util import sorted, lonely\n\n\n"
                "def run(xs):\n    return sorted(xs, key=lonely)\n"
            ),
            "m.py": (
                "def twin(a): return 1\n"
                "def other(): return twin(1)\n"
                "if True:\n    def twin(b): return 2\n"
            ),
        },
    )
    app_cb = _resolutions(m2, ".pkg.app.run")
    assert app_cb["sorted"] == {cs.EdgeResolution.EXACT}
    assert not any(k.startswith("lonely") for k in app_cb)
    refs = _resolutions(m2, ".pkg.app.run", "REFERENCES")
    lonely = {k: v for k, v in refs.items() if k.startswith("overload.pkg.util.lonely")}
    assert len(lonely) == 2
    assert all(v == {cs.EdgeResolution.OVERLOAD} for v in lonely.values())
    twin_edges = [
        props for src, _dst, props in _edges(m2, "CALLS") if src.endswith(".m.other")
    ]
    assert len(twin_edges) >= 2
    assert {p.get(cs.KEY_RESOLUTION) for p in twin_edges} == {
        cs.EdgeResolution.OVERLOAD
    }


def test_python_property_read_write_and_receiver_resolution(tmp_path: Path) -> None:
    # A property needs a bound receiver at each site, including lambda defaults.
    m = _run_py(
        tmp_path / "props",
        {
            "models.py": (
                "class Remote:\n    @property\n    def name(self):\n        return 'r'\n\n"
                "class Plain:\n    name: str\n    def label(self):\n        return self.name.upper()\n"
                "    def update(self, name):\n        self.name = name\n\n"
                "class Base:\n    @property\n    def title(self):\n        return 'b'\n\n"
                "class Child(Base):\n"
                "    def label(self):\n        return self.title.upper()\n"
                "    def lam(self):\n        return lambda self=self.title: self\n"
                "    def both(self, value):\n        return self.title, value.title, self.title\n\n"
                "def free_read(value):\n    return value.name.upper()\n"
            )
        },
    )
    edges = _edges(m, cs.RelationshipType.CALLS)
    assert not any(
        src.endswith(".models.Plain.label") and dst.endswith(".models.Remote.name")
        for src, dst, _ in edges
    )
    assert not any(src.endswith(".models.Plain.update") for src, _, _ in edges)
    assert _resolutions(m, ".models.Child.label")["title"] == {cs.EdgeResolution.EXACT}
    assert _resolutions(m, ".models.Child.lam")["title"] == {cs.EdgeResolution.EXACT}
    assert "name" not in _resolutions(m, ".models.free_read")

    reads = [
        props
        for src, dst, props in edges
        if src.endswith(".models.Child.both") and dst.endswith(".models.Base.title")
    ]
    assert len(reads) == 2
    assert {str(p[cs.KEY_RESOLUTION]) for p in reads} == {
        cs.EdgeResolution.EXACT,
    }
    assert len({(p[cs.KEY_LINE], p[cs.KEY_COL]) for p in reads}) == 2
    assert (
        len(
            [
                p
                for p in reads
                if resolution_at_least(
                    p.get(cs.KEY_RESOLUTION), cs.EdgeResolution.EXACT
                )
            ]
        )
        == 2
    )

    # Direct writes vs augmented assignment vs nested assignment target reads.
    for idx, (stmt, expect_getter) in enumerate(
        [
            ("self.prop = value", False),
            ("self.prop += value", True),
            ("self.prop, value = value, value", False),
            ("self.prop.field = value", True),
            ("self.prop[0] = value", True),
            ("value[self.prop] = value", True),
            ("value[: self.prop] = value", True),
            ("value[0], value[self.prop] = value", True),
        ]
    ):
        mw = _run_py(
            tmp_path / f"w{idx}",
            {
                "models.py": (
                    "class Local:\n    @property\n    def prop(self):\n        return 'l'\n"
                    f"    def update(self, value):\n        {stmt}\n"
                )
            },
        )
        res = _resolutions(mw, ".models.Local.update")
        if expect_getter:
            assert res["prop"] == {cs.EdgeResolution.EXACT}, stmt
        else:
            assert not res, stmt

    # Unbound receiver names are not exact; classmethod/__init_subclass__ do not invoke getter.
    for idx, method in enumerate(
        [
            "    def read(self, cls):\n        return cls.name\n",
            "    @staticmethod\n    def read(self):\n        return self.name\n",
            "    def read(self):\n        return (lambda self: self.name)(None)\n",
        ]
    ):
        mu = _run_py(
            tmp_path / f"u{idx}",
            {
                "models.py": (
                    "class Local:\n    @property\n    def name(self):\n        return 'l'\n"
                    + method
                )
            },
        )
        assert cs.EdgeResolution.EXACT not in _resolutions(
            mu, ".models.Local.read"
        ).get("name", set())

    for idx, method in enumerate(
        [
            "    @classmethod\n    def read(cls):\n        return cls.name\n",
            "    def __init_subclass__(cls):\n        cls.kept = cls.name\n",
        ]
    ):
        mc = _run_py(
            tmp_path / f"c{idx}",
            {
                "models.py": (
                    "class Local:\n    @property\n    def name(self):\n        return 'l'\n"
                    + method
                )
            },
        )
        assert not any(
            dst.endswith(".models.Local.name")
            for _, dst, _ in _edges(mc, cs.RelationshipType.CALLS)
        )


def test_java_and_cpp_engine_bound_and_constructor_resolution(tmp_path: Path) -> None:
    java_root = tmp_path / "java_repo"
    java_root.mkdir()
    (java_root / "Svc.java").write_text(
        "public class Svc {\n    public Svc() {}\n    public Svc(String s) {}\n"
        "    public Svc(int a) {}\n    public void bar() {}\n}\n"
    )
    (java_root / "Main.java").write_text(
        "public class Main {\n    Svc s;\n    void run() {\n        s.bar();\n"
        "        new Svc();\n        s.bar();\n    }\n"
        "    void ctors() {\n        new Svc(1);\n    }\n}\n"
    )
    jmock = _MockIngestor()
    create_and_run_updater(java_root, jmock, skip_if_missing="java")
    assert _resolutions(jmock, ".Main.run()")["bar()"] == {cs.EdgeResolution.EXACT}
    ctor_labels = {
        k: v
        for k, v in _resolutions(jmock, ".Main.ctors()").items()
        if k.startswith("Svc(")
    }
    assert ctor_labels
    assert all(v == {cs.EdgeResolution.OVERLOAD} for v in ctor_labels.values())

    cpp_root = tmp_path / "cpp_repo"
    cpp_root.mkdir()
    (cpp_root / "vec.cpp").write_text(
        "namespace far { int lonely(); }\n"
        "namespace math {\n"
        "class Vec {\npublic:\n    Vec operator+(const Vec& other) const;\n};\n"
        "Vec Vec::operator+(const Vec& other) const { return *this; }\n"
        "class Foo { public: Foo(); };\nFoo::Foo() {}\n"
        "int combine(Vec a, Vec b) {\n"
        "    lonely();\n    Vec c = a + b;\n"
        "    lonely();\n    using Alias = Foo;\n    Alias();\n    return 0;\n}\n}\n"
    )
    cmock = _MockIngestor()
    create_and_run_updater(cpp_root, cmock, skip_if_missing="cpp")
    by_callee = _resolutions(cmock, ".math.combine")
    assert by_callee["lonely"] == {cs.EdgeResolution.HEURISTIC}
    assert by_callee["operator_plus"] == {cs.EdgeResolution.EXACT}
    assert by_callee["Foo"] == {cs.EdgeResolution.EXACT}


def test_schema_queries_and_callers_surface_resolution() -> None:
    assert "coalesce(r.static_missed, false) = false" in (
        build_trace_confirm_calls_query("Function", "Method")
    )
    calls_schema = next(
        s for s in RELATIONSHIP_PROPERTY_SCHEMAS if "CALLS" in str(s.rel_types)
    )
    assert "resolution: string?" in calls_schema.properties
    assert "r.resolution AS resolution" in cq.CYPHER_GRAPH_CALLERS
    assert "r.resolution AS resolution" in cq.CYPHER_DEAD_CODE_RELS

    def fetch_all(query: str, params: PropertyDict | None = None) -> list:
        assert query == cq.CYPHER_GRAPH_CALLERS
        return [
            {
                cs.KEY_LABEL: "Function",
                cs.KEY_QUALIFIED_NAME: f"{PROJECT}.a.f",
                cs.KEY_PATH: "a.py",
                cs.KEY_LINE: 3,
                cs.KEY_COL: 4,
                cs.KEY_RESOLUTION: cs.EdgeResolution.HEURISTIC,
            }
        ]

    (row,) = graph_query.callers(fetch_all, PROJECT, f"{PROJECT}.b.g")
    assert row["resolution"] == "heuristic"


def test_trace_upgrades_observed_edges_and_tags_dynamic_ones(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "app.py").write_text(
        "def run(obj):\n"
        "    known(obj)\n"
        '    getattr(obj, "hidden")()\n'
        "    return REGISTRY['keyed']()\n"
    )
    (repo / "pkg" / "svc.py").write_text(
        "def known(o): pass\ndef hidden(): pass\ndef keyed(): pass\ndef ghost(): pass\n"
    )
    graph = _Graph(
        [
            _callable(f"{PROJECT}.pkg.app.run", "pkg/app.py", 1, 4),
            _callable(f"{PROJECT}.pkg.svc.known", "pkg/svc.py", 1, 1),
            _callable(f"{PROJECT}.pkg.svc.hidden", "pkg/svc.py", 2, 2),
            _callable(f"{PROJECT}.pkg.svc.keyed", "pkg/svc.py", 3, 3),
            _callable(f"{PROJECT}.pkg.svc.ghost", "pkg/svc.py", 4, 4),
        ],
        [
            {
                cs.KEY_FROM_QN: f"{PROJECT}.pkg.app.run",
                cs.KEY_TO_QN: f"{PROJECT}.pkg.svc.known",
            }
        ],
    )
    run = ("pkg/app.py", "run", 1)
    trace = _trace(
        tmp_path / "t.jsonl",
        repo,
        [
            (run, ("pkg/svc.py", "known", 1)),
            (run, ("pkg/svc.py", "hidden", 2)),
            (run, ("pkg/svc.py", "keyed", 3)),
            (run, ("pkg/svc.py", "ghost", 4)),
        ],
    )
    summary = ingest_trace(trace, graph, repo, PROJECT)
    assert summary.confirmed_static == 1
    assert summary.static_missed == 3
    ((query, params),) = graph.writes
    assert query == build_trace_confirm_calls_query("Function", "Function")
    assert params[cs.KEY_RESOLUTION] == "trace_confirmed"
    by_callee = {dst.rsplit(".", 1)[-1]: props for _src, dst, props in graph.edges}
    assert "known" not in by_callee
    assert (by_callee["hidden"][cs.KEY_LINE], by_callee["hidden"][cs.KEY_COL]) == (
        3,
        17,
    )
    assert by_callee["hidden"][cs.KEY_DISPATCH_LITERAL] is True
    assert by_callee["keyed"][cs.KEY_LINE] == 4
    assert by_callee["ghost"][cs.KEY_UNLOCATABLE] is True
    assert cs.KEY_LINE not in by_callee["ghost"]


def test_dispatch_literal_uniqueness_invoked_rules_and_nested_scopes(
    tmp_path: Path,
) -> None:
    (tmp_path / "app.py").write_text(
        "def run(obj):\n"
        "    def inner():\n"
        '        return getattr(obj, "solo")\n'
        '    later = lambda: getattr(obj, "solo")\n'
        '    getattr(obj, "solo")()\n'
        '    table = {"twice": 1}\n'
        '    return getattr(obj, "twice")()\n\n'
        "def other(obj):\n"
        '    return getattr(obj, "elsewhere")\n'
    )
    solo = locate_dispatch_literal(tmp_path, "app.py", 1, 7, "solo")
    assert solo is not None
    assert (solo[cs.KEY_LINE], solo[cs.KEY_COL]) == (5, 17)
    twice = locate_dispatch_literal(tmp_path, "app.py", 1, 7, "twice")
    assert twice is not None
    assert twice[cs.KEY_LINE] == 7
    assert locate_dispatch_literal(tmp_path, "app.py", 1, 7, "elsewhere") is None

    for name, body in (
        ("key.py", '    registry = {"target": 1}\n'),
        ("sub.py", '    unused = table["target"]\n'),
        ("attr.py", '    getattr(obj, "target")\n'),
    ):
        (tmp_path / name).write_text(f"def run(obj, table):\n{body}    return 0\n")
        assert locate_dispatch_literal(tmp_path, name, 1, 3, "target") is None
    (tmp_path / "bound.py").write_text(
        'def run(table):\n    fn = table["target"]\n    return fn()\n'
    )
    bound = locate_dispatch_literal(tmp_path, "bound.py", 1, 3, "target")
    assert bound is not None
    assert bound[cs.KEY_LINE] == 2
    (tmp_path / "direct.py").write_text(
        'def run(obj):\n    return getattr(obj, "target")()\n'
    )
    assert locate_dispatch_literal(tmp_path, "direct.py", 1, 2, "target") is not None

    (tmp_path / "nest.py").write_text(
        "def run(obj):\n"
        "    def first(o):\n"
        '        return getattr(o, "target")()\n\n'
        "    def second(o):\n"
        '        table = {"target": 1}\n'
        '        return getattr(o, "target")()\n\n'
        "    def third(o):\n"
        "        return o.plain()\n\n"
        "    return first(obj) or second(obj) or third(obj)\n"
    )
    first = locate_dispatch_literal(tmp_path, "nest.py", 2, 3, "target")
    assert first is not None
    assert (first[cs.KEY_LINE], first[cs.KEY_COL]) == (3, 26)
    second = locate_dispatch_literal(tmp_path, "nest.py", 5, 7, "target")
    assert second is not None
    assert second[cs.KEY_LINE] == 7
    assert locate_dispatch_literal(tmp_path, "nest.py", 9, 10, "target") is None
    assert locate_dispatch_literal(tmp_path, "nest.py", 1, 12, "target") is None


def test_dispatch_literal_computed_lookups_and_captured_scopes(tmp_path: Path) -> None:
    for stored in (
        "fn = registry[name]",
        "fn = getattr(obj, name)",
        "fn = (registry[name])",
    ):
        (tmp_path / "a.py").write_text(
            f'def run(obj, registry, name, other):\n    {stored}\n    getattr(other, "target")\n    return fn()\n'
        )
        assert locate_dispatch_literal(tmp_path, "a.py", 1, 4, "target") is None
        (tmp_path / "p.py").write_text(
            f'def run(obj, registry, name, other):\n    {stored}\n    getattr(other, "target")()\n    return (fn)()\n'
        )
        assert locate_dispatch_literal(tmp_path, "p.py", 1, 4, "target") is None

    for wrapped in ("(registry[name])()", "(getattr(obj, name))()"):
        (tmp_path / "w.py").write_text(
            f'def run(obj, registry, name, other):\n    {wrapped}\n    getattr(other, "target")()\n'
        )
        assert locate_dispatch_literal(tmp_path, "w.py", 1, 3, "target") is None

    for spelling in ('registry["target"]', '(registry["target"])'):
        (tmp_path / "pl.py").write_text(
            f"def run(registry):\n    fn = {spelling}\n    return fn()\n"
        )
        assert locate_dispatch_literal(tmp_path, "pl.py", 1, 3, "target") is not None

    for spelling in ('(registry["target"])()', '(getattr(obj, "target"))()'):
        (tmp_path / "d.py").write_text(
            f"def run(obj, registry):\n    return {spelling}\n"
        )
        assert locate_dispatch_literal(tmp_path, "d.py", 1, 2, "target") is not None

    # Enclosing computed capture vs sibling scope isolation.
    (tmp_path / "cap.py").write_text(
        "def run(registry, name, other):\n    fn = registry[name]\n\n"
        '    def inner():\n        getattr(other, "target")\n        return fn()\n\n'
        "    return inner()\n"
    )
    assert locate_dispatch_literal(tmp_path, "cap.py", 4, 6, "target") is None
    (tmp_path / "sib.py").write_text(
        "def run(registry, name, other):\n"
        "    def first():\n        fn = registry[name]\n        return fn\n\n"
        '    def inner():\n        getattr(other, "target")()\n        return other.fn()\n\n'
        "    return first() or inner()\n"
    )
    assert locate_dispatch_literal(tmp_path, "sib.py", 6, 8, "target") is not None

    for computed in (
        "getattr(obj, name)()",
        "TABLE[name]()",
        "fn = getattr(obj, name)\n    fn()",
    ):
        (tmp_path / "c.py").write_text(
            f'def run(obj, name):\n    {computed}\n    getattr(obj, "hidden")()\n    TABLE["keyed"]()\n'
        )
        assert locate_dispatch_literal(tmp_path, "c.py", 1, 5, "hidden") is None
    (tmp_path / "ok.py").write_text(
        'def run(obj, name):\n    getattr(obj, "hidden")()\n    TABLE["keyed"]()\n'
    )
    assert locate_dispatch_literal(tmp_path, "ok.py", 1, 3, "hidden") is not None


def test_dispatch_literal_rebinding_ordering_and_conditional_guards(
    tmp_path: Path,
) -> None:
    for body in (
        '    fn = table["target"]\n    fn = other["target"]\n    return fn()\n',
        '    fn = table["target"]\n    fn()\n    fn = other["target"]\n    return 0\n',
        '    if table:\n        fn = table["target"]\n    else:\n        fn = other["target"]\n    return fn()\n',
    ):
        (tmp_path / "multi.py").write_text("def run(table, other):\n" + body)
        assert (
            locate_dispatch_literal(
                tmp_path, "multi.py", 1, body.count("\n") + 1, "target"
            )
            is None
        )

    # Local rebinding before call masks enclosing computed; after call does not.
    (tmp_path / "mask.py").write_text(
        "def run(registry, key, obj):\n    fn = registry[key]\n\n"
        '    def inner():\n        fn = lambda: 0\n        getattr(obj, "target")()\n        return fn()\n\n'
        "    return fn() + inner()\n"
    )
    site = locate_dispatch_literal(tmp_path, "mask.py", 4, 7, "target")
    assert site is not None
    assert site[cs.KEY_LINE] == 6

    for fname, nl_line, end_line in (
        ("nl.py", "        nonlocal fn\n", 9),
        ("loc.py", "", 8),
    ):
        (tmp_path / fname).write_text(
            "def run(registry, key, obj):\n    fn = registry[key]\n\n"
            f'    def inner():\n{nl_line}        fn()\n        getattr(obj, "target")()\n'
            "        fn = lambda: 0\n        return fn()\n\n    return inner()\n"
        )
        assert locate_dispatch_literal(tmp_path, fname, 4, end_line, "target") is None

    # Literal binding after call vs before call.
    (tmp_path / "after.py").write_text(
        'def run(registry):\n    fn = registry["target"]\n\n'
        '    def inner():\n        nonlocal fn\n        fn()\n        fn = registry["target"]\n'
        "        return fn()\n\n    return inner()\n"
    )
    assert locate_dispatch_literal(tmp_path, "after.py", 4, 8, "target") is None
    (tmp_path / "before.py").write_text(
        'def run(registry, key):\n    def inner():\n        fn = registry["target"]\n'
        "        return fn()\n\n    return inner()\n"
    )
    b_site = locate_dispatch_literal(tmp_path, "before.py", 2, 4, "target")
    assert b_site is not None
    assert b_site[cs.KEY_LINE] == 3

    # Conditional literal bindings vs unconditional control.
    for guard in (
        '    if flag:\n        fn = registry["target"]\n',
        '    for _ in items:\n        fn = registry["target"]\n',
        '    try:\n        fn = registry["target"]\n    except KeyError:\n        pass\n',
    ):
        (tmp_path / "cond.py").write_text(
            "def run(registry, flag, items, fallback):\n    fn = fallback\n"
            + guard
            + "    return fn()\n"
        )
        assert (
            locate_dispatch_literal(
                tmp_path, "cond.py", 1, 3 + guard.count("\n"), "target"
            )
            is None
        )
    (tmp_path / "uncond.py").write_text(
        'def run(registry, fallback):\n    fn = fallback\n    fn = registry["target"]\n    return fn()\n'
    )
    u_site = locate_dispatch_literal(tmp_path, "uncond.py", 1, 4, "target")
    assert u_site is not None
    assert u_site[cs.KEY_LINE] == 3


def test_dead_code_min_resolution_ranking_filtering_and_cli() -> None:
    for label, minimum, expected in (
        (None, "exact", True),
        ("heuristic", "exact", False),
        ("overload", "exact", False),
        ("overload", "overload", True),
        ("dynamic", "trace_confirmed", True),
        ("trace_confirmed", "exact", True),
        ("garbage", "heuristic", False),
    ):
        assert resolution_at_least(label, minimum) is expected

    nodes = [
        {
            cs.KEY_LABEL: "Function",
            cs.KEY_QUALIFIED_NAME: f"{PROJECT}.m.{name}",
            cs.KEY_NAME: name,
            cs.KEY_PATH: "m.py",
            cs.KEY_DECORATORS: [],
            cs.KEY_START_LINE: i * 2 + 1,
            cs.KEY_END_LINE: i * 2 + 2,
        }
        for i, name in enumerate(("main", "guess", "sure"))
    ]
    rels = [
        {
            cs.KEY_FROM_LABEL: "Function",
            cs.KEY_FROM_QN: f"{PROJECT}.m.main",
            cs.KEY_REL_TYPE: "CALLS",
            cs.KEY_TO_LABEL: "Function",
            cs.KEY_TO_QN: f"{PROJECT}.m.guess",
            cs.KEY_RESOLUTION: "heuristic",
        },
        {
            cs.KEY_FROM_LABEL: "Function",
            cs.KEY_FROM_QN: f"{PROJECT}.m.main",
            cs.KEY_REL_TYPE: "CALLS",
            cs.KEY_TO_LABEL: "Function",
            cs.KEY_TO_QN: f"{PROJECT}.m.sure",
            cs.KEY_RESOLUTION: None,
        },
    ]

    def _dead(min_res: str | None) -> set[str]:
        ing = MagicMock()
        ing.fetch_all = MagicMock(
            side_effect=lambda q, p=None: (
                nodes if q == cq.CYPHER_DEAD_CODE_NODES else rels
            )
        )
        cfg = default_dead_code_config(
            include_tests=False, include_classes=False
        )._replace(entry_points=(f"{PROJECT}.m.main",), min_resolution=min_res)
        return {
            str(r[cs.KEY_QUALIFIED_NAME]) for r in collect_dead_code(ing, PROJECT, cfg)
        }

    assert _dead(None) == set()
    assert _dead("exact") == {f"{PROJECT}.m.guess"}
    assert _dead("heuristic") == set()

    # Structural relationships survive floors above exact.
    struct_rels = [
        {
            cs.KEY_FROM_LABEL: "Class",
            cs.KEY_FROM_QN: f"{PROJECT}.m.Derived",
            cs.KEY_REL_TYPE: "INHERITS",
            cs.KEY_TO_LABEL: "Class",
            cs.KEY_TO_QN: f"{PROJECT}.m.Base",
            cs.KEY_RESOLUTION: None,
        },
        {
            cs.KEY_FROM_LABEL: "Function",
            cs.KEY_FROM_QN: f"{PROJECT}.m.main",
            cs.KEY_REL_TYPE: "CALLS",
            cs.KEY_TO_LABEL: "Function",
            cs.KEY_TO_QN: f"{PROJECT}.m.sure",
            cs.KEY_RESOLUTION: "exact",
        },
    ]
    s_ing = MagicMock()
    s_ing.fetch_all = MagicMock(
        side_effect=lambda q, p=None: (
            [] if q == cq.CYPHER_DEAD_CODE_NODES else struct_rels
        )
    )
    cfg = default_dead_code_config(include_tests=False, include_classes=False)._replace(
        entry_points=(f"{PROJECT}.m.main",), min_resolution="dynamic"
    )
    with patch.object(
        dead_code_module, "dead_code_from_graph", return_value=set()
    ) as walk:
        collect_dead_code(s_ing, PROJECT, cfg)
    assert {rel[2] for rel in walk.call_args.args[1]} == {"INHERITS"}

    cli_ing = MagicMock()
    cli_ing.list_projects.return_value = [PROJECT]
    cli_ing.fetch_all = MagicMock(return_value=[])
    cli_ing.__enter__ = MagicMock(return_value=cli_ing)
    cli_ing.__exit__ = MagicMock(return_value=False)
    with patch("codebase_rag.cli.connect_memgraph", return_value=cli_ing):
        ok = CliRunner().invoke(
            app,
            [
                "dead-code",
                "-n",
                PROJECT,
                "--format",
                "json",
                "--min-resolution",
                "exact",
            ],
        )
        bad = CliRunner().invoke(
            app, ["dead-code", "-n", PROJECT, "--min-resolution", "maybe"]
        )
    assert ok.exit_code == 0, ok.output
    assert bad.exit_code == 2
