# Python taint through non-first-party transforms (issue #2588): a tainted
# value passed through a builtin (`float(raw)`), a method on the value
# (`t.strip()`), or string building (f-string, `%`, `.format`, `+`, `join`)
# keeps its origin, the way an unknown function propagates taint in a taint
# engine. A short list of calls whose result reveals nothing of their input
# (`len`, predicates, one-way digests) still clears it, and first-party
# callees keep their summary-based model instead of becoming pass-throughs.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.flow_verdict import (
    CYPHER_FLOW_COVERAGE_GAPS,
    CYPHER_FLOW_EDGES,
    CYPHER_FLOW_REMOTE_EDGES,
    FLOW_VERDICT_FOUND,
    FLOW_VERDICT_NO_FLOW,
    flow_reachability_verdict,
)
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.flow_access import FlowKind
from codebase_rag.parsers.flow_access.processor import FlowProcessor
from codebase_rag.parsers.io_access import python_name_binding_sites
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.types_defs import PropertyParams, ResultRow

FLOWS_TO = cs.RelationshipType.FLOWS_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])

FlowEdge = tuple[str, str, dict[str, str]]


def _run_flow(
    tmp_path: Path,
    files: dict[str, str],
    capture: CaptureSelection = _CAPTURE_IO,
) -> list[FlowEdge]:
    parsers, queries = load_parsers()
    for rel, content in files.items():
        (tmp_path / rel).write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=capture,
    ).run()
    edges: list[FlowEdge] = []
    for c in mock.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != FLOWS_TO:
            continue
        props = c.kwargs.get("properties")
        if props is None and len(c.args) > 3:
            props = c.args[3]
        edges.append((c.args[0][2], c.args[2][2], dict(props or {})))
    return edges


def _has(edges: list[FlowEdge], frm: str, to: str, **props: str) -> bool:
    return any(
        a.endswith(frm)
        and b.endswith(to)
        and all(p.get(k) == v for k, v in props.items())
        for a, b, p in edges
    )


def _arg_edge(edges: list[FlowEdge], frm: str, to: str) -> bool:
    return _has(edges, frm, to, kind=FlowKind.ARG.value, via="arg:0")


def _return_edge(edges: list[FlowEdge], frm: str, to: str) -> bool:
    return _has(edges, frm, to, kind=FlowKind.RETURN.value, via="return")


def _env_to_stdout(edges: list[FlowEdge], key: str = "API_TOKEN") -> bool:
    return _has(
        edges,
        f"resource::ENV::{key}",
        "resource::STDOUT::<dynamic>",
        kind=FlowKind.RESOURCE.value,
    )


def _handler_src(body: str, key: str = "API_TOKEN") -> str:
    return (
        "import hashlib\nimport os\n\n"
        "def emit(v):\n"
        "    print(v)\n\n"
        "def handler():\n"
        f"    t = os.getenv('{key}')\n"
        f"{body}"
    )


def _verdict_fetch(edges: list[FlowEdge]):
    rows = [{"source": a, "target": b} for a, b, _ in edges]

    def fetch_all(query: str, params: PropertyParams | None = None) -> list[ResultRow]:
        if query == CYPHER_FLOW_EDGES:
            return list(rows)
        if query in (CYPHER_FLOW_COVERAGE_GAPS, CYPHER_FLOW_REMOTE_EDGES):
            return []
        return []

    return fetch_all


_LOOKUPS_WITH_AN_ARGUMENT = (
    "find",
    "rfind",
    "index",
    "rindex",
    "count",
    "startswith",
    "endswith",
)


def test_transformed_calls_returns_verdicts_and_capture_opt_in(tmp_path: Path) -> None:
    repro_preamble = (
        "import os\n\n"
        "def secret():\n"
        "    return os.getenv('API_TOKEN')\n\n"
        "def emit(v):\n"
        "    print(v)\n\n"
    )
    bodies = {
        "handler_plain": "    emit(t)\n",
        "handler_strip": "    emit(t.strip())\n",
        "handler_fmt": "    emit(f'token={t}')\n",
        "handler_len": "    emit(len(t))\n",
    }
    repro_src = repro_preamble + "".join(
        f"def {name}():\n    t = secret()\n{body}\n" for name, body in bodies.items()
    )

    # Without IO capture, no flow work happens.
    sub_off = tmp_path / "off"
    sub_off.mkdir()
    assert _run_flow(sub_off, {"app.py": repro_src}, capture=resolve_capture([])) == []

    # Repro 1 + verdicts + return transforms + inline conversion + direct sink + await + deep concat.
    chain = " + ".join(["t"] * 600)
    files = {
        "app.py": repro_src,
        "sink_strip.py": (
            repro_preamble.replace("API_TOKEN", "K_STRIP")
            + "def handler_strip():\n    t = secret()\n    emit(t.strip())\n"
        ),
        "sink_fmt.py": (
            repro_preamble.replace("API_TOKEN", "K_FMT")
            + "def handler_fmt():\n    t = secret()\n    emit(f'token={t}')\n"
        ),
        "flow.py": (
            "import os\n\n"
            "def via_builtin():\n    raw = os.getenv('K')\n    return float(raw)\n\n"
            "def via_method():\n    raw = os.getenv('K')\n    return raw.strip()\n\n"
            "def via_fstring():\n    raw = os.getenv('K')\n    return f'k={raw}'\n\n"
            "def use():\n    return via_builtin(), via_method(), via_fstring()\n"
        ),
        "pricing.py": (
            "import os\n\n"
            "def load_rate():\n    return float(os.environ.get('TAX_RATE', ''))\n\n"
            "def apply_tax(amount):\n    rate = load_rate()\n    return amount * rate\n"
        ),
        "direct.py": (
            "import os\n\n"
            "def leak():\n"
            "    t = os.getenv('K_DIRECT')\n"
            "    print(f'token={t.strip()}')\n"
        ),
        "awaited.py": (
            "import os\n\n"
            "def emit(v):\n    print(v)\n\n"
            "async def handler(client):\n"
            "    t = os.getenv('K_AWAIT')\n"
            "    r = await client.sign(t)\n"
            "    emit(r)\n"
        ),
        "deep.py": (
            "import os\n\n"
            "def leak():\n"
            "    t = os.getenv('K_DEEP')\n"
            f"    x = {chain}\n"
            "    print(x)\n"
        ),
    }
    sub_on = tmp_path / "on"
    sub_on.mkdir()
    edges = _run_flow(sub_on, files)

    for h in ("handler_plain", "handler_strip", "handler_fmt"):
        assert _arg_edge(edges, f"app.{h}", "app.emit"), h
        assert _return_edge(edges, "app.secret", f"app.{h}"), h
    assert _env_to_stdout(edges, "K_STRIP")
    assert _env_to_stdout(edges, "K_FMT")
    assert _env_to_stdout(edges, "K_DIRECT")
    assert _env_to_stdout(edges, "K_DEEP")
    assert _arg_edge(edges, "awaited.handler", "awaited.emit")

    emit_qn = next(b for _a, b, _p in edges if b.endswith("app.emit"))
    project = emit_qn.removesuffix(".app.emit")
    fetch = _verdict_fetch(edges)
    for h in ("handler_strip", "handler_fmt"):
        res = flow_reachability_verdict(fetch, project, f"{project}.app.{h}", emit_qn)
        assert res.verdict == FLOW_VERDICT_FOUND
        assert res.path == (f"{project}.app.{h}", emit_qn)
    res_len = flow_reachability_verdict(
        fetch, project, f"{project}.app.handler_len", emit_qn
    )
    assert res_len.verdict == FLOW_VERDICT_NO_FLOW

    for fn in ("via_builtin", "via_method", "via_fstring"):
        assert _return_edge(edges, f"flow.{fn}", "flow.use"), fn
    assert _return_edge(edges, "pricing.load_rate", "pricing.apply_tax")


def test_string_building_conversions_and_param_transforms_keep_taint(
    tmp_path: Path,
) -> None:
    bodies = {
        "percent": "    emit('token=%s' % t)\n",
        "percent_tuple": "    emit('%s:%s' % ('k', t))\n",
        "format": "    emit('token={}'.format(t))\n",
        "concat": "    emit('token=' + t)\n",
        "join_list": "    emit(', '.join(['a', t]))\n",
        "join_gen": "    emit(''.join(c for c in t))\n",
        "gen_arg": "    emit(c for c in t)\n",
        "fstring_spec": "    emit(f\"{'':{t}>10}\")\n",
        "fstring_nested": "    emit(f\"{'':{'*':{t}}>10}\")\n",
        "method_chain": "    emit(t.strip().lower().encode())\n",
        "builtin_str": "    emit(str(t))\n",
        "builtin_int": "    emit(int(t))\n",
        "slice": "    emit(t[:4])\n",
        "dict_val": "    emit({'token': t})\n",
        "rebind": "    t = t.strip()\n    emit(t)\n",
        "aug_assign": "    s = 'token='\n    s += t\n    emit(s)\n",
    }
    files = {
        f"c_{name}.py": _handler_src(body, key=f"K_{name}")
        for name, body in bodies.items()
    }
    files["p_sink.py"] = (
        "import os\n\n"
        "def log_it(m):\n    print(m.upper())\n\n"
        "def caller():\n    log_it(os.getenv('K_PSINK'))\n"
    )
    files["p_ret.py"] = (
        "import os\n\n"
        "def clean(v):\n    return v.strip()\n\n"
        "def caller():\n    y = clean(os.getenv('K_PRET'))\n    print(y)\n"
    )
    for cname, arg in (
        ("list", "[c for c in p]"),
        ("dict", "{k: v for k, v in p}"),
        ("gen", "c for c in p"),
    ):
        files[f"comp_{cname}.py"] = (
            "import os\n\n"
            "def redact(v):\n    return ''.join(v)\n\n"
            f"def wrap(p):\n    return redact({arg})\n\n"
            f"def caller():\n    y = wrap(os.getenv('K_COMP_{cname}'))\n    print(y)\n"
        )

    edges = _run_flow(tmp_path, files)
    for name in bodies:
        assert _arg_edge(edges, f"c_{name}.handler", f"c_{name}.emit"), name
        assert _env_to_stdout(edges, f"K_{name}"), name
    for key in ("K_PSINK", "K_PRET", "K_COMP_list", "K_COMP_dict", "K_COMP_gen"):
        assert _env_to_stdout(edges, key), key


def test_negative_controls_sanitizers_first_party_and_rust(tmp_path: Path) -> None:
    negative_bodies = {
        "constant": "    t = t.strip()\n    t = 'fixed'\n    emit(t)\n",
        "clean_concat": "    t = f'{t}'\n    t = 'x' + 'y'\n    emit(t)\n",
        "static_fstring": "    emit(f'static')\n",
        "spec_cleared": "    emit(f\"{'':>{len(t)}}\")\n",
        "clean_builtin": "    emit(str(42))\n",
        "comparison": "    emit(t == 'x')\n",
        "not_op": "    emit(not t)\n",
        "len": "    emit(len(t))\n",
        "isinstance": "    emit(isinstance(t, str))\n",
        "pred_method": "    emit(t.startswith('sk-'))\n",
        "count_method": "    emit(t.count('-'))\n",
        "sha256": "    emit(hashlib.sha256(t.encode()).hexdigest())\n",
        "digest_obj": "    d = hashlib.sha256(t.encode())\n    emit(d.hexdigest())\n",
        "no_resurrect": "    n = len(t)\n    emit(f'len={n}')\n",
    }
    files = {
        f"n_{name}.py": _handler_src(body, key=f"K_{name}")
        for name, body in negative_bodies.items()
    }
    files["fp_fresh.py"] = (
        "import os\n\n"
        "def fresh(v):\n    return 'clean'\n\n"
        "def emit(v):\n    print(v)\n\n"
        "def handler():\n    t = os.getenv('K_FRESH')\n    emit(fresh(t))\n"
    )
    files["fp_strip.py"] = (
        "import os\n\n"
        "def strip(v):\n    return ''\n\n"
        "def emit(v):\n    print(v)\n\n"
        "def handler():\n    t = os.getenv('K_STRIP_FP')\n    emit(strip(t))\n"
    )
    files["main.rs"] = (
        "fn leak() {\n"
        '    let s = std::env::var("K_RUST").unwrap();\n'
        "    let n = s.len();\n"
        '    println!("{}", n);\n'
        "}\n"
    )
    edges = _run_flow(tmp_path, files)
    for name in negative_bodies:
        assert not _arg_edge(edges, f"n_{name}.handler", f"n_{name}.emit"), name
        assert not _env_to_stdout(edges, f"K_{name}"), name
    assert not _arg_edge(edges, "fp_fresh.handler", "fp_fresh.emit")
    assert not _env_to_stdout(edges, "K_FRESH")
    assert not _arg_edge(edges, "fp_strip.handler", "fp_strip.emit")
    assert not _env_to_stdout(edges, "K_RUST")


def test_lookup_on_non_string_and_secret_objects_keeps_taint(tmp_path: Path) -> None:
    files: dict[str, str] = {}
    for method in _LOOKUPS_WITH_AN_ARGUMENT:
        files[f"arg_{method}.py"] = (
            "import os\nimport external_client\n\n"
            "def handler():\n"
            f"    secret = os.getenv('KA_{method}')\n"
            "    client = external_client.Client()\n"
            f"    print(client.{method}(secret))\n"
        )
    recv_calls = [f"client.{m}()" for m in sorted(cs.PY_TAINT_CLEARING_METHODS)] + [
        "client.startswith('x')",
        "client.count('-')",
    ]
    for i, call in enumerate(recv_calls):
        files[f"recv_{i}.py"] = (
            "import os\nimport external_client\n\n"
            "def handler():\n"
            f"    secret = os.getenv('KR_{i}')\n"
            "    client = external_client.connect(secret)\n"
            f"    print({call})\n"
        )
    files["untyped_param.py"] = (
        "import os\n\n"
        "def emit(v):\n    print(v)\n\n"
        "def handler(store):\n"
        "    t = os.getenv('K_UNTYPED')\n"
        "    emit(store.find(t))\n"
    )

    edges = _run_flow(tmp_path, files)
    for method in _LOOKUPS_WITH_AN_ARGUMENT:
        assert _env_to_stdout(edges, f"KA_{method}"), method
    for i, call in enumerate(recv_calls):
        assert _env_to_stdout(edges, f"KR_{i}"), call
    assert _arg_edge(edges, "untyped_param.handler", "untyped_param.emit")
    assert _env_to_stdout(edges, "K_UNTYPED")


def test_lookup_on_rebound_scoped_or_self_cycled_names_keeps_taint(
    tmp_path: Path,
) -> None:
    parsers, _ = load_parsers()
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(
        b"def handler[label]():\n    label = 'x'\n"
    )
    assert python_name_binding_sites(tree.root_node.children[0], "label") is None

    rebinds = {
        "assign": "    label = external_client.Client()\n",
        "for_t": "    for label in external_client.clients():\n        pass\n",
        "walrus": "    if label := external_client.Client():\n        pass\n",
    }
    files: dict[str, str] = {}
    for name, rebind in rebinds.items():
        files[f"rb_{name}.py"] = (
            "import os\nimport external_client\n\n"
            "def handler(label: str):\n"
            f"    t = os.getenv('KRB_{name}')\n"
            f"{rebind}"
            "    print(label.find(t))\n"
        )
    files["comp_shadow.py"] = (
        "import os\nimport external_client\n\n"
        "def handler():\n"
        "    t = os.getenv('K_COMP')\n"
        "    s = 'sk-live-abc'\n"
        "    print([s.find(t) for s in external_client.clients()])\n"
    )
    for decl in ("global", "nonlocal"):
        files[f"sc_{decl}.py"] = (
            "import os\n\nlabel = None\n\n"
            "def outer():\n"
            "    label = None\n"
            "    def handler():\n"
            f"        {decl} label\n"
            f"        t = os.getenv('KSC_{decl}')\n"
            "        label = 'sk-live-abc'\n"
            "        print(label.find(t))\n"
            "    return handler\n"
        )
    files["self_cycle.py"] = _handler_src(
        "    t = t.strip()\n    emit(t.startswith(t))\n", key="K_CYCLE"
    )

    edges = _run_flow(tmp_path, files)
    for name in rebinds:
        assert _env_to_stdout(edges, f"KRB_{name}"), name
    assert _env_to_stdout(edges, "K_COMP")
    for decl in ("global", "nonlocal"):
        assert _env_to_stdout(edges, f"KSC_{decl}"), decl
    assert _arg_edge(edges, "self_cycle.handler", "self_cycle.emit")


def test_lookup_after_any_other_binding_form_keeps_taint(tmp_path: Path) -> None:
    p = "    print(label.find(t))\n"
    m = "    match external_client.Client():\n"
    forms = [
        ("tuple_unpack", "    _, label = 1, external_client.Client()\n" + p, False),
        ("list_unpack", "    [label] = [external_client.Client()]\n" + p, False),
        ("star_unpack", "    *label, = external_client.clients()\n" + p, False),
        ("aug", "    label += external_client.Client()\n" + p, False),
        ("ann", "    label: object = external_client.Client()\n" + p, False),
        (
            "walrus",
            "    if label := external_client.Client():\n        pass\n" + p,
            False,
        ),
        (
            "walrus_comp",
            "    [(label := c) for c in external_client.clients()]\n" + p,
            False,
        ),
        (
            "walrus_def",
            "    def wrap(x=(label := external_client.Client())):\n        pass\n" + p,
            False,
        ),
        (
            "for",
            "    for label in external_client.clients():\n        pass\n" + p,
            False,
        ),
        (
            "afor",
            "    async for label in external_client.clients():\n        pass\n" + p,
            True,
        ),
        (
            "with",
            "    with external_client.session() as label:\n        pass\n" + p,
            False,
        ),
        (
            "with_tup",
            "    with external_client.session() as (_, label):\n        pass\n" + p,
            False,
        ),
        (
            "awith",
            "    async with external_client.session() as label:\n        pass\n" + p,
            True,
        ),
        (
            "except",
            "    try:\n        pass\n    except external_client.Error as label:\n    "
            + p,
            False,
        ),
        (
            "except_star",
            "    try:\n        pass\n    except* external_client.Error as label:\n    "
            + p,
            False,
        ),
        ("m_cap", m + "        case label:\n            pass\n" + p, False),
        ("m_as", m + "        case object() as label:\n            pass\n" + p, False),
        ("m_star", m + "        case [*label]:\n            pass\n" + p, False),
        ("m_map", m + "        case {**label}:\n            pass\n" + p, False),
        (
            "m_ckw",
            m + "        case external_client.Box(item=label):\n            pass\n" + p,
            False,
        ),
        (
            "m_cpos",
            m + "        case external_client.Pair(label, _):\n            pass\n" + p,
            False,
        ),
        ("m_seq", m + "        case [label, _]:\n            pass\n" + p, False),
        ("imp", "    import label\n" + p, False),
        ("imp_as", "    import external_client.sub as label\n" + p, False),
        ("from_imp", "    from external_client import label\n" + p, False),
        ("def", "    def label():\n        pass\n" + p, False),
        ("cls", "    class label:\n        pass\n" + p, False),
        (
            "dec_def",
            "    @external_client.wrap\n    def label():\n        pass\n" + p,
            False,
        ),
        ("del", "    del label\n" + p, False),
        ("type_alias", "    type label = external_client.Client\n" + p, False),
        (
            "nested_nonlocal",
            "    def rebind():\n        nonlocal label\n"
            "        label = external_client.Client()\n    rebind()\n" + p,
            False,
        ),
    ]
    files = {}
    for name, form, is_async in forms:
        kw = "async def" if is_async else "def"
        files[f"b_{name}.py"] = (
            "import os\nimport external_client\n\n"
            f"{kw} handler():\n"
            f"    t = os.getenv('KB_{name}')\n"
            "    label = 'sk-live-abc'\n"
            f"{form}"
        )
    edges = _run_flow(tmp_path, files)
    for name, _, _ in forms:
        assert _env_to_stdout(edges, f"KB_{name}"), name


def test_shadowed_vs_unshadowed_str_builtins(tmp_path: Path) -> None:
    def _src(preamble: str, local: str, call: str, key: str) -> str:
        return (
            "import os\nimport external_client\n"
            f"{preamble}\n"
            "def emit(v):\n    print(v)\n\n"
            "def handler():\n"
            f"    t = os.getenv('{key}')\n"
            f"{local}"
            f"    receiver = {call}(t)\n"
            "    emit(receiver.find(t))\n"
        )

    shadowed = [
        ("local_str", "", "    str = lambda x: external_client.Client()\n", "str"),
        ("mod_str", "str = lambda x: external_client.Client()\n", "", "str"),
        ("mod_repr", "def repr(x):\n    return external_client.Client()\n", "", "repr"),
        ("imp_str", "from mylib import str\n", "", "str"),
        ("imp_input", "from mylib import input\n", "", "input"),
        ("loc_repr", "", "    from mylib import repr\n", "repr"),
        ("star", "from mylib import *\n", "", "str"),
        ("fake_b", "import mylib as builtins\n", "", "builtins.str"),
    ]
    unshadowed = [
        ("str", "", "str"),
        ("repr", "", "repr"),
        ("b_str", "import builtins\n", "builtins.str"),
        (
            "str_read",
            "def typed(v: str, w: list[str]) -> str:\n    return isinstance(v, str) and str(v)\n",
            "str",
        ),
    ]
    files = {
        f"sh_{n}.py": _src(pre, loc, call, f"KSH_{n}") for n, pre, loc, call in shadowed
    }
    for n, pre, call in unshadowed:
        files[f"un_{n}.py"] = _src(pre, "", call, f"KUN_{n}")

    edges = _run_flow(tmp_path, files)
    for n, _, _, _ in shadowed:
        assert _arg_edge(edges, f"sh_{n}.handler", f"sh_{n}.emit"), n
        assert _env_to_stdout(edges, f"KSH_{n}"), n
    for n, _, _ in unshadowed:
        assert not _arg_edge(edges, f"un_{n}.handler", f"un_{n}.emit"), n
        assert not _env_to_stdout(edges, f"KUN_{n}"), n


def test_env_read_string_proof_and_known_string_receivers(tmp_path: Path) -> None:
    files: dict[str, str] = {}
    non_str_env = [
        "os.getenv('LABEL', external_client.Client())",
        "os.getenv('LABEL', default=external_client.Client())",
        "os.environ.get('LABEL', external_client.Client())",
    ]
    str_env = [
        "os.getenv('LABEL')",
        "os.getenv('LABEL', 'fallback')",
        "os.environ.get('LABEL', 'fallback')",
        "os.environ['LABEL']",
    ]
    for i, read in enumerate(non_str_env):
        files[f"en_{i}.py"] = (
            "import os\nimport external_client\n\n"
            f"def handler():\n    t = os.getenv('KEN_{i}')\n"
            f"    label = {read}\n    print(label.find(t))\n"
        )
    for i, read in enumerate(str_env):
        files[f"es_{i}.py"] = (
            "import os\nimport external_client\n\n"
            f"def handler():\n    t = os.getenv('KES_{i}')\n"
            f"    label = {read}\n    print(label.find(t))\n"
        )
    for r_idx, receiver in enumerate(("'sk-live-abc'", "f'sk-{1}'", "label")):
        for method in _LOOKUPS_WITH_AN_ARGUMENT:
            key = f"KKS_{r_idx}_{method}"
            files[f"ks_{r_idx}_{method}.py"] = (
                "import external_client\n"
                + _handler_src(
                    f"    label: str = external_client.name()\n    emit({receiver}.{method}(t))\n",
                    key=key,
                )
            )
    files["param_str.py"] = (
        "import os\n\ndef handler(label: str):\n"
        "    t = os.getenv('K_PSTR')\n    print(label.find(t))\n"
    )
    bound_str_cases = {
        "env_sub": "    s = os.environ['KBS_env_sub']\n    emit(s.startswith('sk-'))\n",
        "env_get": "    s = os.environ.get('KBS_env_get')\n    emit(s.count('-'))\n",
        "chain": "    u = t.strip().lower()\n    emit(u.startswith('sk-'))\n",
        "lit": "    s = 'sk-live-abc'\n    emit(s.find(t))\n",
        "str_b": "    s = str(42)\n    emit(s.find(t))\n",
        "input_b": "    s = input()\n    emit(s.find(t))\n",
    }
    for name, body in bound_str_cases.items():
        files[f"bs_{name}.py"] = _handler_src(body, key=f"KBS_{name}")

    edges = _run_flow(tmp_path, files)
    for i in range(len(non_str_env)):
        assert _env_to_stdout(edges, f"KEN_{i}"), i
    for i in range(len(str_env)):
        assert not _env_to_stdout(edges, f"KES_{i}"), i
    for r_idx in range(3):
        for method in _LOOKUPS_WITH_AN_ARGUMENT:
            assert not _arg_edge(
                edges, f"ks_{r_idx}_{method}.handler", f"ks_{r_idx}_{method}.emit"
            ), (r_idx, method)
            assert not _env_to_stdout(edges, f"KKS_{r_idx}_{method}"), (r_idx, method)
    assert not _env_to_stdout(edges, "K_PSTR")
    for name in bound_str_cases:
        assert not _arg_edge(edges, f"bs_{name}.handler", f"bs_{name}.emit"), name
        assert not _env_to_stdout(edges, f"KBS_{name}"), name


class _ProofBudgetExceededError(Exception):
    pass


@not_compared()
def test_alias_chain_is_classified_in_linear_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each level binds its alias twice from the level below. Without a kept
    # answer per name the proof re-walks every level twice: 2**40 paths.
    levels = 40
    budget = 4 * levels
    chain = "".join(
        f"    a{i} = a{i - 1}\n    a{i} = a{i - 1}\n" for i in range(1, levels + 1)
    )
    body = f"    a0 = os.getenv('LABEL')\n{chain}    emit(a{levels}.find(t))\n"
    calls = 0
    original = FlowProcessor._py_binds_str

    def counting(self: FlowProcessor, *args: object) -> bool:
        nonlocal calls
        calls += 1
        if calls > budget:
            raise _ProofBudgetExceededError
        return original(self, *args)

    monkeypatch.setattr(FlowProcessor, "_py_binds_str", counting)
    edges = _run_flow(tmp_path, {"app.py": _handler_src(body)})
    assert calls <= budget
    assert not _arg_edge(edges, "app.handler", "app.emit")
