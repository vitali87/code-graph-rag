"""Client URLs built from constants and concatenation link (issue #2521).

`requests.get(f"{BASE}/users/{uid}")` over a module-level `BASE` recorded
`{BASE}/users/{uid}`, and `requests.post(BASE + "/users")` or
`fetch("/orders/" + id)` recorded `<dynamic>`: both are statically
resolvable, yet neither could link to the endpoint it calls. A literal
prefix plus an expression now renders like the template-literal form does
(`/orders/{id}`), and a module-level string constant folds into the URL.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.endpoints import url_matches_template
from codebase_rag.parsers.io_access.constants import DYNAMIC_TARGET

_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])
_ACCESS_RELS = {
    cs.RelationshipType.READS_FROM.value,
    cs.RelationshipType.WRITES_TO.value,
}


def _accesses(
    tmp_path: Path, files: dict[str, str], language: str, kind: str = "NETWORK"
) -> dict[str, set[tuple[str, str]]]:
    # caller leaf name -> {(relationship, resource identity)} for one kind
    parsers, queries = load_parsers()
    if language not in parsers:
        pytest.skip(f"{language} parser not available")
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    ).run()
    marker = f"resource::{kind}::"
    out: dict[str, set[tuple[str, str]]] = {}
    for call in mock.ensure_relationship_batch.call_args_list:
        rel = str(call.args[1])
        target_qn = call.args[2][2]
        if rel not in _ACCESS_RELS or not target_qn.startswith(marker):
            continue
        caller_qn = str(call.args[0][2])
        # A rootful URL's resource is scoped to the project requesting it
        # (issue #3190); what is folded here is the URL itself.
        scope = f"{caller_qn.split('.', 1)[0]}::"
        identity = target_qn.removeprefix(marker).removeprefix(scope)
        out.setdefault(caller_qn.rsplit(".", 1)[-1], set()).add((rel, identity))
    return out


def _urls(accesses: dict[str, set[tuple[str, str]]], caller: str) -> set[str]:
    return {url for _rel, url in accesses.get(caller, set())}


_ISSUE_CLIENT = (
    "import requests\n\n"
    'BASE = "http://localhost:5000"\n\n\n'
    "def fetch_user(uid):\n"
    '    return requests.get(f"{BASE}/users/{uid}").json()\n\n\n'
    "def make_user():\n"
    '    return requests.post(BASE + "/users", json={})\n'
)

_ISSUE_WEB = (
    "export async function loadOrder(id) {\n"
    "  const r = await fetch(`/orders/${id}`);\n"
    "  return r.json();\n"
    "}\n"
    "export function removeOrder(id) {\n"
    '  return fetch("/orders/" + id, { method: "DELETE" });\n'
    "}\n"
)


def test_python_url_folding(tmp_path: Path) -> None:
    cases = [
        (
            "issue",
            {"client/client.py": _ISSUE_CLIENT},
            "fetch_user",
            {"http://localhost:5000/users/{uid}"},
        ),
        (
            "concat",
            {
                "client.py": (
                    "import requests\n\n\n"
                    "def get_order(order_id):\n"
                    '    return requests.get("/orders/" + str(order_id) + "/items")\n'
                )
            },
            "get_order",
            {"/orders/{str(order_id)}/items"},
        ),
        (
            "kwarg",
            {
                "client.py": (
                    "import requests\n\n"
                    'BASE = "http://orders:8000"\n\n\n'
                    "def ping():\n"
                    '    return requests.get(url=BASE + "/health")\n'
                )
            },
            "ping",
            {"http://orders:8000/health"},
        ),
        (
            "chained",
            {
                "client.py": (
                    "import requests\n\n"
                    'HOST = "http://localhost:5000"\n'
                    'API = HOST + "/api/v1"\n\n\n'
                    "def list_users():\n"
                    '    return requests.get(f"{API}/users")\n'
                )
            },
            "list_users",
            {"http://localhost:5000/api/v1/users"},
        ),
        (
            "plain",
            {
                "client.py": (
                    "import requests\n\n\n"
                    "def health():\n"
                    '    return requests.get("http://svc:8000/health")\n'
                )
            },
            "health",
            {"http://svc:8000/health"},
        ),
        (
            "named_import",
            {
                "settings.py": "TIMEOUT = 5\n",
                "client.py": (
                    "import requests\n"
                    "from settings import TIMEOUT\n\n"
                    'BASE = "http://localhost:5000"\n\n\n'
                    "def get_users():\n"
                    '    return requests.get(BASE + "/users", timeout=TIMEOUT)\n'
                ),
            },
            "get_users",
            {"http://localhost:5000/users"},
        ),
    ]
    for name, files, caller, expected in cases:
        accesses = _accesses(tmp_path / name, files, "python")
        assert _urls(accesses, caller) == expected, name
        if name == "issue":
            assert accesses["make_user"] == {
                (cs.RelationshipType.WRITES_TO.value, "http://localhost:5000/users")
            }


def test_js_and_ts_url_folding(tmp_path: Path) -> None:
    web = _accesses(tmp_path / "web", {"node/web.js": _ISSUE_WEB}, "javascript")
    assert _urls(web, "removeOrder") == {"/orders/{id}"}
    assert _urls(web, "loadOrder") == {"/orders/{id}"}

    const_js = _accesses(
        tmp_path / "const_js",
        {
            "web.js": (
                'const API = "http://orders:3000";\n'
                "export function loadOrder(id) {\n"
                "  return fetch(`${API}/orders/${id}`);\n"
                "}\n"
                "export function cancel(id) {\n"
                '  return fetch(API + "/orders/" + id + "/cancel", { method: "POST" });\n'
                "}\n"
            )
        },
        "javascript",
    )
    assert _urls(const_js, "loadOrder") == {"http://orders:3000/orders/{id}"}
    assert _urls(const_js, "cancel") == {"http://orders:3000/orders/{id}/cancel"}

    ts = _accesses(
        tmp_path / "ts",
        {
            "web.ts": (
                'export const API: string = "http://orders:3000";\n'
                "export async function list(): Promise<Response> {\n"
                '  return fetch(API + "/orders");\n'
                "}\n"
            )
        },
        "typescript",
    )
    assert _urls(ts, "list") == {"http://orders:3000/orders"}

    for name, src in (
        (
            "let_binding",
            'let API = "http://orders:3000";\n'
            'export function list() {\n  return fetch(API + "/orders");\n}\n',
        ),
        (
            "shadowed_param",
            'const API = "http://orders:3000";\n'
            "export function list(API) {\n  return fetch(`${API}/orders`);\n}\n",
        ),
    ):
        acc = _accesses(tmp_path / name, {"web.js": src}, "javascript")
        assert _urls(acc, "list") == {"{API}/orders"}, name


def test_unresolved_and_non_url_expressions_do_not_fold(tmp_path: Path) -> None:
    param_acc = _accesses(
        tmp_path / "param",
        {
            "client.py": (
                "import requests\n\n\n"
                "def get_users(base):\n"
                '    return requests.get(base + "/users")\n'
            )
        },
        "python",
    )
    param_urls = _urls(param_acc, "get_users")
    assert param_urls == {"{base}/users"}
    assert not any(url_matches_template(url, "/users") for url in param_urls)

    shadowed = _accesses(
        tmp_path / "shadow",
        {
            "client.py": (
                "import requests\n\n"
                'BASE = "http://localhost:5000"\n\n\n'
                "def get_users(BASE):\n"
                '    return requests.get(BASE + "/users")\n\n\n'
                "def get_orders():\n"
                '    BASE = "http://orders:9000"\n'
                '    return requests.get(f"{BASE}/orders")\n'
            )
        },
        "python",
    )
    assert _urls(shadowed, "get_users") == {"{BASE}/users"}
    assert _urls(shadowed, "get_orders") == {"{BASE}/orders"}

    rebound = _accesses(
        tmp_path / "rebound",
        {
            "client.py": (
                "import requests\n\n"
                'BASE = "http://localhost:5000"\n'
                'BASE = "http://localhost:6000"\n\n\n'
                "def get_users():\n"
                '    return requests.get(BASE + "/users")\n'
            )
        },
        "python",
    )
    assert _urls(rebound, "get_users") == {"{BASE}/users"}

    for idx, client in enumerate(
        (
            "import requests\nfrom settings import *\n\n\n"
            'def get_users():\n    return requests.get(BASE + "/users")\n\n\n'
            'get_users()\nBASE = "/other"\n',
            'import requests\n\nBASE = "/other"\n'
            "try:\n    from settings import *\nexcept ImportError:\n    pass\n\n\n"
            'def get_users():\n    return requests.get(BASE + "/users")\n',
        )
    ):
        acc = _accesses(
            tmp_path / f"star_{idx}",
            {"settings.py": 'BASE = "/imported"\n', "client.py": client},
            "python",
        )
        assert _urls(acc, "get_users") == {"{BASE}/users"}, idx

    conv = _accesses(
        tmp_path / "conv",
        {
            "client.py": (
                'import requests\n\nBASE = "http://localhost:5000"\n\n\n'
                'def debug():\n    return requests.get(f"{BASE!r}/users")\n'
            )
        },
        "python",
    )
    assert _urls(conv, "debug") == {"{BASE!r}/users"}

    dyn = _accesses(
        tmp_path / "dyn",
        {
            "client.py": (
                "import requests\n\n\n"
                "def get(base, path):\n    return requests.get(base + path)\n"
            )
        },
        "python",
    )
    assert _urls(dyn, "get") == {DYNAMIC_TARGET}

    file_acc = _accesses(
        tmp_path / "file",
        {
            "loader.py": (
                'DATA = "/var/data"\n\n\n'
                'def load():\n    with open(DATA + "/seed.json") as fh:\n'
                "        return fh.read()\n"
            )
        },
        "python",
        kind="FILE",
    )
    assert _urls(file_acc, "load") == {DYNAMIC_TARGET}
