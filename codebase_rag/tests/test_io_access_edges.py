from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

READS_FROM = cs.RelationshipType.READS_FROM.value
WRITES_TO = cs.RelationshipType.WRITES_TO.value
_CAPTURE_IO = resolve_capture([cs.CaptureGroup.IO.value])


def _run_io(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if "python" not in parsers:
        pytest.skip("python parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=_CAPTURE_IO,
    ).run()
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) in (READS_FROM, WRITES_TO)
    }


def _has(rels: set[tuple[str, str, str]], caller: str, rel: str, resource: str) -> bool:
    return any(a.endswith(caller) and r == rel and b == resource for a, r, b in rels)


def test_direct_sinks_open_requests_env_stdout_and_plain(tmp_path: Path) -> None:
    files = {
        "m.py": (
            "import os\nimport requests\n\n"
            "def load(): open('config.yaml')\n"
            "def save_w(): open('out.txt', 'w')\n"
            "def save_dyn(path): open(path, 'w')\n"
            "def save_kw(): open('kw.txt', mode='w')\n"
            "def save_allkw(): open(file='allkw.txt', mode='w')\n"
            "def fetch(url): requests.get(url)\n"
            "def cfg(): os.getenv('HOME')\n"
            "def show(x): print(x)\n"
            "def helper(): return 1\n"
            "def plain(): helper()\n"
        )
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "m.load", READS_FROM, "resource::FILE::config.yaml")
    assert _has(rels, "m.save_w", WRITES_TO, "resource::FILE::out.txt")
    assert _has(rels, "m.save_dyn", WRITES_TO, "resource::FILE::<dynamic>")
    assert _has(rels, "m.save_kw", WRITES_TO, "resource::FILE::kw.txt")
    assert _has(rels, "m.save_allkw", WRITES_TO, "resource::FILE::allkw.txt")
    assert _has(rels, "m.fetch", READS_FROM, "resource::NETWORK::<dynamic>")
    assert _has(rels, "m.cfg", READS_FROM, "resource::ENV::HOME")
    assert _has(rels, "m.show", WRITES_TO, "resource::STDOUT::<dynamic>")
    assert not any(a.endswith("m.plain") for a, _, _ in rels)


def test_handle_bindings_rebind_ordering_and_sql_refinement(tmp_path: Path) -> None:
    files = {
        "m.py": (
            "import sqlite3\n\n"
            "def file_w(data):\n    f = open('a.txt', 'w')\n    f.write(data)\n"
            "def with_db():\n    with sqlite3.connect('w.sqlite') as c:\n        c.execute('INSERT INTO t VALUES (1)')\n"
            "def use_before():\n    c.execute('INSERT INTO t VALUES (1)')\n    c = sqlite3.connect('early.db')\n"
            "def rebind():\n    c = sqlite3.connect('first.db')\n    c = sqlite3.connect('second.db')\n    c.execute('INSERT INTO t VALUES (1)')\n"
            "def sel():\n    c = sqlite3.connect('sel.db')\n    c.execute('SELECT * FROM t')\n"
            "def ins():\n    c = sqlite3.connect('ins.db')\n    c.execute('INSERT INTO t VALUES (1)')\n"
            "def tx():\n    c = sqlite3.connect('tx.db')\n    c.execute('COMMIT')\n"
        )
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "m.file_w", WRITES_TO, "resource::FILE::a.txt")
    assert _has(rels, "m.with_db", WRITES_TO, "resource::DATABASE::w.sqlite")
    assert not _has(rels, "m.use_before", WRITES_TO, "resource::DATABASE::early.db")
    assert _has(rels, "m.rebind", WRITES_TO, "resource::DATABASE::second.db")
    assert not _has(rels, "m.rebind", WRITES_TO, "resource::DATABASE::first.db")
    assert _has(rels, "m.sel", READS_FROM, "resource::DATABASE::sel.db")
    assert _has(rels, "m.ins", WRITES_TO, "resource::DATABASE::ins.db")
    assert _has(rels, "m.tx", WRITES_TO, "resource::DATABASE::tx.db")
    assert not _has(rels, "m.tx", READS_FROM, "resource::DATABASE::tx.db")


def test_write_only_capture_drops_dangling_read_resource(tmp_path: Path) -> None:
    capture = resolve_capture(
        [cs.CAPTURE_TOKEN_NONE, f"{cs.CAPTURE_ADD_PREFIX}{WRITES_TO}"]
    )
    parsers, queries = load_parsers()
    if "python" not in parsers:
        pytest.skip("python parser not available")
    (tmp_path / "m.py").write_text(
        "import os\n\ndef cfg():\n    os.getenv('HOME')\n", encoding="utf-8"
    )
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        capture=capture,
    ).run()
    node_qns = {
        c.args[1].get(cs.KEY_QUALIFIED_NAME)
        for c in mock.ensure_node_batch.call_args_list
        if len(c.args) >= 2
    }
    assert "resource::ENV::HOME" not in node_qns


def test_scope_attribution_nested_module_default_and_decorator(tmp_path: Path) -> None:
    files = {
        "m.py": (
            "import os\n\n"
            "def deco(v): return lambda fn: fn\n"
            "def outer():\n    def inner():\n        os.getenv('K_NEST')\n"
            "def load():\n    os.getenv('K_BODY')\n"
            "def with_def(x=os.getenv('K_DEF')):\n    pass\n"
            "@deco(os.getenv('K_DECO'))\ndef decorated():\n    pass\n"
        )
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "m.outer.inner", READS_FROM, "resource::ENV::K_NEST")
    assert not _has(rels, "m.outer", READS_FROM, "resource::ENV::K_NEST")
    assert _has(rels, "m.load", READS_FROM, "resource::ENV::K_BODY")
    assert not _has(rels, ".m", READS_FROM, "resource::ENV::K_BODY")
    assert _has(rels, ".m", READS_FROM, "resource::ENV::K_DEF")
    assert not _has(rels, "m.with_def", READS_FROM, "resource::ENV::K_DEF")
    assert _has(rels, ".m", READS_FROM, "resource::ENV::K_DECO")
    assert not _has(rels, "m.decorated", READS_FROM, "resource::ENV::K_DECO")


def test_cross_scope_handles_self_attr_module_enclosing_reexport_and_shadowing(
    tmp_path: Path,
) -> None:
    files = {
        "cls.py": (
            "import sqlite3\n\n"
            "class DB:\n"
            "    def __init__(self): self.conn = sqlite3.connect('app.db')\n"
            "    def run(self, sql): self.conn.execute(sql)\n"
            "class Log:\n"
            "    def __init__(self, p): self.f = open(p, 'w')\n"
            "    def emit(self, msg): self.f.write(msg)\n"
        ),
        "mod_handle.py": (
            "import sqlite3\nconn = sqlite3.connect('mod.db')\n"
            "def run(): conn.executemany('INSERT INTO t VALUES (?)', [])\n"
            "def shadow(sql):\n    conn.execute(sql)\n    conn = sqlite3.connect('local.db')\n    conn.execute(sql)\n"
            "def outer(p):\n    f = open(p, 'w')\n    def inner(): f.write('x')\n"
        ),
        "pkg/__init__.py": "",
        "pkg/utils.py": "import sqlite3  # noqa: F401\n",
        "pkg/db.py": (
            "from .utils import sqlite3\n"
            "def run(sql): conn = sqlite3.connect('reexp.db'); conn.execute(sql)\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "cls.DB.run", READS_FROM, "resource::DATABASE::app.db")
    assert _has(rels, "cls.DB.run", WRITES_TO, "resource::DATABASE::app.db")
    assert not _has(rels, "cls.DB.__init__", READS_FROM, "resource::DATABASE::app.db")
    assert _has(rels, "cls.Log.emit", WRITES_TO, "resource::FILE::<dynamic>")
    assert _has(rels, "mod_handle.run", WRITES_TO, "resource::DATABASE::mod.db")
    assert not _has(rels, "mod_handle.shadow", READS_FROM, "resource::DATABASE::mod.db")
    assert not _has(rels, "mod_handle.shadow", WRITES_TO, "resource::DATABASE::mod.db")
    assert _has(rels, "mod_handle.shadow", READS_FROM, "resource::DATABASE::local.db")
    assert _has(rels, "mod_handle.outer.inner", WRITES_TO, "resource::FILE::<dynamic>")
    assert _has(rels, "pkg.db.run", READS_FROM, "resource::DATABASE::reexp.db")
    assert _has(rels, "pkg.db.run", WRITES_TO, "resource::DATABASE::reexp.db")


def test_fstring_and_escape_resource_identities(tmp_path: Path) -> None:
    files = {
        "m.py": (
            "import requests\n\n"
            "def fetch(user_id): requests.get(f'http://user-service:8000/users/{user_id}')\n"
            "def dyn(url, uid): requests.get(f'{url}{uid}')\n"
            'def esc(): open("logs\\nightly.txt")\n'
            "def slash(o, l): requests.get(f'http://svc:8000/users/{o/l}')\n"
        )
    }
    rels = _run_io(tmp_path, files)
    assert _has(
        rels,
        "m.fetch",
        READS_FROM,
        "resource::NETWORK::http://user-service:8000/users/{user_id}",
    )
    assert not _has(
        rels,
        "m.fetch",
        READS_FROM,
        "resource::NETWORK::http://user-service:8000/users/",
    )
    assert _has(rels, "m.dyn", READS_FROM, "resource::NETWORK::<dynamic>")
    assert _has(rels, "m.esc", READS_FROM, "resource::FILE::logs\\nightly.txt")
    assert _has(
        rels, "m.slash", READS_FROM, "resource::NETWORK::http://svc:8000/users/{*}"
    )


def test_python_os_environ_subscript_reads_writes_and_globals(tmp_path: Path) -> None:
    files = {
        "m.py": (
            "import os\nclass Fake:\n    environ = {'TOKEN': 'x'}\n\n"
            "def rd(): return os.environ['R_TOK']\n"
            "def wr(v): os.environ['W_TOK'] = v\n"
            "def aug(v): os.environ['A_TOK'] += v\n"
            "k = 'X'\ndef dyn(): return os.environ[k]\n"
            "def g_pre():\n    global os\n    print(os.environ['GP_TOK'])\n    os = Fake()\n"
            "def g_rhs():\n    global os\n    os = os.environ['GR_TOK']\n"
        ),
        "ali.py": "import os as o\ndef rd(): return o.environ['ALI_TOK']\n",
    }
    rels = _run_io(tmp_path, files)
    assert _has(rels, "m.rd", READS_FROM, "resource::ENV::R_TOK")
    assert not _has(rels, "m.rd", WRITES_TO, "resource::ENV::R_TOK")
    assert _has(rels, "m.wr", WRITES_TO, "resource::ENV::W_TOK")
    assert not _has(rels, "m.wr", READS_FROM, "resource::ENV::W_TOK")
    assert _has(rels, "m.aug", READS_FROM, "resource::ENV::A_TOK")
    assert _has(rels, "m.aug", WRITES_TO, "resource::ENV::A_TOK")
    assert _has(rels, "m.dyn", READS_FROM, "resource::ENV::<dynamic>")
    assert _has(rels, "m.g_pre", READS_FROM, "resource::ENV::GP_TOK")
    assert _has(rels, "m.g_rhs", READS_FROM, "resource::ENV::GR_TOK")
    assert _has(rels, "ali.rd", READS_FROM, "resource::ENV::ALI_TOK")


def test_python_os_environ_subscript_shadowing_controls(tmp_path: Path) -> None:
    files = {
        "unrel.py": "import config\ndef leak(): return config['T1']\n",
        "unimp.py": "def leak(): return os.environ['T2']\n",
        "g_rebind.py": (
            "import os\nclass Fake:\n    environ = {'T3': 'x'}\n"
            "def leak():\n    global os\n    os = Fake()\n    return os.environ['T3']\n"
        ),
        "aug_sh.py": "import os\ndef leak(v):\n    os += v\n    return os.environ['T4']\n",
        "wal_sh.py": "import os\ndef leak():\n    (os := source())\n    return os.environ['T5']\n",
        "loc_sh.py": (
            "import os\nclass Fake:\n    environ = {'T6': 'x'}\n"
            "def leak():\n    os = Fake()\n    return os.environ['T6']\n"
        ),
    }
    rels = _run_io(tmp_path, files)
    assert not any("resource::ENV::" in b for _, _, b in rels), rels
