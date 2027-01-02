"""`with X() as v` / `async with` and `v = mod.Class()` type `v` (issue #2558).

Two of the most common ways to obtain an object in Python never gave the
variable a type: the `as` target of a with statement (the type pass only
looked at assignments and `for` targets), and a class constructed through a
module attribute (`pkg.Client()`, `pkg._client.Client()`), whose dotted text
was stored raw and never resolved through the import map or the package's
re-exports. A method call on such a variable then got no edge, or fell to the
name-only fallback, which bound `client.send()` to the free function
`pkg._api.send` in another module.

The with target takes the type `X.__enter__` (`__aenter__` for `async with`)
gives it: its declared return type, or what its `return` statements return,
where `return self` and `-> Self` mean the class being entered (a subclass
that inherits the method included). Only when no indexed class in X's bases
defines the method (X is external, or inherits it from an unindexed base such
as `contextlib.AbstractContextManager`, whose `__enter__` returns `self`) is
the target typed as X itself. An `__enter__` that returns something the pass
cannot read leaves the target untyped rather than guessing X.

Some assertions read the type map directly: the fallback can pick the right
method by coincidence, which would let an edge-level check pass either way.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "proj"
CLIENT = f"{PROJECT}.pkg._client.Client"
ASYNC_CLIENT = f"{PROJECT}.pkg._client.AsyncClient"
API_SEND = f"{PROJECT}.pkg._api.send"

# The issue's package: `Client` is defined in a private module and
# re-exported by the package, next to a same-named free function `send`.
PKG = {
    "pkg/__init__.py": (
        "from ._client import Client, AsyncClient\nfrom ._api import send\n"
    ),
    "pkg/_client.py": (
        "class Client:\n"
        '    def __enter__(self) -> "Client":\n'
        "        return self\n"
        "    def __exit__(self, *exc: object) -> None:\n"
        "        pass\n"
        "    def send(self, request: str) -> str:\n"
        "        return request\n"
        "\n"
        "class AsyncClient:\n"
        '    async def __aenter__(self) -> "AsyncClient":\n'
        "        return self\n"
        "    async def __aexit__(self, *exc: object) -> None:\n"
        "        pass\n"
        "    async def send(self, request: str) -> str:\n"
        "        return request\n"
    ),
    "pkg/_api.py": "def send(request: str) -> str:\n    return request\n",
}

# Context managers whose `__enter__` says different things about the value
# it hands to the `as` target.
MANAGERS = (
    "import contextlib\n"
    "\n"
    "class Session:\n"
    "    def send(self) -> int:\n"
    "        return 1\n"
    "    def fork(self) -> Other:\n"
    "        return Other()\n"
    "    def pool(self) -> Pool:\n"
    "        return Pool()\n"
    "\n"
    "class Pool:\n"
    "    def __enter__(self) -> Session:\n"
    "        return Session()\n"
    "    def __exit__(self, *exc: object) -> None:\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 2\n"
    "\n"
    "class Factory:\n"
    "    def __enter__(self):\n"
    "        return Session()\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 3\n"
    "\n"
    "class Base:\n"
    "    def __enter__(self):\n"
    "        return self\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 4\n"
    "\n"
    "class Sub(Base):\n"
    "    def send(self) -> int:\n"
    "        return 5\n"
    "\n"
    "def make_sub() -> Sub:\n"
    "    return Sub()\n"
    "\n"
    "def make_pool() -> Pool:\n"
    "    return Pool()\n"
    "\n"
    "class SelfBase:\n"
    '    def __enter__(self) -> "Self":\n'
    "        return self\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "\n"
    "class SelfSub(SelfBase):\n"
    "    def send(self) -> int:\n"
    "        return 6\n"
    "\n"
    "class Managed(contextlib.AbstractContextManager):\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 7\n"
    "\n"
    "class Holder:\n"
    "    def __init__(self, conn):\n"
    "        self._conn = conn\n"
    "    def __enter__(self):\n"
    "        return self._conn\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 8\n"
    "\n"
    "class Silent:\n"
    "    def __enter__(self) -> None:\n"
    "        pass\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 9\n"
    "\n"
    "class Pair:\n"
    "    def __enter__(self):\n"
    "        return self\n"
    "    def __exit__(self, *exc):\n"
    "        pass\n"
    "    def send(self) -> int:\n"
    "        return 10\n"
    "\n"
    "class Other:\n"
    "    def send(self) -> int:\n"
    "        return 11\n"
    "\n"
    "class Reader:\n"
    "    def read(self) -> str:\n"
    '        return ""\n'
)

LOCAL_PKG_CLASS = (
    "class pkg:\n"
    "    class Client:\n"
    "        def send(self, request):\n"
    "            return request\n"
)


def _build(tmp_path: Path, source: str, managers: bool) -> GraphUpdater:
    files = {**PKG, "app.py": source}
    if managers:
        files["managers.py"] = MANAGERS
    return _indexed(tmp_path, files)


def _indexed(tmp_path: Path, files: dict[str, str]) -> GraphUpdater:
    repo = tmp_path / PROJECT
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=_StatefulIngestor(), repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    return updater


def _app_calls(ingestor: _StatefulIngestor) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for edge in ingestor.keyed_edges:
        _src_label, src, rel, _dst_label, dst, _site = edge
        if rel != cs.RelationshipType.CALLS or not str(src).startswith(
            f"{PROJECT}.app."
        ):
            continue
        resolution = ingestor.edge_props.get(edge, {}).get(cs.KEY_RESOLUTION)
        found.setdefault(str(src).rsplit(".", 1)[-1], {})[str(dst)] = str(resolution)
    return found


def _functions(node: Node) -> Iterator[Node]:
    for child in node.children:
        if child.type == cs.TS_PY_FUNCTION_DEFINITION:
            yield child
        yield from _functions(child)


def _analyze(
    tmp_path: Path, source: str, *, managers: bool = True
) -> tuple[dict[str, dict[str, str]], Callable[[str], dict[str, str]]]:
    """Index `source` once and return (app_calls, local_types_for_function)."""
    updater = _build(tmp_path, source, managers=managers)
    ingestor = updater.ingestor
    assert isinstance(ingestor, _StatefulIngestor)
    parsers, _ = load_parsers()
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference

    def types_of(function: str) -> dict[str, str]:
        node = next(
            candidate
            for candidate in _functions(tree.root_node)
            if (candidate.child_by_field_name("name").text or b"").decode() == function
        )
        return engine.build_local_variable_type_map(node, f"{PROJECT}.app")

    return _app_calls(ingestor), types_of


EXACT = str(cs.EdgeResolution.EXACT)


# --- the issue's table ---------------------------------------------------------


def test_with_and_module_attribute_construction_bind_exact_methods(
    tmp_path: Path,
) -> None:
    # Direct imported class in `with`.
    calls, _ = _analyze(
        tmp_path / "imported",
        "from pkg import Client\n\n"
        "def use():\n"
        "    with Client() as client:\n"
        '        client.send("b")\n',
        managers=False,
    )
    assert calls["use"].get(f"{CLIENT}.send") == EXACT
    assert API_SEND not in calls["use"]

    # Module attribute `with`, `async with`, local aliased import, and re-export ctor.
    calls, types_of = _analyze(
        tmp_path / "mod_attr",
        "import pkg\n\n"
        "def with_mod_attr():\n"
        "    with pkg.Client() as client:\n"
        '        client.send("a")\n\n'
        "async def async_with_mod_attr():\n"
        "    async with pkg.AsyncClient() as client:\n"
        '        await client.send("d")\n\n'
        "def with_local_alias():\n"
        "    from pkg._client import Client as C\n"
        "    with C() as client:\n"
        '        client.send("g")\n\n'
        "def ctor_reexport():\n"
        "    client = pkg.Client()\n"
        "    client.send('c')\n",
        managers=False,
    )
    for caller in ("with_mod_attr", "with_local_alias", "ctor_reexport"):
        assert calls[caller].get(f"{CLIENT}.send") == EXACT, caller
        assert API_SEND not in calls[caller], caller
    assert calls["async_with_mod_attr"].get(f"{ASYNC_CLIENT}.send") == EXACT
    assert API_SEND not in calls["async_with_mod_attr"]
    assert types_of("ctor_reexport")["client"] == CLIENT

    # `import pkg._client` records `pkg -> proj.pkg._client`, repeating the tail.
    calls, _ = _analyze(
        tmp_path / "defining_mod",
        "import pkg, pkg._client\n\n"
        "def via_defining_module():\n"
        "    client = pkg._client.Client()\n"
        "    client.send('i')\n\n"
        "def via_reexport():\n"
        "    client = pkg.Client()\n"
        "    client.send('h')\n",
        managers=False,
    )
    for caller in ("via_defining_module", "via_reexport"):
        assert calls[caller].get(f"{CLIENT}.send") == EXACT, caller
        assert API_SEND not in calls[caller], caller


# --- what `__enter__` returns decides ------------------------------------------


def test_enter_return_types_inheritance_and_parenthesised_with(
    tmp_path: Path,
) -> None:
    calls, types_of = _analyze(
        tmp_path,
        "from managers import Factory, Managed, Pool, SelfSub, Sub\n\n"
        "def enter_annotated():\n"
        "    with Pool() as session:\n"
        "        session.send()\n\n"
        "def enter_constructed():\n"
        "    with Factory() as session:\n"
        "        session.send()\n\n"
        "def inherited_self_return():\n"
        "    with Sub() as sub:\n"
        "        sub.send()\n\n"
        "def inherited_self_annotated():\n"
        "    with SelfSub() as sub:\n"
        "        sub.send()\n\n"
        "def unindexed_base():\n"
        "    with Managed() as managed:\n"
        "        managed.send()\n\n"
        "def parenthesised_with():\n"
        "    with (Pool() as session, Sub() as sub):\n"
        "        session.send()\n"
        "        sub.send()\n\n"
        "def only_aliased_item():\n"
        "    with Pool(), Sub() as v:\n"
        "        v.send()\n",
    )
    assert calls["enter_annotated"].get(f"{PROJECT}.managers.Session.send") == EXACT
    assert f"{PROJECT}.managers.Pool.send" not in calls["enter_annotated"]
    assert types_of("enter_constructed")["session"] == f"{PROJECT}.managers.Session"
    assert calls["inherited_self_return"].get(f"{PROJECT}.managers.Sub.send") == EXACT
    assert f"{PROJECT}.managers.Base.send" not in calls["inherited_self_return"]
    assert (
        calls["inherited_self_annotated"].get(f"{PROJECT}.managers.SelfSub.send")
        == EXACT
    )
    assert calls["unindexed_base"].get(f"{PROJECT}.managers.Managed.send") == EXACT
    assert types_of("parenthesised_with")["session"] == f"{PROJECT}.managers.Session"
    assert types_of("parenthesised_with")["sub"] == "Sub"
    assert types_of("only_aliased_item")["v"] == "Sub"


def test_late_typed_factory_managers_and_retry_chains(tmp_path: Path) -> None:
    calls, types_of = _analyze(
        tmp_path,
        "from managers import Other, Pool, Reader, Sub, make_pool, make_sub\n\n"
        "def factory_manager():\n"
        "    sub = make_sub()\n"
        "    with sub as entered:\n"
        "        entered.send()\n\n"
        "def local_from_target():\n"
        "    with Pool() as session:\n"
        "        forked = session.fork()\n"
        "    forked.send()\n\n"
        "def local_from_late_target():\n"
        "    pool = make_pool()\n"
        "    with pool as session:\n"
        "        forked = session.fork()\n"
        "    forked.send()\n\n"
        "def chain_of_late_targets():\n"
        "    pool = make_pool()\n"
        "    with pool as first:\n"
        "        again = first.pool()\n"
        "    with again as second:\n"
        "        forked = second.fork()\n"
        "    forked.send()\n\n"
        "def does_not_retype_already_typed():\n"
        "    pool = make_pool()\n"
        "    with pool as session:\n"
        "        forked = Reader()\n"
        "    forked.read()\n\n"
        "def retry_skips_pre_rebind_read(session):\n"
        "    forked = session.fork()\n"
        "    pool = make_pool()\n"
        "    with pool as session:\n"
        "        later = session.fork()\n"
        "    forked.send()\n\n"
        "def with_after_assignment_takes_over():\n"
        "    v = Other()\n"
        "    with Sub() as v:\n"
        "        v.send()\n",
    )
    assert types_of("factory_manager")["entered"] == f"{PROJECT}.managers.Sub"
    assert types_of("local_from_target")["forked"] == f"{PROJECT}.managers.Other"

    late = types_of("local_from_late_target")
    assert late["session"] == f"{PROJECT}.managers.Session"
    assert late["forked"] == f"{PROJECT}.managers.Other"
    assert calls["local_from_late_target"].get(f"{PROJECT}.managers.Other.send") == (
        EXACT
    )

    chain = types_of("chain_of_late_targets")
    assert chain["second"] == f"{PROJECT}.managers.Session"
    assert chain["forked"] == f"{PROJECT}.managers.Other"

    keep = types_of("does_not_retype_already_typed")
    assert keep["session"] == f"{PROJECT}.managers.Session"
    assert keep["forked"] == "Reader"

    pre = types_of("retry_skips_pre_rebind_read")
    assert pre["session"] == f"{PROJECT}.managers.Session"
    assert pre["later"] == f"{PROJECT}.managers.Other"
    assert "forked" not in pre

    assert types_of("with_after_assignment_takes_over")["v"] == "Sub"


# --- negatives: what must stay as it was -----------------------------------------


def test_external_untyped_destructuring_rebind_and_nested_with_negatives(
    tmp_path: Path,
) -> None:
    calls, types_of = _analyze(
        tmp_path,
        "import pandas as pd\n"
        "from managers import Holder, Other, Pair, Reader, Silent, Sub\n\n"
        "def external_with(path):\n"
        "    with pd.ExcelWriter(path) as writer:\n"
        "        writer.send()\n\n"
        "def external_ctor(rows):\n"
        "    df = pd.DataFrame(rows)\n\n"
        "def open_target(path):\n"
        "    with open(path) as f:\n"
        "        return f.read()\n\n"
        "def unreadable_enter(raw):\n"
        "    with Holder(raw) as conn:\n"
        "        conn.send()\n\n"
        "def none_enter():\n"
        "    with Silent() as nothing:\n"
        "        nothing.send()\n\n"
        "def destructuring():\n"
        "    with Pair() as (first, second):\n"
        "        first.send()\n\n"
        "def rebound_later():\n"
        "    with Sub() as v:\n"
        "        pass\n"
        "    v = Other()\n"
        "    v.send()\n\n"
        "def outer(v):\n"
        "    def inner():\n"
        "        with Sub() as v:\n"
        "            v.send()\n"
        "    v.send()\n",
    )
    assert not any(
        callee.endswith(".send") for callee in calls.get("external_with", {})
    )
    assert types_of("external_ctor")["df"] == "pd.DataFrame"
    assert "f" not in types_of("open_target")
    assert calls.get("open_target", {}).get(f"{PROJECT}.managers.Reader.read") != EXACT
    assert "conn" not in types_of("unreadable_enter")
    assert "nothing" not in types_of("none_enter")
    assert "first" not in types_of("destructuring")
    assert "second" not in types_of("destructuring")
    assert types_of("rebound_later")["v"] == "Other"
    assert calls["rebound_later"].get(f"{PROJECT}.managers.Other.send") == EXACT
    assert f"{PROJECT}.managers.Sub.send" not in calls["rebound_later"]
    assert "v" not in types_of("outer")


# --- self.attr and local shadowing of imported module ----------------------------


def test_self_attribute_and_local_shadowing_of_imported_module(
    tmp_path: Path,
) -> None:
    calls, types_of = _analyze(
        tmp_path,
        "import pkg\n\n"
        "class ServiceImport:\n"
        "    def __init__(self):\n"
        "        self.client = pkg.Client()\n"
        "    def run_import(self):\n"
        "        self.client.send('x')\n\n"
        "class ServiceParam:\n"
        "    def __init__(self, pkg):\n"
        "        self.client = pkg.Client()\n"
        "    def run_param(self):\n"
        "        self.client.send('x')\n\n"
        "class ServiceLocal:\n"
        "    def run_local(self, factory):\n"
        "        pkg = factory()\n"
        "        self.client = pkg.Client()\n"
        "        self.client.send('x')\n\n"
        "def local_param(pkg):\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n\n"
        "def local_shadow(make):\n"
        "    pkg = make()\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n\n"
        "def with_param(pkg):\n"
        "    with pkg.Client() as client:\n"
        "        client.send('x')\n\n"
        "def cond_param(pkg, flag):\n"
        "    client = pkg.Client() if flag else pkg.Client()\n"
        "    client.send('x')\n\n"
        "def unshadowed():\n"
        "    client = pkg.Client()\n"
        "    client.send('y')\n",
        managers=False,
    )
    assert calls["run_import"].get(f"{CLIENT}.send") == EXACT
    assert API_SEND not in calls["run_import"]
    assert calls["unshadowed"].get(f"{CLIENT}.send") == EXACT
    assert API_SEND not in calls["unshadowed"]

    for shadowed_fn in (
        "run_param",
        "run_local",
        "local_param",
        "local_shadow",
        "with_param",
        "cond_param",
    ):
        assert f"{CLIENT}.send" not in calls.get(shadowed_fn, {}), shadowed_fn

    assert types_of("run_local")["self.client"] == "pkg.Client"
    assert types_of("local_param")["client"] == "pkg.Client"
    assert types_of("local_shadow")["client"] == "pkg.Client"


# --- module class vs import precedence & TYPE_CHECKING guards --------------------


def test_module_class_vs_import_precedence_and_local_reimport(
    tmp_path: Path,
) -> None:
    # Module class defined after `import pkg` wins for both assignment and `with`.
    calls, types_of = _analyze(
        tmp_path / "class_after_import",
        "import pkg\n\n" + LOCAL_PKG_CLASS + "\n"
        "def use():\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n",
        managers=False,
    )
    assert types_of("use")["client"] == f"{PROJECT}.app.pkg.Client"
    assert calls["use"].get(f"{PROJECT}.app.pkg.Client.send") == EXACT
    assert f"{CLIENT}.send" not in calls["use"]

    calls, _ = _analyze(
        tmp_path / "with_after_import",
        "import pkg\n\n"
        "class pkg:\n"
        "    class Client:\n"
        "        def __enter__(self):\n"
        "            return self\n"
        "        def __exit__(self, *exc):\n"
        "            pass\n"
        "        def send(self, request):\n"
        "            return request\n\n"
        "def use():\n"
        "    with pkg.Client() as client:\n"
        "        client.send('x')\n",
        managers=False,
    )
    assert calls["use"].get(f"{PROJECT}.app.pkg.Client.send") == EXACT
    assert f"{CLIENT}.send" not in calls["use"]

    # Local re-import inside `use` reaches the package; sibling `other` sees local class.
    calls, types_of = _analyze(
        tmp_path / "local_reimport",
        "import pkg\n\n" + LOCAL_PKG_CLASS + "\n"
        "def use():\n"
        "    import pkg\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n\n"
        "def other():\n"
        "    client = pkg.Client()\n"
        "    client.send('y')\n",
        managers=False,
    )
    assert types_of("use")["client"] == CLIENT
    assert calls["use"].get(f"{CLIENT}.send") == EXACT
    assert f"{PROJECT}.app.pkg.Client.send" not in calls["use"]
    assert calls["other"].get(f"{PROJECT}.app.pkg.Client.send") == EXACT

    # An import after a module class of that name wins.
    calls, types_of = _analyze(
        tmp_path / "import_after_class",
        LOCAL_PKG_CLASS + "\n"
        "import pkg\n\n"
        "def use():\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n",
        managers=False,
    )
    assert types_of("use")["client"] == CLIENT
    assert calls["use"].get(f"{CLIENT}.send") == EXACT


def _guarded_pkg_class(guard: str) -> str:
    return (
        "import pkg\n"
        "import typing\n"
        "from typing import TYPE_CHECKING\n\n"
        f"if {guard}:\n"
        "    class pkg:\n"
        "        class Client:\n"
        "            def send(self, request):\n"
        "                return request\n\n"
        "def use():\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n"
    )


def test_type_checking_guards_on_shadowing_module_class(tmp_path: Path) -> None:
    # Type-checking-only branches never run, so the import wins.
    for case_id, guard in (
        ("bare_tc", "TYPE_CHECKING"),
        ("qualified_tc", "typing.TYPE_CHECKING"),
    ):
        calls, types_of = _analyze(
            tmp_path / case_id, _guarded_pkg_class(guard), managers=False
        )
        assert types_of("use")["client"] == CLIENT, case_id
        assert calls["use"].get(f"{CLIENT}.send") == EXACT, case_id
        assert f"{PROJECT}.app.pkg.Client.send" not in calls["use"], case_id

    # Negated TYPE_CHECKING guards and `else:` branches run at runtime, so local wins.
    for case_id, guard in (
        ("not_qualified", "not typing.TYPE_CHECKING"),
        ("not_bare", "not TYPE_CHECKING"),
    ):
        calls, types_of = _analyze(
            tmp_path / case_id, _guarded_pkg_class(guard), managers=False
        )
        assert types_of("use")["client"] == f"{PROJECT}.app.pkg.Client", case_id
        assert calls["use"].get(f"{PROJECT}.app.pkg.Client.send") == EXACT, case_id
        assert f"{CLIENT}.send" not in calls["use"], case_id

    _, types_of = _analyze(
        tmp_path / "else_branch",
        "import pkg\n"
        "import typing\n\n"
        "if typing.TYPE_CHECKING:\n"
        "    pass\n"
        "else:\n"
        "    class pkg:\n"
        "        class Client:\n"
        "            def send(self, request):\n"
        "                return request\n\n"
        "def use():\n"
        "    client = pkg.Client()\n"
        "    client.send('x')\n",
        managers=False,
    )
    assert types_of("use")["client"] == f"{PROJECT}.app.pkg.Client"


# --- incremental: the entered type is read from another file ----------------------


def test_reingesting_only_the_caller_types_the_target_like_a_clean_index(
    tmp_path: Path,
) -> None:
    # A fresh updater re-parses app.py alone; `Pool.__enter__` lives in
    # managers.py, which it does not re-parse, and must still decide the type.
    updater = _build(tmp_path, "def use():\n    return 1\n", managers=True)
    store = updater.ingestor
    assert isinstance(store, _StatefulIngestor)
    (tmp_path / PROJECT / "app.py").write_text(
        "from managers import Pool\n\n"
        "def use():\n"
        "    with Pool() as session:\n"
        "        session.send()\n",
        encoding="utf-8",
    )
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=store,
        repo_path=tmp_path / PROJECT,
        parsers=parsers,
        queries=queries,
    ).reingest(["app.py"])
    store.flush_all()

    # `send` is typed through Pool.__enter__'s return; entering Pool also
    # calls its own __enter__ and __exit__, as a clean index records them.
    assert _app_calls(store)["use"] == {
        f"{PROJECT}.managers.Session.send": EXACT,
        f"{PROJECT}.managers.Pool.__enter__": EXACT,
        f"{PROJECT}.managers.Pool.__exit__": EXACT,
    }


def test_package_constructor_after_function_local_import(tmp_path: Path) -> None:
    calls, types_of = _analyze(
        tmp_path,
        "def shadow(pkg):\n"
        "    client = pkg.Client()\n"
        "    client.send('request')\n"
        "def package_only():\n"
        "    import pkg\n"
        "    client = pkg.Client()\n"
        "    client.send('request')\n\n"
        "def with_submodule():\n"
        "    import pkg\n"
        "    import pkg._api\n"
        "    client = pkg.Client()\n"
        "    client.send('request')\n",
        managers=False,
    )
    assert types_of("shadow")["client"] == "pkg.Client"
    assert f"{CLIENT}.send" not in calls.get("shadow", {})
    for name in ("package_only", "with_submodule"):
        assert types_of(name)["client"] == CLIENT
        assert calls[name].get(f"{CLIENT}.send") == EXACT
        assert API_SEND not in calls[name]


def test_local_package_import_stays_shadowed_under_unrelated_alias(
    tmp_path: Path,
) -> None:
    # Codex P2 / Greptile P1, PR #4032: an unrelated alias whose qualified name
    # contains `pkg` as an interior segment (`import vendor.pkg.impl as pkg`)
    # must not be accepted as a re-import for a caller that wrote `import pkg`.
    repo = tmp_path / PROJECT
    files = {
        **PKG,
        "vendor/__init__.py": "",
        "vendor/pkg/__init__.py": "",
        "vendor/pkg/impl.py": (
            "class Client:\n"
            "    def send(self, request: str) -> str:\n"
            "        return request\n"
        ),
        "app.py": (
            "def use():\n"
            "    import pkg\n"
            "    client = pkg.Client()\n"
            "    client.send('request')\n\n"
            "def other():\n"
            "    import vendor.pkg.impl as pkg\n"
            "    return pkg.Client()\n"
        ),
    }
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    ingestor = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    source = files["app.py"]
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    use_node = next(
        n
        for n in _functions(tree.root_node)
        if (n.child_by_field_name("name").text or b"").decode() == "use"
    )
    vendor_client = f"{PROJECT}.vendor.pkg.impl.Client"
    assert "pkg" in engine.shadowed_import_names(use_node, f"{PROJECT}.app")
    assert (
        engine.build_local_variable_type_map(use_node, f"{PROJECT}.app")["client"]
        != vendor_client
    )
    assert f"{vendor_client}.send" not in _app_calls(ingestor).get("use", {})


def test_split_namespace_package_local_dotted_import_keeps_class_type(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4032: when a namespace package spans two source roots
    # (`packages/a/src/common` and `packages/b/src/common`), a local
    # `import common.only_in_b` must derive its package root from the resolved
    # child target rather than re-resolving bare `common` to the first root.
    repo = tmp_path / PROJECT
    files = {
        "packages/a/pyproject.toml": '[project]\nname = "a"\n',
        "packages/a/src/common/only_in_a.py": "VALUE = 1\n",
        "packages/b/pyproject.toml": '[project]\nname = "b"\n',
        "packages/b/src/common/only_in_b.py": (
            "class Client:\n"
            "    def send(self, request: str) -> str:\n"
            "        return request\n"
        ),
        "app.py": (
            "def use():\n"
            "    import common.only_in_b\n"
            "    client = common.only_in_b.Client()\n"
            "    client.send('request')\n"
        ),
    }
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    ingestor = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    source = files["app.py"]
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    use_node = next(
        n
        for n in _functions(tree.root_node)
        if (n.child_by_field_name("name").text or b"").decode() == "use"
    )
    expected_client = f"{PROJECT}.packages.b.src.common.only_in_b.Client"
    assert "common" not in engine.shadowed_import_names(use_node, f"{PROJECT}.app")
    assert (
        engine.build_local_variable_type_map(use_node, f"{PROJECT}.app")["client"]
        == expected_client
    )
    assert _app_calls(ingestor)["use"].get(f"{expected_client}.send") == EXACT


def test_package_root_beats_child_for_constructor_and_unpacked_calls(
    tmp_path: Path,
) -> None:
    # CodeRabbit QUIET Minors, PR #4032: after `import pkg; import pkg.child`,
    # Python binds `pkg` to the package root, so both `pkg.Client()` and
    # `a, b = pkg.make_pair()` must resolve through `pkg` (and its exports)
    # rather than `pkg.child`, while `pkg.child.Client()` still reaches child.
    repo = tmp_path / PROJECT
    files = {
        "pkg/__init__.py": (
            "from .api import Client, make_pair\n__all__ = ['Client', 'make_pair']\n"
        ),
        "pkg/api.py": (
            "class Client:\n"
            "    def send(self) -> str:\n"
            "        return 'api'\n\n"
            "class First:\n"
            "    def ping(self) -> None: pass\n\n"
            "class Second:\n"
            "    def pong(self) -> None: pass\n\n"
            "def make_pair() -> tuple[First, Second]:\n"
            "    return First(), Second()\n"
        ),
        "pkg/child.py": (
            "class Client:\n"
            "    def send(self) -> str:\n"
            "        return 'child'\n\n"
            "class Wrong:\n"
            "    def ping(self) -> None: pass\n\n"
            "def make_pair() -> tuple[Wrong, Wrong]:\n"
            "    return Wrong(), Wrong()\n"
        ),
        "app.py": (
            "def use():\n"
            "    import pkg\n"
            "    import pkg.child\n"
            "    client = pkg.Client()\n"
            "    child_client = pkg.child.Client()\n"
            "    a, b = pkg.make_pair()\n"
            "    client.send()\n"
            "    child_client.send()\n"
            "    a.ping()\n"
            "    b.pong()\n"
        ),
    }
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    ingestor = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=ingestor, repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run(force=True)
    source = files["app.py"]
    tree = parsers[cs.SupportedLanguage.PYTHON].parse(source.encode())
    engine = updater.factory.type_inference.python_type_inference
    use_node = next(
        n
        for n in _functions(tree.root_node)
        if (n.child_by_field_name("name").text or b"").decode() == "use"
    )
    types = engine.build_local_variable_type_map(use_node, f"{PROJECT}.app")
    assert types["client"] == f"{PROJECT}.pkg.api.Client"
    assert types["child_client"] == f"{PROJECT}.pkg.child.Client"
    assert types["a"] == "First"
    assert types["b"] == "Second"
    calls = _app_calls(ingestor)["use"]
    assert calls.get(f"{PROJECT}.pkg.api.Client.send") == EXACT
    assert calls.get(f"{PROJECT}.pkg.child.Client.send") == EXACT
    assert calls.get(f"{PROJECT}.pkg.api.First.ping") == EXACT
    assert calls.get(f"{PROJECT}.pkg.api.Second.pong") == EXACT
    assert f"{PROJECT}.pkg.child.Wrong.ping" not in calls


# --- a manager a package hands on by `import *` ---------------------------------


@pytest.mark.parametrize(
    "use",
    [
        "from tools import opened\n\ndef use():\n    with opened() as held:\n",
        "import tools\n\ndef use():\n    with tools.opened() as held:\n",
    ],
    ids=["imported", "of-the-module"],
)
@pytest.mark.parametrize(
    ("package", "bound"),
    [
        ("from .first import *\nfrom .second import *\n", "second"),
        # `hidden` lists what it exports, and not this.
        ("from .first import *\nfrom .hidden import *\n", "first"),
    ],
    ids=["the-last-one-binds", "one-that-does-not-export-it"],
)
def test_a_star_import_binds_a_context_manager_as_python_does(
    tmp_path: Path, use: str, package: str, bound: str
) -> None:
    module = (
        "from contextlib import contextmanager\n\n"
        "class Held:\n    def send(self):\n        return 1\n\n"
        "@contextmanager\ndef opened():\n    yield Held()\n"
    )
    updater = _indexed(
        tmp_path,
        {
            "tools/__init__.py": package,
            "tools/first.py": module,
            "tools/second.py": module,
            "tools/hidden.py": '__all__ = ["Held"]\n' + module,
            "app.py": f"{use}        held.send()\n",
        },
    )

    assert isinstance(updater.ingestor, _StatefulIngestor)
    called = f"{PROJECT}.tools.{bound}.Held.send"
    assert _app_calls(updater.ingestor)["use"].get(called) == EXACT
