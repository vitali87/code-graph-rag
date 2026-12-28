"""A method on a Python package construction uses the class it instantiated."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _index(root: Path, caller: str) -> MagicMock:
    package = root / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from .public import Request, Session\nfrom .models import factory\n",
        encoding="utf-8",
    )
    (package / "public.py").write_text(
        "from .models import Request, Session\n", encoding="utf-8"
    )
    (package / "models.py").write_text(
        """class Base:
    def send(self, request): return request

class Session(Base): pass

class Request:
    def __init__(self, *args): pass
    def prepare(self): return PreparedRequest()

class PreparedRequest:
    def prepare(self): return self

def factory() -> PreparedRequest: return PreparedRequest()
""",
        encoding="utf-8",
    )
    (root / "app.py").write_text(caller, encoding="utf-8")
    graph = MagicMock()
    create_and_run_updater(root, graph, skip_if_missing="python")
    return graph


def _edges(graph: MagicMock, kind: str) -> set[tuple[str, str, str]]:
    found = set()
    for edge in get_relationships(graph, kind):
        caller = edge.args[0][2]
        if ".app." not in caller:
            continue
        target = edge.args[2][2]
        if target.endswith(".__init__"):
            continue
        props = edge.args[3] if len(edge.args) > 3 else edge.kwargs["properties"]
        found.add(
            (
                caller.split(".app.")[1],
                target.split(".", 1)[1],
                props[cs.KEY_RESOLUTION],
            )
        )
    return found


def test_inline_reexport_and_dotted_module_use_the_instantiated_class(
    temp_repo: Path,
) -> None:
    graph = _index(
        temp_repo,
        """import pkg
import pkg.models
from pkg import models
import pkg as api

def public(): return pkg.Request().prepare()
def dotted(): return pkg.models.Request().prepare()
def alias(): return api.Request('GET', 'https://example.org/v1.2').prepare()
def nested(x): return pkg.Request(x.url, x.data).prepare()
def inherited(x): return pkg.Session().send(x)
def control(): return models.Request().prepare()
""",
    )
    requests = {"public", "dotted", "alias", "nested", "control"}
    assert _edges(graph, "INSTANTIATES") == {
        (name, "pkg.models.Request", "exact") for name in requests
    } | {("inherited", "pkg.models.Session", "exact")}
    assert _edges(graph, "CALLS") == {
        (name, "pkg.models.Request.prepare", "exact") for name in requests
    } | {("inherited", "pkg.models.Base.send", "exact")}


def test_only_a_class_reached_through_the_actual_import_types_the_call(
    temp_repo: Path,
) -> None:
    graph = _index(
        temp_repo,
        """import pkg
import outside
from pkg import models

def shadow(pkg): return pkg.Request().prepare()
def other(): return outside.Request().prepare()
def rebound(value):
    pkg = value
    return pkg.Request().prepare()
def unknown(): return pkg.Missing("https://example.org").prepare()
def grouped(): return ((pkg.Missing("https://example.org"))).prepare()
def unbound(): return outside.Request("x.y").prepare()
def factory(): return models.factory().prepare()
""",
    )
    assert _edges(graph, "CALLS") == {
        ("factory", "pkg.models.factory", "exact"),
        ("factory", "pkg.models.PreparedRequest.prepare", "exact"),
    }


def test_another_functions_import_does_not_type_the_call(temp_repo: Path) -> None:
    # Review of PR 4221: the import map holds one `api` for the whole file.
    for name in ("first", "second"):
        (temp_repo / f"{name}.py").write_text(
            """class Request:
    def prepare(self): return self
class Store:
    def get(self, key): return key
""",
            encoding="utf-8",
        )
    graph = _index(
        temp_repo,
        """from typing import cast
import first as api
from first import Store

def use(): return api.Request().prepare()
def other():
    import second as api
    from second import Store
    api.Request().prepare()
    return Store
def tested(value):
    if isinstance(value, Store):
        value.get(0)
def converted(value): return cast(api.Store, value).get(0)
def own(value):
    from second import Store
    if isinstance(value, Store):
        value.get(0)
""",
    )
    assert _edges(graph, "CALLS") == {
        ("use", "first.Request.prepare", "exact"),
        ("other", "second.Request.prepare", "exact"),
        ("tested", "first.Store.get", "exact"),
        ("converted", "first.Store.get", "exact"),
        ("own", "second.Store.get", "exact"),
    }
