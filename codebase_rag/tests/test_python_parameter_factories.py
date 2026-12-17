"""An annotated factory gives its result a type in the annotation's module."""

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.tests.test_python_with_binding_types import CLIENT, _analyze


def test_parameter_calls_type_assignments_and_entered_values(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "factories.py").write_text(
        "import typing as t\nfrom pkg import Client\nBuild = t.Callable[..., Client]\n"
    )
    calls, types = _analyze(
        tmp_path,
        """import typing
from collections.abc import Callable as Factory
from factories import Build as MakeClient
from pkg import Client as RequestClient

class Client:
    def send(self, request): pass

Local = Factory[[int, str], RequestClient]
Ambiguous = typing.Callable[..., Client]
Ambiguous = typing.Callable[..., RequestClient]

def assigned(make: MakeClient):
    c = make()
    c.send("x")

def entered(make: MakeClient):
    with make() as c:
        c.send("x")

def inline(make: typing.Callable[..., "RequestClient"]):
    c = make()
    c.send("x")

def local(make: Local):
    c = make(1, "x")
    c.send("x")

def class_parameter(cls: type[RequestClient]):
    with cls() as c:
        c.send("x")

def rebound(make: MakeClient, other):
    make = other
    c = make()
    c.send("x")

def ambiguous(make: Ambiguous):
    c = make()
    c.send("x")

def ordinary(make: RequestClient):
    c = make()
    c.send("x")

def unrelated(make: custom.Callable[..., RequestClient]):
    c = make()
    c.send("x")
""",
        managers=False,
    )
    for name in ("assigned", "entered", "inline", "local", "class_parameter"):
        assert types(name).get("c") == CLIENT, name
        assert calls[name][f"{CLIENT}.send"] == cs.EdgeResolution.EXACT
        assert "proj.app.Client.send" not in calls[name]
    for name in ("rebound", "unrelated", "ordinary", "ambiguous"):
        assert "c" not in types(name)
        assert f"{CLIENT}.send" not in calls.get(name, {})
