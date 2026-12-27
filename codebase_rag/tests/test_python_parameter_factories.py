"""An annotated factory gives its result a type in the annotation's module."""

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.parsers.py.utils import class_object_target, factory_result
from codebase_rag.tests.test_python_with_binding_types import CLIENT, _analyze


def test_a_callable_returns_the_class_but_is_not_a_class_receiver() -> None:
    imports = {"Build": "collections.abc.Callable"}
    annotation = 'Build[[int, str], "pkg.Client"]'
    assert factory_result(annotation, imports) == "pkg.Client"
    assert class_object_target(annotation, imports) is None
    assert factory_result("Build[..., Client | None]", imports) is None
    assert factory_result(annotation, {"Build": "custom.Callable"}) is None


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

def aliased(make: MakeClient, other):
    match other:
        case _ as make:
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
    for name in ("rebound", "aliased", "unrelated", "ordinary", "ambiguous"):
        assert "c" not in types(name)
        assert f"{CLIENT}.send" not in calls.get(name, {})


def test_factory_wrapper_requires_an_import_or_the_builtin() -> None:
    annotation = "Callable[..., Client]"
    assert factory_result(annotation, {}) is None
    assert factory_result(annotation, {"*typing": "typing"}) == "Client"
    assert factory_result(annotation, {"*abc": "collections.abc"}) == "Client"
    assert factory_result("Type[Client]", {"*abc": "collections.abc"}) is None
    assert factory_result("type[Client]", {}) == "Client"


def test_shadowed_wrappers_do_not_manufacture_factory_results(tmp_path: Path) -> None:
    _, types = _analyze(
        tmp_path,
        """from typing import *
from pkg import Client

class Callable: pass
class type: pass

def custom(make: Callable[..., Client]):
    c = make()

def shadow(cls: type[Client]):
    c = cls()
""",
        managers=False,
    )
    assert "c" not in types("custom")
    assert "c" not in types("shadow")


def test_reassigned_factory_wrappers_do_not_type_the_result(tmp_path: Path) -> None:
    _, types = _analyze(
        tmp_path,
        """from typing import Callable
from pkg import Client

class Custom: pass
Callable = Custom
type = Custom

def build(make: Callable[..., Client]):
    c = make()

def construct(cls: type[Client]):
    c = cls()
""",
        managers=False,
    )
    assert "c" not in types("build")
    assert "c" not in types("construct")


def test_conditional_factory_alias(tmp_path: Path) -> None:
    _, types = _analyze(
        tmp_path,
        """from typing import Callable
from pkg import Client
class Other: pass
Build = Callable[..., Client]
if use_other:
    Build = Callable[..., Other]

def build(make: Build):
    c = make()
""",
        managers=False,
    )
    assert "c" not in types("build")


def test_factory_replaced_in_pattern(tmp_path: Path) -> None:
    _, types = _analyze(
        tmp_path,
        """from typing import Callable
from pkg import Client

def build(make: Callable[..., Client], obj):
    match obj:
        case _ as make:
            c = make()
""",
        managers=False,
    )
    assert "c" not in types("build")


def test_an_enclosing_scope_hides_a_module_factory_alias(tmp_path: Path) -> None:
    _, types = _analyze(
        tmp_path,
        """from typing import Callable
from pkg import Client
class Other: pass
Build = Callable[..., Client]

def outer():
    Build = Callable[..., Other]
    def hidden(make: Build):
        c = make()

def outer_without_alias():
    def visible(make: Build):
        c = make()
""",
        managers=False,
    )
    assert "c" not in types("hidden")
    assert types("visible").get("c") == CLIENT
