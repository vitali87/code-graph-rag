"""A property call needs an instance of its declaring class (#3053)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_CLIENT = """class Client:
    @property
    def headers(self): return self._headers
    @headers.setter
    def headers(self, value): self._headers = value

class Child(Client): pass
class Envelope:
    def __init__(self, client: Client): self.client = client
"""
_GET = "p.client.Client.headers"
_SET = f"{_GET}@5"


def _headers(root: Path, store: MagicMock, use: str) -> set[tuple[str, str, str]]:
    project = root / "p"
    project.mkdir()
    (project / "client.py").write_text(_CLIENT, encoding="utf-8")
    (project / "use.py").write_text(use, encoding="utf-8")
    create_and_run_updater(project, store, skip_if_missing=cs.SupportedLanguage.PYTHON)
    return {
        (edge.args[0][2], edge.args[2][2], edge.kwargs["properties"][cs.KEY_RESOLUTION])
        for edge in get_relationships(store, cs.RelationshipType.CALLS)
        if ".headers" in edge.args[2][2]
    }


def test_plain_attributes_and_unknowns_do_not_use_a_distant_property(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _headers(
        tmp_path,
        mock_ingestor,
        """class Request:
    def __init__(self, headers): self.headers = headers
    def content_type(self): return self.headers.get('content-type')
def describe(req: Request): return req.headers['host']
def replace():
    r = Request({})
    r.headers = {}
    return r.headers
def unknown(x): return x.headers
""",
    )


def test_parameter_name_alone_and_class_object_are_not_receivers(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _headers(
        tmp_path,
        mock_ingestor,
        """from client import Client
import client
from typing import Type as Meta
def extra(c: Meta[Client]): return c.headers
def untyped(client): return client.headers
def descriptor(): return Client.headers
def qualified(): return client.Client.headers
def class_param(c: type[Client]): return c.headers
class Other(Client):
    headers = None
    def own(self): return self.headers
""",
    )


def test_typed_chains_parentheses_factories_and_inheritance_keep_the_accessor(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _headers(
        tmp_path,
        mock_ingestor,
        """import client
from client import Child, Client, Envelope
def read(c: Client): return c.headers
def write(c: Client): c.headers = {}
def construct(): return Client().headers
def make() -> Client: return Client()
def factory(): return make().headers
def inside(e: Envelope): return e.client.headers
def change(e: Envelope): e.client.headers = {}
def group(c: Client): return (c).headers
def dotted(c: client.Client): return c.headers
def local():
    c = Child()
    return c.headers
class Nested(Child):
    def inherited(self): return self.headers
    def update(self): self.headers += {}
""",
    )
    assert edges == {
        (f"p.use.{caller}", _GET, "exact")
        for caller in (
            "read",
            "construct",
            "factory",
            "inside",
            "group",
            "dotted",
            "local",
            "Nested.inherited",
            "Nested.update",
        )
    } | {
        (f"p.use.{caller}", _SET, "exact")
        for caller in ("write", "change", "Nested.update")
    }


def test_chain_through_a_conditional_field_requires_both_branches_to_agree(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _headers(
        tmp_path,
        mock_ingestor,
        """from client import Client
class Container:
    def __init__(self, flag):
        self.client = Client() if flag else Client()
class Mixed:
    def __init__(self, flag):
        self.client = Client() if flag else object()
class Partial:
    def __init__(self, other, flag):
        self.client = Client() if flag else other
def known(c: Container): return c.client.headers
def mixed(c: Mixed): return c.client.headers
def unknown(c: Partial): return c.client.headers
""",
    )
    assert edges == {("p.use.known", _GET, "exact")}


def test_an_inline_conditional_receiver_keeps_the_accessor(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _headers(
        tmp_path,
        mock_ingestor,
        """from client import Client
def read(flag): return (Client() if flag else Client()).headers
def write(flag, other: Client): (other or Client()).headers = {}
def mixed(flag): return (Client() if flag else object()).headers
""",
    )
    assert edges == {("p.use.read", _GET, "exact"), ("p.use.write", _SET, "exact")}


def test_a_callback_hides_the_factory_it_is_named_after(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    edges = _headers(
        tmp_path,
        mock_ingestor,
        """from client import Client
def make_client(name) -> Client: return Client()
class Own:
    def __init__(self, flag):
        self.client = make_client('a') if flag else make_client('b')
class Given:
    def __init__(self, make_client, flag):
        self.client = make_client('a') if flag else make_client('b')
class Outer:
    def build(self, make_client):
        def fill(flag):
            self.client = make_client('a') if flag else make_client('b')
        fill(True)
def own(c: Own): return c.client.headers
def given(c: Given): return c.client.headers
def outer(c: Outer): return c.client.headers
""",
    )
    assert edges == {("p.use.own", _GET, "exact")}


def test_a_comment_before_self_does_not_hide_the_receiver(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # superset writes `def values_for_column(  # pylint: disable=...`.
    assert _headers(
        tmp_path,
        mock_ingestor,
        """from client import Client
class Wide(Client):
    def read(  # pylint: disable=too-many-arguments
        self,
        limit: int = 1,
    ):
        return self.headers
""",
    ) == {("p.use.Wide.read", _GET, "exact")}


def test_a_result_type_imported_through_another_module_keeps_its_property(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    project = tmp_path / "p"
    project.mkdir()
    (project / "models.py").write_text("from client import Client\n", "utf-8")
    (project / "make.py").write_text(
        "from models import Client\ndef make() -> Client: return build()\n", "utf-8"
    )
    (project / "client.py").write_text(_CLIENT, "utf-8")
    (project / "use.py").write_text(
        "from make import make\ndef use():\n    made = make()\n    return made.headers\n",
        "utf-8",
    )
    create_and_run_updater(
        project, mock_ingestor, skip_if_missing=cs.SupportedLanguage.PYTHON
    )
    assert ("p.use.use", _GET) in {
        (edge.args[0][2], edge.args[2][2])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
    }


def test_a_class_declared_in_the_function_keeps_its_property(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Django's form tests declare the form in the test method.
    assert _headers(
        tmp_path,
        mock_ingestor,
        """from client import Client
class Case:
    def test(self):
        class Own(Client): pass
        own = Own()
        def inner(): return own.headers
        return own.headers
def other(own): return own.headers
""",
    ) >= {("p.use.Case.test", _GET, "exact")}
