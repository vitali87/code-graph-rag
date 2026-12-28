"""Missing calls and callable arguments on Jinja's Environment.from_string."""

from pathlib import Path

import pytest

from codebase_rag.editing.rename import rename
from codebase_rag.tests.test_database_schema import _build, _db

_JINJA = {
    "environment.py": """import typing as t
from functools import lru_cache
_T = t.TypeVar("_T", bound="Environment")

@lru_cache(maxsize=10)
def factory(cls: type[_T], *args: t.Any) -> _T:
    env = cls(*args)
    env.shared = True
    return env

class Environment:
    def from_string(self, source, template_class=None): pass

class Template:
    environment_class: type[Environment] = Environment

    def __new__(cls, source):
        env = factory(cls.environment_class, None)
        return env.from_string(source, template_class=cls)
""",
    "test_ext.py": """from environment import Environment
import pytest
i18n_env = Environment()

class TestExample:
    def test_uses(self):
        i18n_env.from_string("hi")
        pytest.raises(Exception, i18n_env.from_string, "foo")

def test_top():
    pytest.raises(Exception, i18n_env.from_string, "foo")

def test_local():
    local = Environment()
    pytest.raises(Exception, local.from_string, "foo")
""",
}


def test_factory_and_passed_method_have_sites_for_rename(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "", _JINJA)
        report = rename(
            root,
            db.fetch_all,
            "app",
            "app.environment.Environment.from_string",
            "from_source",
            dry_run=True,
            allow_unique_heuristic=True,
        )
        assert {(s.path, s.line) for s in report.sites} == {
            ("environment.py", 12),
            ("environment.py", 19),
            ("test_ext.py", 7),
            ("test_ext.py", 8),
            ("test_ext.py", 11),
            ("test_ext.py", 15),
        }
        assert not report.unplanned


@pytest.mark.parametrize(
    ("extra", "parameter"),
    [
        ("", "i18n_env"),
        ("i18n_env = external()", ""),
        ("if flag:\n    i18n_env = external()", ""),
        ("del i18n_env", ""),
        ("", ""),
    ],
)
def test_an_unproved_receiver_is_not_a_callback(
    tmp_path: Path,
    extra: str,
    parameter: str,
) -> None:
    assignment = (
        "i18n_env = Environment()" if extra or parameter else "i18n_env = external()"
    )
    source = f"""from environment import Environment
{assignment}
{extra}
def run({parameter}):
    register(i18n_env.from_string)
"""
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", {**_JINJA, "test_ext.py": source})
        assert not db.fetch_all(
            "MATCH (a)-[:REFERENCES]->(b) WHERE b.name='from_string' RETURN a.name AS name"
        )


@pytest.mark.parametrize(
    "binding",
    [
        '_T = t.TypeVar("_T")',
        '_T = t.TypeVar("_T", bound="External")',
        '_T = unrelated.TypeVar("_T", bound="Environment")',
        '_T = t.TypeVar("_T", bound="Environment")\n_T = external()',
    ],
)
def test_an_unproved_return_does_not_bind_a_receiver(
    tmp_path: Path, binding: str
) -> None:
    source = _JINJA["environment.py"].replace(
        '_T = t.TypeVar("_T", bound="Environment")', binding
    )
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", {"environment.py": source})
        assert not db.fetch_all(
            "MATCH (a)-[:CALLS]->(b) WHERE b.name='from_string' RETURN a.name AS name"
        )


@pytest.mark.parametrize(
    ("original", "shadow"),
    [
        ("import typing as t", "from . import typing as t"),
        ("def factory(", "def factory[_T]("),
    ],
)
def test_type_variables_must_be_unshadowed_typing_exports(
    tmp_path: Path, original: str, shadow: str
) -> None:
    source = _JINJA["environment.py"].replace(original, shadow)
    with _db(tmp_path) as db:
        _build(tmp_path / "app", db, "app", "", {"environment.py": source})
        assert not db.fetch_all(
            "MATCH (a)-[:CALLS]->(b) WHERE b.name='from_string' RETURN a.name AS name"
        )
