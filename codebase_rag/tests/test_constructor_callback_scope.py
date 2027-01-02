"""Resolve stored callbacks where arguments are passed to the constructor (#3054)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships
from codebase_rag.tests.test_incremental_interface_skip import PROJECT, _clean, _sync
from codebase_rag.tests.test_incremental_interface_skip import _calls as _snapshot_calls

_JOB = """class Job:
    def __init__(self, fn): self._fn = fn
    def run(self): return self._fn()
"""


def _calls(
    root: Path, store: MagicMock, source: str, other: str = ""
) -> set[tuple[str, str, int, str]]:
    root.mkdir()
    (root / "jobs.py").write_text(_JOB + source, encoding="utf-8")
    if other:
        (root / "other.py").write_text(other, encoding="utf-8")
    create_and_run_updater(root, store, skip_if_missing=cs.SupportedLanguage.PYTHON)
    return {
        (
            edge.args[0][2],
            edge.args[2][2],
            edge.kwargs["properties"][cs.KEY_LINE],
            edge.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for kind in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
        for edge in get_relationships(store, kind)
        if edge.args[0][2] in {"p.jobs.Job.run", "p.jobs.Task.run", "p.jobs.dynamic"}
    }


def test_parameter_and_property_names_never_seed_a_constructor(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _calls(
        tmp_path / "p",
        mock_ingestor,
        """def handler(): pass
def make_job(handler): return Job(handler)
class Task:
    def __init__(self, callback): self._callback = callback
    def run(self): return self._callback()
class Client:
    @property
    def auth(self): return "token"
    def schedule(self, auth): return Task(auth)
    def read(self): return Task(self.auth)
def main():
    return make_job(lambda: 42).run() + Client().schedule(lambda: 7).run()
""",
    )


@pytest.mark.parametrize(
    "body",
    [
        "data = {}\n    return Job(fn=data)",
        "for data in items: Job(data)",
        "return [Job(data) for data in items]",
        "with items as data: Job(data)",
        "return Job(items.data)",
    ],
)
def test_unrelated_names_are_not_callable_field_bindings(
    tmp_path: Path, mock_ingestor: MagicMock, body: str
) -> None:
    assert not _calls(
        tmp_path / "p",
        mock_ingestor,
        f"def data(): pass\ndef build(items):\n    {body}\n",
        """def another_test():
    def data(): yield b'chunk'
    return data
class Payload:
    def data(self): pass
""",
    )


def test_real_targets_flow_through_wrappers_and_inherited_constructors(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p",
        mock_ingestor,
        """class Child(Job): pass
def handler(): pass
def make(handler): return Child(fn=handler)
def wrap(f): return make(f)
def dynamic(obj): return obj._fn()
""",
        """from jobs import wrap

def real(): pass
def run(): return wrap(f=real)
""",
    )
    assert calls == {
        ("p.jobs.Job.run", "p.other.real", 3, "exact"),
        ("p.jobs.dynamic", "p.other.real", 8, "heuristic"),
    }


def test_a_class_named_like_its_imported_base_keeps_its_own_constructor(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    """Its parameters were recorded as those of the class it imports, which
    then kept none of what it is given."""
    calls = _calls(
        tmp_path / "p",
        mock_ingestor,
        "def real(): pass\ndef make(): return Job(real)\n",
        """from jobs import Job

class Job(Job):
    def __init__(self, name): self.name = name
""",
    )
    assert calls == {("p.jobs.Job.run", "p.jobs.real", 3, "exact")}


def test_argument_bindings_include_imports_classes_methods_and_nested_functions(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p",
        mock_ingestor,
        """from other import imported, Factory
class Service:
    def act(self): pass
    def build(self): return Job(self.act)
class Another:
    def act(self): pass
def create(obj: Another): return Job(obj.act)
def build():
    def handler(): pass
    return Job(handler)
def local(): pass
defaults = [Job(local), Job(imported), Job(Factory)]
""",
        """def imported(): pass
class Factory: pass
def unrelated():
    def handler(): pass
    return handler
""",
    )
    assert {target for _, target, _, _ in calls} == {
        "p.jobs.Service.act",
        "p.jobs.Another.act",
        "p.jobs.build.handler",
        "p.jobs.local",
        "p.other.imported",
        "p.other.Factory",
    }
    assert {line for _, _, line, _ in calls} == {3}


def test_rebound_parameter_no_longer_carries_the_callers_function(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _calls(
        tmp_path / "p",
        mock_ingestor,
        """def fn(): pass
def real(): pass
def build(fn):
    fn = {}
    return Job(fn)
job = build(real)
""",
    )


def test_local_json_payload_cannot_select_another_tests_generator(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    assert not _calls(
        tmp_path / "p",
        mock_ingestor,
        """def response():
    data = {"hello": True}
    return Job(fn=data)
""",
        """def test_upload():
    def data(): yield b'chunk'
    return data
""",
    )


def test_subclass_of_reexport_keeps_constructor_callback(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    package = root / "lib"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .model import Job\n", encoding="utf-8")
    (package / "model.py").write_text(_JOB, encoding="utf-8")
    (root / "main.py").write_text(
        """import lib
class Child(lib.Job):
    def execute(self): return self._fn()
def task(): return 1
job = Child(task)
""",
        encoding="utf-8",
    )
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.PYTHON
    )
    assert {
        (edge.args[0][2], edge.kwargs["properties"][cs.KEY_RESOLUTION])
        for edge in get_relationships(mock_ingestor, cs.RelationshipType.CALLS)
        if edge.args[2][2] == "p.main.task"
    } == {("p.lib.model.Job.run", "exact"), ("p.main.Child.execute", "exact")}


def test_incremental_wrapper_argument_change_replaces_the_field_target(
    tmp_path: Path,
) -> None:
    files = {
        "jobs.py": _JOB,
        "factory.py": "from jobs import Job\n\ndef make(fn): return Job(fn)\n",
        "use.py": """from factory import make
def first(): pass
def second(): pass
job = make(first)
""",
    }
    root = tmp_path / PROJECT
    _, synced = _sync(
        root, files, {"use.py": files["use.py"].replace("make(first)", "make(second)")}
    )
    assert _snapshot_calls(synced, "proj.jobs.Job.run") == {"proj.use.second"}
    assert synced == _clean(root)


def test_a_branch_that_replaces_the_callback_keeps_the_callers_function(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        tmp_path / "p",
        mock_ingestor,
        """def real(): pass
def fallback(): pass
def off(): pass
def build(fn, disabled):
    if disabled:
        fn = None
    return Job(fn)
def choose(fn, quiet):
    if quiet:
        fn = off
    return Task(fn)
class Task:
    def __init__(self, callback): self._callback = callback
    def run(self): return self._callback()
build(real, False)
choose(fallback, False)
""",
    )
    assert {(caller, target) for caller, target, _, _ in calls} == {
        ("p.jobs.Job.run", "p.jobs.real"),
        ("p.jobs.Task.run", "p.jobs.fallback"),
        ("p.jobs.Task.run", "p.jobs.off"),
    }


@pytest.mark.parametrize("reader", ["def fire(b):", "def fire(b: Box):"])
def test_incremental_edit_of_the_wiring_and_the_reader_updates_the_field_call(
    tmp_path: Path, reader: str
) -> None:
    fire = f"from box import Box\n{reader}\n    b.cb()\n"
    wire = "from cbs import h1\nfrom box import Box\nb = Box(h1)\n"
    root = tmp_path / PROJECT
    _, synced = _sync(
        root,
        {
            "cbs.py": "def h1(): pass\ndef h2(): pass\n",
            "box.py": "class Box:\n    def __init__(self, cb): self.cb = cb\n",
            "wire.py": wire,
            "fire.py": fire,
        },
        {"wire.py": wire.replace("h1", "h2"), "fire.py": fire + "\n# edited\n"},
    )
    assert _snapshot_calls(synced, "proj.fire.fire") == {"proj.cbs.h2"}
    assert synced == _clean(root)
