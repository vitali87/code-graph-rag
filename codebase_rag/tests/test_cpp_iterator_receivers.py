from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

# `Rule` has a `get_name` too, so a call names `Field` only by its receiver.
_TYPES = """
class Type { public: bool is_void() { return true; } };
class Field {
 public:
  int get_name() { return 1; }
  Type* get_type() { return type_; }
  Type* type_;
};
class Rule { public: int get_name() { return 2; } };
typedef std::vector<Field*> Fields;
class Struct {
 public:
  const std::vector<Field*>& members() { return members_; }
  std::vector<Field*> members_;
};
"""


def _calls(root: Path, body: str, types: str = _TYPES) -> set[tuple[str, str]]:
    """The calls of the function `use` that `body` defines, with how sure."""
    root.mkdir()
    (root / "s.cc").write_text(types + body, encoding="utf-8")
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor)
    return {
        (
            str(call.args[2][2]).removeprefix(f"{root.name}.s."),
            call.kwargs["properties"][cs.KEY_RESOLUTION],
        )
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
        if call.args[0][2] == f"{root.name}.s.use"
    }


@pytest.mark.parametrize(
    "body",
    [
        "void use(std::vector<Field*>& f) {"
        " std::vector<Field*>::iterator it = f.begin(); (*it)->get_name(); }",
        "void use(std::vector<Field*>& f) {"
        " std::vector<Field*>::const_iterator it;"
        " for (it = f.begin(); it != f.end(); ++it) { (*it)->get_name(); } }",
        "using std::vector; void use(vector<Field*>& f) {"
        " vector<Field*>::const_iterator it = f.begin(); (*it)->get_name(); }",
        "void use(Fields& f) {"
        " Fields::const_iterator it = f.begin(); (*it)->get_name(); }",
        "void use(std::vector<Field*>& f) {"
        " for (auto it = f.begin(); it != f.end(); ++it) { (*it)->get_name(); } }",
        "void use(std::vector<Field>& f) {"
        " std::vector<Field>::iterator it = f.begin(); it->get_name(); }",
        "void use(std::vector<Field>& f) {"
        " std::vector<Field>::iterator it = f.begin(); (*it).get_name(); }",
        "void use(std::map<int, Field*>& f) {"
        " std::map<int, Field*>::iterator it = f.find(1);"
        " it->second->get_name(); }",
        "using std::map; void use(map<int, Field*>& f) {"
        " auto it = f.find(1); it->second->get_name(); }",
        "void use(std::map<int, Field*>& f) {"
        " for (auto& entry : f) { entry.second->get_name(); } }",
        "using namespace std; void use(vector<Field*>& f) {"
        " for (auto* one : f) { one->get_name(); } }",
        "void use(std::pair<int, Field*> f) { f.second->get_name(); }",
    ],
)
def test_an_iterator_gives_the_element_of_its_container(
    tmp_path: Path, body: str
) -> None:
    assert _calls(tmp_path / "p", body) == {("Field.get_name", cs.EdgeResolution.EXACT)}


def test_a_chain_goes_on_through_the_element(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path / "p",
        "void use(Struct* s) { auto it = s->members().begin();"
        " (*it)->get_type()->is_void(); }",
    )

    assert calls == {
        ("Struct.members", cs.EdgeResolution.EXACT),
        ("Field.get_type", cs.EdgeResolution.EXACT),
        ("Type.is_void", cs.EdgeResolution.EXACT),
    }


def test_the_first_of_a_map_entry_is_not_its_second(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path / "p",
        "void use(std::map<Rule*, Field*>& f) {"
        " std::map<Rule*, Field*>::iterator it = f.begin();"
        " it->first->get_name(); }",
    )

    assert ("Field.get_name", cs.EdgeResolution.EXACT) not in calls


def test_a_class_of_the_project_named_like_a_container_is_its_own(
    tmp_path: Path,
) -> None:
    own = """
template <class T>
class vector {
 public:
  T* begin() { return first_; }
  T* first_;
};
"""
    calls = _calls(
        tmp_path / "p",
        "void use(vector<Field>& f) { f.begin(); }",
        _TYPES + own,
    )

    assert calls == {("vector.begin", cs.EdgeResolution.EXACT)}


def test_an_iterator_of_an_unknown_container_leaves_a_guess(tmp_path: Path) -> None:
    # `get_type` has one owner in the project, so the call may still name it.
    calls = _calls(
        tmp_path / "p",
        "void use(folly::fbvector<Field*>& f) {"
        " folly::fbvector<Field*>::iterator it = f.begin(); (*it)->get_type(); }",
    )

    assert calls == {("Field.get_type", cs.EdgeResolution.HEURISTIC)}


def test_a_container_of_a_nested_type_holds_the_one_of_its_class(
    tmp_path: Path,
) -> None:
    # `Source` alone names the class of the namespace, but not inside `Stack`.
    root = tmp_path / "p"
    root.mkdir()
    (root / "s.cc").write_text(
        """
struct Source { int hash() { return 1; } };
class Stack {
 public:
  void loop() { for (auto const& s : sources_) { s.second.hash(); } }
  void walk() {
    std::map<int, Source>::iterator it = sources_.begin();
    it->second.hash();
  }
 private:
  struct Source { int hash() { return 2; } };
  std::map<int, Source> sources_;
};
""",
        encoding="utf-8",
    )
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor)

    calls = {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }

    assert calls == {
        ("p.s.Stack.loop", "p.s.Stack.Source.hash"),
        ("p.s.Stack.walk", "p.s.Stack.Source.hash"),
    }


def test_a_container_in_one_nested_class_holds_another_defined_outside(
    tmp_path: Path,
) -> None:
    # The header only declares `Pool::Task`. Its members are in the source file.
    root = tmp_path / "p"
    root.mkdir()
    (root / "pool.h").write_text(
        """
namespace work {
class Pool {
 public:
  class Task;
  class Worker;
};
}
""",
        encoding="utf-8",
    )
    (root / "pool.cc").write_text(
        """
#include "pool.h"
namespace work {
class Pool::Task { public: void run() {} };
class Pool::Worker {
 public:
  void drain() {
    std::shared_ptr<Pool::Task> task;
    task->run();
  }
};
}
""",
        encoding="utf-8",
    )
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor)

    calls = {
        (call.args[0][2], call.args[2][2])
        for call in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }

    assert calls == {("p.pool.work.Pool::Worker.drain", "p.pool.work.Pool::Task.run")}
