from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_HEADER = """
#pragma once
namespace db {
class Impl {
 public:
  void OnStack();
  void OnHeap();
  void Held();
 private:
  struct Writer;
  class Builder;
  Writer* last_;
};
}
"""
_SOURCE = """
#include "impl.h"
namespace db {
struct Impl::Writer {
  explicit Writer(int m) {}
  void Go() {}
};
class Impl::Builder {
 public:
  Builder(int a, int b) {}
  ~Builder() {}
  void Apply() {}
};
void Impl::OnStack() {
  Builder builder(1, 2);
  builder.Apply();
}
void Impl::OnHeap() {
  auto* w = new Writer(2);
  w->Go();
}
void Impl::Held() {
  last_->Go();
}
}
"""
_IMPL = "impl.h.db.Impl"
_WRITER = "impl.db.Impl::Writer"
_BUILDER = "impl.db.Impl::Builder"


def _edges(
    root: Path, files: dict[str, str], rel_type: cs.RelationshipType
) -> set[tuple[str, str]]:
    root.mkdir(exist_ok=True)
    for name, source in files.items():
        (root / name).write_text(source, encoding="utf-8")
    ingestor = MagicMock()
    create_and_run_updater(root, ingestor)
    prefix = f"{root.name}."
    return {
        (
            str(call.args[0][2]).removeprefix(prefix),
            str(call.args[2][2]).removeprefix(prefix),
        )
        for call in get_relationships(ingestor, rel_type)
    }


def test_construction_names_the_definition_and_not_the_declaration(
    tmp_path: Path,
) -> None:
    built = _edges(
        tmp_path / "p",
        {"impl.h": _HEADER, "impl.cc": _SOURCE},
        cs.RelationshipType.INSTANTIATES,
    )

    assert built == {(f"{_IMPL}.OnStack", _BUILDER), (f"{_IMPL}.OnHeap", _WRITER)}


def test_construction_calls_the_constructor_and_destructor(tmp_path: Path) -> None:
    calls = _edges(
        tmp_path / "p",
        {"impl.h": _HEADER, "impl.cc": _SOURCE},
        cs.RelationshipType.CALLS,
    )

    assert calls == {
        (f"{_IMPL}.OnStack", f"{_BUILDER}.Builder"),
        (f"{_IMPL}.OnStack", f"{_BUILDER}.~Builder"),
        (f"{_IMPL}.OnStack", f"{_BUILDER}.Apply"),
        (f"{_IMPL}.OnHeap", f"{_WRITER}.Writer"),
        (f"{_IMPL}.OnHeap", f"{_WRITER}.Go"),
        (f"{_IMPL}.Held", f"{_WRITER}.Go"),
    }


def test_a_field_of_a_template_reaches_the_node_defined_below_it(
    tmp_path: Path,
) -> None:
    header = """
template <typename Key, class Comparator>
class SkipList {
 private:
  struct Node;
 public:
  class Iterator {
   public:
    void Seek();
   private:
    const SkipList* list_;
    Node* node_;
  };
 private:
  Node* const head_;
};
template <typename Key, class Comparator>
struct SkipList<Key, Comparator>::Node {
  Node* Next(int n) { return 0; }
};
template <typename Key, class Comparator>
inline void SkipList<Key, Comparator>::Iterator::Seek() {
  node_ = list_->head_->Next(0);
}
"""
    calls = _edges(tmp_path / "p", {"skiplist.h": header}, cs.RelationshipType.CALLS)

    assert calls == {
        (
            "skiplist.SkipList.Iterator.Seek",
            "skiplist.SkipList<Key, Comparator>::Node.Next",
        )
    }


def test_a_class_defined_inside_its_outer_one_keeps_its_own_members(
    tmp_path: Path,
) -> None:
    # Another program in the project has an `Impl::Writer` of its own.
    header = """
#pragma once
namespace db {
class Impl {
 public:
  void Write();
 private:
  struct Writer { void Go() {} };
};
}
"""
    source = """
#include "own.h"
namespace db {
void Impl::Write() {
  Writer w;
  w.Go();
}
}
"""
    files = {
        "own.h": header,
        "own.cc": source,
        "impl.h": _HEADER,
        "impl.cc": _SOURCE,
    }

    built = _edges(tmp_path / "a", files, cs.RelationshipType.INSTANTIATES)
    calls = _edges(tmp_path / "b", files, cs.RelationshipType.CALLS)

    assert ("own.h.db.Impl.Write", "own.h.db.Impl.Writer") in built
    assert ("own.h.db.Impl.Write", "own.h.db.Impl.Writer.Go") in calls
    assert ("own.h.db.Impl.Write", _WRITER) not in built
    assert ("own.h.db.Impl.Write", f"{_WRITER}.Go") not in calls


def test_a_declaration_with_two_unseen_definitions_stays_the_target(
    tmp_path: Path,
) -> None:
    # One header, two platforms: nothing in `use.cc` tells which one is built.
    platform = """
#include "impl.h"
namespace db {
struct Impl::Writer { void Go() {} };
}
"""
    user = """
#include "impl.h"
namespace db {
void Impl::Held() { last_->Go(); }
}
"""
    calls = _edges(
        tmp_path / "p",
        {
            "impl.h": _HEADER,
            "posix.cc": platform,
            "windows.cc": platform,
            "use.cc": user,
        },
        cs.RelationshipType.CALLS,
    )

    assert not {target for caller, target in calls if caller == f"{_IMPL}.Held"}


def test_a_new_object_is_of_the_class_the_file_includes(tmp_path: Path) -> None:
    # `DBImpl::Writer` and `log::Writer` both answer to `Writer`.
    log_header = """
#pragma once
namespace db {
namespace log {
class Writer {
 public:
  explicit Writer(int n) {}
};
}
}
"""
    test = """
#include "log_writer.h"
namespace db {
namespace log {
class LogTest {
 public:
  LogTest() : writer_(new Writer(1)) {}
  void Reopen() { writer_ = new Writer(2); }
 private:
  Writer* writer_;
};
}
}
"""
    files = {
        "impl.h": _HEADER,
        "impl.cc": _SOURCE,
        "log_writer.h": log_header,
        "log_test.cc": test,
    }

    built = _edges(tmp_path / "a", files, cs.RelationshipType.INSTANTIATES)
    calls = _edges(tmp_path / "b", files, cs.RelationshipType.CALLS)

    test_class = "log_test.db.log.LogTest"
    writer = "log_writer.db.log.Writer"
    callers = {f"{test_class}.LogTest", f"{test_class}.Reopen"}
    assert {edge for edge in built if edge[0] in callers} == {
        (caller, writer) for caller in callers
    }
    assert {edge for edge in calls if edge[0] in callers} == {
        (caller, f"{writer}.Writer") for caller in callers
    }


def test_an_array_of_pointers_builds_no_object(tmp_path: Path) -> None:
    source = """
class Item {
 public:
  Item() {}
};
class Bag {
 public:
  void Pointers(int n) { Item** all = new Item*[n]; }
  void One() { auto* one = new Item*; }
  void Objects(int n) { Item* all = new Item[n]; }
  void Next() { auto* one = new Item; *seen_ = 3; }
 private:
  int* seen_;
};
"""
    built = _edges(tmp_path / "p", {"bag.cc": source}, cs.RelationshipType.INSTANTIATES)

    assert built == {("bag.Bag.Objects", "bag.Item"), ("bag.Bag.Next", "bag.Item")}
