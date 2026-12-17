# An out-of-line C++ member definition (`int Writer::AddRecord() {}` inside
# `namespace ns { namespace log {`) bound to the first registered class whose
# qn merely ENDED with `.Writer`: a class nested in another class
# (`ns::Impl::Writer`, private to db/impl.cc) took all of log_writer.cc's
# bodies, and renaming db/impl.* to db/zimpl.* moved them back, because
# log_writer.cc is parsed before its header and impl.cc before it (issue
# #3137). The class is now looked up as C++ does, from the definition's
# namespace outward, and anything less certain waits for the full registry.


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp import out_of_line
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.types_defs import CppClassLookup

SKIPLIST_H = """#pragma once

namespace leveldb {

template <typename Key, class Comparator>
class SkipList {
 public:
  class Iterator {
   public:
    explicit Iterator(const SkipList* list);
    bool Valid() const;

   private:
    const SkipList* list_;
  };
};

template <typename Key, class Comparator>
inline SkipList<Key, Comparator>::Iterator::Iterator(const SkipList* list) {
  list_ = list;
}

template <typename Key, class Comparator>
inline bool SkipList<Key, Comparator>::Iterator::Valid() const {
  return list_ != nullptr;
}

}  // namespace leveldb
"""


ITERATOR_CC = """namespace leveldb {

Iterator::Iterator() { cleanup_ = 0; }

Iterator::~Iterator() {}

}  // namespace leveldb
"""


class _Graph:
    def __init__(self, mock_ingestor: MagicMock) -> None:
        self.methods: dict[tuple[str, int], str] = {}
        self.class_paths: dict[str, str] = {}
        for call in mock_ingestor.ensure_node_batch.call_args_list:
            label, props = str(call.args[0]), call.args[1]
            qn, path = props.get(cs.KEY_QUALIFIED_NAME), props.get(cs.KEY_PATH)
            if qn is None or path is None:
                continue
            if label == cs.NodeLabel.METHOD.value:
                self.methods[(path, props[cs.KEY_START_LINE])] = qn
            elif label == cs.NodeLabel.CLASS.value:
                self.class_paths[qn] = path
        self.owners = {
            str(call.args[2][2]): str(call.args[0][2])
            for call in get_relationships(
                mock_ingestor, cs.RelationshipType.DEFINES_METHOD.value
            )
        }
        self.calls = {
            (str(call.args[0][2]), str(call.args[2][2]))
            for call in get_relationships(
                mock_ingestor, cs.RelationshipType.CALLS.value
            )
        }

    def owner_path(self, path: str, line: int) -> str | None:
        owner = self.owners.get(self.methods[(path, line)])
        return None if owner is None else self.class_paths.get(owner)


def test_a_bare_qualifier_never_joins_a_nested_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # No top-level `Iterator` exists, only SkipList's nested one: the
    # namespace-scope `Iterator::Iterator()` names a class this repo does not
    # declare (leveldb's is an export-macro class, #2840), so it stays
    # unattached rather than joining SkipList::Iterator.
    (temp_repo / "db").mkdir()
    (temp_repo / "table").mkdir()
    (temp_repo / "db" / "skiplist.h").write_text(SKIPLIST_H)
    (temp_repo / "table" / "iterator.cc").write_text(ITERATOR_CC)
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    for line in (3, 5):
        qn = graph.methods[("table/iterator.cc", line)]
        assert qn not in graph.owners, (qn, graph.owners)
    module_children = {
        str(call.args[2][2])
        for call in get_relationships(mock_ingestor, cs.RelationshipType.DEFINES.value)
        if str(call.args[0][0]) == cs.NodeLabel.MODULE.value
    }
    assert graph.methods[("table/iterator.cc", 3)] in module_children


def test_a_qualifier_through_a_template_still_reaches_its_nested_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `SkipList<Key, Comparator>::Iterator::Valid` names the nested class
    # through its template; reading it as a bare `Iterator::` would orphan it.
    (temp_repo / "db").mkdir()
    (temp_repo / "db" / "skiplist.h").write_text(SKIPLIST_H)
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    for line in (18, 19, 23, 24):
        qn = graph.methods[("db/skiplist.h", line)]
        assert graph.owners.get(qn, "").endswith(".SkipList.Iterator"), (
            qn,
            graph.owners,
        )


def test_a_class_private_to_another_source_file_is_no_candidate(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # leveldb's util/comparator.cc defines leveldb::Comparator's destructor;
    # db/skiplist_test.cc declares a test-only `leveldb::Comparator` of its
    # own, at the same path but in another translation unit, where no other
    # file can define its members.
    (temp_repo / "include").mkdir()
    (temp_repo / "util").mkdir()
    (temp_repo / "db").mkdir()
    (temp_repo / "include" / "comparator.h").write_text(
        "#pragma once\nnamespace leveldb {\nclass Comparator {\n public:\n"
        "  virtual ~Comparator();\n  virtual int Compare(int a, int b) const = 0;\n"
        "};\n}  // namespace leveldb\n"
    )
    (temp_repo / "util" / "comparator.cc").write_text(
        '#include "include/comparator.h"\nnamespace leveldb {\n'
        "Comparator::~Comparator() = default;\n}  // namespace leveldb\n"
    )
    (temp_repo / "db" / "skiplist_test.cc").write_text(
        "namespace leveldb {\nstruct Comparator {\n"
        "  int operator()(int a, int b) const { return a - b; }\n"
        "};\n}  // namespace leveldb\n"
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    assert graph.owner_path("util/comparator.cc", 3) == "include/comparator.h"


def test_an_alias_in_scope_reaches_the_nested_class_it_names(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The header sorts first, so the class is registered when the definition
    # is parsed and binds at once; `Inner` is the alias, not a bare lookup.
    (temp_repo / "a").mkdir()
    (temp_repo / "b").mkdir()
    (temp_repo / "a" / "outer.h").write_text(
        "#pragma once\nnamespace lib {\nclass Outer {\n public:\n  class Inner;\n};\n"
        "class Outer::Inner {\n public:\n  bool run();\n};\n}  // namespace lib\n"
    )
    (temp_repo / "b" / "inner.cc").write_text(
        '#include "a/outer.h"\nnamespace lib {\nusing Inner = Outer::Inner;\n'
        "bool Inner::run() { return true; }\n}  // namespace lib\n"
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    qn = graph.methods[("b/inner.cc", 4)]
    assert graph.owners.get(qn, "").endswith("Inner"), (qn, graph.owners)
    assert graph.owner_path("b/inner.cc", 4) == "a/outer.h"


def test_a_using_directive_still_reaches_a_namespace_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "a").mkdir()
    (temp_repo / "b").mkdir()
    (temp_repo / "a" / "widget.h").write_text(
        "#pragma once\nnamespace lib {\nclass Widget {\n public:\n  void draw();\n"
        "};\n}  // namespace lib\n"
    )
    (temp_repo / "b" / "widget.cc").write_text(
        '#include "a/widget.h"\nusing namespace lib;\nvoid Widget::draw() {}\n'
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    assert graph.owner_path("b/widget.cc", 3) == "a/widget.h"


def test_a_destructor_of_a_nested_class_joins_that_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "reader.h").write_text(
        "#pragma once\nnamespace log {\nclass Reader {\n public:\n"
        "  class Reporter {\n   public:\n    virtual ~Reporter();\n  };\n};\n"
        "}  // namespace log\n"
    )
    (temp_repo / "reader.cc").write_text(
        '#include "reader.h"\nnamespace log {\n'
        "Reader::Reporter::~Reporter() = default;\n}  // namespace log\n"
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    qn = graph.methods[("reader.cc", 3)]
    assert graph.owners.get(qn, "").endswith(".log.Reader.Reporter"), (
        qn,
        graph.owners,
    )


def test_an_anchored_qualifier_follows_a_global_alias(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "lib.h").write_text(
        "#pragma once\nnamespace lib {\nclass Owner {\n public:\n  void run();\n"
        "};\n}  // namespace lib\n"
    )
    (temp_repo / "use.cc").write_text(
        '#include "lib.h"\nusing Alias = lib::Owner;\nvoid ::Alias::run() {}\n'
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)

    assert graph.owner_path("use.cc", 3) == "lib.h", graph.owners


@pytest.fixture(scope="module")
def cpp_parser():
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.CPP not in parsers:
        pytest.skip("cpp parser not available")
    return parsers[cs.SupportedLanguage.CPP]


def test_scope_candidates_walk_out_to_the_global_namespace() -> None:
    assert out_of_line.scope_candidates(CppClassLookup("W", "ns.log")) == [
        "ns.log.W",
        "ns.W",
        "W",
    ]
