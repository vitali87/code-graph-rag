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
from codebase_rag.capture import resolve_capture
from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp import out_of_line
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.types_defs import CppClassLookup
from evals.cgr_graph import _StatefulIngestor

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


@pytest.mark.parametrize("alias", ["Inner", "PublicInner"])
@pytest.mark.parametrize("source", ["a.cc", "z.cc"])
def test_included_alias_beats_an_outer_class(
    temp_repo: Path, mock_ingestor: MagicMock, alias: str, source: str
) -> None:
    (temp_repo / "inc").mkdir()
    (temp_repo / "inc" / "outer.h").write_text(
        '#pragma once\n#include "public.h"\n'
        f"struct {alias} {{ void run(); }};\n"
        "namespace lib { struct Outer { struct Inner { void run(); }; }; }\n"
    )
    (temp_repo / "inc" / "public.h").write_text(
        '#ifndef PUBLIC_H\n#define PUBLIC_H\n#include "outer.h"\n'
        f"namespace lib {{ using {alias} = Outer::Inner; }}\n#endif\n"
    )
    (temp_repo / "api.h").write_text('#include "inc/public.h"\n')
    (temp_repo / source).write_text(
        f'#include "api.h"\nnamespace lib {{ void {alias}::run() {{}} }}\n'
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)
    qn = graph.methods[(source, 2)]
    assert graph.owners[qn].endswith(".lib.Outer.Inner")
    assert graph.owner_path(source, 2) == "inc/outer.h"


@pytest.mark.parametrize("include", ["", '#if 0\n#include "outer.h"\n#endif\n'])
def test_an_invisible_header_cannot_publish_a_nested_class(
    temp_repo: Path, mock_ingestor: MagicMock, include: str
) -> None:
    (temp_repo / "outer.h").write_text(
        "struct Outer { struct Inner { void run(); }; };\nusing Inner = Outer::Inner;\n"
    )
    (temp_repo / "use.cc").write_text(
        f'{include}void Inner::run() {{}}\n#include "outer.h"\n'
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)
    assert graph.owner_path("use.cc", include.count("\n") + 1) is None


@pytest.mark.parametrize(
    ("aliases", "expected"),
    [
        (
            "using Alias = right::Owner;\n#if 0\nusing Alias = wrong::Owner;\n#endif",
            "right",
        ),
        (
            "#if (0)\nusing Alias = wrong::Owner;\n#elif 1\nusing Alias = right::Owner;\n"
            "#else\nusing Alias = wrong::Owner;\n#endif",
            "right",
        ),
        (
            "#if FLAG\nusing Alias = right::Owner;\n#else\nusing Alias = wrong::Owner;\n#endif",
            None,
        ),
        (
            "#ifdef FLAG\nusing Alias = right::Owner;\n#else\nusing Alias = right::Owner;\n#endif",
            "right",
        ),
        ("namespace right { using A = Owner; }\nusing Alias = right::A;", "right"),
        (
            "using A = right::Owner;\nnamespace api {\n#if FLAG\nusing A = ::wrong::Owner;\n"
            "#endif\nusing Public = A;\n}\nusing Alias = api::Public;",
            None,
        ),
        (
            "using A = ::right::Owner;\nnamespace api {\n#if FLAG\nusing A = ::right::Owner;\n"
            "#endif\nusing Public = A;\n}\nusing Alias = api::Public;",
            "right",
        ),
        (
            "using A = wrong::Owner;\nnamespace api {\nusing A = ::right::Owner;\n"
            "using Public = A;\n}\nusing Alias = api::Public;",
            "right",
        ),
    ],
)
def test_lookup_follows_namespace_alias_targets_and_possible_branches(
    temp_repo: Path, mock_ingestor: MagicMock, aliases: str, expected: str | None
) -> None:
    (temp_repo / "owners.h").write_text(
        "namespace right { struct Owner { void run(); }; }\n"
        "namespace wrong { struct Owner { void run(); }; }\n"
    )
    (temp_repo / "use.cc").write_text(
        f'#include "owners.h"\n{aliases}\nvoid Alias::run() {{}}\n'
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)
    qn = graph.methods[("use.cc", 3 + aliases.count("\n"))]
    if expected is None:
        assert qn not in graph.owners
    else:
        assert graph.owners[qn].endswith(f".{expected}.Owner")


@pytest.mark.parametrize("known", [True, False])
def test_lambda_parent_is_the_enclosing_definition_span(
    temp_repo: Path, mock_ingestor: MagicMock, known: bool
) -> None:
    if known:
        (temp_repo / "z.h").write_text("struct C { void run();\n void run(int); };\n")
    (temp_repo / "a.cc").write_text(
        '#include "z.h"\nvoid C::run() {}\nvoid C::run(int) { auto fn = [] {}; }\n'
    )
    run_updater(temp_repo, mock_ingestor)
    graph = _Graph(mock_ingestor)
    method = graph.methods[("a.cc", 3)]
    assert method != graph.methods[("a.cc", 2)]
    for rel in (cs.RelationshipType.DEFINES, cs.RelationshipType.REFERENCES):
        assert [
            edge.args[0][2]
            for edge in get_relationships(mock_ingestor, rel.value)
            if ".lambda_" in edge.args[2][2]
        ] == [method]


@pytest.mark.parametrize("reingest", [False, True])
def test_a_qualified_alias_in_an_edited_header_is_read_again(
    tmp_path: Path, reingest: bool
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "owners.h").write_text(
        "struct First { void run(); };\nstruct Second { void run(); };\n"
    )
    (root / "use.cc").write_text(
        '#include "public.h"\nusing B = lib::api::A;\nvoid B::run() { auto x = [] {}; }\n'
    )
    header = root / "public.h"
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        for target in ("First", "Second"):
            header.write_text(
                f'#include "owners.h"\nnamespace lib::api {{ using A = ::{target}; }}\n'
            )
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=root,
                parsers=parsers,
                queries=queries,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
            )
            if target == "Second" and reingest:
                updater.reingest([header])
            else:
                updater.run()
            ingestor.flush_all()
            for rel in ("DEFINES", "REFERENCES"):
                assert ingestor.fetch_all(
                    f"MATCH (m:Method)-[:{rel}]->(:Function) RETURN m.qualified_name AS method"
                ) == [{"method": f"proj.owners.{target}.run"}]


@pytest.mark.parametrize("reingest", [False, True])
@pytest.mark.parametrize("own_classes", [False, True])
@pytest.mark.parametrize(
    ("before", "after"),
    [("First", "Second"), ("First", None), (None, "Second")],
)
def test_an_alias_edited_behind_another_header_is_read_again(
    tmp_path: Path,
    before: str | None,
    after: str | None,
    own_classes: bool,
    reingest: bool,
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    classes = "".join(
        f"struct {name} {{\n  void run();\n  void stop() {{}}\n}};\n"
        for name in ("First", "Second")
    )
    (root / "owners.h").write_text("" if own_classes else classes)
    (root / "facade.h").write_text('#include "leaf.h"\n')
    (root / "use.cc").write_text(
        f"{classes if own_classes else ''}"
        '#include "facade.h"\nvoid Alias::run() { auto x = [] {}; }\n'
    )
    # Behind the same headers, but it defines no member of anything.
    (root / "main.cc").write_text('#include "facade.h"\nint main() { return 0; }\n')
    header = root / "leaf.h"
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        for edit, target in enumerate((before, after)):
            alias = f"using Alias = {target};\n" if target else ""
            header.write_text(f'#include "owners.h"\n{alias}')
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=root,
                parsers=parsers,
                queries=queries,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
            )
            if edit and reingest:
                updater.reingest([header])
            else:
                updater.run()
            ingestor.flush_all()
            file = "use" if own_classes else "owners"
            method = f"proj.{file}.{target}.run" if target else "proj.use.Alias.run"
            assert ingestor.fetch_all(
                "MATCH (m:Method)-[:DEFINES]->(:Function) "
                "RETURN m.qualified_name AS method"
            ) == [{"method": method}]
            if not own_classes:
                assert ingestor.fetch_all(
                    "MATCH (m:Method) WHERE m.path = 'use.cc' "
                    "RETURN m.qualified_name AS method"
                ) == [{"method": method}]
        assert updater._cpp_out_of_line_dependents(["leaf.h"]) == {"use.cc"}


def test_a_graph_without_structure_edges_follows_the_alias_too(tmp_path: Path) -> None:
    # With no edge from a class to its methods, nothing in the graph says which
    # file behind the header defines one outside its class.
    root = tmp_path / "proj"
    root.mkdir()
    (root / "owners.h").write_text(
        "struct First { void run(); };\nstruct Second { void run(); };\n"
        "inline void help() {}\n"
    )
    (root / "facade.h").write_text('#include "leaf.h"\n')
    (root / "use.cc").write_text('#include "facade.h"\nvoid Alias::run() { help(); }\n')
    parsers, queries = load_parsers()
    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        ingestor.ensure_constraints()
        for target in ("First", "Second"):
            (root / "leaf.h").write_text(
                f'#include "owners.h"\nusing Alias = {target};\n'
            )
            GraphUpdater(
                ingestor=ingestor,
                repo_path=root,
                parsers=parsers,
                queries=queries,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
                capture=resolve_capture(["none", "calls", "imports"]),
            ).run()
            ingestor.flush_all()
            assert ingestor.fetch_all(
                "MATCH (m)-[:CALLS]->(:Function) RETURN m.qualified_name AS caller"
            ) == [{"caller": f"proj.owners.{target}.run"}]


def test_the_eval_store_follows_an_alias_behind_another_header(tmp_path: Path) -> None:
    (tmp_path / "owners.h").write_text(
        "struct First { void run(); };\nstruct Second { void run(); };\n"
    )
    (tmp_path / "facade.h").write_text('#include "leaf.h"\n')
    (tmp_path / "use.cc").write_text('#include "facade.h"\nvoid Alias::run() {}\n')
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    for target in ("First", "Second"):
        (tmp_path / "leaf.h").write_text(
            f'#include "owners.h"\nusing Alias = {target};\n'
        )
        GraphUpdater(
            ingestor=store,
            repo_path=tmp_path,
            parsers=parsers,
            queries=queries,
            skip_embeddings=True,
        ).run()
        assert [
            str(qn).rpartition(".owners.")[2]
            for (label, qn), props in store.nodes.items()
            if label == cs.NodeLabel.METHOD and props.get(cs.KEY_PATH) == "use.cc"
        ] == [f"{target}.run"]
