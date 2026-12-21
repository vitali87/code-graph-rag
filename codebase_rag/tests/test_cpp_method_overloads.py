# C++ member-function overloads used to collapse into one Method node: the
# in-class and out-of-class paths both keyed a member by `Class.name` alone,
# so every overload MERGEd onto the same qualified name and only the last one
# ingested survived (issue #2455). Free-function overloads already got
# `@<line>` variants. A member overload is now one node per signature: the
# first overload keeps the plain name, a later one takes `@<line>` of where it
# is first declared, and an in-class declaration and its out-of-class
# definition still share one node.


from __future__ import annotations

import json
from pathlib import Path

import pytest

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.cpp_frontend import cpp_frontend_available, run_cpp_frontend
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.conftest import (
    _MockIngestor,
    get_nodes,
    get_qualified_names,
    get_relationships,
    run_updater,
)
from evals.cgr_graph import _StatefulIngestor

PROJECT = "ovl"


INL_CPP = """class Inline {
public:
  int f(int a) { return a; }
  int f(double a) { return (int)a; }
};
int use_inline() { Inline i; return i.f(1) + i.f(2.0); }
"""


SEP_H = """class Sep {
public:
  int g(int a);
  int g(double a);
};
"""


SEP_CPP = """#include "sep.h"
int Sep::g(int a) { return a; }
int Sep::g(double a) { return (int)a; }
int use_sep() { Sep s; return s.g(1) + s.g(2.0); }
"""


def _write(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (root / rel).write_text(text, encoding="utf-8")
    return root


def _index(root: Path) -> _MockIngestor:
    ingestor = _MockIngestor()
    run_updater(root, ingestor, skip_if_missing=cs.SupportedLanguage.CPP.value)
    return ingestor


def _final_methods(ingestor: _MockIngestor, suffix: str) -> dict[str, dict]:
    # A node write MERGEs on qualified_name and SETs its properties, so the
    # graph holds the LAST write per qn: a declaration and its definition are
    # one node whose location is the definition's.
    final: dict[str, dict] = {}
    for call in ingestor.ensure_node_batch.call_args_list:
        if str(call.args[0]) != cs.NodeLabel.METHOD.value:
            continue
        props = call.args[1]
        qn = props[cs.KEY_QUALIFIED_NAME]
        if qn.endswith(suffix) or qn.rsplit(cs.DUP_QN_MARKER, 1)[0].endswith(suffix):
            final[qn] = props
    return final


def _calls(ingestor: _MockIngestor) -> list[tuple[str, str, object]]:
    edges = []
    for call in get_relationships(ingestor, cs.RelationshipType.CALLS.value):
        props = call.args[3] if len(call.args) > 3 else call.kwargs.get("properties")
        props = props or {}
        edges.append(
            (str(call.args[0][2]), str(call.args[2][2]), props.get(cs.KEY_RESOLUTION))
        )
    return edges


def _overrides(ingestor: _MockIngestor) -> set[tuple[str, str]]:
    return {
        (str(call.args[0][2]), str(call.args[2][2]))
        for call in get_relationships(ingestor, cs.RelationshipType.OVERRIDES.value)
    }


def _defines_method(ingestor: _MockIngestor) -> set[tuple[str, str]]:
    return {
        (str(call.args[0][2]), str(call.args[2][2]))
        for call in get_relationships(
            ingestor, cs.RelationshipType.DEFINES_METHOD.value
        )
    }


def test_in_class_overloads_get_one_node_each(temp_repo: Path) -> None:
    root = _write(temp_repo / PROJECT, {"inl.cpp": INL_CPP})
    ingestor = _index(root)

    methods = _final_methods(ingestor, ".Inline.f")
    assert set(methods) == {f"{PROJECT}.inl.Inline.f", f"{PROJECT}.inl.Inline.f@4"}
    assert methods[f"{PROJECT}.inl.Inline.f"][cs.KEY_START_LINE] == 3
    assert methods[f"{PROJECT}.inl.Inline.f@4"][cs.KEY_START_LINE] == 4
    assert {m[cs.KEY_NAME] for m in methods.values()} == {"f"}
    assert _defines_method(ingestor) >= {
        (f"{PROJECT}.inl.Inline", f"{PROJECT}.inl.Inline.f"),
        (f"{PROJECT}.inl.Inline", f"{PROJECT}.inl.Inline.f@4"),
    }


def test_out_of_class_overloads_pair_each_declaration_with_its_definition(
    temp_repo: Path,
) -> None:
    root = _write(temp_repo / PROJECT, {"sep.h": SEP_H, "sep.cpp": SEP_CPP})
    ingestor = _index(root)

    methods = _final_methods(ingestor, ".Sep.g")
    # Two overloads, two nodes: neither the header declarations nor the
    # source definitions mint a node of their own.
    plain = f"{PROJECT}.sep.h.Sep.g"
    variant = f"{PROJECT}.sep.h.Sep.g@4"
    assert set(methods) == {plain, variant}
    assert (methods[plain][cs.KEY_PATH], methods[plain][cs.KEY_START_LINE]) == (
        "sep.cpp",
        2,
    )
    assert (methods[variant][cs.KEY_PATH], methods[variant][cs.KEY_START_LINE]) == (
        "sep.cpp",
        3,
    )


def test_calls_to_an_overloaded_method_fan_out_as_overload(temp_repo: Path) -> None:
    root = _write(
        temp_repo / PROJECT,
        {"inl.cpp": INL_CPP, "sep.h": SEP_H, "sep.cpp": SEP_CPP},
    )
    ingestor = _index(root)
    calls = _calls(ingestor)

    for caller, natural in (
        (f"{PROJECT}.inl.use_inline", f"{PROJECT}.inl.Inline.f"),
        (f"{PROJECT}.sep.use_sep", f"{PROJECT}.sep.h.Sep.g"),
    ):
        edges = {(dst, res) for src, dst, res in calls if src == caller}
        targets = {dst for dst, _ in edges}
        assert targets == {natural, f"{natural}@4"}, edges
        assert {res for _, res in edges} == {cs.EdgeResolution.OVERLOAD}, edges


def test_const_and_non_const_overloads_are_two_nodes(temp_repo: Path) -> None:
    root = _write(
        temp_repo / PROJECT,
        {
            "vec.h": (
                "class Vec {\n"
                "public:\n"
                "  int get(int i);\n"
                "  int get(int i) const;\n"
                "  int& at(int i);\n"
                "  const int& at(int i) const;\n"
                "  int d[4];\n"
                "};\n"
            ),
            "vec.cpp": (
                '#include "vec.h"\n'
                "int Vec::get(int i) { return d[i]; }\n"
                "int Vec::get(int i) const { return d[i]; }\n"
                "int& Vec::at(int i) { return d[i]; }\n"
                "const int& Vec::at(int i) const { return d[i]; }\n"
            ),
        },
    )
    ingestor = _index(root)

    get = _final_methods(ingestor, ".Vec.get")
    assert set(get) == {f"{PROJECT}.vec.h.Vec.get", f"{PROJECT}.vec.h.Vec.get@4"}
    assert get[f"{PROJECT}.vec.h.Vec.get@4"][cs.KEY_SIGNATURE] == "(int) const"
    # A declaration returning a reference is not ingested from the class body,
    # so the definitions alone name these; still one node per overload.
    at = _final_methods(ingestor, ".Vec.at")
    assert len(at) == 2, at
    assert f"{PROJECT}.vec.h.Vec.at" in at, at
    assert {m[cs.KEY_START_LINE] for m in at.values()} == {4, 5}


def test_overloaded_constructors_are_one_node_each(temp_repo: Path) -> None:
    root = _write(
        temp_repo / PROJECT,
        {
            "w.cpp": (
                "class W {\n"
                "public:\n"
                "  W();\n"
                "  W(int n);\n"
                "  W(const W& other);\n"
                "};\n"
                "W::W() {}\n"
                "W::W(int n) {}\n"
                "W::W(const W& other) {}\n"
            )
        },
    )
    ingestor = _index(root)

    methods = _final_methods(ingestor, ".W.W")
    assert set(methods) == {
        f"{PROJECT}.w.W.W",
        f"{PROJECT}.w.W.W@4",
        f"{PROJECT}.w.W.W@5",
    }
    assert {m[cs.KEY_START_LINE] for m in methods.values()} == {7, 8, 9}


def test_an_override_links_to_the_base_overload_of_its_signature(
    temp_repo: Path,
) -> None:
    root = _write(
        temp_repo / PROJECT,
        {
            "ovr.cpp": (
                "class Base {\n"
                "public:\n"
                "  virtual int f(int a) { return a; }\n"
                "  virtual int f(double a) { return 0; }\n"
                "};\n"
                "class One : public Base {\n"
                "public:\n"
                "  int f(double a) override { return 1; }\n"
                "};\n"
                "class Both : public Base {\n"
                "public:\n"
                "  int f(int a) override { return 2; }\n"
                "  int f(double a) override { return 3; }\n"
                "};\n"
            )
        },
    )
    ingestor = _index(root)

    base = f"{PROJECT}.ovr.Base"
    assert {
        edge for edge in _overrides(ingestor) if edge[1].startswith(f"{base}.f")
    } == {
        (f"{PROJECT}.ovr.One.f", f"{base}.f@4"),
        (f"{PROJECT}.ovr.Both.f", f"{base}.f"),
        (f"{PROJECT}.ovr.Both.f@13", f"{base}.f@4"),
    }


def test_overloads_on_same_named_types_of_two_namespaces_stay_apart(
    temp_repo: Path,
) -> None:
    # The namespace is what tells these parameter types apart, so it stays in
    # the signature: stripped, both read `(T)` and the second overload
    # overwrote the first.
    root = _write(
        temp_repo / PROJECT,
        {
            "qual.h": (
                "namespace a { struct T {}; }\n"
                "namespace b { struct T {}; }\n"
                "class Q {\n"
                "public:\n"
                "  void f(a::T x);\n"
                "  void f(b::T x);\n"
                "};\n"
            ),
            "qual.cpp": (
                '#include "qual.h"\nvoid Q::f(a::T x) {}\nvoid Q::f(b::T x) {}\n'
            ),
        },
    )
    ingestor = _index(root)

    methods = _final_methods(ingestor, ".Q.f")
    plain = f"{PROJECT}.qual.h.Q.f"
    variant = f"{PROJECT}.qual.h.Q.f@6"
    assert set(methods) == {plain, variant}
    assert (methods[plain][cs.KEY_START_LINE], methods[plain][cs.KEY_SIGNATURE]) == (
        2,
        "(a::T)",
    )
    assert (
        methods[variant][cs.KEY_START_LINE],
        methods[variant][cs.KEY_SIGNATURE],
    ) == (3, "(b::T)")


DECLARATOR_OVERRIDE_CPP = """typedef int Alias;
class Foo {};
class DB {
public:
  virtual int p(int a) { return 0; }
  virtual int q(int* a) { return 0; }
  virtual int v(const Foo a) { return 0; }
  virtual int r(const Foo& a) { return 0; }
};
class DD : public DB {
public:
  int p(Alias* a) { return 1; }
  int q(Alias* a) override { return 1; }
  int v(Foo a) override { return 1; }
  int r(Foo& a) { return 1; }
};
"""


def test_an_override_compares_pointers_references_and_pointee_const_exactly(
    temp_repo: Path,
) -> None:
    # Only the base type may hide behind an alias: `Alias*` is a pointer and
    # `int` is not, while `Alias*` may be `int*`. A by-value parameter's own
    # `const` is no part of the type, so `v(Foo)` overrides `v(const Foo)`;
    # the `const` a reference refers to is, so `r(Foo&)` hides
    # `r(const Foo&)`.
    root = _write(temp_repo / PROJECT, {"decl.cpp": DECLARATOR_OVERRIDE_CPP})
    ingestor = _index(root)

    base = f"{PROJECT}.decl.DB"
    derived = f"{PROJECT}.decl.DD"
    assert {
        edge for edge in _overrides(ingestor) if edge[0].startswith(f"{derived}.")
    } == {(f"{derived}.q", f"{base}.q"), (f"{derived}.v", f"{base}.v")}


def test_non_overloaded_methods_keep_their_plain_name(temp_repo: Path) -> None:
    root = _write(
        temp_repo / PROJECT,
        {
            "solo.h": (
                "class Solo {\n"
                "public:\n"
                "  void run();\n"
                "  int size() const { return 0; }\n"
                "};\n"
            ),
            "solo.cpp": (
                '#include "solo.h"\n'
                "void Solo::run() {}\n"
                "int use_solo() { Solo s; s.run(); return s.size(); }\n"
            ),
        },
    )
    ingestor = _index(root)

    methods = _final_methods(ingestor, "")
    solo = {qn for qn in methods if ".Solo." in qn}
    assert solo == {f"{PROJECT}.solo.h.Solo.run", f"{PROJECT}.solo.h.Solo.size"}
    assert methods[f"{PROJECT}.solo.h.Solo.run"][cs.KEY_PATH] == "solo.cpp"
    calls = {
        (dst, res)
        for src, dst, res in _calls(ingestor)
        if src == f"{PROJECT}.solo.use_solo"
    }
    assert calls == {
        (f"{PROJECT}.solo.h.Solo.run", cs.EdgeResolution.EXACT),
        (f"{PROJECT}.solo.h.Solo.size", cs.EdgeResolution.EXACT),
    }


def test_definition_spelled_differently_from_its_declaration_stays_one_node(
    temp_repo: Path,
) -> None:
    # Parameter names, default arguments, namespace qualification and spacing
    # are not part of an overload's identity: the declaration and the
    # definition below are one member.
    root = _write(
        temp_repo / PROJECT,
        {
            "cfg.h": (
                "#include <string>\n"
                "class Cfg {\n"
                "public:\n"
                "  void set(const std::string& value, int n = 0);\n"
                "};\n"
            ),
            "cfg.cpp": (
                '#include "cfg.h"\n'
                "using namespace std;\n"
                "void Cfg::set(const string &v, int count) {}\n"
            ),
        },
    )
    ingestor = _index(root)

    methods = _final_methods(ingestor, ".Cfg.set")
    assert set(methods) == {f"{PROJECT}.cfg.h.Cfg.set"}
    assert methods[f"{PROJECT}.cfg.h.Cfg.set"][cs.KEY_PATH] == "cfg.cpp"


def test_respelled_definitions_of_an_overloaded_member_pair_with_their_declarations(
    temp_repo: Path,
) -> None:
    # Overloaded, so no lone declaration to fall back on: `string` pairs with
    # `std::string` because the spellings agree up to qualification, and the
    # default argument is not part of the type.
    root = _write(
        temp_repo / PROJECT,
        {
            "kv.h": (
                "#include <string>\n"
                "class Kv {\n"
                "public:\n"
                "  void put(const std::string& key, int ttl = 0);\n"
                "  void put(int slot);\n"
                "};\n"
            ),
            "kv.cpp": (
                '#include "kv.h"\n'
                "using namespace std;\n"
                "void Kv::put(int slot) {}\n"
                "void Kv::put(const string &k, int t) {}\n"
            ),
        },
    )
    ingestor = _index(root)

    methods = _final_methods(ingestor, ".Kv.put")
    assert {
        qn: (m[cs.KEY_PATH], m[cs.KEY_START_LINE]) for qn, m in methods.items()
    } == {
        f"{PROJECT}.kv.h.Kv.put": ("kv.cpp", 4),
        f"{PROJECT}.kv.h.Kv.put@5": ("kv.cpp", 3),
    }


SEP_CPP_EDITED = """#include "sep.h"

int Sep::g(double a) { return (int)a; }
int Sep::g(int a) { return a; }
int use_sep() { Sep s; return s.g(1) + s.g(2.0); }
"""


def _updater(store: _StatefulIngestor, repo: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.CPP not in parsers:
        pytest.skip("cpp parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )


def _state(store: _StatefulIngestor, root: Path) -> tuple[frozenset, frozenset, dict]:
    # File nodes are keyed by absolute path; the clean index lives elsewhere.
    def uid(value: object) -> str:
        return str(value).replace(root.resolve().as_posix(), "<root>")

    nodes = frozenset((label, uid(value)) for (label, value) in store.nodes)
    edges = frozenset(
        (str(fl), uid(fv), str(rel), str(tl), uid(tv))
        for (fl, fv, rel, tl, tv) in store.edges
    )
    methods = {
        str(value): (
            props.get(cs.KEY_PATH),
            props.get(cs.KEY_START_LINE),
            props.get(cs.KEY_SIGNATURE),
        )
        for (label, value), props in store.nodes.items()
        if label == cs.NodeLabel.METHOD.value
    }
    return nodes, edges, methods


VREF_H = """class V {
public:
  int& at(int i);
  int& at(long i);
  int d[4];
};
"""


VREF_CPP = """#include "vref.h"
int& V::at(int i) { return d[i]; }
"""


def test_the_overload_properties_survive_a_protobuf_export(
    temp_repo: Path, tmp_path: Path
) -> None:
    # The incremental runs above read the signature and the in-class mark
    # back from the graph, so an exported graph must carry them as well.
    root = _write(
        temp_repo / PROJECT,
        {"sep.h": SEP_H, "sep.cpp": SEP_CPP, "vref.h": VREF_H, "v.cpp": VREF_CPP},
    )
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    graph = {
        str(value): (
            props.get(cs.KEY_SIGNATURE, ""),
            bool(props.get(cs.KEY_DECLARED_IN_CLASS)),
        )
        for (label, value), props in store.nodes.items()
        if label == cs.NodeLabel.METHOD.value
    }

    out = tmp_path / "export"
    out.mkdir()
    parsers, queries = load_parsers()
    GraphUpdater(
        ingestor=ProtobufFileIngestor(str(out), split_index=False),
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    index = pb.GraphCodeIndex()
    index.ParseFromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    exported = {
        node.method.qualified_name: (
            node.method.signature,
            node.method.declared_in_class,
        )
        for node in index.nodes
        if node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) == "method"
    }

    assert exported == graph
    assert all(signature for signature, _ in exported.values()), exported
    # Both values of the mark cross the wire, not only the default.
    assert {declared for _, declared in exported.values()} == {True, False}


def test_warm_reingest_of_a_definition_file_keeps_each_overload(
    temp_repo: Path,
) -> None:
    root = _write(temp_repo / PROJECT, {"sep.h": SEP_H, "sep.cpp": SEP_CPP})
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)
    (root / "sep.cpp").write_text(SEP_CPP_EDITED, encoding="utf-8")
    updater.reingest([root / "sep.cpp"])

    methods = _state(store, root)[2]
    assert {qn: v for qn, v in methods.items() if ".Sep.g" in qn} == {
        f"{PROJECT}.sep.h.Sep.g": ("sep.cpp", 4, "(int)"),
        f"{PROJECT}.sep.h.Sep.g@4": ("sep.cpp", 3, "(double)"),
    }


libclang = pytest.mark.skipif(
    not cpp_frontend_available(), reason="libclang not available"
)


LIBCLANG_SEP_H = SEP_H + "#define CALL_G(s, x) (s).g(x)\n"


LIBCLANG_SEP_CPP = SEP_CPP + (
    "int use_macro_int() { Sep s; return CALL_G(s, 1); }\n"
    "int use_macro_dbl() { Sep s; return CALL_G(s, 2.0); }\n"
)


def _write_compdb(root: Path, sources: tuple[str, ...]) -> None:
    (root / "compile_commands.json").write_text(
        json.dumps(
            [
                {
                    "directory": str(root),
                    "arguments": ["c++", "-std=c++17", f"-I{root}", str(root / src)],
                    "file": str(root / src),
                }
                for src in sources
            ]
        ),
        encoding="utf-8",
    )


@libclang
def test_hybrid_libclang_setup_gives_each_overload_its_node(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    root = _write(
        temp_repo / PROJECT,
        {"inl.cpp": INL_CPP, "sep.h": LIBCLANG_SEP_H, "sep.cpp": LIBCLANG_SEP_CPP},
    )
    _write_compdb(root, ("inl.cpp", "sep.cpp"))
    ingestor = _index(root)

    # The macro node exists only because libclang ran.
    functions = get_qualified_names(get_nodes(ingestor, cs.NodeLabel.FUNCTION.value))
    assert f"{PROJECT}.sep.h.CALL_G" in functions
    assert set(_final_methods(ingestor, ".Inline.f")) == {
        f"{PROJECT}.inl.Inline.f",
        f"{PROJECT}.inl.Inline.f@4",
    }
    assert set(_final_methods(ingestor, ".Sep.g")) == {
        f"{PROJECT}.sep.h.Sep.g",
        f"{PROJECT}.sep.h.Sep.g@4",
    }
    calls = _calls(ingestor)
    by_caller = {}
    for src, dst, res in calls:
        by_caller.setdefault(src.rsplit(".", 1)[-1], set()).add((dst, res))
    natural = f"{PROJECT}.sep.h.Sep.g"
    assert by_caller["use_sep"] == {
        (natural, cs.EdgeResolution.EXACT),
        (f"{natural}@4", cs.EdgeResolution.EXACT),
    }
    assert sorted(
        (edge.kwargs["properties"][cs.KEY_COL], edge.args[2][2])
        for edge in ingestor.ensure_relationship_batch.call_args_list
        if edge.args[1] == cs.RelationshipType.CALLS
        and edge.args[0][2] == f"{PROJECT}.sep.use_sep"
    ) == [(32, natural), (41, f"{natural}@4")]
    # libclang resolved the overload inside each expansion: one edge each,
    # to the overload the argument selects.
    assert {dst for dst, _ in by_caller["use_macro_int"]} - {
        f"{PROJECT}.sep.h.CALL_G"
    } == {natural}
    assert {dst for dst, _ in by_caller["use_macro_dbl"]} - {
        f"{PROJECT}.sep.h.CALL_G"
    } == {f"{natural}@4"}


PURE_INL_CPP = INL_CPP.replace(
    "int use_inline() { Inline i; return", "int use_inline(Inline& i) { return"
)


PURE_SEP_H = """class Sep {
public:
  int g(int a);
  int g(double a);
  Sep(int n);
  Sep(const Sep& o);
  void k() const;
  void k();
};
"""


PURE_SEP_CPP = """#include "sep.h"
int Sep::g(int a) { return a; }
int Sep::g(double a) { return (int)a; }
Sep::Sep(int n) {}
Sep::Sep(const Sep& o) {}
void Sep::k() const {}
void Sep::k() {}
int use_sep(Sep& s) { s.k(); return s.g(1) + s.g(2.0); }
"""


PURE_BOX_CPP = """template <typename T> class Box {
public:
  void put(T v) { v_ = v; }
  void put(T a, T b) { v_ = a; }
  T v_;
};
int use_box(Box<int>& b) { b.put(1); b.put(1, 2); return 0; }
"""


PURE_FWD_H = """class Fwd {
public:
  void a() { later(1.0); }
  void later(int x);
  void later(double x);
  void b();
};
"""


PURE_FWD_CPP = """#include "fwd.h"
void Fwd::b() { later(2.0); }
void Fwd::later(int x) {}
void Fwd::later(double x) {}
"""


def _pure_libclang_project(root: Path) -> Path:
    _write(
        root,
        {
            "inl.cpp": PURE_INL_CPP,
            "sep.h": PURE_SEP_H,
            "sep.cpp": PURE_SEP_CPP,
            "box.cpp": PURE_BOX_CPP,
            "fwd.h": PURE_FWD_H,
            "fwd.cpp": PURE_FWD_CPP,
        },
    )
    _write_compdb(root, ("inl.cpp", "sep.cpp", "box.cpp", "fwd.cpp"))
    return root


@libclang
def test_pure_libclang_frontend_names_overloads_as_tree_sitter_does(
    temp_repo: Path,
) -> None:
    root = _pure_libclang_project(temp_repo / PROJECT)
    tree_sitter = _index(root)
    frontend = _MockIngestor()
    run_cpp_frontend(frontend, root, root.name, root)

    label = cs.NodeLabel.METHOD.value
    expected = {
        f"{PROJECT}.inl.Inline.f",
        f"{PROJECT}.inl.Inline.f@4",
        f"{PROJECT}.sep.h.Sep.g",
        f"{PROJECT}.sep.h.Sep.g@4",
        f"{PROJECT}.sep.h.Sep.Sep",
        f"{PROJECT}.sep.h.Sep.Sep@6",
        f"{PROJECT}.sep.h.Sep.k",
        f"{PROJECT}.sep.h.Sep.k@8",
        f"{PROJECT}.box.Box.put",
        f"{PROJECT}.box.Box.put@4",
        f"{PROJECT}.fwd.h.Fwd.later",
        f"{PROJECT}.fwd.h.Fwd.later@5",
    }
    frontend_methods = get_qualified_names(get_nodes(frontend, label))
    assert frontend_methods >= expected
    assert frontend_methods == get_qualified_names(get_nodes(tree_sitter, label))


@libclang
def test_pure_libclang_frontend_binds_each_call_to_its_overload(
    temp_repo: Path,
) -> None:
    root = _pure_libclang_project(temp_repo / PROJECT)
    frontend = _MockIngestor()
    run_cpp_frontend(frontend, root, root.name, root)

    nodes = get_qualified_names(get_nodes(frontend, cs.NodeLabel.METHOD.value))
    calls = {(src, dst) for src, dst, _ in _calls(frontend)}
    sep = f"{PROJECT}.sep.h.Sep"
    assert {dst for src, dst in calls if src == f"{PROJECT}.sep.use_sep"} == {
        f"{sep}.g",
        f"{sep}.g@4",
        # `s` is a non-const reference, so the non-const `k()` is called.
        f"{sep}.k@8",
    }
    # A call into an instantiated template resolves to the member libclang
    # instantiated, which carries the template's declaration: it lands on the
    # emitted overload, never on a name no node holds.
    box_targets = {dst for src, dst in calls if src == f"{PROJECT}.box.use_box"}
    assert box_targets == {f"{PROJECT}.box.Box.put", f"{PROJECT}.box.Box.put@4"}
    assert box_targets <= nodes


@libclang
def test_editing_just_the_caller_of_same_line_overloads(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    root = _write(
        temp_repo / PROJECT,
        {
            "api.h": "int f(int); int f(double);\n",
            "impl.cpp": '#include "api.h"\nint f(int x) {return x;} int f(double x) {return (int)x;}\n',
            "user.cpp": '#include "api.h"\nint use() { return f(1); }\n',
        },
    )
    _write_compdb(root, ("impl.cpp", "user.cpp"))
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    def targets() -> list[str]:
        return [
            str(dst)
            for _, src, rel, _, dst in store.edges
            if rel == cs.RelationshipType.CALLS and src == f"{PROJECT}.user.use"
        ]

    assert targets() == [f"{PROJECT}.impl.f"]
    (root / "user.cpp").write_text('#include "api.h"\nint use() { return f(1.0); }\n')
    _updater(store, root).run()
    assert targets() == [f"{PROJECT}.impl.f@2"]
