"""Issue #2707: C, C++ and Scala public API is a dead-code root.

Every function and method of these languages was stored `is_exported:
false` (C++ counted only a C++20 module `export`), so `dead-code` listed a
library's whole public surface and every private helper it reaches. The
rules are each language's own: C external linkage (no `static`), a C++
non-`static` namespace function or a non-`private` class member, a Scala
definition that is not `private`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import cypher_queries as cq
from codebase_rag.dead_code import collect_dead_code, default_dead_code_config
from codebase_rag.tests.test_is_exported_roots import _one, _run
from codebase_rag.tests.test_rename_op import RecordedGraph, _index, _write
from codebase_rag.types_defs import PropertyParams, ResultRow

MATHLIB_C = """\
static int square(int x) { return x * x; }

int sum_of_squares(int a, int b) { return square(a) + square(b); }
"""


SHAPES_CPP = """\
namespace geo {
class Circle {
public:
    explicit Circle(double r) : r_(r) {}
    double area() const { return 3.14 * r_ * r_; }
private:
    double r_;
};
double total_area(const Circle& a, const Circle& b) { return a.area() + b.area(); }
}
"""


GEO_SCALA = """\
package geo

object Geo {
  private def sq(x: Double): Double = x * x
  def dist(a: Double, b: Double): Double = math.sqrt(sq(a) + sq(b))
}
"""


UTIL_C = """\
static inline int clamp(int x) { return x; }

extern int scale(int x) { return clamp(x) * 2; }
"""


KINDS_CPP = """\
static int file_local() { return 1; }

namespace {
int anonymous_local() { return 2; }
}

class Box {
    int hidden() { return 3; }
public:
    int shown() { return hidden(); }
protected:
    int for_subclasses() { return 4; }
private:
    int secret() { return 5; }
};

struct Point {
    int x() { return 6; }
};

int make() {
    struct Local {
        int value() { return 7; }
    };
    return Local().value() + file_local() + anonymous_local();
}
"""


KINDS_SCALA = """\
package kinds

class Account {
  protected def audit(): Int = 1
  private[kinds] def internal(): Int = 2
  def balance(): Int = {
    def round(x: Int): Int = x
    round(audit() + internal())
  }
}

def topLevel(): Int = 3

private def hiddenTop(): Int = 4
"""


@pytest.fixture
def exported(tmp_path: Path) -> dict[str, bool]:
    return _run(
        tmp_path,
        {
            "mathlib.c": MATHLIB_C,
            "util.c": UTIL_C,
            "shapes.cpp": SHAPES_CPP,
            "kinds.cpp": KINDS_CPP,
            "Geo.scala": GEO_SCALA,
            "Kinds.scala": KINDS_SCALA,
        },
    )


def test_public_api_is_exported(exported: dict[str, bool]) -> None:
    for symbol in (
        "mathlib.sum_of_squares",
        "util.scale",
        "shapes.geo.Circle.Circle",
        "shapes.geo.Circle.area",
        "shapes.geo.total_area",
        "kinds.make",
        "kinds.Box.shown",
        "kinds.Box.for_subclasses",
        "kinds.Point.x",
        "Geo.Geo.dist",
        "Kinds.Account.audit",
        "Kinds.Account.balance",
        "Kinds.topLevel",
    ):
        assert _one(exported, f".{symbol}") is True, symbol


def test_what_only_its_own_file_or_class_can_call_stays_private(
    exported: dict[str, bool],
) -> None:
    for symbol in (
        "mathlib.square",
        "util.clamp",
        "kinds.file_local",
        "kinds.anonymous_local",
        "kinds.Box.hidden",
        "kinds.Box.secret",
        "kinds.make.Local.value",
        "Geo.Geo.sq",
        "Kinds.Account.internal",
        "Kinds.Account.round",
        "Kinds.hiddenTop",
    ):
        matches = [qn for qn, flag in exported.items() if qn.endswith(f".{symbol}")]
        assert matches, symbol
        assert not any(exported[qn] for qn in matches), symbol


class _Graph:
    """The dead-code queries answered from what the indexer emitted."""

    def __init__(self, graph: RecordedGraph) -> None:
        self._nodes = [
            {
                "label": props[cs.KEY_LABEL],
                "qualified_name": qn,
                "name": props.get(cs.KEY_NAME),
                "path": props.get(cs.KEY_PATH),
                "start_line": props.get(cs.KEY_START_LINE),
                "end_line": props.get(cs.KEY_END_LINE),
                "decorators": props.get(cs.KEY_DECORATORS, []),
                "is_exported": props.get(cs.KEY_IS_EXPORTED, False),
                "overrides_external": props.get(cs.KEY_OVERRIDES_EXTERNAL, False),
            }
            for qn, props in graph.nodes.items()
            if props[cs.KEY_LABEL]
            in (cs.NodeLabel.FUNCTION.value, cs.NodeLabel.METHOD.value)
        ]
        labels = {qn: props[cs.KEY_LABEL] for qn, props in graph.nodes.items()}
        self._rels = [
            {
                "from_label": labels.get(src),
                "from_qn": src,
                "rel_type": rel,
                "to_label": labels.get(dst),
                "to_qn": dst,
            }
            for src, rel, dst, _props in graph.edges
        ]

    def fetch_all(
        self, query: str, params: PropertyParams | None = None
    ) -> list[ResultRow]:
        return self._nodes if query == cq.CYPHER_DEAD_CODE_NODES else self._rels


def _indexed(tmp_path: Path, files: dict[str, str]) -> RecordedGraph:
    root = tmp_path / "apiroots"
    for rel, text in files.items():
        _write(root, rel, text)
    return _index(root, MagicMock())


def test_the_issue_library_has_no_dead_code(tmp_path: Path) -> None:
    graph = _indexed(
        tmp_path,
        {"mathlib.c": MATHLIB_C, "shapes.cpp": SHAPES_CPP, "Geo.scala": GEO_SCALA},
    )
    config = default_dead_code_config(include_tests=True, include_classes=False)

    assert collect_dead_code(_Graph(graph), graph.project, config) == []


def test_a_cpp_module_export_edge_is_still_only_for_export(tmp_path: Path) -> None:
    # `is_exported` widens to public API; the Module -[EXPORTS]-> edge stays
    # the C++20 `export` it always meant.
    graph = _indexed(tmp_path, {"shapes.cpp": SHAPES_CPP, "kinds.cpp": KINDS_CPP})

    assert [e for e in graph.edges if e[1] == cs.RelationshipType.EXPORTS.value] == []


LINKAGE_C = """\
static int helper(void);

int helper(void) { return 1; }

int api(void) { return helper(); }

#ifdef FEATURE
int guarded(void) { return 2; }
#endif
"""


EXTRA_CPP = """\
struct Factory {
    static int create() { return 1; }
private:
    static int hidden_static() { return 2; }
};

template <typename T> T convert(T value) { return value; }

namespace lib {
template <typename T> T twice(T value) { return value; }
}

#ifdef FEATURE
int guarded_cpp() { return 3; }
#endif

class Guarded {
public:
#ifdef FEATURE
    int maybe() { return 4; }
#endif
};

namespace {
template <typename T> T anon_tmpl(T v) { return v; }
}
"""


LOCAL_SCALA = """\
package loc

object Holder {
  private def unused(): Int = {
    object Local { def helper(): Int = 1 }
    Local.helper()
  }
}
"""


OWNER_SCALA = """\
package own

object Outer {
  private object Hidden { def helper(): Int = 1 }
  private class Inner { def work(): Int = 2 }
  object Open { def shown(): Int = 3 }
}
"""


@pytest.fixture
def reviewed(tmp_path: Path) -> dict[str, bool]:
    return _run(
        tmp_path,
        {
            "linkage.c": LINKAGE_C,
            "extra.cpp": EXTRA_CPP,
            "Local.scala": LOCAL_SCALA,
            "Owner.scala": OWNER_SCALA,
        },
    )


LINKAGE_CPP = """\
namespace N {
static void helper();
void helper() {}
void visible() {}
}

static void process(int);
void process(double) {}
void process(int) {}

namespace Q {
namespace V {
void f();
}
void V::f() {}
}

struct Box {
    int area();
};
int Box::area() { return 1; }

namespace M {
static void hidden();
}
void M::hidden() {}
"""


@pytest.fixture
def linkage(tmp_path: Path) -> dict[str, bool]:
    return _run(tmp_path, {"link2.cpp": LINKAGE_CPP})


NESTED_CPP = """\
class Outer {
private:
    struct Hidden {
        static int helper() { return 1; }
        struct Below { void below_hidden() {} };
    };
    struct Fwd;
    template <class T> struct Tmpl { void tmpl_hidden() {} };
public:
    class Open {
        struct Deep { void deep_default() {} };
    public:
        struct Inner { void inner_public() {} };
    private:
        class Closed { public: void closed_public() {} };
    };
protected:
    struct Prot { void prot_public() {} };
};

class Plain { struct ByDefault { void by_default() {} }; };
struct Pub { struct Nested { void nested_public() {} }; };

struct Outer::Fwd { void fwd_member() {} };

namespace ns {
namespace { struct Anon { void anon_member() {} }; }
class Box { int qualified_member(); };
namespace in { void qualified_free(); }
}
int ns::Box::qualified_member() { return 2; }
void ns::in::qualified_free() {}
"""


NESTED_C = """\
int outer(void) {
    int nested(int x) { return x; }
    return nested(1);
}
"""


@pytest.fixture
def nested(tmp_path: Path) -> dict[str, bool]:
    return _run(tmp_path, {"nest.cpp": NESTED_CPP, "gnu.c": NESTED_C})


def test_an_unused_member_of_a_private_nested_struct_is_dead(tmp_path: Path) -> None:
    source = """\
static int unused_callee() { return 1; }

class Outer {
private:
    struct Hidden { static int helper() { return unused_callee(); } };
};
"""
    graph = _indexed(tmp_path, {"hidden.cpp": source})
    config = default_dead_code_config(include_tests=True, include_classes=False)

    dead = collect_dead_code(_Graph(graph), graph.project, config)

    assert {row["name"] for row in dead} >= {"helper", "unused_callee"}


PREPROC_CPP = """\
class SameBlockNested {
#ifdef FEATURE
public:
    struct Inner { void same_block_nested() {} };
#endif
};
class SameBlockMember {
#ifdef FEATURE
public:
    void same_block_member() {}
#endif
};
class EarlierBlock {
#ifdef FEATURE
public:
#endif
    void after_earlier_block() {}
};
class NestedBlocks {
#ifdef A
#ifdef B
public:
    void nested_blocks() {}
#endif
#endif
};
class Branches {
#if A
public:
#else
private:
#endif
    void after_branches() {}
#ifdef C
private:
    void inside_private_branch() {}
#elif D
    void elif_inherits() {}
#else
public:
    void else_public() {}
#endif
};
struct Debug {
#ifdef DEBUG
private:
    void debug_only() {}
#endif
    void after_maybe_private() {}
};
class BothPrivate {
#ifdef A
private:
#else
private:
#endif
    void private_both_ways() {}
};
void ::global_qualified() {}
static void global_static();
void ::global_static() {}
"""


@pytest.fixture
def preproc(tmp_path: Path) -> dict[str, bool]:
    return _run(tmp_path, {"pp.cpp": PREPROC_CPP})


def test_a_public_method_behind_an_ifdef_label_is_not_dead(tmp_path: Path) -> None:
    source = """\
static int helper() { return 1; }

class Outer {
#ifdef FEATURE
public:
    struct Inner { int api() { return helper(); } };
#endif
};
"""
    graph = _indexed(tmp_path, {"guarded.cpp": source})
    config = default_dead_code_config(include_tests=True, include_classes=False)

    assert collect_dead_code(_Graph(graph), graph.project, config) == []


SPECIALIZED_CPP = """\
struct Foo { int v; };
template <class T> struct Box { T v; };

template <> struct std::hash<Foo> {
    unsigned long full_spec(const Foo& f) const { return f.v; }
};

template <class T> struct std::hash<Box<T>> {
    unsigned long partial_spec(const Box<T>& b) const { return 0; }
};

template <> struct fmt::formatter<Foo> {
    int format_foo(const Foo& f) const { return f.v; }
private:
    int private_in_spec() const { return 0; }
};

template <> struct nlohmann::adl_serializer<Foo> {
    static void to_json_foo(int& j, const Foo& f) { j = f.v; }
};

template <> struct lib::detail::trait<Foo> {
    static int deep_trait() { return 1; }
};

#ifdef WITH_FMT
template <> struct fmt::formatter<Box<int>> {
    int guarded_spec() const { return 1; }
};
#endif

class Outer {
    struct PrivateNested;
};
struct Outer::PrivateNested { void private_nested() {} };

struct ext::Thing { void ext_thing() {} };
"""


STD_INSIDE_CPP = """\
struct Bar { int v; };

namespace std {
template <> struct hash<Bar> {
    unsigned long inside_std(const Bar& b) const { return b.v; }
};
}
"""


@pytest.fixture
def specialized(tmp_path: Path) -> dict[str, bool]:
    return _run(tmp_path, {"spec.cpp": SPECIALIZED_CPP, "inside.cpp": STD_INSIDE_CPP})


def test_a_formatter_specialization_and_its_helper_are_not_dead(
    tmp_path: Path,
) -> None:
    source = """\
struct Foo { int v; };

static int render(int v) { return v * 31; }

template <> struct fmt::formatter<Foo> {
    int format(const Foo& f) const { return render(f.v); }
};
"""
    graph = _indexed(tmp_path, {"formatter.cpp": source})
    config = default_dead_code_config(include_tests=True, include_classes=False)

    assert collect_dead_code(_Graph(graph), graph.project, config) == []


CORRELATED_CPP = """\
class SameFlag {
#ifdef FEATURE
public:
#endif
#ifdef FEATURE
private:
#endif
    void same_flag() {}
};
class SameExpression {
#if LEVEL > 1
public:
#endif
#if LEVEL > 1
private:
#endif
    void same_expression() {}
};
class OnlyWithoutLabel {
#ifdef FEATURE
public:
#endif
#ifndef FEATURE
    void only_without_label() {}
#endif
};
class DefinedSpellings {
#ifdef FEATURE
public:
#endif
#if !defined(FEATURE)
    void defined_spellings() {}
#endif
};
class OnlyWithLabel {
#ifdef FEATURE
public:
#endif
#if defined FEATURE
    void only_with_label() {}
#endif
};
class OtherFlags {
#ifdef A
public:
#endif
#ifdef B
private:
#endif
    void other_flags() {}
};
"""


MEMBER_TEMPLATE_CPP = """\
class Outer { template <class T> struct Hidden; };
template <> struct Outer::Hidden<int> { void member_template_spec() {} };
"""


@pytest.fixture
def correlated(tmp_path: Path) -> dict[str, bool]:
    return _run(
        tmp_path, {"flags.cpp": CORRELATED_CPP, "member.cpp": MEMBER_TEMPLATE_CPP}
    )


REDEFINED_CPP = """\
class Undefined {
#ifdef FEATURE
public:
#endif
#undef FEATURE
#ifdef FEATURE
private:
#endif
    void after_undef() {}
};
class DefinedBetween {
#ifndef LATE
public:
#endif
#define LATE
#ifndef LATE
private:
#endif
    void after_define() {}
};
class UndefinedInNested {
#ifdef NESTED
public:
#endif
    struct Inner {
#undef NESTED
    };
#ifdef NESTED
private:
#endif
    void after_nested_undef() {}
};
class ExpressionUndefined {
#if LEVEL > 1
public:
#endif
#undef LEVEL
#if LEVEL > 1
private:
#endif
    void after_expression_undef() {}
};
class UnrelatedDefine {
#ifdef FEATURE
public:
#endif
#define HELPER 1
#ifdef FEATURE
private:
#endif
    void after_unrelated_define() {}
};
"""


SCOPED_QUALIFIER_CPP = """\
namespace app { struct fmt {}; }
struct Foo { int v; };
struct Bar { int v; };

template <> struct fmt::formatter<Foo> {
    int format_beside_app_fmt(const Foo& f) const { return f.v; }
};

template <> struct ::fmt::formatter<Bar> {
    int format_from_global(const Bar& b) const { return b.v; }
};

namespace app {
class own { template <class T> struct formatter; };
template <> struct own::formatter<int> { void own_member_template() {} };
}

namespace lib { class V {}; }
namespace V { void beside_lib_v(); }
void V::beside_lib_v() {}
"""


@pytest.fixture
def redefined(tmp_path: Path) -> dict[str, bool]:
    return _run(
        tmp_path,
        {"redefined.cpp": REDEFINED_CPP, "scoped.cpp": SCOPED_QUALIFIER_CPP},
    )


ONE_BUILD_CPP = """\
class OuterFlag {
#ifdef FEATURE
public:
#endif
    class Inner {
#ifndef FEATURE
    public:
#endif
        void opposite_flags() {}
    };
};
class OuterSame {
#ifdef FEATURE
public:
#endif
    class Inner {
#ifdef FEATURE
    public:
#endif
        void same_flags_nested() {}
    };
};
class OuterBlock {
public:
#ifdef FEATURE
    class Inner {
#ifndef FEATURE
    public:
#endif
        void block_opposite() {}
    };
#endif
};
#ifndef WRAPPED
class Wrapped {
#ifdef WRAPPED
public:
#endif
    void wrapper_opposite() {}
};
#endif
class DefinedFirst {
#define EARLY
#ifdef EARLY
public:
#endif
#ifdef EARLY
private:
#endif
    void defined_before_tests() {}
};
"""


GUARDED_H = """\
#ifndef GUARDED_H
#define GUARDED_H
class Guarded {
#ifdef FEATURE
public:
#endif
    void guarded_public() {}
};
class GuardedPrivate {
#ifdef FEATURE
public:
#endif
#ifdef FEATURE
private:
#endif
    void guarded_private() {}
};
#endif
"""


LOOKUP_CPP = """\
namespace N { void alias_api(); }
namespace Alias = N;
void Alias::alias_api() {}

namespace outer { namespace inner { void nested_alias_api(); } }
namespace AN = outer::inner;
void AN::nested_alias_api() {}

namespace ext = lib::detail;
void ext::external_alias_api() {}

namespace Q { namespace W { void using_api(); } }
using namespace Q;
void W::using_api() {}

namespace { namespace Hidden { void anon_api(); } }
void Hidden::anon_api() {}

namespace S { static void via_alias(); }
namespace SA = S;
void SA::via_alias() {}

namespace app2 { class fmt2 { template <class T> struct formatter; }; }
using app2::fmt2;
template <> struct fmt2::formatter<int> { void using_decl_member_template() {} };

class Real { template <class T> struct Nested; };
using RealAlias = Real;
template <> struct RealAlias::Nested<int> { void type_alias_member_template() {} };

namespace { class anonfmt { template <class T> struct formatter; }; }
template <> struct anonfmt::formatter<int> { void anon_class_member_template() {} };

namespace { namespace ilib { template <class T> struct trait; } }
template <> struct ilib::trait<int> { void internal_lib_spec() {} };

namespace { namespace iv { struct Box; } }
struct iv::Box { void internal_out_of_line_class() {} };
"""


FRIENDS_CPP = """\
class Point {
    int x;
    friend bool operator==(const Point& a, const Point& b) { return a.x == b.x; }
    friend void swap_points(Point& a, Point& b) { int t = a.x; a.x = b.x; b.x = t; }
};
namespace { struct AnonFriend { friend void anon_friend(AnonFriend) {} }; }
"""


@pytest.fixture
def one_build(tmp_path: Path) -> dict[str, bool]:
    return _run(
        tmp_path,
        {
            "one_build.cpp": ONE_BUILD_CPP,
            "guarded.h": GUARDED_H,
            "lookup.cpp": LOOKUP_CPP,
            "friends.cpp": FRIENDS_CPP,
        },
    )


def test_a_function_defined_through_an_alias_is_not_dead(tmp_path: Path) -> None:
    source = """\
static int helper() { return 1; }

namespace N { int api(); }
namespace Alias = N;
int Alias::api() { return helper(); }
"""
    graph = _indexed(tmp_path, {"alias.cpp": source})
    config = default_dead_code_config(include_tests=True, include_classes=False)

    # The prototype `N::api` stays a node of its own, as for any namespace
    # function defined with a qualified name; this checks the definition.
    dead = {
        str(row["qualified_name"])
        for row in collect_dead_code(_Graph(graph), graph.project, config)
    }

    assert not {qn for qn in dead if qn.endswith((".Alias.api", ".helper"))}


ONE_LINKAGE_CPP = """\
struct X;
static void friend_after_static(X&);
struct X { friend void friend_after_static(X&) {} };

namespace FN {
struct Y;
static void friend_in_namespace(Y&);
struct Y { friend void friend_in_namespace(Y&) {} };
}

namespace FV { struct V2; static void friend_of_qualified_class(V2&); }
struct FV::V2 { friend void friend_of_qualified_class(V2&) {} };

namespace { namespace FH { struct Z; } }
struct FH::Z { friend void friend_in_internal_namespace(Z&) {} };

struct Pub;
void friend_declared_extern(Pub&);
struct Pub { friend void friend_declared_extern(Pub&) {} };

namespace N3 { static void alias_inside_namespace(); }
namespace W { namespace A = N3; }
void W::A::alias_inside_namespace() {}

namespace N4 { static void chained_alias(); }
namespace B1 = N4;
namespace B2 = B1;
void B2::chained_alias() {}

namespace N5 { void later_alias_public(); }
namespace W5 { namespace A5 = N5; }
void W5::A5::later_alias_public() {}

namespace { namespace H6 { void later_alias_internal(); } }
namespace W6 { namespace A6 = H6; }
void W6::A6::later_alias_internal() {}

namespace N7 { struct Box7 { void using_decl_later_part(); }; }
namespace W7 { using N7::Box7; }
void W7::Box7::using_decl_later_part() {}

namespace outer8 { namespace { namespace deep8 { void deep_internal(); } } }
void outer8::deep8::deep_internal() {}

namespace { static void twin(int); }
void twin(int) {}

static void const_param(int);
void const_param(const int n) {}

namespace { namespace detail { int hidden_twin(); } }
namespace detail { int named_twin(); }
int detail::named_twin() { return 1; }

namespace NI { inline namespace v1 { namespace api { void inline_api(); } } }
void NI::api::inline_api() {}

namespace NJ { inline namespace v1 { inline namespace v2 {
namespace api { void nested_inline_api(); }
} } }
void NJ::api::nested_inline_api() {}

namespace IS { inline namespace v1 { static void inline_static(); } }
void IS::inline_static() {}

namespace IP { inline namespace v1 { void inline_public(); } }
void IP::inline_public() {}

namespace NS { namespace { static void unnamed_static(); } void unnamed_static(); }
void NS::unnamed_static() {}
"""


@pytest.fixture
def linkage_check(tmp_path: Path) -> dict[tuple[str, int], bool]:
    # By name and line: a definition and the declaration before it can share
    # a qualified name, which `_one` cannot tell apart.
    graph = _indexed(tmp_path, {"one_linkage.cpp": ONE_LINKAGE_CPP})
    return {
        (str(props[cs.KEY_NAME]), int(props[cs.KEY_START_LINE])): bool(
            props[cs.KEY_IS_EXPORTED]
        )
        for props in graph.nodes.values()
        if cs.KEY_IS_EXPORTED in props and cs.KEY_START_LINE in props
    }


def test_a_friend_after_a_static_declaration_is_dead(tmp_path: Path) -> None:
    source = """\
static int callee() { return 1; }

struct X;
static int unused(X&);
struct X { friend int unused(X&) { return callee(); } };
"""
    graph = _indexed(tmp_path, {"friend.cpp": source})
    config = default_dead_code_config(include_tests=True, include_classes=False)

    dead = collect_dead_code(_Graph(graph), graph.project, config)

    assert {row["name"] for row in dead} >= {"unused", "callee"}


EXTENSIONS_SCALA = """\
object Ext {
  extension (x: Int) def twice: Int = x * 2
  extension (s: String)
    private def hiddenExt: Int = 1
    def shout: String = s
}
extension (x: Long) def topExt: Long = x
private object Closed { extension (x: Int) def closedExt: Int = x }
"""


@pytest.fixture
def extensions(tmp_path: Path) -> dict[str, bool]:
    return _run(tmp_path, {"Ext.scala": EXTENSIONS_SCALA})


def test_scala_extension_methods(extensions: dict[str, bool]) -> None:
    for symbol, is_exported in (
        ("twice", True),
        ("shout", True),
        ("topExt", True),
        ("hiddenExt", False),
        ("closedExt", False),
    ):
        assert _one(extensions, f".{symbol}") is is_exported, symbol
