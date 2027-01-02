"""A C++ call that writes its template arguments links as the plain call does."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_SOURCE = """#include <algorithm>
#include <memory>
#include <string>
#include <tuple>

template <typename T> T same(T v) { return v; }
template <typename T> T blank() { return T(); }

struct Json {
    template <typename T> T put(T v) { return v; }
    template <typename T> static T make(T v) { return v; }
    template <typename T> Json& with(T) { return *this; }
    int bare(int v) { return put<int>(v); }
    int through_this(int v) { return this->put<int>(v); }
};
struct Child : Json {};
struct Other {
    template <typename T> T put(T v) { return v; }
    template <typename T> T get(int v) { return T(v); }
    template <typename T> T max(T a, T) { return a; }
    template <typename T> static T make(T v) { return v; }
};
template <typename T> struct Box {
    explicit Box(T v) : v(v) {}
    template <typename U> static U of(T v) { return U(v); }
    T v;
};

namespace ns {
template <typename T> T same(T v) { return v; }
struct Json { template <typename T> static T make(T v) { return v; } };
}

int free_call() { return same<int>(1); }
int no_argument() { return blank<int>(); }
int nested_arguments() { return same<Box<int>>(Box(1)).v; }
std::string scoped_argument(std::string s) { return same<std::string>(s); }
int global_call() { return ::same<int>(1); }
int namespace_call() { return ns::same<int>(1); }
int namespace_scoped(std::string s) { return ns::same<std::string>(s).size(); }
namespace alias = ns;
int namespace_alias(std::string s) { return alias::same<std::string>(s).size(); }

int member(Json& j) { return j.put<int>(1); }
int pointer(Json* j) { return j->put<int>(1); }
int smart_pointer(std::unique_ptr<Json>& j) { return j->put<int>(1); }
int keyword(Json& j) { return j.template put<int>(1); }
int inherited(Child& c) { return c.put<int>(1); }
int member_scoped(Json& j, std::string s) { return j.put<std::string>(s).size(); }
int other_class(Other& o) { return o.put<int>(1); }
int chain(Json& j) { return j.with<int>(1).put<int>(2); }

int static_call() { return Json::make<int>(1); }
int static_scoped(std::string s) { return Json::make<std::string>(s).size(); }
int static_in_namespace() { return ns::Json::make<int>(1); }
int static_of_template() { return Box<int>::of<int>(1); }

struct Conf {
    template <typename T> T get(int v) { return T(v); }
    template <typename T> static T from(int v) { return T(v); }
};
template <> int Conf::get<int>(int v) { return v + 1; }
template <> int Conf::from<int>(int v) { return v + 1; }
template <typename T> T pick(T v) { return v; }
template <> int pick<int>(int v) { return v + 1; }

int specialized(Conf& c) { return c.get<int>(1); }
long not_specialized(Conf& c) { return c.get<long>(1); }
int specialized_static() { return Conf::from<int>(1); }
int specialized_free() { return pick<int>(1); }
int not_the_specialized_class(Other& o) { return o.get<int>(1); }

namespace matchers {
namespace internal {
template <typename T> struct Ref;
template <typename T> struct Ref<T&> { explicit Ref(T&) {} };
}
template <typename T> internal::Ref<T&> ref(T& x) { return internal::Ref<T&>(x); }
}

namespace range {
int low = 1;
bool outside(int a, int b, int high) { return low < a || b > (high); }
bool below(int a) { return low < a; }
}
namespace level { int low(int v) { return v; } }
int standard(int a, int b) { return std::max<int>(a, b); }
int element(std::tuple<int>& t) { return std::get<0>(t); }
int cast(double d) { return static_cast<int>(d); }
template <typename T> int any_type(T& x) { return x.template put<int>(1); }
template <typename T> void one_candidate(T& x) { x.template with<int>(1); }
int build() { return Box<int>(1).v; }
"""

# g++ runs the same function for every caller here.
_TARGETS = {
    "free_call": "same",
    "no_argument": "blank",
    "scoped_argument": "same",
    "global_call": "same",
    "namespace_call": "ns.same",
    "namespace_scoped": "ns.same",
    "namespace_alias": "ns.same",
    "Json.bare": "Json.put",
    "Json.through_this": "Json.put",
    "member": "Json.put",
    "pointer": "Json.put",
    "smart_pointer": "Json.put",
    "keyword": "Json.put",
    "inherited": "Json.put",
    "member_scoped": "Json.put",
    "other_class": "Other.put",
    "static_call": "Json.make",
    "static_scoped": "Json.make",
    "static_in_namespace": "ns.Json.make",
    "static_of_template": "Box.of",
    "specialized": "Conf.get<int>",
    "not_specialized": "Conf.get",
    "specialized_static": "Conf.from<int>",
    "specialized_free": "pick<int>",
    "not_the_specialized_class": "Other.get",
}


type Links = dict[str, dict[str, str]]


def _links(updater: GraphUpdater, kind: cs.RelationshipType) -> Links:
    links: Links = {}
    for call in get_relationships(updater.ingestor, kind):
        caller = str(call.args[0][2]).removeprefix("args.main.")
        target = str(call.args[2][2]).removeprefix("args.main.")
        props = call.kwargs.get("properties") or {}
        links.setdefault(caller, {})[target] = str(props.get(cs.KEY_RESOLUTION))
    return links


@pytest.fixture(scope="module")
def updater(tmp_path_factory: pytest.TempPathFactory) -> GraphUpdater:
    root = tmp_path_factory.mktemp("explicit") / "args"
    root.mkdir()
    (root / "main.cpp").write_text(_SOURCE, encoding="utf-8")
    return create_and_run_updater(root, MagicMock(), skip_if_missing="cpp")


@pytest.fixture(scope="module")
def calls(updater: GraphUpdater) -> Links:
    return _links(updater, cs.RelationshipType.CALLS)


@pytest.mark.parametrize(("caller", "target"), _TARGETS.items())
def test_explicit_template_arguments_link_the_function(
    calls: Links, caller: str, target: str
) -> None:
    assert calls.get(caller) == {target: cs.EdgeResolution.EXACT}


def test_a_chain_is_typed_through_an_explicit_call(
    calls: Links,
) -> None:
    assert calls["chain"] == {
        "Json.with": cs.EdgeResolution.EXACT,
        "Json.put": cs.EdgeResolution.EXACT,
    }


def test_an_unknown_receiver_keeps_the_one_candidate_as_a_guess(calls: Links) -> None:
    assert calls["one_candidate"] == {"Json.with": cs.EdgeResolution.HEURISTIC}


@pytest.mark.parametrize("caller", ["build", "nested_arguments"])
def test_an_explicit_construction_runs_the_constructor(
    calls: Links, caller: str
) -> None:
    assert calls[caller].get("Box.Box") == cs.EdgeResolution.EXACT


def test_an_explicit_construction_builds_the_partial_specialization(
    updater: GraphUpdater,
) -> None:
    built = _links(updater, cs.RelationshipType.INSTANTIATES)
    assert built["matchers.ref"] == {
        "matchers.internal.Ref<T&>": cs.EdgeResolution.EXACT
    }


@pytest.mark.parametrize(
    "caller",
    ["range.outside", "range.below", "standard", "element", "cast", "any_type"],
)
def test_what_names_no_known_function_gets_no_link(calls: Links, caller: str) -> None:
    assert caller not in calls


def test_a_file_waits_for_the_plain_name_and_for_no_cast(updater: GraphUpdater) -> None:
    waiting = updater.factory.import_processor.unresolved_references["args.main"]
    assert "max" in waiting
    assert not {"max<int>", "static_cast"} & set(waiting)


_RESULTS = """#include <memory>
#include <string>

struct Widget { int draw() { return 1; } int size() { return 1; } };
struct Other { int draw() { return 2; } };
struct Made { int draw() { return 3; } };

struct Factory {
    template <typename T> T get() { return T(); }
    template <typename T> std::shared_ptr<T> share() { return std::make_shared<T>(); }
    template <int N, typename K, typename T> T third(K) { return T(); }
    template <typename T> Other fixed(T) { return Other(); }
    template <typename... Ts> Ts pack();
    int on_this() { return this->get<Widget>().draw(); }
};
template <> Made Factory::get<Made>() { return Made(); }
struct Shelf {
    struct U { int draw() { return 4; } };
    template <typename U> U hides() { return U(); }
    template <typename K, typename T> T get(K) { return T(); }
    template <typename T> T made();
};
namespace store {
template <typename T> struct Crate {
    template <typename K, typename U> U made(K);
};
}
namespace store {
template <> struct Crate<long> {
    template <typename U> int count(U) { return 1; }
    template <typename U> static int many(U) { return 1; }
};
template <typename T> struct Tray {
    template <typename U> static int many(U) { return 2; }
};
template <> struct Tray<store::Crate<int>> {
    template <typename U> static int many(U) { return 3; }
};
}
template <typename T> T Shelf::made() { return T(); }
template <typename T> template <typename K, typename U>
U store::Crate<T>::made(K) { return U(); }
template <typename T> struct Box {
    T v;
    template <typename U> T held(U) { return v; }
};

int given(Factory& f) { return f.get<Widget>().draw(); }
int given_again(Factory* f) { return f->get<Other>().draw(); }
int specialized(Factory& f) { return f.get<Made>().draw(); }
int shared(Factory& f) { return f.share<Other>()->draw(); }
int later_argument(Factory& f) { return f.third<3, int, Other>(1).draw(); }
int own_type(Factory& f) { return f.fixed<Widget>(Widget()).draw(); }
int library_type(Factory& f) { return f.get<std::string>().size(); }
int other_class(Shelf& s) { return s.get<int, Other>(1).draw(); }
int hidden_class(Shelf& s) { return s.hides<Other>().draw(); }
int specialized_class() { return store::Crate<long>::many<int>(1); }
int specialized_by_path() { return ::store::Tray<store::Crate<int>>::many<int>(1); }
int general_class() { return store::Tray<int>::many<int>(1); }
int outside(Shelf& s) { return s.made<Widget>().draw(); }
int outside_a_template(store::Crate<int>& c) { return c.made<int, Made>(1).draw(); }
template <typename T> int callers_own(Factory& f) { return f.get<T>().size(); }
int of_the_class(Box<Other>& b) { return b.held<int>(1).size(); }
"""

# What each caller calls on the result, and how sure the link is. g++ runs the
# same functions, but for the last two: it is not known there what `T` is, so
# the one `size` of the project is a guess, as it is for a plain call.
_ON_RESULTS = {
    "Factory.on_this": ("Widget.draw", cs.EdgeResolution.EXACT),
    "given": ("Widget.draw", cs.EdgeResolution.EXACT),
    "given_again": ("Other.draw", cs.EdgeResolution.EXACT),
    "specialized": ("Made.draw", cs.EdgeResolution.EXACT),
    "shared": ("Other.draw", cs.EdgeResolution.EXACT),
    "later_argument": ("Other.draw", cs.EdgeResolution.EXACT),
    "own_type": ("Other.draw", cs.EdgeResolution.EXACT),
    # Two classes of one file have a `get` and a `made` of their own.
    "other_class": ("Other.draw", cs.EdgeResolution.EXACT),
    # The template's own `U` hides the class `Shelf::U`.
    "hidden_class": ("Other.draw", cs.EdgeResolution.EXACT),
    "specialized_class": ("store.Crate<long>.many", cs.EdgeResolution.EXACT),
    "specialized_by_path": (
        "store.Tray<store::Crate<int>>.many",
        cs.EdgeResolution.EXACT,
    ),
    "general_class": ("store.Tray.many", cs.EdgeResolution.EXACT),
    "outside": ("Widget.draw", cs.EdgeResolution.EXACT),
    "outside_a_template": ("Made.draw", cs.EdgeResolution.EXACT),
    "callers_own": ("Widget.size", cs.EdgeResolution.HEURISTIC),
    "of_the_class": ("Widget.size", cs.EdgeResolution.HEURISTIC),
}


@pytest.fixture(scope="module")
def on_results(tmp_path_factory: pytest.TempPathFactory) -> Links:
    root = tmp_path_factory.mktemp("results") / "args"
    root.mkdir()
    (root / "main.cpp").write_text(_RESULTS, encoding="utf-8")
    return _links(
        create_and_run_updater(root, MagicMock(), skip_if_missing="cpp"),
        cs.RelationshipType.CALLS,
    )


_MAKERS = {
    *(f"Factory.{name}" for name in ("get", "get<Made>", "share", "third", "fixed")),
    "Shelf.get",
    "Shelf.made",
    "Shelf.hides",
    "store.Crate.made",
    "Box.held",
}


@pytest.mark.parametrize(("caller", "link"), _ON_RESULTS.items())
def test_what_a_template_call_returns_types_the_next_call(
    on_results: Links, caller: str, link: tuple[str, str]
) -> None:
    links = on_results[caller]
    called = {target: how for target, how in links.items() if target not in _MAKERS}
    target, how = link
    assert called == {target: how}


def test_a_library_type_a_template_call_returns_is_no_class_of_the_project(
    on_results: Links,
) -> None:
    assert set(on_results["library_type"]) == {"Factory.get"}


_PACKS = """
struct Wrong { int draw() { return 1; } };
struct Other { int draw() { return 2; } };
// The template's own `T` hides this class too.
struct T { int draw() { return 3; } };
struct Made {
    template <typename... P, typename T> T types(T v) { return v; }
    template <int... N, typename T> T values(T v) { return v; }
    template <template <typename> class... C, typename T> T templates(T v) { return v; }
    template <typename T, typename... P> T first(P... p) { return T(); }
};
int after_types(Made& m) { return m.types<int, Wrong>(Other{}).draw(); }
int after_values(Made& m) { return m.values<1, 2>(Other{}).draw(); }
int after_templates(Made& m) { return m.templates<Box, Wrong>(Other{}).draw(); }
int before_pack(Made& m) { return m.first<Other, Wrong>(Wrong{}).draw(); }
"""


def test_a_parameter_after_a_pack_takes_no_written_argument(tmp_path: Path) -> None:
    # The pack takes every argument the call writes, and C++ deduces the rest.
    root = tmp_path / "args"
    root.mkdir()
    (root / "main.cpp").write_text(_PACKS, encoding="utf-8")
    links = _links(
        create_and_run_updater(root, MagicMock(), skip_if_missing="cpp"),
        cs.RelationshipType.CALLS,
    )
    assert {caller: set(links[caller]) for caller in links} == {
        "after_types": {"Made.types"},
        "after_values": {"Made.values"},
        "after_templates": {"Made.templates"},
        "before_pack": {"Made.first", "Other.draw"},
    }


_CHOICES = """#include <memory>
template <bool B> int flag() { return B; }
struct Switch {
    template <bool B> int on() { return B; }
    template <bool B> static int of() { return B; }
    int low = 1;
};
int a_condition() { return flag<true && true>(); }
int member_condition(Switch& s) { return s.on<true || false>(); }
int static_condition() { return Switch::of<true || false>(); }
bool comparison(Switch& s, int a, int b, int high) { return s.low < a || b > (high); }

template <class T> int pick(T) { return 1; }
template <class T> int pick(T, T) { return 2; }
template <> int pick<int>(int, int) { return 3; }
int one_argument() { return pick<int>(1); }
int two_arguments() { return pick<int>(1, 2); }

struct Other { int draw() { return 1; } };
struct Factory {
    struct T { int draw() { return 2; } };
    template <class T> std::shared_ptr<T> share() { return nullptr; }
    std::shared_ptr<T> plain() { return nullptr; }
};
int hidden_class(Factory& f) { return f.share<Other>()->draw(); }
int own_class(Factory& f) { return f.plain()->draw(); }

namespace a {
template <class T> struct Box { template <class U> static int many(U) { return 1; } };
template <> struct Box<int> { template <class U> static int many(U) { return 2; } };
}
namespace inner {
namespace a {
template <class T> struct Box { template <class U> static int many(U) { return 3; } };
}
int inside() { return a::Box<int>::many<int>(1); }
}
int outside() { return a::Box<int>::many<int>(1); }
"""

_CHOSEN = {
    "a_condition": {"flag"},
    "member_condition": {"Switch.on"},
    "static_condition": {"Switch.of"},
    "comparison": set(),
    # The specialization is one of the overload with two parameters.
    "one_argument": {"pick"},
    "two_arguments": {"pick<int>"},
    # The template's own `T` hides the class, held by a pointer as well.
    "hidden_class": {"Factory.share", "Other.draw"},
    "own_class": {"Factory.plain", "Factory.T.draw"},
    # `inner::a` has a `Box` of its own, without a specialization.
    "inner.inside": {"inner.a.Box.many"},
    "outside": {"a.Box<int>.many"},
}


@pytest.fixture(scope="module")
def choices(tmp_path_factory: pytest.TempPathFactory) -> Links:
    root = tmp_path_factory.mktemp("choices") / "args"
    root.mkdir()
    (root / "main.cpp").write_text(_CHOICES, encoding="utf-8")
    return _links(
        create_and_run_updater(root, MagicMock(), skip_if_missing="cpp"),
        cs.RelationshipType.CALLS,
    )


@pytest.mark.parametrize(("caller", "targets"), _CHOSEN.items())
def test_a_template_call_reaches_the_function_cpp_runs(
    choices: Links, caller: str, targets: set[str]
) -> None:
    assert choices.get(caller, {}) == dict.fromkeys(targets, cs.EdgeResolution.EXACT)


_OVERLOADS = """
struct Good { int draw() { return 1; } };
struct Bad { int draw() { return 2; } };
struct Other { int draw() { return 3; } };
struct Counted {
    template <class T> Good get(T) { return {}; }
    template <class T> Bad get(T, T) { return {}; }
};
template <> Bad Counted::get<int>(int, int) { return {}; }
int takes_one(Counted& c) { return c.get<int>(1).draw(); }
int takes_two(Counted& c) { return c.get<int>(1, 2).draw(); }

struct Mixed {
    Bad on(int) { return {}; }
    template <class T> Good on(T) { return {}; }
};
int of_a_template(Mixed& m) { return m.on<int>(1).draw(); }

struct Shaped {
    template <class T> Good at(T) { return {}; }
    template <class T> Bad at(T*) { return {}; }
};
template <> Bad Shaped::at<int>(int*) { return {}; }
int any_of_three(Shaped& s) { return s.at<int>(1).draw(); }

template <class T> int pick(T) { return 1; }
template <class T> int pick(T*) { return 2; }
template <> int pick<int>(int*) { return 3; }
int any_free() { return pick<int>(1); }

namespace a { struct Maker { template <class T> T get() { return {}; } }; }
namespace b {
struct Maker {
    struct T { int draw() { return 4; } };
    template <class U> T get() { return {}; }
};
}
int of_a(a::Maker& m) { return m.get<Other>().draw(); }
int of_b(b::Maker& m) { return m.get<Other>().draw(); }

namespace c {
template <class T> struct Maker { struct Deep { template <class V> V get(); }; };
}
template <class T> template <class V> V c::Maker<T>::Deep::get() { return {}; }
int of_deep(c::Maker<int>::Deep& m) { return m.get<Other>().draw(); }

struct Brief {
    Good as(auto) { return {}; }
    Bad as(int, auto&... rest) { return {}; }
    Bad as(Other) { return {}; }
};
int of_auto(Brief& b) { return b.as<int>(1).draw(); }
"""

_FITTING = {
    "takes_one": ({"Counted.get", "Good.draw"}, cs.EdgeResolution.EXACT),
    "takes_two": ({"Counted.get<int>", "Bad.draw"}, cs.EdgeResolution.EXACT),
    # `on<int>` cannot name the function that is no template.
    "of_a_template": ({"Mixed.on@15", "Good.draw"}, cs.EdgeResolution.EXACT),
    # An `auto` parameter makes a template as well.
    "of_auto": ({"Brief.as", "Brief.as@49"}, cs.EdgeResolution.OVERLOAD),
    # Either template can be the one specialized.
    "any_of_three": (
        {"Shaped.at", "Shaped.at@21", "Shaped.at<int>"},
        cs.EdgeResolution.OVERLOAD,
    ),
    "any_free": ({"pick", "pick@27", "pick<int>"}, cs.EdgeResolution.OVERLOAD),
    # Two namespaces have a `Maker`; only one's `T` is a template parameter.
    "of_a": ({"a.Maker.get", "Other.draw"}, cs.EdgeResolution.EXACT),
    "of_b": ({"b.Maker.get", "b.Maker.T.draw"}, cs.EdgeResolution.EXACT),
    "of_deep": ({"c.Maker.Deep.get", "Other.draw"}, cs.EdgeResolution.EXACT),
}


@pytest.fixture(scope="module")
def overloads(tmp_path_factory: pytest.TempPathFactory) -> Links:
    root = tmp_path_factory.mktemp("overloads") / "args"
    root.mkdir()
    (root / "main.cpp").write_text(_OVERLOADS, encoding="utf-8")
    return _links(
        create_and_run_updater(root, MagicMock(), skip_if_missing="cpp"),
        cs.RelationshipType.CALLS,
    )


@pytest.mark.parametrize(("caller", "link"), _FITTING.items())
def test_a_template_call_reaches_only_overloads_it_can_be(
    overloads: Links, caller: str, link: tuple[set[str], str]
) -> None:
    targets, how = link
    assert overloads[caller] == dict.fromkeys(targets, how)
