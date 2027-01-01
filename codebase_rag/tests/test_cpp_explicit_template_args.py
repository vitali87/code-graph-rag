"""A C++ call that writes its template arguments links as the plain call does."""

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
