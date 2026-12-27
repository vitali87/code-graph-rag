"""C++ pointees, inferred locals and range variables (#3087)."""

from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.test_rename_op import _index, _write

_HEADER = """#pragma once
#include <array>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>
struct Widget { int draw() const { return 1; } void reset() {} };
struct Gadget { int draw() const { return 2; } };
std::unique_ptr<Widget> make_widget();
"""


def _calls(root: Path, mock: MagicMock, source: str) -> Counter[tuple[str, str, str]]:
    _write(root, "widgets.hpp", _HEADER)
    _write(root, "app.cpp", '#include "widgets.hpp"\n' + source)
    graph = _index(root, mock)
    return Counter(
        (
            src.rsplit(".", 1)[-1],
            ".".join(dst.split(".")[-2:]),
            str(props[cs.KEY_RESOLUTION]),
        )
        for src, rel, dst, props in graph.edges
        if rel == cs.RelationshipType.CALLS and dst.endswith((".draw", ".reset"))
    )


def test_smart_pointer_access_and_wrapper_methods(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
int direct(std::unique_ptr<Widget> w) { return w->draw(); }
int shared(const std::shared_ptr<Gadget>& g) { return g->draw(); }
int weak(std::weak_ptr<Widget> p) { return p.lock()->draw(); }
int local(std::weak_ptr<Gadget> p) { auto g = p.lock(); return g->draw(); }
int value(std::optional<Widget> o) { return o.value().draw(); }
int arrow(std::optional<Gadget> o) { return o->draw(); }
int deref(std::shared_ptr<Widget> w) { return (*w).draw(); }
int star(std::optional<Gadget> o) { return (*o).draw(); }
void wrapper(std::unique_ptr<Widget> w) { w.reset(); }
""",
    )
    assert calls == Counter(
        (name, owner + ".draw", cs.EdgeResolution.EXACT)
        for name, owner in (
            ("direct", "Widget"),
            ("shared", "Gadget"),
            ("weak", "Widget"),
            ("local", "Gadget"),
            ("value", "Widget"),
            ("arrow", "Gadget"),
            ("deref", "Widget"),
            ("star", "Gadget"),
        )
    )


def test_auto_uses_the_constructor_or_declared_return(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
std::unique_ptr<Widget> make_widget() { return std::make_unique<Widget>(); }
Gadget build() { return {}; }
struct MakerClass {
    static std::unique_ptr<Widget> make() { return std::make_unique<Widget>(); }
};
int qualified() { auto p=MakerClass::make(); return p->draw(); }
int factory() { auto p = make_widget(); return p->draw(); }
int chained() { return make_widget()->draw(); }
int plain() { auto g = build(); return g.draw(); }
int unique() { auto p = std::make_unique<Widget>(); return p->draw(); }
int shared() { auto p = std::make_shared<Gadget>(); return p->draw(); }
int raw() { auto* p = new Widget(); int n=p->draw(); delete p; return n; }
int ctor() { auto w = Widget(); return w.draw(); }
int brace() { auto g = Gadget{}; return g.draw(); }
template<class F> int unknown(F f) { auto x = f(); return x.draw(); }
using Maker = Gadget (*)();
int hidden(Maker build) { auto x = build(); return x.draw(); }
""",
    )
    assert calls == Counter(
        (name, owner + ".draw", cs.EdgeResolution.EXACT)
        for name, owner in (
            ("factory", "Widget"),
            ("qualified", "Widget"),
            ("chained", "Widget"),
            ("plain", "Gadget"),
            ("unique", "Widget"),
            ("shared", "Gadget"),
            ("raw", "Widget"),
            ("ctor", "Widget"),
            ("brace", "Gadget"),
        )
    )


def test_range_type_stays_inside_the_loop(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
int values(const std::vector<Widget>& ws) {
    int n=0; for (const auto& w:ws) n+=w.draw(); return n;
}
int pointers(const std::list<std::unique_ptr<Gadget>>& gs) {
    int n=0; for (const auto& g:gs) n+=g->draw(); return n;
}
int shadow(Widget w, const std::array<Gadget,2>& gs) {
    int n=w.draw();
    for (const auto& w:gs) n+=w.draw();
    return n+w.draw();
}
""",
    )
    assert calls == Counter(
        {
            ("values", "Widget.draw", cs.EdgeResolution.EXACT): 1,
            ("pointers", "Gadget.draw", cs.EdgeResolution.EXACT): 1,
            ("shadow", "Widget.draw", cs.EdgeResolution.EXACT): 2,
            ("shadow", "Gadget.draw", cs.EdgeResolution.EXACT): 1,
        }
    )


def test_inferred_type_obeys_scope_and_field_ownership(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
struct Page {
    std::shared_ptr<Widget> owner;
    std::vector<std::unique_ptr<Gadget>> elements;
    int count() {return owner->draw();}
    int first() {return elements[0]->draw();}
    int total() {int n=0; for (const auto& g: elements) n+=g->draw(); return n;}
};
int nested(Page& page) { return page.owner->draw(); }
int local() {
    auto p=std::make_shared<Widget>();
    int n=p->draw();
    { Gadget p; n+=p.draw(); }
    return n+p->draw();
}
""",
    )
    assert calls == Counter(
        {
            ("count", "Widget.draw", cs.EdgeResolution.EXACT): 1,
            ("first", "Gadget.draw", cs.EdgeResolution.EXACT): 1,
            ("total", "Gadget.draw", cs.EdgeResolution.EXACT): 1,
            ("nested", "Widget.draw", cs.EdgeResolution.EXACT): 1,
            ("local", "Widget.draw", cs.EdgeResolution.EXACT): 2,
            ("local", "Gadget.draw", cs.EdgeResolution.EXACT): 1,
        }
    )


def test_a_name_of_unknown_type_hides_the_outer_one(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
int hidden(std::shared_ptr<Gadget> (*maker)()) {
    auto p = std::make_shared<Widget>();
    { auto p = maker(); p->draw(); }
    return p->draw();
}
""",
    )
    assert calls == Counter({("hidden", "Widget.draw", cs.EdgeResolution.EXACT): 1})


def test_a_type_means_what_it_does_where_it_is_written(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        "lib.hpp",
        """#include <memory>
namespace lib {
struct Part { int draw() { return 3; } };
std::shared_ptr<Part> make();
struct Box { std::shared_ptr<Part> part; struct Lid { int draw() { return 4; } };
    std::shared_ptr<Lid> lid(); };
}
""",
    )
    _write(
        temp_repo,
        "app.cpp",
        """#include "lib.hpp"
struct Part { int draw() { return 5; } };
struct Lid { int draw() { return 6; } };
std::shared_ptr<lib::Part> lib::make() { return nullptr; }
std::shared_ptr<lib::Box::Lid> lib::Box::lid() { auto l = lid(); l->draw(); return l; }
int factory() { auto p = lib::make(); return p->draw(); }
int field(lib::Box& box) { return box.part->draw(); }
int own() { auto p = std::make_shared<Part>(); return p->draw(); }
""",
    )
    graph = _index(temp_repo, mock_ingestor)
    root = temp_repo.name
    assert {
        (src.rsplit(".", 1)[-1], dst.removeprefix(f"{root}."))
        for src, rel, dst, _ in graph.edges
        if rel == cs.RelationshipType.CALLS and dst.endswith(".draw")
    } == {
        ("factory", "lib.lib.Part.draw"),
        ("field", "lib.lib.Part.draw"),
        ("own", "app.Part.draw"),
        ("lid", "lib.lib.Box.Lid.draw"),
    }


def test_the_called_member_decides_the_receiver(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
struct Shelf {
    Widget item;
    Widget at;
    std::shared_ptr<Widget> make() { return nullptr; }
    std::shared_ptr<Gadget> make(int) { return nullptr; }
    int explicit_field(Gadget item) { return this->item.draw(); }
    int none() { auto p = make(); return p->draw(); }
    int one() { auto p = make(1); return p->draw(); }
    Gadget* get() { return nullptr; }
    int draw() { return 0; }
};
struct Bag {
    Widget& operator[](int) { return item; }
    int draw() { return 0; }
    Widget item;
};
int payload(std::shared_ptr<Shelf> p) { return p->get()->draw(); }
int wrapper(std::shared_ptr<Shelf> p) { return p.get()->draw(); }
int index(Bag bag) { return bag[0].draw(); }
int array() { Bag bags[3]; return bags[0].draw(); }
int plain(Gadget* items) { return items[1].draw(); }
""",
    )
    assert calls == Counter(
        (name, owner + ".draw", cs.EdgeResolution.EXACT)
        for name, owner in (
            ("explicit_field", "Widget"),
            ("none", "Widget"),
            ("one", "Gadget"),
            ("payload", "Gadget"),
            ("wrapper", "Shelf"),
            ("index", "Widget"),
            ("array", "Bag"),
            ("plain", "Gadget"),
        )
    )


def test_a_chained_call_reaches_the_class_the_inner_call_returns(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        "panel.hpp",
        """#pragma once
#include "widgets.hpp"
class Panel {
public:
  Widget& first() { return held; }
  Gadget* second() { return nullptr; }
  std::unique_ptr<Widget> const& owned() { return kept; }
  Panel& self() { return *this; }
  std::string label() { return {}; }
  int inside() { return this->second()->draw(); }
  Widget held;
  std::unique_ptr<Widget> kept;
};
struct Frame { Panel panel; };
namespace other { using Gadget = std::vector<int>; using Panel = int; }
""",
    )
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """#include "panel.hpp"
int reference(Panel& p) { return p.first().draw(); }
int pointer(Panel* p) { return p->second()->draw(); }
int smart(Panel& p) { return p.owned()->draw(); }
int longer(Panel& p) { return p.self().self().second()->draw(); }
int member(Frame& f) { return f.panel.self().first().draw(); }
int field(Panel& p) { return p.self().held.draw(); }
void outside(Panel& p) { p.label().reset(); }
""",
    )
    assert calls == Counter(
        (name, owner + ".draw", cs.EdgeResolution.EXACT)
        for name, owner in (
            ("inside", "Gadget"),
            ("reference", "Widget"),
            ("pointer", "Gadget"),
            ("smart", "Widget"),
            ("longer", "Gadget"),
            ("member", "Widget"),
            ("field", "Widget"),
        )
    )


def _exact(*reached: tuple[str, str]) -> Counter[tuple[str, str, str]]:
    return Counter(
        (name, f"{owner}.draw", cs.EdgeResolution.EXACT) for name, owner in reached
    )


def test_casts_conditions_and_built_objects_name_their_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
struct Shape { virtual ~Shape() {} };
struct Box : Widget, Shape {
    Widget* inner();
    int own() { auto w = inner(); return w->draw(); }
    int tested() { if (auto w = inner()) return w->draw(); return 0; }
    int looped() { while (auto w = inner()) { return w->draw(); } return 0; }
};
Widget* Box::inner() { return this; }
int cast(Shape* s) { return dynamic_cast<Box*>(s)->draw(); }
int cast_test(Shape const* s) {
    if (auto const* g = dynamic_cast<Gadget const*>(s)) return g->draw();
    return 0;
}
int cast_shared(std::shared_ptr<Shape> s) {
    return std::dynamic_pointer_cast<Gadget>(s)->draw();
}
int c_cast(void* p) { return ((Widget*)p)->draw(); }
int c_cast_result(void* p) { return ((Box*)p)->inner()->draw(); }
int built() { return Widget().draw(); }
int braced() { return Gadget{}.draw(); }
""",
    )
    assert calls == _exact(
        ("own", "Widget"),
        ("tested", "Widget"),
        ("looped", "Widget"),
        ("cast", "Widget"),
        ("cast_test", "Gadget"),
        ("cast_shared", "Gadget"),
        ("c_cast", "Widget"),
        ("c_cast_result", "Widget"),
        ("built", "Widget"),
        ("braced", "Gadget"),
    )


def test_elements_and_mapped_values_name_their_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
#include <map>
int first(std::vector<Widget*> const& w) { return w.front()->draw(); }
int last(std::vector<std::shared_ptr<Gadget>> const& g) { return g.back()->draw(); }
int at(std::vector<Widget> const& w) { return w.at(0).draw(); }
int index(std::array<Gadget, 2> const& g) { return g[1].draw(); }
int mapped(std::map<std::string, Widget> w) { return w["a"].draw(); }
int assigned(std::map<int, Gadget> g) { auto& x = g[1] = Gadget(); return x.draw(); }
""",
    )
    assert calls == _exact(
        ("first", "Widget"),
        ("last", "Gadget"),
        ("at", "Widget"),
        ("index", "Gadget"),
        ("mapped", "Widget"),
        ("assigned", "Gadget"),
    )


def test_a_projects_own_names_for_standard_wrappers(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `Gadget` is a class here, and another file's name for a list.
    _write(
        temp_repo,
        "other.hpp",
        "#pragma once\n#include <vector>\nnamespace o { struct P {}; "
        "using Gadget = std::vector<P>; }\n",
    )
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
template <class T> using Ptr = std::shared_ptr<T>;
using Widgets = std::vector<Widget const*>;
int pointed(Ptr<Widget> const& w) { return w->draw(); }
int listed(Widgets const& w) { return w[0]->draw(); }
int ranged(Widgets const& all) { for (auto const* w : all) return w->draw(); return 0; }
int nested(std::vector<Ptr<Gadget const>> const& g) { return g.front()->draw(); }
int plain(Gadget const& g) { auto const& same = g; return same.draw(); }
""",
    )
    assert calls == _exact(
        ("pointed", "Widget"),
        ("listed", "Widget"),
        ("ranged", "Widget"),
        ("nested", "Gadget"),
        ("plain", "Gadget"),
    )


def test_a_member_function_looks_in_the_namespace_of_its_class_first(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    for space in ("a", "b"):
        _write(
            temp_repo,
            f"{space}.hpp",
            f"#pragma once\nnamespace {space} {{ struct Node {{ int draw() const {{ return 1; }} "
            "}; struct Item; }\n",
        )
    _write(
        temp_repo,
        "view.hpp",
        '#pragma once\n#include <vector>\n#include "a.hpp"\n#include "b.hpp"\n'
        "namespace b { struct Item; }\n"
        "namespace a { struct View { int show(std::vector<Node*> const& n); }; }\n",
    )
    _write(
        temp_repo,
        "view.cpp",
        '#include "view.hpp"\nusing namespace a;\nusing namespace b;\n'
        "int View::show(std::vector<Node*> const& n) { return n.front()->draw(); }\n",
    )
    reached = {
        (dst, props[cs.KEY_RESOLUTION])
        for _, rel, dst, props in _index(temp_repo, mock_ingestor).edges
        if rel == cs.RelationshipType.CALLS and dst.endswith(".draw")
    }
    assert [(dst.split(".", 1)[1], kind) for dst, kind in reached] == [
        ("a.a.Node.draw", cs.EdgeResolution.EXACT)
    ]


def test_two_overloads_of_one_class_are_one_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """
struct Panel {
    void draw(int& depth) {}
    void draw(int const& depth) const {}
};
void every(std::vector<Panel const*> const& all) { for (auto const* p : all) p->draw(1); }
""",
    )
    assert {(name, owner.partition("@")[0]) for name, owner, _ in calls} == {
        ("every", "Panel.draw")
    }
