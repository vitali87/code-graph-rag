"""C++ call lookup must retain the namespace a qualifier or using names."""

from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_FILES = {
    "text.h": """#pragma once
namespace app { namespace text {
int pad(int);
int trim(int);
} }
namespace aaa { int pad(int); int trim(int); }
namespace rival::text { int pad(int); }
#include <cstdlib>
""",
    "text.cpp": """#include "text.h"
namespace app { namespace text {
int pad(int x) { return x + 1; }
int trim(int x) { return x - 1; }
} }
""",
    "aaa.cpp": """#include "text.h"
namespace aaa {
int abs(int x) { return x; }
int pad(int x) { return x * 2; }
int trim(int x) { return x * 3; }
}
namespace rival::text { int pad(int x) { return x; } }
""",
    "main.cpp": """#include "text.h"
namespace t = app::text;

int qualified() { return app::text::pad(1); }
int aliased() { return t::trim(2); }
int declaration() { using app::text::pad; return pad(3); }
int directive() { using namespace app::text; return trim(4); }
int nested() { return rival::text::pad(5); }
struct Widget { int size() { return 0; } };
int external(int size) { return std::abs(size); }
int through_directive() { using namespace app; return text::trim(6); }
namespace many {
int pad(int x) { return x; }
int pad(int x, int y) { return x + y; }
}
int overloaded() { return many::pad(42); }
int local() { namespace t = aaa; return t::trim(7); }
int outside() { return t::trim(8); }
int global() { return ::app::text::pad(9); }

namespace app {
int relative() { return text::pad(10); }
}
int early() { using aaa::trim; return trim(1); }
using t::trim;
int brought_in() { return trim(11); }
""",
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root = tmp_path_factory.mktemp("namespace") / "cppns"
    root.mkdir()
    for name, source in _FILES.items():
        (root / name).write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="cpp")
    edges: dict[str, dict[str, str]] = {}
    for call in get_relationships(mock, cs.RelationshipType.CALLS):
        caller = str(call.args[0][2]).removeprefix("cppns.main.")
        target = str(call.args[2][2]).removeprefix("cppns.")
        props = call.kwargs.get("properties") or {}
        edges.setdefault(caller, {})[target] = str(props.get(cs.KEY_RESOLUTION))
    return edges


@pytest.mark.parametrize(
    ("caller", "target"),
    [
        ("qualified", "text.app.text.pad"),
        ("aliased", "text.app.text.trim"),
        ("declaration", "text.app.text.pad"),
        ("directive", "text.app.text.trim"),
        ("through_directive", "text.app.text.trim"),
        ("nested", "aaa.rival.text.pad"),
        ("local", "aaa.aaa.trim"),
        ("outside", "text.app.text.trim"),
        ("global", "text.app.text.pad"),
        ("app.relative", "text.app.text.pad"),
        ("early", "aaa.aaa.trim"),
        ("brought_in", "text.app.text.trim"),
    ],
)
def test_cpp_namespace_call(
    calls: dict[str, dict[str, str]], caller: str, target: str
) -> None:
    assert calls.get(caller) == {target: cs.EdgeResolution.EXACT}


def test_external_namespace_cannot_reach_project_homonym(
    calls: dict[str, dict[str, str]],
) -> None:
    assert not calls.get("external")


def test_cpp_namespace_keeps_overloads(calls: dict[str, dict[str, str]]) -> None:
    assert set(calls["overloaded"]) == {"main.many.pad"}


_LOOKUPS = {
    "names.h": """namespace app { int start(); }
namespace shortened = app;
namespace shorter = shortened;
namespace lib { inline namespace v2 { int open(); } }
""",
    "lib.cpp": """#include "names.h"
namespace lib { inline namespace v2 { int open() { return 1; } } }
""",
    "main.cpp": """#include "names.h"
#include <algorithm>
namespace app { int start() { return 1; } }
int by_header_alias() { return shortened::start(); }
int by_alias_of_alias() { return shorter::start(); }
int by_header_inline() { return lib::open(); }

namespace target { int f() { return 1; } }
namespace other { int f() { return 2; } }
int from_the_root() { namespace target = other; return ::target::f(); }

namespace one { int g(int x) { return x; } }
namespace none { int g() { return 0; } }
int picks_one() { using one::g; using none::g; return g(1); }
int picks_none() { using one::g; using none::g; return g(); }

int h() { return 0; }
namespace outer {
namespace inner { int h() { return 1; } }
using namespace inner;
int nearest() { return h(); }
}

namespace part { int k() { return 1; } int m() { return 2; } }
namespace whole { using namespace part; using part::m; }
int by_directive_inside() { return whole::k(); }
int by_declaration_inside() { return whole::m(); }

namespace v { inline namespace v1 { int q() { return 7; } } int near() { return q(); } }
int by_inline() { return v::q(); }

int max(int a, int b) { return a; }
int external_declaration() { using std::max; return max(1, 2); }
int own() { return max(1, 2); }
""",
}


# Every caller below was run through g++ 13, which calls the same function.
@pytest.fixture(scope="module")
def lookups(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    root = tmp_path_factory.mktemp("lookups") / "cppns"
    root.mkdir()
    for name, source in _LOOKUPS.items():
        (root / name).write_text(source, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="cpp")
    edges: dict[str, dict[str, str]] = {}
    for call in get_relationships(mock, cs.RelationshipType.CALLS):
        caller = str(call.args[0][2]).removeprefix("cppns.main.")
        target = str(call.args[2][2]).removeprefix("cppns.")
        props = call.kwargs.get("properties") or {}
        edges.setdefault(caller, {})[target] = str(props.get(cs.KEY_RESOLUTION))
    return edges


@pytest.mark.parametrize(
    ("caller", "target"),
    [
        ("by_header_alias", "main.app.start"),
        ("by_alias_of_alias", "main.app.start"),
        ("by_header_inline", "lib.lib.v2.open"),
        ("from_the_root", "main.target.f"),
        ("picks_one", "main.one.g"),
        ("picks_none", "main.none.g"),
        ("outer.nearest", "main.outer.inner.h"),
        ("by_directive_inside", "main.part.k"),
        ("by_declaration_inside", "main.part.m"),
        ("v.near", "main.v.v1.q"),
        ("by_inline", "main.v.v1.q"),
        ("own", "main.max"),
    ],
)
def test_cpp_lookup_order(
    lookups: dict[str, dict[str, str]], caller: str, target: str
) -> None:
    assert lookups.get(caller) == {target: cs.EdgeResolution.EXACT}


def test_an_outside_declaration_hides_a_project_function(
    lookups: dict[str, dict[str, str]],
) -> None:
    assert "external_declaration" not in lookups
