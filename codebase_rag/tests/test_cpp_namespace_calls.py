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
