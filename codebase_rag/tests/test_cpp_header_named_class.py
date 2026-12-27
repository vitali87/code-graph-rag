"""A C++ class in a header of its own name: `Utils` in Utils.h."""

from pathlib import Path

import pytest

from codebase_rag.tests.test_inherited_bare_calls import _callees, _calls

_HEADER = """#pragma once
namespace sol {
class Context {};
class Memory { public: void allocate(int size); };
class Utils {
public:
  explicit Utils(Context& context);
  void allocate(int size);
  void push();
  Context* held;
};
}
"""

_SOURCE = """#include {include}
using namespace sol;
void Utils::push() {
  Utils utils(*held);
  utils.allocate(1);
  run([](Context& given) { Utils inner(given); inner.allocate(2); });
}
void other(Context& given) { Utils utils(given); utils.allocate(3); }
"""


@pytest.mark.parametrize("include", ['"Utils.h"', "<src/Utils.h>"])
def test_a_receiver_of_a_class_named_like_its_header_keeps_its_calls(
    tmp_path: Path, include: str
) -> None:
    calls = _calls(
        tmp_path,
        {
            "src/Utils.h": _HEADER,
            "src/Utils.cpp": _SOURCE.replace("{include}", include),
        },
        "cpp",
    )
    callers = {
        caller: found
        for caller, _ in calls
        if (
            found := {
                callee: resolution
                for callee, resolution in _callees(calls, caller).items()
                if callee.endswith(".allocate")
            }
        )
    }
    assert callers == {
        "src.Utils.h.sol.Utils.push": {"src.Utils.h.sol.Utils.allocate": "exact"},
        "src.Utils.lambda_5_6": {"src.Utils.h.sol.Utils.allocate": "exact"},
        "src.Utils.other": {"src.Utils.h.sol.Utils.allocate": "exact"},
    }


def test_a_typed_receiver_keeps_its_member_when_its_header_is_not_known(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        {
            "src/Utils.h": _HEADER,
            "src/use.cpp": """#include <generated/all.h>
using namespace sol;
void use(Context& given) { Utils utils(given); utils.allocate(1); }
""",
        },
        "cpp",
    )
    callees = _callees(calls, "src.use.use")
    assert callees["src.Utils.sol.Utils.allocate"] == "heuristic"
