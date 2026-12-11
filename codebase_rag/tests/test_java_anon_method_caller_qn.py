# A method-body anonymous-class method (`make(){ return new Reader(){ read(){
# helper(); } }; }`) was registered by the definition pass as `Class.read` (the
# unified-FQN scope walk dropped the enclosing method `make`), but the call pass
# attributes its outgoing calls to `Class.make.read`, a phantom qn with no node.
# Every edge FROM such a method dangled and its callees looked dead. The two
# passes must agree on the qn (both `Class.make.read`).
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def test_anon_method_caller_qn_and_base_dispatch(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    root = temp_repo / "jfqn"
    pkg = root / "com" / "example"
    pkg.mkdir(parents=True)
    (pkg / "M.java").write_text(
        "package com.example;\n"
        "class Base {\n"
        "  int helper() { return 1; }\n"
        "  int read() { return 0; }\n"
        "  int readThis() { return 0; }\n"
        "}\n"
        "public class M {\n"
        "  interface Reader { int read(); }\n"
        "  static int staticHelper(int x) { return x; }\n"
        "  int helper() { return 99; }\n"
        "  static Reader makeReader() {\n"
        "    return new Reader() {\n"
        "      @Override public int read() { return staticHelper(1); }\n"
        "    };\n"
        "  }\n"
        "  Base makeBase() {\n"
        "    return new Base() {\n"
        "      @Override int read() { return helper(); }\n"
        "      @Override int readThis() { return this.helper(); }\n"
        "    };\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    updater = create_and_run_updater(root, mock_ingestor, skip_if_missing="java")
    registry = updater.factory.function_registry
    raw_calls = get_relationships(mock_ingestor, "CALLS")
    # CALLS edge from anon method must originate from a registered node.
    helper_callers = [
        c.args[0][2] for c in raw_calls if c.args[2][2].endswith(".staticHelper(int)")
    ]
    assert helper_callers
    for caller_qn in helper_callers:
        assert caller_qn in registry, caller_qn

    calls = {(c.args[0][2], c.args[2][2]) for c in raw_calls}
    for caller_suffix in (".read", ".readThis"):
        assert any(
            f.endswith(caller_suffix) and t.endswith(".Base.helper()") for f, t in calls
        ), (caller_suffix, sorted(t for _, t in calls if "helper" in t))
        assert not any(
            f.endswith(caller_suffix) and t.endswith(".M.helper()") for f, t in calls
        )


def test_anon_own_method_scoping(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    root = temp_repo / "janonown"
    pkg = root / "com" / "example"
    pkg.mkdir(parents=True)
    (pkg / "M.java").write_text(
        "package com.example;\n"
        "public class M {\n"
        "  Object make() {\n"
        "    return new Object() {\n"
        "      int helper() { return 1; }\n"
        "      int read() { return helper(); }\n"
        "    };\n"
        "  }\n"
        "  int use() { return helper(); }\n"
        "}\n",
        encoding="utf-8",
    )
    create_and_run_updater(root, mock_ingestor, skip_if_missing="java")
    calls = {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }
    assert any(f.endswith(".read") and t.endswith(".helper") for f, t in calls)
    assert not any(
        f.endswith(".M.use()") and t.endswith(".make.helper") for f, t in calls
    )
