"""A nested Java dispatcher must not climb to the class at each call."""

from collections.abc import Iterable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.parsers.java.type_inference import JavaTypeInferenceEngine
from codebase_rag.tests.conftest import get_relationships, run_updater
from codebase_rag.types_defs import ASTNode


def test_nested_dispatch_looks_up_classes_once(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    branches = " else ".join(f"if (x == {i}) h{i}();" for i in range(120))
    helpers = "".join(f"void h{i}() {{}}\n" for i in range(120))
    (temp_repo / "Dispatch.java").write_text(
        f"class Dispatch {{ void run(int x) {{ {branches} }}\n{helpers}}}",
        encoding="utf-8",
    )
    original = JavaTypeInferenceEngine._find_containing_java_class
    walks = 0
    scans = 0
    find = JavaTypeInferenceEngine._find_registry_entries_under

    def scan(engine: JavaTypeInferenceEngine, prefix: str) -> Iterable[tuple[str, str]]:
        nonlocal scans
        if prefix.endswith(".Dispatch.Dispatch"):
            scans += 1
        return find(engine, prefix)

    monkeypatch.setattr(JavaTypeInferenceEngine, "_find_registry_entries_under", scan)

    def count(engine: JavaTypeInferenceEngine, node: ASTNode) -> ASTNode | None:
        nonlocal walks
        if node.type == "method_invocation":
            walks += 1
        return original(engine, node)

    monkeypatch.setattr(JavaTypeInferenceEngine, "_find_containing_java_class", count)
    run_updater(temp_repo, mock_ingestor, skip_if_missing="java")
    targets = {
        c.args[2][2].split(".")[-1] for c in get_relationships(mock_ingestor, "CALLS")
    }
    assert targets == {f"h{i}()" for i in range(120)}
    assert walks <= 1
    assert scans <= 1


def test_nested_and_anonymous_scopes_end_at_the_right_call_site(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "Owner.java").write_text(
        """
class Base { int read() { return 1; } }
class Owner {
    int read() { return 2; }
    int before() { return read(); }
    Base make() {
        return new Base() { int inside() { return read(); } };
    }
    class Nested {
        int read() { return 3; }
        int inner() { return read(); }
    }
    int after() { return read(); }
}
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor, skip_if_missing="java")
    targets = {
        (c.args[0][2].split(".")[-1].split("(")[0], c.args[2][2].split(".")[-2])
        for c in get_relationships(mock_ingestor, "CALLS")
        if c.args[2][2].endswith(".read()")
    }
    assert targets == {
        ("before", "Owner"),
        ("inside", "Base"),
        ("inner", "Nested"),
        ("after", "Owner"),
    }
