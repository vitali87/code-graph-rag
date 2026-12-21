# A method call on a cast receiver `((T) x).m()` (gson's
# `((JsonTreeReader) in).nextJsonElement()`) dropped: the object extractor ignored
# cast/parenthesized receivers, so the call fell to the unqualified path and never
# resolved m on T. The cast's target type is the receiver.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def test_cast_nested_paren_and_parenthesized_identifier_receivers_resolve(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    root = temp_repo / "jcast"
    pkg = root / "com" / "example"
    pkg.mkdir(parents=True)
    (pkg / "Reader.java").write_text(
        "package com.example;\n"
        "public class Reader { public int nextX() { return 1; } }\n",
        encoding="utf-8",
    )
    (pkg / "Other.java").write_text(
        "package com.example;\n"
        "public class Other { public int nextX() { return 2; } }\n",
        encoding="utf-8",
    )
    (pkg / "M.java").write_text(
        "package com.example;\n"
        "public class M {\n"
        "  int nextX() { return 9; }\n"
        "  int viaCast(Object in) { return ((Reader) in).nextX(); }\n"
        "  int viaNestedCast(Object in) { return (((Reader) in)).nextX(); }\n"
        "  int viaParenId(Reader reader) { return (reader).nextX(); }\n"
        "}\n",
        encoding="utf-8",
    )
    create_and_run_updater(root, mock_ingestor, skip_if_missing="java")
    calls = {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }
    for caller in (
        ".M.viaCast(Object)",
        ".M.viaNestedCast(Object)",
        ".M.viaParenId(Reader)",
    ):
        assert any(
            f.endswith(caller) and t.endswith(".Reader.nextX()") for f, t in calls
        ), (caller, sorted(t for _, t in calls if "nextX" in t))
        assert not any(
            f.endswith(caller)
            and (t.endswith(".Other.nextX()") or t.endswith(".M.nextX()"))
            for f, t in calls
        ), caller


def test_qualified_cast_receiver_does_not_bind_to_same_package_decoy(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    root = temp_repo / "jqcast"
    (root / "com" / "other").mkdir(parents=True)
    (root / "com" / "example").mkdir(parents=True)
    (root / "com" / "other" / "Reader.java").write_text(
        "package com.other;\n"
        "public class Reader { public int nextX() { return 1; } }\n",
        encoding="utf-8",
    )
    (root / "com" / "example" / "Reader.java").write_text(
        "package com.example;\n"
        "public class Reader { public int nextX() { return 2; } }\n",
        encoding="utf-8",
    )
    (root / "com" / "example" / "M.java").write_text(
        "package com.example;\n"
        "public class M {\n"
        "  int use(Object in) { return ((com.other.Reader) in).nextX(); }\n"
        "}\n",
        encoding="utf-8",
    )
    create_and_run_updater(root, mock_ingestor, skip_if_missing="java")
    calls = {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }
    assert not any(
        f.endswith(".M.use(Object)") and t.endswith(".example.Reader.nextX()")
        for f, t in calls
    ), "qualified cast receiver wrongly bound to the same-package decoy"
