"""Intra-project imports under src/main/java must resolve to Module nodes,
not dead-end ExternalModule nodes (issue #1121)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_relationships,
    run_updater,
)

SERVICE = """
package com.example.myapp;

import com.example.myapp.util.MyHelper;

public class MyService {
    public int serve() {
        return MyHelper.help();
    }
}
"""

HELPER = """
package com.example.myapp.util;

public class MyHelper {
    public static int help() {
        return 42;
    }
}
"""


def _write_maven_project(temp_repo: Path) -> None:
    base = temp_repo / "src" / "main" / "java" / "com" / "example" / "myapp"
    (base / "util").mkdir(parents=True)
    (base / "MyService.java").write_text(SERVICE, encoding="utf-8")
    (base / "util" / "MyHelper.java").write_text(HELPER, encoding="utf-8")


def _skip_without_java() -> None:
    parsers, _ = load_parsers()
    if "java" not in parsers:
        pytest.skip("java parser not available")


def _import_edges(mock_ingestor: MagicMock, from_qn: str) -> list[tuple[str, str]]:
    return [
        (str(call.args[2][0]), call.args[2][2])
        for call in get_relationships(mock_ingestor, cs.RelationshipType.IMPORTS.value)
        if call.args[0][2] == from_qn
    ]


def test_maven_internal_import_resolves_to_module_and_external_stays_external(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _skip_without_java()
    _write_maven_project(temp_repo)
    base = temp_repo / "src" / "main" / "java" / "com" / "example" / "myapp"
    (base / "JsonUser.java").write_text(
        "package com.example.myapp;\n"
        "import com.fasterxml.jackson.databind.ObjectMapper;\n"
        "public class JsonUser { private ObjectMapper mapper = new ObjectMapper(); }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    project = temp_repo.name
    service_qn = f"{project}.src.main.java.com.example.myapp.MyService"
    helper_qn = f"{project}.src.main.java.com.example.myapp.util.MyHelper"
    assert (str(cs.NodeLabel.MODULE), helper_qn) in _import_edges(
        mock_ingestor, service_qn
    )

    external_qns = {
        c.args[1].get("qualified_name")
        for c in mock_ingestor.ensure_node_batch.call_args_list
        if str(c.args[0]) == str(cs.NodeLabel.EXTERNAL_MODULE)
    }
    assert not {qn for qn in external_qns if qn and "com.example.myapp" in qn}

    json_qn = f"{project}.src.main.java.com.example.myapp.JsonUser"
    json_edges = _import_edges(mock_ingestor, json_qn)
    assert not any("fasterxml" in qn and qn.startswith(project) for _, qn in json_edges)
    assert (
        str(cs.NodeLabel.EXTERNAL_MODULE),
        "com.fasterxml.jackson.databind",
    ) in json_edges


def test_maven_static_member_and_nested_class_imports_target_owning_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _skip_without_java()
    _write_maven_project(temp_repo)
    base = temp_repo / "src" / "main" / "java" / "com" / "example" / "myapp"
    (base / "StaticUser.java").write_text(
        "package com.example.myapp;\n"
        "import static com.example.myapp.util.MyHelper.help;\n"
        "public class StaticUser { public int use() { return help(); } }\n",
        encoding="utf-8",
    )
    (base / "Outer.java").write_text(
        "package com.example.myapp;\n"
        "public class Outer {\n"
        "    public static class Inner { public static final int CONSTANT = 1; }\n"
        "}\n",
        encoding="utf-8",
    )
    (base / "NestedUser.java").write_text(
        "package com.example.myapp;\n"
        "import com.example.myapp.Outer.Inner;\n"
        "public class NestedUser { public int use() { return Inner.CONSTANT; } }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    project = temp_repo.name
    static_edges = _import_edges(
        mock_ingestor, f"{project}.src.main.java.com.example.myapp.StaticUser"
    )
    assert (
        str(cs.NodeLabel.MODULE),
        f"{project}.src.main.java.com.example.myapp.util.MyHelper",
    ) in static_edges
    assert not [e for e in static_edges if e[0] == str(cs.NodeLabel.EXTERNAL_MODULE)]

    nested_edges = _import_edges(
        mock_ingestor, f"{project}.src.main.java.com.example.myapp.NestedUser"
    )
    assert (
        str(cs.NodeLabel.MODULE),
        f"{project}.src.main.java.com.example.myapp.Outer",
    ) in nested_edges
    assert not [e for e in nested_edges if e[0] == str(cs.NodeLabel.EXTERNAL_MODULE)]


def test_test_root_class_resolves_to_the_test_source_root(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    """With com/ under both roots, a test-only class binds to src/test/java."""
    _skip_without_java()
    _write_maven_project(temp_repo)
    test_base = temp_repo / "src" / "test" / "java" / "com" / "example" / "myapp"
    (test_base / "support").mkdir(parents=True)
    (test_base / "support" / "Fixtures.java").write_text(
        "package com.example.myapp.support;\n"
        "public class Fixtures { public static int seed() { return 7; } }\n",
        encoding="utf-8",
    )
    (test_base / "MyServiceTest.java").write_text(
        "package com.example.myapp;\n"
        "import com.example.myapp.support.Fixtures;\n"
        "public class MyServiceTest { public int prepare() { return Fixtures.seed(); } }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    project = temp_repo.name
    tester_qn = f"{project}.src.test.java.com.example.myapp.MyServiceTest"
    fixtures_qn = f"{project}.src.test.java.com.example.myapp.support.Fixtures"
    assert (str(cs.NodeLabel.MODULE), fixtures_qn) in _import_edges(
        mock_ingestor, tester_qn
    )


def _write_java_files(temp_repo: Path, files: dict[str, str]) -> None:
    for name, source in files.items():
        path = temp_repo / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(source, encoding="utf-8")


@pytest.mark.parametrize("caller", ["services/app/src/main/java", "core/src/test/java"])
def test_nested_java_roots_bind_the_file_across_modules(
    temp_repo: Path, mock_ingestor: MagicMock, caller: str
) -> None:
    _skip_without_java()
    files = {
        "core/src/main/java/com/core/Svc.java": """
            package com.core;
            public class Svc {
                public Svc(String name) {}
                public void run() {}
            }
        """,
        "api/src/main/java/com/core/Other.java": "package com.core; class Other {}",
        f"{caller}/com/app/Main.java": """
            package com.app;
            import com.core.Svc;
            import com.fasterxml.jackson.databind.ObjectMapper;
            class Main {
                void main() {
                    Svc svc = new Svc("demo");
                    svc.run();
                }
            }
        """,
    }
    _write_java_files(temp_repo, files)
    run_updater(temp_repo, mock_ingestor)

    main = f"{temp_repo.name}.{caller.replace('/', '.')}.com.app.Main"
    service = f"{temp_repo.name}.core.src.main.java.com.core.Svc"
    edges = _import_edges(mock_ingestor, main)
    assert (str(cs.NodeLabel.MODULE), service) in edges
    assert (
        str(cs.NodeLabel.EXTERNAL_MODULE),
        "com.fasterxml.jackson.databind",
    ) in edges
    targets = {
        (str(call.args[1]), call.args[2][2])
        for call in mock_ingestor.ensure_relationship_batch.call_args_list
        if call.args[0][2] == f"{main}.Main.main()"
    }
    assert (cs.RelationshipType.INSTANTIATES, f"{service}.Svc") in targets
    assert (cs.RelationshipType.CALLS, f"{service}.Svc.Svc(String)") in targets
    assert (cs.RelationshipType.CALLS, f"{service}.Svc.run()") in targets


def test_subproject_imports_only_consider_eligible_sources(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _skip_without_java()
    files = {
        "lib.core/src/test/java/acme/Tool.java": """
            package acme;
            public class Tool {
                public static class Inner { public static int value = 1; }
            }
        """,
        "ignored/src/main/java/acme/Foreign.java": "package acme; public class Foreign {}",
        "lib.core/src/test/java/tests/Use.java": """
            package tests;
            import static acme.Tool.Inner.value;
            import acme.Foreign;
            public class Use { int field = value; }
        """,
    }
    _write_java_files(temp_repo, files)
    create_and_run_updater(
        temp_repo, mock_ingestor, exclude_paths=frozenset({"ignored/"})
    )
    edges = _import_edges(
        mock_ingestor, f"{temp_repo.name}.lib.core.src.test.java.tests.Use"
    )
    assert (
        str(cs.NodeLabel.MODULE),
        f"{temp_repo.name}.lib.core.src.test.java.acme.Tool",
    ) in edges
    assert (str(cs.NodeLabel.EXTERNAL_MODULE), "acme") in edges


def test_reingest_on_fresh_updater_preserves_nested_java_imports(
    tmp_path: Path,
) -> None:
    parsers, queries = load_parsers()
    if "java" not in parsers:
        pytest.skip("java parser not available")
    from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
    from codebase_rag.graph_updater import GraphUpdater
    from codebase_rag.services.graph_service import MemgraphIngestor

    repo = tmp_path / "demo"
    files = {
        "core/src/main/java/com/core/Svc.java": """
            package com.core;
            public class Svc {
                public void run() {}
            }
        """,
        "services/app/src/main/java/com/app/Main.java": """
            package com.app;
            import com.core.Svc;
            class Main {
                void main() {
                    new Svc().run();
                }
            }
        """,
    }
    _write_java_files(repo, files)
    main_rel = "services/app/src/main/java/com/app/Main.java"
    svc_rel = "core/src/main/java/com/core/Svc.java"
    main_qn = f"{repo.name}.services.app.src.main.java.com.app.Main"
    svc_qn = f"{repo.name}.core.src.main.java.com.core.Svc"

    with MemgraphIngestor(
        host="unused",
        port=0,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as graph:
        graph.ensure_constraints()

        def updater() -> GraphUpdater:
            return GraphUpdater(
                ingestor=graph,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                skip_embeddings=True,
            )

        def imports() -> list[tuple[list[str], str]]:
            graph.flush_all()
            rows = graph.fetch_all(
                "MATCH (m:Module {qualified_name: $qn})-[:IMPORTS]->(t) "
                "RETURN labels(t) AS labels, t.qualified_name AS target",
                {"qn": main_qn},
            )
            return [(list(row["labels"]), str(row["target"])) for row in rows]

        updater().run()
        assert imports() == [(["Module"], svc_qn)]

        (repo / main_rel).write_text(
            "package com.app;\n"
            "import com.core.Svc;\n"
            "class Main { void main() { new Svc().run(); /* edit */ } }\n",
            encoding="utf-8",
        )
        updater().reingest([main_rel])
        assert imports() == [(["Module"], svc_qn)]

        (repo / svc_rel).unlink()
        updater().reingest([], deleted=[svc_rel])
        assert imports() == [(["ExternalModule"], "com.core")]
