# Issue #1140 tier 2: annotation-processor output under target/ and build/ is
# real API surface (Lombok, Dagger, MapStruct) that the prune previously hid,
# leaving every call into a generated method dangling. Discovery next to a
# build file carves out the exact generated subtrees, registers them as Java
# import-probe roots, and stamps their modules generated with a processor
# hint. A repo without build files keeps today's prune untouched.
from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED, resolve_capture
from codebase_rag.config import load_ignore_patterns
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.java_generated import (
    discover_generated_source_roots,
    generated_prefixes_for,
    generator_hint,
)
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions

_CALLER = (
    "package com.app;\n\nimport com.example.gen.Widget;\n\n"
    "public class Caller {\n    public String use() {\n"
    "        Widget w = new Widget();\n        return w.getName();\n    }\n}\n"
)
_WIDGET = (
    "package com.example.gen;\n\npublic class Widget {\n"
    "    private String name;\n\n    public String getName() {\n"
    "        return this.name;\n    }\n}\n"
)


def _run(repo: Path, *exclude: str) -> MagicMock:
    rules = load_ignore_patterns(repo)
    parsers, queries = load_parsers()
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=repo,
        exclude_paths=rules.exclude | frozenset(exclude),
        unignore_paths=rules.unignore,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    ).run()
    return mock


def _modules(mock: MagicMock) -> dict[str, dict]:
    return {
        c.args[1]["qualified_name"]: c.args[1]
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == "Module"
    }


def _edges(mock: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) == rel
    }


def _write_maven_repo(repo: Path) -> None:
    (repo / "src/main/java/com/app").mkdir(parents=True)
    (repo / "pom.xml").write_text("<project/>", encoding="utf-8")
    (repo / "src/main/java/com/app/Caller.java").write_text(_CALLER, encoding="utf-8")
    gen = repo / "target/generated-sources/annotations/com/example/gen"
    gen.mkdir(parents=True)
    (gen / "Widget.java").write_text(_WIDGET, encoding="utf-8")


def test_maven_generated_call_resolves_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    mock = _run(repo)
    modules = _modules(mock)
    widget_qn = "proj.target.generated-sources.annotations.com.example.gen.Widget"
    assert modules[widget_qn]["generated"] is True
    assert modules[widget_qn]["generator"] == "annotations"
    assert (
        "proj.src.main.java.com.app.Caller",
        widget_qn,
    ) in _edges(mock, "IMPORTS")
    assert any(
        src.startswith("proj.src.main.java.com.app.Caller")
        and dst.startswith(f"{widget_qn}.Widget.getName")
        for src, dst in _edges(mock, "CALLS")
    )


def test_handwritten_modules_carry_no_generated_flag(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    mock = _run(repo)
    caller = _modules(mock)["proj.src.main.java.com.app.Caller"]
    assert "generated" not in caller
    assert "generator" not in caller


def test_gradle_layout_is_discovered_with_the_fixed_hint(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "build.gradle").write_text("plugins {}\n", encoding="utf-8")
    gen = repo / "build/generated/sources/annotationProcessor/java/main/com/example/gen"
    gen.mkdir(parents=True)
    (gen / "Widget.java").write_text(_WIDGET, encoding="utf-8")
    roots = discover_generated_source_roots(repo)
    assert roots == [
        ("build", "generated", "sources", "annotationProcessor", "java", "main")
    ]
    prefixes = generated_prefixes_for(roots)
    assert (
        generator_hint(
            "build/generated/sources/annotationProcessor/java/main/com/example/gen/Widget.java",
            prefixes,
        )
        == "annotationProcessor"
    )
    mock = _run(repo)
    generated = [
        props for props in _modules(mock).values() if props.get("generated") is True
    ]
    assert generated
    assert all(p["generator"] == "annotationProcessor" for p in generated)


def test_repo_without_build_files_keeps_the_prune(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    (repo / "target/generated-sources/annotations/com").mkdir(parents=True)
    (repo / "target/generated-sources/annotations/com/W.java").write_text(
        "package com;\npublic class W {}\n", encoding="utf-8"
    )
    (repo / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    assert discover_generated_source_roots(repo) == []
    mock = _run(repo)
    assert not any("target" in qn for qn in _modules(mock))


def test_vanished_generated_roots_stop_rescuing(tmp_path: Path) -> None:
    import shutil

    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    parsers, queries = load_parsers()
    mock = MagicMock()
    updater = GraphUpdater(
        ingestor=mock,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    )
    updater.run()
    assert any("generated-sources" in p for p in (updater.unignore_paths or ()))
    shutil.rmtree(repo / "target")
    updater.run(force=True)
    assert not any("generated-sources" in p for p in (updater.unignore_paths or ()))


def test_generated_provenance_survives_the_protobuf_round_trip(
    tmp_path: Path,
) -> None:
    import codec.schema_pb2 as pb
    from codebase_rag.services.protobuf_service import ProtobufFileIngestor

    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    out = tmp_path / "out"
    parsers, queries = load_parsers()
    ingestor = ProtobufFileIngestor(output_path=str(out), repo_path=str(repo))
    GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    ).run(force=True)
    ingestor.flush_all()
    index = pb.GraphCodeIndex()
    index.ParseFromString((out / "index.bin").read_bytes())
    generated = [
        n.module
        for n in index.nodes
        if n.WhichOneof("payload") == "module" and n.module.generated
    ]
    assert generated
    assert all(m.generator == "annotations" for m in generated)


@needs_binding_permissions
@pytest.mark.parametrize(
    "locked_rel",
    [
        "target",
        "target/generated-sources",
        "target/generated-sources/annotations",
        "build",
        "build/generated/sources/annotationProcessor",
        "build/generated/sources/annotationProcessor/java/main",
    ],
)
def test_a_generated_dir_cgr_may_not_enter_holds_no_root(
    tmp_path: Path, locked_rel: str
) -> None:
    # Issue #3748: a `target/` or `build/` a container build left root-owned
    # raised PermissionError out of discovery on Python 3.12 and 3.13, which
    # ended the run before the walk. A root cgr may not enter is no root
    # either: the walk indexes nothing in it. Only the roots there are lost.
    (tmp_path / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    (tmp_path / "build.gradle").write_text("\n", encoding="utf-8")
    (tmp_path / "target/generated-sources/annotations").mkdir(parents=True)
    gradle = tmp_path / "build/generated/sources/annotationProcessor/java/main"
    gradle.mkdir(parents=True)
    every_root = discover_generated_source_roots(tmp_path)
    locked = tuple(locked_rel.split("/"))

    with entry_denied(tmp_path / locked_rel):
        roots = discover_generated_source_roots(tmp_path)

    assert len(every_root) == 2
    assert roots == [r for r in every_root if r[: len(locked)] != locked]


def test_a_generated_dir_that_vanishes_before_its_listing_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A build can remove (or lock) `target/generated-sources` between the
    # check that admits it and the listing of it. The listing's own catch
    # skips it; the error otherwise ended the whole scan (Greptile on #3749).
    (tmp_path / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    (tmp_path / "build.gradle").write_text("\n", encoding="utf-8")
    (tmp_path / "target/generated-sources/annotations").mkdir(parents=True)
    (tmp_path / "build/generated/sources/annotationProcessor/java/main").mkdir(
        parents=True
    )
    vanished = tmp_path.resolve() / "target/generated-sources"
    real_iterdir = Path.iterdir

    def iterdir(self: Path) -> Iterator[Path]:
        if self == vanished:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(self))
        yield from real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)

    assert discover_generated_source_roots(tmp_path) == [
        ("build", "generated", "sources", "annotationProcessor", "java", "main")
    ]


@pytest.mark.parametrize(
    ("build", "ignored", "root", "generator"),
    [
        ("pom.xml", "target/", "target/generated-sources/annotations", "annotations"),
        ("pom.xml", "/target/", "target/generated-sources/protobuf/java", "protobuf"),
        (
            "pom.xml",
            "**/target/",
            "target/generated-sources/protobuf/grpc-java",
            "protobuf",
        ),
        (
            "pom.xml",
            "target/**",
            "target/generated-sources/openapi/src/main/java",
            "openapi",
        ),
        (
            "build.gradle",
            "build/",
            "build/generated/sources/annotationProcessor/java/main",
            "annotationProcessor",
        ),
    ],
)
def test_gitignored_build_output_keeps_only_generated_sources(
    tmp_path: Path, build: str, ignored: str, root: str, generator: str
) -> None:
    repo = tmp_path / "proj"
    build_dir = root.split("/", maxsplit=1)[0]
    files = {
        build: "",
        ".gitignore": f"{ignored}\ntmp/\n!tmp/keep.txt\n",
        "src/main/java/com/app/Caller.java": _CALLER,
        f"{root}/com/example/gen/Widget.java": _WIDGET,
        f"{build_dir}/classes/Other.java": "class Other {}",
        f"{root}/unrelated.py": "def skip(): pass",
        f"elsewhere/{root}/other/Decoy.java": "package other; class Decoy {}",
    }
    for rel, source in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    mock = _run(repo)
    caller = "proj.src.main.java.com.app.Caller"
    target = f"proj.{root.replace('/', '.')}.com.example.gen.Widget"
    modules = _modules(mock)
    assert modules[target]["generator"] == generator
    assert modules[target]["generated"] is True
    assert not any(
        name.endswith((".Other", ".Decoy", ".unrelated")) for name in modules
    )
    assert (caller, target) in _edges(mock, "IMPORTS")
    assert any(
        str(edge.args[1]) == cs.RelationshipType.CALLS
        and edge.args[0][2].startswith(caller)
        and edge.args[2][2].startswith(f"{target}.Widget.getName")
        and edge.kwargs["properties"][cs.KEY_RESOLUTION] == cs.EdgeResolution.EXACT
        for edge in mock.ensure_relationship_batch.call_args_list
    )


@pytest.mark.parametrize("command_line", [False, True])
def test_explicit_generated_exclude_wins_even_if_git_has_the_same_line(
    tmp_path: Path, command_line: bool
) -> None:
    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    (repo / ".gitignore").write_text("target/\n", encoding="utf-8")
    if not command_line:
        (repo / ".cgrignore").write_text("target/\n", encoding="utf-8")
    mock = _run(repo, *(["target/"] if command_line else []))
    assert not any("target" in name for name in _modules(mock))
    assert not any("target" in target for _, target in _edges(mock, "IMPORTS"))


def test_removing_the_opt_out_restores_generated_sources(tmp_path: Path) -> None:
    from evals.cgr_graph import _StatefulIngestor

    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    (repo / ".gitignore").write_text("target/\n", encoding="utf-8")
    ignored = repo / ".cgrignore"
    ignored.write_text("target/\n", encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()

    def sync() -> bool:
        rules = load_ignore_patterns(repo)
        GraphUpdater(
            ingestor=store,
            repo_path=repo,
            parsers=parsers,
            queries=queries,
            exclude_paths=rules.exclude,
            unignore_paths=rules.unignore,
            capture=resolve_capture([]),
        ).run()
        return any(
            rel == cs.RelationshipType.CALLS
            and "Caller" in str(src)
            and "Widget.getName" in str(dst)
            for _, src, rel, _, dst in store.edges
        )

    assert not sync()
    ignored.unlink()
    assert sync()


def test_module_gitignore_keeps_generated_sources_and_prunes_other_output(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proj"
    module = repo / "backend"
    _write_maven_repo(module)
    (module / ".gitignore").write_text("target/\n", encoding="utf-8")
    decoy = module / "target" / "other" / "Other.java"
    decoy.parent.mkdir(parents=True, exist_ok=True)
    decoy.write_text("class Other {}", encoding="utf-8")

    modules = _modules(_run(repo))

    assert any(name.endswith(".Widget") for name in modules)
    assert not any(name.endswith(".Other") for name in modules)


_GENERATED = "target/generated-sources"


@pytest.mark.parametrize(
    "gitignore",
    [
        "target/\n{hidden}\n",
        "{hidden}\ntarget/\n",
        # A `!` line makes the file one ordered list, the last match deciding.
        "target/\n{hidden}\ntmp/\n!tmp/keep.txt\n",
        "{hidden}\ntmp/\n!tmp/keep.txt\ntarget/\n",
        "!*/\n{hidden}\ntmp/\n!tmp/keep.txt\n**/target/**\n",
    ],
)
@pytest.mark.parametrize(
    "hidden",
    [
        f"{_GENERATED}/annotations/com/acme/Private.java",
        f"/{_GENERATED}/annotations/com/acme/Private.java",
        f"{_GENERATED}/annotations/com/acme/",
        "**/generated-sources/*/com/acme/",
        "Private.java",
        "acme/",
    ],
)
def test_an_exclude_inside_generated_sources_still_holds(
    tmp_path: Path, gitignore: str, hidden: str
) -> None:
    # PR #4155 review: only the rule about the build folder gives way. A file
    # the user names inside it stays out of the graph, whatever the order.
    repo = tmp_path / "proj"
    _write_maven_repo(repo)
    acme = repo / _GENERATED / "annotations/com/acme"
    acme.mkdir()
    (acme / "Private.java").write_text(
        "package com.acme;\npublic class Private {}\n", encoding="utf-8"
    )
    (repo / "target/classes").mkdir()
    (repo / "target/classes/Out.java").write_text("class Out {}", encoding="utf-8")
    (repo / ".gitignore").write_text(gitignore.format(hidden=hidden), encoding="utf-8")

    modules = _modules(_run(repo))

    assert any(name.endswith(".gen.Widget") for name in modules)
    assert not any(name.endswith((".Private", ".Out")) for name in modules)


def test_a_module_s_own_order_of_rules_holds_outside_its_generated_sources(
    tmp_path: Path,
) -> None:
    # The lines repeated for the generated folder must not reach past it.
    repo = tmp_path / "proj"
    module = repo / "backend"
    _write_maven_repo(module)
    (module / ".gitignore").write_text(
        "Kept.java\n!src/Kept.java\ntarget/\n", encoding="utf-8"
    )
    kept = "class Kept {}"
    (module / "src/Kept.java").write_text(kept, encoding="utf-8")
    (module / _GENERATED / "annotations/com/Kept.java").write_text(
        f"package com;\n{kept}", encoding="utf-8"
    )

    modules = _modules(_run(repo))

    assert [name for name in modules if name.endswith(".Kept")] == [
        "proj.backend.src.Kept"
    ]
    assert any(name.endswith(".gen.Widget") for name in modules)


def test_generated_default_package_files_stay_beside_a_package_root(
    tmp_path: Path,
) -> None:
    # PR #4155 review: the package root of one source set left the other's
    # files under the built-in `target` prune.
    repo = tmp_path / "proj"
    base = repo / _GENERATED / "protobuf"
    (base / "java/p").mkdir(parents=True)
    (base / "grpc-java").mkdir()
    (repo / "pom.xml").write_text("<project/>", encoding="utf-8")
    (base / "java/p/Message.java").write_text(
        "package p;\npublic class Message {}\n", encoding="utf-8"
    )
    (base / "grpc-java/ServiceGrpc.java").write_text(
        "public class ServiceGrpc {}\n", encoding="utf-8"
    )

    assert discover_generated_source_roots(repo) == [
        ("target", "generated-sources", "protobuf", "grpc-java"),
        ("target", "generated-sources", "protobuf", "java"),
    ]
    modules = _modules(_run(repo))
    assert {
        name.rsplit(".", 1)[-1]: props["generator"]
        for name, props in modules.items()
        if props.get("generated")
    } == {"Message": "protobuf", "ServiceGrpc": "protobuf"}
