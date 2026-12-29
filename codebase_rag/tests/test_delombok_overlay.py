# Issue #1140 tier 1: Lombok-generated members exist only after expansion, so
# the updater parses delomboked BYTES keyed by the ORIGINAL path. The seam is
# subprocess-shaped: these tests fake the delombok run (no jar in CI) and
# assert the graph gains the expanded member while the on-disk source lacks
# it, the hash cache keys the checked-in bytes, and every missing piece
# degrades to raw parsing.
from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import java_lombok

_RAW = (
    "package com.app;\n\nimport lombok.Getter;\n\n@Getter\n"
    "public class Widget {\n    private String name;\n}\n"
)
_EXPANDED = (
    "package com.app;\n\npublic class Widget {\n    private String name;\n\n"
    "    public String getName() {\n        return this.name;\n    }\n}\n"
)


def _write_repo(repo: Path) -> None:
    (repo / "src/main/java/com/app").mkdir(parents=True)
    (repo / "pom.xml").write_text(
        "<project><dependencies><dependency>"
        "<groupId>org.projectlombok</groupId><artifactId>lombok</artifactId>"
        "</dependency></dependencies></project>",
        encoding="utf-8",
    )
    (repo / "src/main/java/com/app/Widget.java").write_text(_RAW, encoding="utf-8")


def _fake_java(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        java_lombok,
        "program_on_path",
        lambda command: "/fake/java" if command == "java" else None,
    )


def _fake_delombok(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_java(monkeypatch)

    def fake_run(java, jar, source_root, out_dir):
        for original in Path(source_root).rglob("*.java"):
            target = Path(out_dir) / original.relative_to(source_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                _EXPANDED
                if "@Getter" in original.read_text()
                else original.read_text(),
                encoding="utf-8",
            )
        return True

    monkeypatch.setattr(java_lombok, "_run_delombok", fake_run)
    monkeypatch.setattr(
        java_lombok, "find_lombok_jar", lambda: Path("/fake/lombok.jar")
    )


def _index_repo_with_mock_ingestor(repo: Path) -> MagicMock:
    parsers, queries = load_parsers()
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    ).run()
    return mock


def _method_qns(mock: MagicMock) -> set[str]:
    return {
        c.args[1]["qualified_name"]
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == "Method"
    }


def test_delombok_overlay_expansion_degradation_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real delombok e2e if java & lombok jar are installed.
    if shutil.which("java") is not None and java_lombok.find_lombok_jar() is not None:
        real_repo = tmp_path / "real_proj"
        _write_repo(real_repo)
        assert any(
            "Widget.getName" in qn
            for qn in _method_qns(_index_repo_with_mock_ingestor(real_repo))
        )

    # Expanded member lands without touching checked-in source; editing source invalidates hash cache.
    repo = tmp_path / "exp_proj"
    _write_repo(repo)
    _fake_delombok(monkeypatch)
    parsers, queries = load_parsers()
    mock = MagicMock()
    updater = GraphUpdater(mock, repo, parsers, queries, capture=ALL_ENABLED)
    updater.run()
    assert any("Widget.getName" in qn for qn in _method_qns(mock))
    widget = repo / "src/main/java/com/app/Widget.java"
    assert "@Getter" in widget.read_text()

    widget.write_text(_RAW.replace("name;", "name;\n    private int age;"), "utf-8")
    mock.reset_mock()
    updater.run()
    reparsed = {
        c.args[1].get("path")
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == "Module"
    }
    assert "src/main/java/com/app/Widget.java" in reparsed

    # Failed run never commits overlay state.
    fail_repo = tmp_path / "fail_proj"
    _write_repo(fail_repo)
    u_fail = GraphUpdater(MagicMock(), fail_repo, parsers, queries, capture=ALL_ENABLED)
    monkeypatch.setattr(
        u_fail,
        "_generate_semantic_embeddings",
        lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError):
        u_fail.run()
    assert not state_file(fail_repo, cs.DELOMBOK_STATE_FILENAME).exists()

    # Missing jar, missing java, and lombok-free project degrade to raw parsing without running delombok.
    no_jar = tmp_path / "no_jar"
    _write_repo(no_jar)
    monkeypatch.setattr(java_lombok, "find_lombok_jar", lambda: None)
    assert not any(
        "Widget.getName" in qn
        for qn in _method_qns(_index_repo_with_mock_ingestor(no_jar))
    )

    no_java = tmp_path / "no_java"
    _write_repo(no_java)
    monkeypatch.setattr(java_lombok, "program_on_path", lambda _c: None)
    monkeypatch.setattr(
        java_lombok, "find_lombok_jar", lambda: Path("/fake/lombok.jar")
    )
    assert not any(
        "Widget.getName" in qn
        for qn in _method_qns(_index_repo_with_mock_ingestor(no_java))
    )

    plain = tmp_path / "plain"
    (plain / "src/main/java/com/app").mkdir(parents=True)
    (plain / "pom.xml").write_text("<project/>", encoding="utf-8")
    (plain / "src/main/java/com/app/Plain.java").write_text(
        "package com.app;\npublic class Plain {}\n", encoding="utf-8"
    )
    _fake_java(monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(
        java_lombok, "_run_delombok", lambda *a: calls.append("run") or True
    )
    _index_repo_with_mock_ingestor(plain)
    assert calls == []


def test_jar_appearance_and_forced_reparse_deletes_old_subtree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals.cgr_graph import _StatefulIngestor

    parsers, queries = load_parsers()
    repo = tmp_path / "proj"
    _write_repo(repo)
    _fake_java(monkeypatch)
    monkeypatch.setattr(java_lombok, "find_lombok_jar", lambda: None)

    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store, repo_path=repo, parsers=parsers, queries=queries
    )
    updater.run()
    widget_class = "proj.src.main.java.com.app.Widget.Widget"
    assert (cs.NodeLabel.CLASS.value, widget_class) in store.nodes
    assert not any(
        ".getName(" in str(uid)
        for (label, uid) in store.nodes
        if label == cs.NodeLabel.METHOD.value
    )

    # Jar appears -> forced reparse deletes previous Widget subtree first and adds getName().
    _fake_delombok(monkeypatch)
    updater.run()
    classes = sorted(
        str(uid) for (label, uid) in store.nodes if label == cs.NodeLabel.CLASS.value
    )
    methods = sorted(
        str(uid) for (label, uid) in store.nodes if label == cs.NodeLabel.METHOD.value
    )
    assert classes == [widget_class]
    assert f"{widget_class}.getName()" in methods

    # Jar vanishes -> forced reparse removes generated method again.
    monkeypatch.setattr(java_lombok, "find_lombok_jar", lambda: None)
    updater.run()
    assert not any(
        ".getName(" in str(uid)
        for (label, uid) in store.nodes
        if label == cs.NodeLabel.METHOD.value
    )


def test_delombok_jar_selection_identity_and_corrupt_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.graph_updater import _load_delombok_state

    # Maven cache prefers numerically newest version.
    m2 = tmp_path / ".m2"
    for version in ("1.18.9", "1.18.30"):
        jar_dir = m2 / "repository/org/projectlombok/lombok" / version
        jar_dir.mkdir(parents=True)
        (jar_dir / f"lombok-{version}.jar").write_bytes(b"jar")
    monkeypatch.setattr(java_lombok.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(java_lombok.settings, "LOMBOK_JAR", None)
    jar = java_lombok.find_lombok_jar()
    assert jar is not None
    assert jar.name == "lombok-1.18.30.jar"

    # Replacing same-named jar flips content digest.
    local_jar = tmp_path / "lombok.jar"
    local_jar.write_bytes(b"first")
    monkeypatch.setattr(java_lombok, "find_lombok_jar", lambda: local_jar)
    first = java_lombok.current_lombok_identity()
    local_jar.write_bytes(b"second")
    assert java_lombok.current_lombok_identity() != first

    # Jar version change alone marks delombok state changed.
    repo = tmp_path / "ver_proj"
    _write_repo(repo)
    _fake_delombok(monkeypatch)
    monkeypatch.setattr(
        java_lombok, "find_lombok_jar", lambda: Path("/fake/lombok-1.18.30.jar")
    )
    parsers, queries = load_parsers()
    updater = GraphUpdater(MagicMock(), repo, parsers, queries, capture=ALL_ENABLED)
    updater.run()
    monkeypatch.setattr(
        java_lombok, "find_lombok_jar", lambda: Path("/fake/lombok-1.18.42.jar")
    )
    updater.run()
    assert updater._delombok_state_changed

    # Corrupt state file degrades cleanly.
    state = tmp_path / "state.json"
    for payload in ('{"keys": null}', "[1, 2]", "not json", '{"identity": 5}'):
        state.write_text(payload, encoding="utf-8")
        assert _load_delombok_state(state) == {"identity": "", "keys": [], "lombok": ""}
