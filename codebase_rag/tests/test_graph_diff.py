# Issue #1139: the structural diff between two canonical snapshots. Identical
# states diff to nothing; a single added call site reports as exactly one new
# CALLS edge; a flow_covered flip lands in the coverage delta; artifacts from
# different codec schemas refuse to diff.
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import codec.schema_pb2 as pb
from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED, CaptureSelection, resolve_capture
from codebase_rag.cli import app
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_diff import DiffError, diff_indexes, diff_is_empty
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.services.provenance import (
    MANIFEST_FILE,
    capture_description,
    source_state,
    write_manifest,
)


def _export(
    repo: Path,
    out: Path,
    capture: CaptureSelection = ALL_ENABLED,
    *,
    split: bool = False,
) -> None:
    parsers, queries = load_parsers()
    ingestor = ProtobufFileIngestor(
        output_path=str(out), repo_path=str(repo), split_index=split
    )
    GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=capture,
    ).run(force=True)
    ingestor.flush_all()
    write_manifest(out, source_state(repo), capture_description(capture))


def _write(repo: Path, body: str) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text(body, encoding="utf-8")


_BASE = "def helper():\n    return 1\n\n\ndef use():\n    return 2\n"
_WITH_CALL = "def helper():\n    return 1\n\n\ndef use():\n    return helper()\n"


def test_identical_snapshots_diff_to_nothing(tmp_path: Path) -> None:
    repo_a = tmp_path / "a" / "proj"
    repo_b = tmp_path / "b" / "proj"
    _write(repo_a, _BASE)
    _write(repo_b, _BASE)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _export(repo_a, out_a)
    _export(repo_b, out_b)
    diff = diff_indexes(out_a, out_b)
    assert diff_is_empty(diff), diff
    assert "capture" not in diff


def test_one_new_call_reports_one_calls_edge(tmp_path: Path) -> None:
    repo_old = tmp_path / "old" / "proj"
    repo_new = tmp_path / "new" / "proj"
    _write(repo_old, _BASE)
    _write(repo_new, _WITH_CALL)
    out_old = tmp_path / "out_old"
    out_new = tmp_path / "out_new"
    _export(repo_old, out_old)
    _export(repo_new, out_new)
    diff = diff_indexes(out_old, out_new)
    calls = diff["relationships"].get("CALLS")
    assert calls is not None
    assert calls["added"] == ["proj.app.use -> proj.app.helper"]
    assert calls["removed"] == []
    assert diff["nodes"]["added"] == []
    assert diff["nodes"]["removed"] == []


def _export_without_flow_coverage(repo: Path, out: Path) -> None:
    # Model an analyzer that missed coverage under the same capture selection.
    _export(repo, out)
    path = out / cs.PROTOBUF_INDEX_FILE
    index = pb.GraphCodeIndex.FromString(path.read_bytes())
    for node in index.nodes:
        if node.WhichOneof(cs.PROTOBUF_PAYLOAD_ONEOF) == cs.ONEOF_MODULE:
            node.module.flow_covered = False
    path.write_bytes(index.SerializeToString(deterministic=True))
    write_manifest(out, source_state(repo), capture_description(ALL_ENABLED))


def test_flow_covered_flip_lands_in_coverage_delta(tmp_path: Path) -> None:
    repo_old = tmp_path / "old" / "proj"
    repo_new = tmp_path / "new" / "proj"
    _write(repo_old, _BASE)
    _write(repo_new, _BASE)
    out_old = tmp_path / "out_old"
    out_new = tmp_path / "out_new"
    _export_without_flow_coverage(repo_old, out_old)
    _export(repo_new, out_new, capture=ALL_ENABLED)
    diff = diff_indexes(out_old, out_new)
    flips = diff["coverage"]["flow_covered_flips"]
    assert any("proj.app" in key for key in flips), diff["coverage"]
    for delta in flips.values():
        assert delta == {"old": False, "new": True}


def test_cross_schema_artifacts_refuse_to_diff(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write(repo, _BASE)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _export(repo, out_a)
    _export(repo, out_b)
    manifest_path = out_b / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["codec_schema_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DiffError, match="schema mismatch"):
        diff_indexes(out_a, out_b)
    with pytest.raises(DiffError, match="schema mismatch"):
        diff_indexes(out_a, out_b, allow_capture_mismatch=True)


def test_missing_manifest_refuses_to_diff(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write(repo, _BASE)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _export(repo, out_a)
    _export(repo, out_b)
    (out_b / MANIFEST_FILE).unlink()
    with pytest.raises(DiffError, match="schema metadata missing"):
        diff_indexes(out_a, out_b)


def test_missing_schema_hash_refuses_to_diff(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write(repo, _BASE)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _export(repo, out_a)
    _export(repo, out_b)
    manifest_path = out_a / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["codec_schema_sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DiffError, match="schema metadata missing"):
        diff_indexes(out_a, out_b)


def _diff_error(old: Path, new: Path) -> str:
    with pytest.raises(DiffError) as caught:
        diff_indexes(old, new)
    return str(caught.value)


def test_a_null_schema_hash_blames_the_install_not_the_manifest(
    tmp_path: Path,
) -> None:
    # Issue #2399: a cgr installed without codec/schema.proto writes a manifest
    # whose hash is null. Telling the user to "re-export with a manifest" sent
    # them round a loop, since the index had one and re-exporting from the
    # same install wrote the same null.
    repo = tmp_path / "proj"
    _write(repo, _BASE)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _export(repo, out_a)
    _export(repo, out_b)
    manifest_path = out_a / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["codec_schema_sha256"] = None
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    message = _diff_error(out_a, out_b)

    assert message.startswith("schema metadata missing")
    assert str(manifest_path) in message
    assert "re-export with a manifest" not in message
    assert "upgrade code-graph-rag and re-index" in message


def test_a_missing_manifest_keeps_its_re_export_advice(tmp_path: Path) -> None:
    # The upgrade advice is for a manifest that exists but carries no hash; an
    # index with no manifest at all still just needs one written.
    repo = tmp_path / "proj"
    _write(repo, _BASE)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    _export(repo, out_a)
    _export(repo, out_b)
    (out_b / MANIFEST_FILE).unlink()

    message = _diff_error(out_a, out_b)

    assert message.startswith("schema metadata missing")
    assert str(out_b) in message
    assert "re-export with a manifest" in message
    assert "upgrade" not in message


def test_bool_flip_reports_declared_defaults_not_null(tmp_path: Path) -> None:
    repo_old = tmp_path / "old" / "proj"
    repo_new = tmp_path / "new" / "proj"
    _write(repo_old, _BASE)
    _write(repo_new, _BASE)
    out_old = tmp_path / "out_old"
    out_new = tmp_path / "out_new"
    _export_without_flow_coverage(repo_old, out_old)
    _export(repo_new, out_new, capture=ALL_ENABLED)
    diff = diff_indexes(out_old, out_new)
    changed = diff["nodes"]["changed"]
    flips = [
        delta["flow_covered"] for delta in changed.values() if "flow_covered" in delta
    ]
    assert flips
    for flip in flips:
        assert flip == {"old": False, "new": True}


def test_diff_rejects_different_capture_and_can_compare_shared_facts(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proj"
    _write(repo, _WITH_CALL)
    old, new = tmp_path / "old", tmp_path / "new"
    _export(repo, old, capture=resolve_capture(["none", "structure"]), split=True)
    _export(repo, new, capture=resolve_capture([]))
    with pytest.raises(DiffError, match="capture mismatch.*CALLS"):
        diff_indexes(old, new)
    diff = diff_indexes(old, new, allow_capture_mismatch=True)
    assert diff_is_empty(diff), diff
    assert "CALLS" in diff["capture"]["new_only"]["relationships"]
    assert not diff["capture"]["old_only"]["relationships"]


def test_diff_cli_omits_one_sided_io_and_all_flow_counts(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    _write(repo, 'import os\n\ndef read(): return os.environ["REGION"]\n')
    old, new = tmp_path / "old", tmp_path / "new"
    _export(repo, old, capture=resolve_capture(["io"]))
    _export(repo, new, capture=resolve_capture([]))
    args = ["-q", "diff-index", "--old", str(old), "--new", str(new)]
    runner = CliRunner()
    refused = runner.invoke(app, args)
    assert refused.exit_code == 2, refused.output
    assert "Resource" in refused.output
    assert "READS_FROM" in refused.output
    allowed = runner.invoke(app, [*args, "--allow-capture-mismatch"])
    assert allowed.exit_code == 0, allowed.output
    diff = json.loads(allowed.stdout)
    assert diff_is_empty(diff), diff
    assert diff["capture"]["old_only"]["node_labels"] == ["Resource"]
    assert "FLOWS_TO" in diff["capture"]["old_only"]["relationships"]


def test_diff_retains_real_changes_in_shared_categories(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    old, new = tmp_path / "old", tmp_path / "new"
    _write(repo, _BASE)
    _export(repo, old, capture=resolve_capture(["io"]))
    _write(repo, _WITH_CALL)
    extra = repo / "extra.py"
    extra.write_text("def extra(): pass\n", encoding="utf-8")
    _export(repo, new, capture=resolve_capture([]))
    diff = diff_indexes(old, new, allow_capture_mismatch=True)
    assert not diff_is_empty(diff)
    assert diff["relationships"]["CALLS"]["added"] == [
        "proj.app.use -> proj.app.helper"
    ]
    assert diff["coverage"]["per_language"]["python"] == {
        "old": {"modules": 1},
        "new": {"modules": 2},
    }
    assert not diff["coverage"]["flow_covered_flips"]


def test_invalid_capture_cannot_be_overridden(tmp_path: Path) -> None:
    repo, out = tmp_path / "proj", tmp_path / "out"
    _write(repo, _BASE)
    _export(repo, out)
    path = out / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["capture"]["relationships"] = "CALLS"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DiffError, match="capture metadata"):
        diff_indexes(out, out, allow_capture_mismatch=True)


def test_diff_excludes_relationships_touching_excluded_node_labels(
    tmp_path: Path,
) -> None:
    # Greptile P1, PR #4105: a relationship type enabled on both sides (such as
    # OF_TYPE) must still be excluded when an endpoint node label (Field) is
    # only captured on one side, while OF_TYPE edges between shared labels
    # (Parameter -> Type) remain compared.
    repo = tmp_path / "proj"
    header = "class A:\n    pass\n\nclass B:\n    pass\n\nclass Item:\n    count: A\n\n"
    source_v1 = header + "def work(x: A) -> None:\n    pass\n"
    source_v2 = header + "def work(x: B) -> None:\n    pass\n"
    old, new = tmp_path / "old", tmp_path / "new"
    _write(repo, source_v1)
    _export(repo, old, capture=resolve_capture(["defaults", "parameters", "fields"]))
    _export(repo, new, capture=resolve_capture(["defaults", "parameters"]))
    same = diff_indexes(old, new, allow_capture_mismatch=True)
    assert diff_is_empty(same), same
    assert same["capture"]["old_only"]["node_labels"] == ["Field"]

    _write(repo, source_v2)
    changed_new = tmp_path / "changed_new"
    _export(repo, changed_new, capture=resolve_capture(["defaults", "parameters"]))
    changed = diff_indexes(old, changed_new, allow_capture_mismatch=True)
    of_type = changed["relationships"].get("OF_TYPE", {})
    assert any("work" in edge and ".B" in edge for edge in of_type.get("added", [])), (
        changed
    )
    assert not any(
        "Item.count" in edge
        for edge in [*of_type.get("added", []), *of_type.get("removed", [])]
    ), changed


def test_diff_excludes_nodes_produced_only_by_unshared_relationships(
    tmp_path: Path,
) -> None:
    # Codex P2, PR #4105: comparing `none,READS_FROM,WRITES_TO` against
    # `none,WRITES_TO` enables Resource on both sides, but read-only resources
    # are not created on the write-only side and must not appear as removed.
    repo = tmp_path / "proj"
    base_src = (
        'import os\n\ndef read(): return os.environ["REGION"]\n'
        'def write(): open("/tmp/out.txt", "w")\n'
    )
    changed_src = base_src + 'def extra(): open("/tmp/new.txt", "w")\n'
    _write(repo, base_src)
    old, new = tmp_path / "old", tmp_path / "new"
    _export(repo, old, capture=resolve_capture(["none", "READS_FROM", "WRITES_TO"]))
    _export(repo, new, capture=resolve_capture(["none", "WRITES_TO"]))

    same = diff_indexes(old, new, allow_capture_mismatch=True)
    assert diff_is_empty(same), same

    _write(repo, changed_src)
    changed_new = tmp_path / "changed_new"
    _export(repo, changed_new, capture=resolve_capture(["none", "WRITES_TO"]))
    changed = diff_indexes(old, changed_new, allow_capture_mismatch=True)
    assert any("/tmp/new.txt" in node for node in changed["nodes"]["added"]), changed
    assert not any("REGION" in node for node in changed["nodes"]["removed"]), changed
    assert any(
        "/tmp/new.txt" in edge
        for edge in changed["relationships"].get("WRITES_TO", {}).get("added", [])
    ), changed


def test_diff_excludes_parameter_nodes_when_has_parameter_is_unshared(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proj"
    _write(repo, "class Item:\n    pass\n\ndef work(x: Item) -> None:\n    pass\n")
    old, new = tmp_path / "old", tmp_path / "new"
    _export(repo, old, capture=resolve_capture(["none", "HAS_PARAMETER", "OF_TYPE"]))
    _export(repo, new, capture=resolve_capture(["none", "OF_TYPE"]))
    diff = diff_indexes(old, new, allow_capture_mismatch=True)
    assert diff_is_empty(diff), diff


def test_diff_cli_qualifies_partial_equivalence_and_escapes_manifest_errors(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "proj"
    _write(repo, 'import os\n\ndef read(): return os.environ["REGION"]\n')
    old, new = tmp_path / "old", tmp_path / "new"
    _export(repo, old, capture=resolve_capture(["io"]))
    _export(repo, new, capture=resolve_capture([]))
    runner = CliRunner()
    out_file = tmp_path / "delta.json"
    res = runner.invoke(
        app,
        [
            "diff-index",
            "--old",
            str(old),
            "--new",
            str(new),
            "--json-out",
            str(out_file),
            "--allow-capture-mismatch",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "shared capture categories" in res.output
    assert "snapshots are equivalent" not in res.output

    manifest_path = old / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["capture"]["relationships"].append("[red]FAKE[/red]")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    refused = runner.invoke(app, ["diff-index", "--old", str(old), "--new", str(new)])
    assert refused.exit_code == 2
    assert "[red]FAKE[/red]" in refused.output


def test_diff_retains_shared_resolves_to_under_writes_to_mismatch(
    tmp_path: Path,
) -> None:
    # CodeRabbit, PR #4105: dispatch deployment resolution produces Resource
    # endpoints and RESOLVES_TO even without EXPOSES/WRITES_TO; a one-sided
    # WRITES_TO mismatch must still exclude WRITES_TO while preserving shared
    # RESOLVES_TO additions and removals.
    repo = tmp_path / "proj"
    base_template = (
        '@flow(name="run-things")\n'
        "def run_things() -> None:\n"
        "    pass\n\n"
        "def trigger() -> None:\n"
        '    run_deployment(workflow_name="run-things/{env}")\n'
        '    open("/tmp/out.txt", "w")\n'
    )
    old, new = tmp_path / "old", tmp_path / "new"
    _write(repo, base_template.format(env="dev"))
    _export(repo, old, capture=resolve_capture(["none", "RESOLVES_TO"]))
    _write(repo, base_template.format(env="prod"))
    _export(repo, new, capture=resolve_capture(["none", "RESOLVES_TO", "WRITES_TO"]))

    diff = diff_indexes(old, new, allow_capture_mismatch=True)
    resolves = diff["relationships"].get("RESOLVES_TO", {})
    assert any("run-things/dev" in edge for edge in resolves.get("removed", [])), diff
    assert any("run-things/prod" in edge for edge in resolves.get("added", [])), diff
    assert "WRITES_TO" not in diff["relationships"], diff
