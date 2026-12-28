"""Canonical snapshots keep one project namespace across checkout names (#2673)."""

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from codebase_rag.cli import app
from codebase_rag.services.graph_diff import diff_indexes, diff_is_empty
from codebase_rag.services.provenance import MANIFEST_FILE, verify_index


def _export(repo: Path, origin: str | None, *options: str) -> Path:
    repo.mkdir()
    (repo / "app.py").write_text("def answer(): return 42\n", encoding="utf-8")
    if origin:
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "remote", "add", "origin", origin], check=True
        )
    out = repo.with_name(f"{repo.name}-out")
    result = CliRunner().invoke(
        app, ["index", "--repo-path", str(repo), "-o", str(out), *options]
    )
    assert result.exit_code == 0, result.output
    assert verify_index(out) == []
    return out


def test_origin_names_both_checkouts_without_storing_the_remote(tmp_path: Path) -> None:
    old = _export(
        tmp_path / "main", "https://dummy:private@example.org/pkg/api.git?ref=one"
    )
    new = _export(tmp_path / "review", "git@example.org:pkg/api.git")
    assert diff_is_empty(diff_indexes(old, new))
    assert (old / "index.bin").read_bytes() == (new / "index.bin").read_bytes()
    for out in (old, new):
        text = (out / MANIFEST_FILE).read_text(encoding="utf-8")
        assert json.loads(text)["project_name"] == "api"
        assert "example.org" not in text
        assert "private" not in text


def test_explicit_project_overrides_the_remote_for_split_exports(
    tmp_path: Path,
) -> None:
    old = _export(tmp_path / "api", None)
    new = _export(
        tmp_path / "feature",
        "ssh://git@host/fork.git",
        "--split-index",
        "--project-name",
        " api ",
    )
    assert diff_is_empty(diff_indexes(old, new))
    assert (
        json.loads((new / MANIFEST_FILE).read_text(encoding="utf-8"))["project_name"]
        == "api"
    )


def test_diff_refuses_different_projects_even_for_legacy_manifests(
    tmp_path: Path,
) -> None:
    old = _export(tmp_path / "orders", None)
    new = _export(tmp_path / "billing", None)
    path = old / MANIFEST_FILE
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.pop("project_name", None)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert verify_index(old) == []
    result = CliRunner().invoke(
        app, ["diff-index", "--old", str(old), "--new", str(new)]
    )
    assert result.exit_code == 2
    assert "orders" in result.output
    assert "billing" in result.output
    assert "--project-name" in result.output


def test_manifest_cannot_claim_a_different_project(tmp_path: Path) -> None:
    out = _export(tmp_path / "repo", "https://host/team/api.v2.git/")
    path = out / MANIFEST_FILE
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["project_name"] == "api_v2"
    metadata["project_name"] = "other"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert any("project" in claim for claim in verify_index(out))


def test_rejects_ambiguous_dotted_override(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "index",
            "--repo-path",
            str(tmp_path),
            "-o",
            str(tmp_path / "index"),
            "--project-name",
            "api.v2",
        ],
    )
    assert result.exit_code == 2
    assert "api_v2" in result.output
