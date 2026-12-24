"""A Go rename that unexports a name another package uses is refused.

In Go an identifier's case is its visibility: `Slug` is exported, `slug` is
package-private. `cgr rename strs.Slug slug` rewrote the call in package
`main` to `strs.slug(...)`, which can never compile (`undefined: strs.slug`),
and reported `applied`, `verdict.ok` (issue #2813).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import RenameRefused, RenameReport, rename
from codebase_rag.tests.conftest import _MockIngestor
from codebase_rag.tests.test_rename_op import _index, _write

_GO_MOD = "module example.com/goren\n\ngo 1.21\n"
_STRS = "package strs\n\nfunc Slug(s string) string { return s }\n"
_MAIN = (
    "package main\n\n"
    'import (\n\t"fmt"\n\n\t"example.com/goren/strs"\n)\n\n'
    'func main() { fmt.Println(strs.Slug("Hello World")) }\n'
)


def _repo(root: Path, files: dict[str, str]) -> Path:
    _write(root, "go.mod", _GO_MOD)
    for rel, text in files.items():
        _write(root, rel, text)
    return root


def _rename(root: Path, qn_tail: str, new_name: str) -> RenameReport:
    graph = _index(root, _MockIngestor())
    return rename(
        root,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.{qn_tail}",
        new_name,
        allow_heuristic=True,
    )


_COMMENTED_STRS = "/*\npackage strs_test\n*/\n" + _STRS


def test_unexporting_a_name_used_by_another_package_is_refused(
    temp_repo: Path,
) -> None:
    # Covers other directory, external test package, method unexport, and
    # commented-out package clause.
    refused_cases = [
        (
            "other_dir",
            {"strs/strs.go": _STRS, "cmd/main.go": _MAIN},
            "strs.strs.Slug",
            "slug",
            "strs/strs.go",
            None,
        ),
        (
            "ext_test",
            {
                "strs/strs.go": _STRS,
                "strs/strs_test.go": (
                    "package strs_test\n\n"
                    'import (\n\t"testing"\n\n\t"example.com/goren/strs"\n)\n\n'
                    'func TestSlug(t *testing.T) { _ = strs.Slug("a") }\n'
                ),
            },
            "strs.strs.Slug",
            "slug",
            "strs/strs.go",
            None,
        ),
        (
            "method",
            {
                "shape/shape.go": (
                    "package shape\n\ntype Box struct{ W int }\n\n"
                    "func (b Box) Area() int { return b.W * b.W }\n"
                ),
                "cmd/main.go": (
                    'package main\n\nimport "example.com/goren/shape"\n\n'
                    "func main() { b := shape.Box{W: 2}; _ = b.Area() }\n"
                ),
            },
            "shape.shape.Box.Area",
            "area",
            "shape/shape.go",
            None,
        ),
        (
            "commented_clause",
            {
                "strs/strs.go": _COMMENTED_STRS,
                "strs/strs_test.go": (
                    "package strs_test\n\n"
                    'import (\n\t"testing"\n\n\t"example.com/goren/strs"\n)\n\n'
                    'func TestSlug(t *testing.T) { _ = strs.Slug("a") }\n'
                ),
            },
            "strs.strs.Slug",
            "slug",
            "strs/strs.go",
            {"strs/strs_test.go"},
        ),
    ]
    for label, files, qn_tail, new_name, def_file, expected_paths in refused_cases:
        root = _repo(temp_repo / label, files)
        before = {rel: (root / rel).read_text() for rel in files}
        with pytest.raises(RenameRefused) as refused:
            _rename(root, qn_tail, new_name)
        assert new_name in str(refused.value), label
        assert all(s.path != def_file for s in refused.value.ambiguous), label
        assert refused.value.ambiguous, (label, refused.value)
        if expected_paths is not None:
            assert {s.path for s in refused.value.ambiguous} == expected_paths, label
        assert {rel: (root / rel).read_text() for rel in files} == before, label


def test_a_rename_go_accepts_still_applies(temp_repo: Path) -> None:
    accepted_cases = [
        (
            "same_package",
            {
                "strs/strs.go": _STRS
                + "\nfunc Title(s string) string { return Slug(s) }\n",
                "strs/strs_internal_test.go": (
                    'package strs\n\nimport "testing"\n\n'
                    'func TestSlug(t *testing.T) { _ = Slug("a") }\n'
                ),
            },
            "strs.strs.Slug",
            "slug",
            ("strs/strs.go", "return slug(s)"),
        ),
        (
            "stays_exported",
            {"strs/strs.go": _STRS, "cmd/main.go": _MAIN},
            "strs.strs.Slug",
            "MakeSlug",
            ("cmd/main.go", "strs.MakeSlug("),
        ),
        (
            "exports",
            {
                "strs/strs.go": (
                    "package strs\n\nfunc slug(s string) string { return s }\n\n"
                    "func Title(s string) string { return slug(s) }\n"
                )
            },
            "strs.strs.slug",
            "Slug",
            ("strs/strs.go", "return Slug(s)"),
        ),
        (
            "commented_package_line",
            {
                "strs/strs.go": "/*\npackage other\n*/\n" + _STRS,
                "strs/title.go": (
                    "package strs\n\nfunc Title(s string) string { return Slug(s) }\n"
                ),
            },
            "strs.strs.Slug",
            "slug",
            ("strs/title.go", "return slug(s)"),
        ),
    ]
    for label, files, qn_tail, new_name, (rel, text) in accepted_cases:
        root = _repo(temp_repo / label, files)
        report = _rename(root, qn_tail, new_name)
        assert report.applied, (label, report.message)
        assert text in (root / rel).read_text(), label


@pytest.mark.skipif(shutil.which("go") is None, reason="needs the Go toolchain")
def test_the_refused_issue_repo_still_builds(temp_repo: Path) -> None:
    root = _repo(temp_repo, {"strs/strs.go": _STRS, "cmd/main.go": _MAIN})
    with pytest.raises(RenameRefused):
        _rename(root, "strs.strs.Slug", "slug")
    go = subprocess.run(
        ["go", "build", "./..."],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    assert go.returncode == 0, go.stderr
