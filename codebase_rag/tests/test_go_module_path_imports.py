from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

GO_MOD = "module github.com/acme/mytool\n\ngo 1.22\n"
GREET_ALPHA = 'package util\n\nfunc Greet() string {\n    return "alpha"\n}\n'
GREET_BETA = 'package util\n\nfunc Greet() string {\n    return "beta"\n}\n'


def _run_rels(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str, str]]:
    # Build the graph for `files` and return (caller_qn, rel_type, callee_qn).
    parsers, queries = load_parsers()
    if "go" not in parsers:
        pytest.skip("go parser not available")
    root = tmp_path / "mytool"
    root.mkdir(parents=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=root, parsers=parsers, queries=queries).run()
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    }


def _calls(rels: set[tuple[str, str, str]], caller_suffix: str) -> set[str]:
    return {b for a, r, b in rels if r == "CALLS" and a.endswith(caller_suffix)}


def test_import_binds_to_imported_package_not_same_named_sibling(
    tmp_path: Path,
) -> None:
    # Same-named sibling, aliased import, differently-named file, flat package,
    # and IMPORTS edge targeting a project-prefixed module qn.
    base_calls = _calls(
        _run_rels(
            tmp_path / "sibling",
            {
                "go.mod": GO_MOD,
                "main.go": (
                    "package main\n\n"
                    'import "github.com/acme/mytool/beta/util"\n\n'
                    "func main() {\n    util.Greet()\n}\n"
                ),
                "alpha/util/util.go": GREET_ALPHA,
                "beta/util/util.go": GREET_BETA,
            },
        ),
        "main.main",
    )
    assert "mytool.beta.util.util.Greet" in base_calls
    assert "mytool.alpha.util.util.Greet" not in base_calls

    alias_calls = _calls(
        _run_rels(
            tmp_path / "alias",
            {
                "go.mod": GO_MOD,
                "main.go": (
                    "package main\n\n"
                    'import u "github.com/acme/mytool/beta/util"\n\n'
                    "func main() {\n    u.Greet()\n}\n"
                ),
                "alpha/util/util.go": GREET_ALPHA,
                "beta/util/util.go": GREET_BETA,
            },
        ),
        "main.main",
    )
    assert "mytool.beta.util.util.Greet" in alias_calls
    assert "mytool.alpha.util.util.Greet" not in alias_calls

    diff_file_calls = _calls(
        _run_rels(
            tmp_path / "diff_file",
            {
                "go.mod": GO_MOD,
                "main.go": (
                    "package main\n\n"
                    'import "github.com/acme/mytool/beta/util"\n\n'
                    "func main() {\n    util.Greet()\n}\n"
                ),
                "alpha/util/util.go": GREET_ALPHA,
                "beta/util/helpers.go": GREET_BETA,
            },
        ),
        "main.main",
    )
    assert "mytool.beta.util.helpers.Greet" in diff_file_calls
    assert "mytool.alpha.util.util.Greet" not in diff_file_calls

    flat_rels = _run_rels(
        tmp_path / "flat",
        {
            "go.mod": GO_MOD,
            "main.go": (
                "package main\n\n"
                'import "github.com/acme/mytool/util"\n\n'
                "func main() {\n    util.Greet()\n}\n"
            ),
            "util/util.go": 'package util\n\nfunc Greet() string {\n    return "hi"\n}\n',
        },
    )
    assert "mytool.util.util.Greet" in _calls(flat_rels, "main.main")
    import_targets = {
        b for a, r, b in flat_rels if r == "IMPORTS" and a.endswith("main")
    }
    assert "mytool.util.util" in import_targets
    assert not any(t.startswith("github.com/") for t in import_targets)


def test_nested_gomod_module_maps_to_its_directory(tmp_path: Path) -> None:
    # Nested submodule and root-package import.
    nested_calls = _calls(
        _run_rels(
            tmp_path / "nested",
            {
                "go.mod": GO_MOD,
                "services/api/go.mod": "module github.com/acme/api\n\ngo 1.22\n",
                "services/api/main.go": (
                    "package main\n\n"
                    'import "github.com/acme/api/handlers"\n\n'
                    "func main() {\n    handlers.Handle()\n}\n"
                ),
                "services/api/handlers/handlers.go": (
                    'package handlers\n\nfunc Handle() string {\n    return "ok"\n}\n'
                ),
                "handlers/handlers.go": (
                    'package handlers\n\nfunc Handle() string {\n    return "decoy"\n}\n'
                ),
            },
        ),
        "services.api.main.main",
    )
    assert "mytool.services.api.handlers.handlers.Handle" in nested_calls
    assert "mytool.handlers.handlers.Handle" not in nested_calls

    root_calls = _calls(
        _run_rels(
            tmp_path / "root_pkg",
            {
                "go.mod": GO_MOD,
                "version.go": (
                    'package mytool\n\nfunc Version() string {\n    return "1"\n}\n'
                ),
                "cmd/main.go": (
                    "package main\n\n"
                    'import tool "github.com/acme/mytool"\n\n'
                    "func main() {\n    tool.Version()\n}\n"
                ),
                "internal/meta/meta.go": (
                    'package meta\n\nfunc Version() string {\n    return "decoy"\n}\n'
                ),
            },
        ),
        "cmd.main.main",
    )
    assert "mytool.version.Version" in root_calls
    assert "mytool.internal.meta.meta.Version" not in root_calls


def test_module_directive_with_trailing_comment_still_maps(tmp_path: Path) -> None:
    # Trailing comment on module directive and invalid UTF-8 go.mod handling.
    from codebase_rag.parsers.go import discover_go_module_paths

    calls = _calls(
        _run_rels(
            tmp_path / "comment",
            {
                "go.mod": (
                    "module github.com/acme/mytool // Deprecated: use mytool/v2\n\ngo 1.22\n"
                ),
                "main.go": (
                    "package main\n\n"
                    'import "github.com/acme/mytool/beta/util"\n\n'
                    "func main() {\n    util.Greet()\n}\n"
                ),
                "alpha/util/util.go": GREET_ALPHA,
                "beta/util/util.go": GREET_BETA,
            },
        ),
        "main.main",
    )
    assert "mytool.beta.util.util.Greet" in calls
    assert "mytool.alpha.util.util.Greet" not in calls

    bad_root = tmp_path / "bad_utf8"
    bad_root.mkdir()
    (bad_root / "go.mod").write_bytes(b"module github.com/acme/mytool\xff\xfe\n")
    assert discover_go_module_paths(bad_root) == []


def test_external_import_does_not_misbind_to_local_same_name(tmp_path: Path) -> None:
    files = {
        "go.mod": GO_MOD,
        "main_test.go": (
            "package main\n\n"
            'import "github.com/stretchr/testify/assert"\n\n'
            "func TestX(t *T) {\n    assert.Equal(t, 1, 1)\n}\n"
        ),
        "compare/compare.go": (
            "package compare\n\nfunc Equal(a int, b int) bool {\n    return a == b\n}\n"
        ),
    }
    rels = _run_rels(tmp_path, files)
    assert not any(
        r == "CALLS" and b.endswith("compare.compare.Equal") for _, r, b in rels
    )


def test_duplicate_module_directive_resolves_to_dir_with_package(
    tmp_path: Path,
) -> None:
    from codebase_rag.parsers.go import (
        discover_go_module_paths,
        resolve_go_import_path,
    )

    calls = _calls(
        _run_rels(
            tmp_path / "pipe",
            {
                "go.mod": GO_MOD,
                "a_stub/go.mod": "module github.com/acme/mytool/gen\n\ngo 1.22\n",
                "a_stub/main.go": "package main\n\nfunc main() {}\n",
                "alpha/util/util.go": GREET_ALPHA,
                "gen/go.mod": "module github.com/acme/mytool/gen\n\ngo 1.22\n",
                "gen/util/util.go": GREET_BETA,
                "main.go": (
                    "package main\n\n"
                    'import "github.com/acme/mytool/gen/util"\n\n'
                    "func main() {\n    util.Greet()\n}\n"
                ),
            },
        ),
        "main.main",
    )
    assert "mytool.gen.util.util.Greet" in calls, calls
    assert "mytool.alpha.util.util.Greet" not in calls, calls

    unit_dir = tmp_path / "unit"
    (unit_dir / "a_stub").mkdir(parents=True)
    (unit_dir / "a_stub" / "go.mod").write_text(
        "module github.com/acme/mytool/gen\n", encoding="utf-8"
    )
    (unit_dir / "real" / "util").mkdir(parents=True)
    (unit_dir / "real" / "go.mod").write_text(
        "module github.com/acme/mytool/gen\n", encoding="utf-8"
    )
    (unit_dir / "real" / "util" / "util.go").write_text(GREET_BETA, encoding="utf-8")
    mappings = discover_go_module_paths(unit_dir)
    resolved = resolve_go_import_path(mappings, "github.com/acme/mytool/gen/util")
    assert resolved == "real.util", (mappings, resolved)


def _write_duplicate_module_pair(
    tmp_path: Path, stub_main_go: str, real_gen_go: str
) -> None:
    (tmp_path / "a_stub").mkdir(parents=True)
    (tmp_path / "a_stub" / "go.mod").write_text(
        "module github.com/acme/mytool/gen\n", encoding="utf-8"
    )
    (tmp_path / "a_stub" / "main.go").write_text(stub_main_go, encoding="utf-8")
    (tmp_path / "gen").mkdir(parents=True)
    (tmp_path / "gen" / "go.mod").write_text(
        "module github.com/acme/mytool/gen\n", encoding="utf-8"
    )
    (tmp_path / "gen" / "gen.go").write_text(real_gen_go, encoding="utf-8")


def test_duplicate_module_root_import_prefers_importable_package(
    tmp_path: Path,
) -> None:
    # Pipeline regression + unit checks for plain main, block-commented clause,
    # semicolon `package main;`, and inline block comment `package/*doc*/gen`.
    from codebase_rag.parsers.go import (
        discover_go_module_paths,
        resolve_go_import_path,
    )

    calls = _calls(
        _run_rels(
            tmp_path / "pipe",
            {
                "go.mod": GO_MOD,
                "a_stub/go.mod": "module github.com/acme/mytool/gen\n\ngo 1.22\n",
                "a_stub/main.go": "package main\n\nfunc main() {}\n",
                "gen/go.mod": "module github.com/acme/mytool/gen\n\ngo 1.22\n",
                "gen/gen.go": (
                    'package gen\n\nfunc Version() string {\n\treturn "1"\n}\n'
                ),
                "meta/meta.go": (
                    'package meta\n\nfunc Version() string {\n\treturn "x"\n}\n'
                ),
                "main.go": (
                    "package main\n\n"
                    'import gen "github.com/acme/mytool/gen"\n\n'
                    "func main() {\n    gen.Version()\n}\n"
                ),
            },
        ),
        "main.main",
    )
    assert "mytool.gen.gen.Version" in calls, calls
    assert "mytool.meta.meta.Version" not in calls, calls

    clause_cases = [
        (
            "plain",
            "package main\n\nfunc main() {}\n",
            'package gen\n\nfunc Version() string {\n\treturn "1"\n}\n',
        ),
        (
            "block_comment",
            "/*\npackage docs describes why this stub exists.\n*/\n"
            "package main\n\nfunc main() {}\n",
            'package gen\n\nfunc Version() string {\n\treturn "1"\n}\n',
        ),
        (
            "semicolon",
            "package main;\n\nfunc main() {}\n",
            'package gen\n\nfunc Version() string {\n\treturn "1"\n}\n',
        ),
        (
            "inline_comment",
            "package main\n\nfunc main() {}\n",
            'package/*doc*/gen\n\nfunc Version() string {\n\treturn "1"\n}\n',
        ),
    ]
    for label, stub_go, real_go in clause_cases:
        case_dir = tmp_path / f"unit_{label}"
        _write_duplicate_module_pair(case_dir, stub_go, real_go)
        mappings = discover_go_module_paths(case_dir)
        assert (
            resolve_go_import_path(mappings, "github.com/acme/mytool/gen") == "gen"
        ), label
