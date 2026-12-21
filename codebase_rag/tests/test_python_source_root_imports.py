from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.python_source_roots import (
    discover_python_source_roots,
    resolve_via_source_roots,
)


def _run_edges(
    tmp_path: Path, files: dict[str, str]
) -> dict[str, set[tuple[str, str]]]:
    parsers, queries = load_parsers()
    if "python" not in parsers:
        pytest.skip("python parser not available")
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name="repo",
    ).run()
    out: dict[str, set[tuple[str, str]]] = {"CALLS": set(), "REFERENCES": set()}
    for c in mock.ensure_relationship_batch.call_args_list:
        if c.args[1] in out:
            out[c.args[1]].add((c.args[0][2], c.args[2][2]))
    return out


def _run_calls(tmp_path: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    return _run_edges(tmp_path, files)["CALLS"]


def _has(calls: set[tuple[str, str]], caller_suffix: str, callee_suffix: str) -> bool:
    return any(
        a.endswith(caller_suffix) and b.endswith(callee_suffix) for a, b in calls
    )


IMPL = "def _handler(ctx):\n    return 1\n"
CALLER = (
    "from {pkg}.impls import _handler\n\n\ndef use(ctx):\n    return _handler(ctx)\n"
)
DISPATCH = "from {pkg}.impls import _handler\n\nhandlers = {{'a': _handler}}\n"


def test_flat_src_namespace_and_monorepo_source_root_imports(tmp_path: Path) -> None:
    cases = [
        (
            "flat",
            {
                "pkg/__init__.py": "",
                "pkg/impls.py": IMPL,
                "pkg/registry.py": CALLER.format(pkg="pkg"),
            },
            "pkg.registry.use",
            "pkg.impls._handler",
        ),
        (
            "src_layout",
            {
                "packages/a/src/pkg/__init__.py": "",
                "packages/a/src/pkg/impls.py": IMPL,
                "packages/a/src/pkg/registry.py": CALLER.format(pkg="pkg"),
            },
            "src.pkg.registry.use",
            "src.pkg.impls._handler",
        ),
        (
            "monorepo",
            {
                "packages/a/src/liba/__init__.py": "",
                "packages/a/src/liba/impls.py": IMPL,
                "packages/b/src/libb/__init__.py": "",
                "packages/b/src/libb/registry.py": CALLER.format(pkg="liba"),
            },
            "libb.registry.use",
            "liba.impls._handler",
        ),
        (
            "namespace_pkg",
            {
                "packages/a/src/nspkg/impls.py": IMPL,
                "packages/a/src/nspkg/registry.py": CALLER.format(pkg="nspkg"),
            },
            "nspkg.registry.use",
            "nspkg.impls._handler",
        ),
        (
            "same_name_disambig",
            {
                "packages/a/src/common/__init__.py": "",
                "packages/a/src/common/only_in_a.py": IMPL,
                "packages/b/src/common/__init__.py": "",
                "packages/b/src/common/only_in_b.py": IMPL,
                "packages/b/src/app/__init__.py": "",
                "packages/b/src/app/registry.py": (
                    "from common.only_in_a import _handler\n\n\n"
                    "def use(ctx):\n"
                    "    return _handler(ctx)\n"
                ),
            },
            "app.registry.use",
            "a.src.common.only_in_a._handler",
        ),
    ]
    for name, files, caller, callee in cases:
        calls = _run_calls(tmp_path / name, files)
        assert _has(calls, caller, callee), (name, calls)


def test_dispatch_table_references_a_handler_from_a_source_root(tmp_path: Path) -> None:
    files = {
        "packages/a/src/pkg/__init__.py": "",
        "packages/a/src/pkg/impls.py": IMPL,
        "packages/a/src/pkg/registry.py": DISPATCH.format(pkg="pkg"),
    }
    pair = ("src.pkg.registry", "src.pkg.impls._handler")
    edges = _run_edges(tmp_path, files)
    assert _has(edges["REFERENCES"], *pair)
    assert not _has(edges["CALLS"], *pair)


def test_single_module_under_src_resolves_to_module(tmp_path: Path) -> None:
    # A single-module file directly under src (src/mymod.py) maps to its own
    # dotted module path (…src.mymod), not the containing src directory.
    calls = _run_calls(
        tmp_path,
        {
            "packages/a/src/mymod.py": IMPL,
            "packages/a/src/consumer.py": (
                "from mymod import _handler\n\n\n"
                "def use(ctx):\n"
                "    return _handler(ctx)\n"
            ),
        },
    )
    assert _has(calls, "src.consumer.use", "src.mymod._handler")
    roots = discover_python_source_roots(tmp_path)
    assert resolve_via_source_roots(tmp_path, roots, "mymod") == "packages.a.src.mymod"


def test_setuptools_package_dir_remaps(tmp_path: Path) -> None:
    cases = [
        (
            "named_remap",
            {
                "pyproject.toml": (
                    '[project]\nname = "mypkg"\n'
                    '[tool.setuptools.package-dir]\nmypkg = "lib"\n'
                ),
                "lib/__init__.py": "",
                "lib/impls.py": IMPL,
                "lib/registry.py": CALLER.format(pkg="mypkg"),
            },
            "lib.registry.use",
            "lib.impls._handler",
        ),
        (
            "default_key_remap",
            {
                "pyproject.toml": (
                    '[project]\nname = "proj"\n'
                    '[tool.setuptools.package-dir]\n"" = "lib"\n'
                ),
                "lib/nspkg/impls.py": IMPL,
                "lib/nspkg/registry.py": CALLER.format(pkg="nspkg"),
            },
            "nspkg.registry.use",
            "lib.nspkg.impls._handler",
        ),
        (
            "dotted_key_remap",
            {
                "pyproject.toml": (
                    '[project]\nname = "acme-widgets"\n'
                    '[tool.setuptools.package-dir]\n"acme.widgets" = "lib/widgets"\n'
                ),
                "lib/widgets/__init__.py": "",
                "lib/widgets/impl.py": IMPL,
                "app.py": (
                    "from acme.widgets.impl import _handler\n\n\n"
                    "def use(ctx):\n"
                    "    return _handler(ctx)\n"
                ),
            },
            "app.use",
            "lib.widgets.impl._handler",
        ),
    ]
    for name, files, caller, callee in cases:
        calls = _run_calls(tmp_path / name, files)
        assert _has(calls, caller, callee), (name, calls)


def test_package_dir_escaping_repo_does_not_crash(tmp_path: Path) -> None:
    # A package-dir pointing outside the repo (`..`) must be skipped, not crash
    # discovery with a relative_to ValueError; sibling code still resolves.
    (tmp_path.parent / "outside").mkdir(exist_ok=True)
    calls = _run_calls(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\nname = "proj"\n'
                '[tool.setuptools.package-dir]\nescapee = "../outside"\n'
            ),
            "pkg/__init__.py": "",
            "pkg/impls.py": IMPL,
            "pkg/registry.py": CALLER.format(pkg="pkg"),
        },
    )
    assert _has(calls, "pkg.registry.use", "pkg.impls._handler")
