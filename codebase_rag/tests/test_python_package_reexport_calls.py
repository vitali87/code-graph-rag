from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import canonical, difference
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.conftest import force_mtime_after_cache
from codebase_rag.tests.test_handoff import _embedded_graph
from codebase_rag.types_defs import PropertyDict, PropertyValue, ResultRow

PROJECT = "proj"
_DEMO_PROJECT = "demo"

FILES = {
    "net/__init__.py": (
        "from ._click.utils import Style, style\n"
        "from ._click.utils import style as format_text\n"
        "from ._util import echo\n"
        "from .tools import paint\n"
    ),
    "net/_util.py": "def echo(message):\n    return message\n",
    "net/_click/__init__.py": "",
    "net/_click/utils.py": (
        "def style(text):\n"
        "    return text\n\n\n"
        "def _hidden(text):\n"
        "    return text\n\n\n"
        "class Style:\n"
        "    pass\n"
    ),
    "net/tools/__init__.py": "from .colors import paint\n",
    "net/tools/colors.py": "def paint(text):\n    return text\n",
    "use.py": (
        "import net\n\n\n"
        "def one_module_down():\n"
        "    net.echo('x')\n\n\n"
        "def two_modules_down():\n"
        "    net.style('x')\n\n\n"
        "def aliased_two_modules_down():\n"
        "    net.format_text('x')\n\n\n"
        "def class_two_modules_down():\n"
        "    net.Style()\n\n\n"
        "def through_a_subpackage():\n"
        "    net.paint('x')\n\n\n"
        "def unexported_nested():\n"
        "    net._hidden('x')\n"
    ),
}


class _Capture:
    def __init__(self) -> None:
        self.rels: list[tuple[PropertyValue, str, PropertyValue, PropertyDict]] = []

    def ensure_node_batch(self, label: str, properties: PropertyDict) -> None:
        return None

    def ensure_relationship_batch(
        self,
        from_spec: tuple[str, str, PropertyValue],
        rel_type: str,
        to_spec: tuple[str, str, PropertyValue],
        properties: PropertyDict | None = None,
    ) -> None:
        self.rels.append(
            (from_spec[2], str(rel_type), to_spec[2], dict(properties or {}))
        )

    def flush_all(self) -> None:
        return None

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        return []

    def execute_write(self, query: str, params: PropertyDict | None = None) -> None:
        return None


def _index_edges(
    tmp_path: Path,
    files: dict[str, str] = FILES,
    caller_prefix: str = f"{PROJECT}.use.",
) -> list[tuple[str, str, str, object]]:
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    parsers, queries = load_parsers()
    cap = _Capture()
    GraphUpdater(
        ingestor=cap,
        repo_path=tmp_path,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    return sorted(
        (str(frm), rel, str(to), props.get("resolution"))
        for (frm, rel, to, props) in cap.rels
        if str(frm).startswith(caller_prefix)
        and rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
    )


def _write_files(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)


def _demo_updater(
    repo: Path, ingestor: MemgraphIngestor, state_dir: Path | None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=ingestor,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        project_name=_DEMO_PROJECT,
        skip_embeddings=True,
        state_dir=state_dir,
    )


def _canonical_lines(ingestor: MemgraphIngestor, repo: Path) -> list[str]:
    export = json.loads(json.dumps(ingestor.export_graph_to_dict()))
    return canonical(export, repo)


def _fresh_demo_index(repo: Path, scratch: Path) -> list[str]:
    with _embedded_graph(scratch / "fresh.sqlite") as ingestor:
        _demo_updater(repo, ingestor, scratch / "fresh-state").run(force=True)
        return _canonical_lines(ingestor, repo)


def _call_targets(lines: list[str], caller_qn: str) -> list[str]:
    quoted = f'"{caller_qn}"'
    return [
        row[5]
        for line in lines
        if (row := line.split("\t"))[:4] == ["E", "CALLS", "Function", quoted]
    ]


class TestPythonPackageReexportCalls:
    def test_nested_and_chained_package_reexports_resolve_exact(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(tmp_path)
        by_caller = {caller: (rel, target, res) for caller, rel, target, res in edges}

        assert by_caller["proj.use.one_module_down"] == (
            cs.RelationshipType.CALLS,
            "proj.net._util.echo",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.two_modules_down"] == (
            cs.RelationshipType.CALLS,
            "proj.net._click.utils.style",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.aliased_two_modules_down"] == (
            cs.RelationshipType.CALLS,
            "proj.net._click.utils.style",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.class_two_modules_down"] == (
            cs.RelationshipType.INSTANTIATES,
            "proj.net._click.utils.Style",
            cs.EdgeResolution.EXACT,
        )
        assert by_caller["proj.use.through_a_subpackage"] == (
            cs.RelationshipType.CALLS,
            "proj.net.tools.colors.paint",
            cs.EdgeResolution.EXACT,
        )

    def test_unexported_nested_member_does_not_resolve_exact(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(tmp_path)
        unexported = [
            (rel, target, res)
            for caller, rel, target, res in edges
            if caller == "proj.use.unexported_nested"
        ]
        assert all(res != cs.EdgeResolution.EXACT for _, _, res in unexported)

    def test_later_star_reexport_replaces_only_names_it_exports(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(
            tmp_path,
            {
                "net/__init__.py": (
                    "from .deep.a import f as run\n"
                    "from .deep.a import f as retained\n"
                    "from .deep.b import *\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def f():\n    return 'a'\n",
                "net/deep/b.py": (
                    "__all__ = ['run']\n\n"
                    "def run():\n    return 'b'\n\n"
                    "def retained():\n    return 'b'\n"
                ),
                "use.py": (
                    "import net\n\n"
                    "def use_retained():\n    net.retained()\n\n"
                    "def use_run():\n    net.run()\n"
                ),
            },
        )

        assert edges == [
            (
                "proj.use.use_retained",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.f",
                cs.EdgeResolution.EXACT,
            ),
            (
                "proj.use.use_run",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.run",
                cs.EdgeResolution.EXACT,
            ),
        ]

    def test_local_and_typing_imports_do_not_replace_exports(
        self, tmp_path: Path
    ) -> None:
        variants = {
            "local": (
                "def install():\n    from .deep.a import build as run\n    return run()\n"
            ),
            "typing": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n    from .deep.a import build as run\n"
            ),
            "parenthesized": (
                "from typing import TYPE_CHECKING\n"
                "if (TYPE_CHECKING):\n    from .deep.a import build as run\n"
            ),
            "negated_typing_else": (
                "from typing import TYPE_CHECKING\n"
                "if not TYPE_CHECKING:\n    pass\n"
                "else:\n    from .deep.a import build as run\n"
            ),
            "negated_parenthesized": (
                "from typing import TYPE_CHECKING\n"
                "if not (TYPE_CHECKING):\n    pass\n"
                "else:\n    from .deep.a import build as run\n"
            ),
            "aliased_flag": (
                "from typing import TYPE_CHECKING as TC\n"
                "if TC:\n    from .deep.a import build as run\n"
            ),
            "aliased_flag_negated_parenthesized": (
                "from typing import TYPE_CHECKING as TC\n"
                "if not (TC):\n    pass\n"
                "else:\n    from .deep.a import build as run\n"
            ),
            "class_body": "class Box:\n    from .deep.a import build as run\n",
        }
        for case, suffix in variants.items():
            case_dir = tmp_path / case
            files = {
                "net/__init__.py": "from .deep.b import impl as run\n" + suffix,
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            }
            edges = _index_edges(case_dir, files)
            assert edges == [
                (
                    "proj.use.start",
                    cs.RelationshipType.CALLS,
                    "proj.net.deep.b.impl",
                    cs.EdgeResolution.EXACT,
                )
            ], case
            if case == "local":
                local_edges = _index_edges(
                    case_dir, files, caller_prefix="proj.net.install"
                )
                assert (
                    "proj.net.install",
                    cs.RelationshipType.CALLS,
                    "proj.net.deep.a.build",
                    cs.EdgeResolution.EXACT,
                ) in local_edges

    def test_rebound_typing_alias_is_not_treated_as_typing_guard(
        self, tmp_path: Path
    ) -> None:
        variants = {
            "rebound_alias": (
                "from typing import TYPE_CHECKING as TC\n"
                "TC = True\n"
                "if TC:\n    from .deep.a import build as run\n"
            ),
            "own_true_flag": (
                "TYPE_CHECKING = True\n"
                "if (TYPE_CHECKING):\n    from .deep.a import build as run\n"
            ),
        }
        for case, suffix in variants.items():
            edges = _index_edges(
                tmp_path / case,
                {
                    "net/__init__.py": "from .deep.b import impl as run\n" + suffix,
                    "net/deep/__init__.py": "",
                    "net/deep/a.py": "def build():\n    return 1\n",
                    "net/deep/b.py": "def impl():\n    return 2\n",
                    "use.py": "import net\n\ndef start():\n    return net.run()\n",
                },
            )
            assert not any(
                target == "proj.net.deep.b.impl" and res == cs.EdgeResolution.EXACT
                for _, _, target, res in edges
            ), (case, edges)

    def test_only_local_or_typing_import_does_not_resolve_exact(
        self, tmp_path: Path
    ) -> None:
        variants = {
            "local_only": "def install():\n    from .a import run\n    return run()\n",
            "typing_only": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n    from .a import run\n"
            ),
            "aliased_typing_only": (
                "from typing import TYPE_CHECKING as TC\n"
                "if (TC):\n    from .a import run\n"
            ),
        }
        for case, init_src in variants.items():
            edges = _index_edges(
                tmp_path / case,
                {
                    "net/__init__.py": init_src,
                    "net/a.py": "def run():\n    return 1\n",
                    "use.py": "import net\n\ndef start():\n    return net.run()\n",
                },
            )
            assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in edges), (
                case,
                edges,
            )

    def test_replaced_or_deleted_export(self, tmp_path: Path) -> None:
        for case, suffix in {
            "replace": "from .deep.b import impl\nrun = impl\n",
            "delete": "del run\n",
            "unresolvable_replace": "run = make_run()\n",
        }.items():
            edges = _index_edges(
                tmp_path / case,
                {
                    "net/__init__.py": "from .deep.a import build as run\n" + suffix,
                    "net/deep/__init__.py": "",
                    "net/deep/a.py": "def build():\n    return 1\n",
                    "net/deep/b.py": "def impl():\n    return 2\n",
                    "use.py": "import net\n\ndef start():\n    return net.run()\n",
                },
            )
            assert not any(
                target == "proj.net.deep.a.build" and res == cs.EdgeResolution.EXACT
                for _, _, target, res in edges
            ), (case, edges)
            if case == "replace":
                assert edges == [
                    (
                        "proj.use.start",
                        cs.RelationshipType.CALLS,
                        "proj.net.deep.b.impl",
                        cs.EdgeResolution.EXACT,
                    )
                ]

        star_del = _index_edges(
            tmp_path / "delete_after_star",
            {
                "net/__init__.py": "from .deep.a import *\ndel build\n",
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "use.py": "import net\n\ndef start():\n    return net.build()\n",
            },
        )
        assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in star_del), (
            star_del
        )

        restored = _index_edges(
            tmp_path / "delete_then_reimport",
            {
                "net/__init__.py": (
                    "from .deep.a import *\n"
                    "del build\n"
                    "from .deep.b import impl as build\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.build()\n",
            },
        )
        assert restored == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.impl",
                cs.EdgeResolution.EXACT,
            )
        ]

    def test_optional_backend_does_not_force_fallback(self, tmp_path: Path) -> None:
        ambiguous_cases = {
            "try_except": (
                "try:\n    from .deep.b import impl as run\n"
                "except ImportError:\n    from .deep.a import build as run\n"
            ),
            "if_else": (
                "if USE_FAST:\n    from .deep.b import impl as run\n"
                "else:\n    from .deep.a import build as run\n"
            ),
        }
        for case, init_src in ambiguous_cases.items():
            edges = _index_edges(
                tmp_path / case,
                {
                    "net/__init__.py": init_src,
                    "net/deep/__init__.py": "",
                    "net/deep/a.py": "def build():\n    return 1\n",
                    "net/deep/b.py": "def impl():\n    return 2\n",
                    "use.py": "import net\n\ndef start():\n    return net.run()\n",
                },
            )
            assert not any(
                target == "proj.net.deep.a.build" and res == cs.EdgeResolution.EXACT
                for _, _, target, res in edges
            ), (case, edges)
            assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in edges), (
                case,
                edges,
            )

        settled = _index_edges(
            tmp_path / "settled_after_branch",
            {
                "net/__init__.py": (
                    "try:\n    from .deep.b import impl as run\n"
                    "except ImportError:\n    from .deep.a import build as run\n"
                    "from .deep.b import impl as run\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert settled == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.impl",
                cs.EdgeResolution.EXACT,
            )
        ]

    @pytest.mark.parametrize(
        "init_src",
        [
            pytest.param("from .deep import run\n", id="plain"),
            pytest.param(
                (
                    "from .deep import run\n"
                    "def install():\n"
                    "    from .other import other as run\n"
                    "    return run()\n"
                ),
                id="local_shadow",
            ),
            pytest.param(
                (
                    "from .deep import run\n"
                    "from typing import TYPE_CHECKING\n"
                    "if TYPE_CHECKING:\n"
                    "    from .other import other as run\n"
                ),
                id="typing_shadow",
            ),
            pytest.param(
                (
                    "from .deep import run\n"
                    "class Box:\n"
                    "    from .other import other as run\n"
                ),
                id="class_shadow",
            ),
            pytest.param(
                "from .deep import run as helper\nrun = helper\n",
                id="alias_assign",
            ),
        ],
    )
    @pytest.mark.parametrize("reingest", [False, True], ids=["sync", "reingest"])
    def test_retarget_chained_export(
        self, tmp_path: Path, reingest: bool, init_src: str
    ) -> None:
        repo = tmp_path / "repo"
        key = "net/deep/__init__.py"
        _write_files(
            repo,
            {
                "net/__init__.py": init_src,
                "net/other.py": "def other():\n    return 3\n",
                key: "from .a import build as run\n",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def build():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            _demo_updater(repo, ingestor, None).run(force=True)
            before = _canonical_lines(ingestor, repo)
            _write_files(repo, {key: "from .b import build as run\n"})
            force_mtime_after_cache(repo, repo / key)
            updater = _demo_updater(repo, ingestor, None)
            if reingest:
                updater.reingest([key])
            else:
                updater.run()
            synced = _canonical_lines(ingestor, repo)

        fresh = _fresh_demo_index(repo, tmp_path)
        assert _call_targets(before, "demo.use.start") == ['"demo.net.deep.a.build"']
        assert _call_targets(fresh, "demo.use.start") == ['"demo.net.deep.b.build"']
        assert not difference(fresh, synced)

    @pytest.mark.parametrize("reingest", [False, True], ids=["sync", "reingest"])
    def test_unchanged_exporter_runtime_bindings_survive_rehydration(
        self, tmp_path: Path, reingest: bool
    ) -> None:
        repo = tmp_path / "repo"
        _write_files(
            repo,
            {
                "net/__init__.py": (
                    "from .deep.b import impl as run\n\n"
                    "def install():\n"
                    "    from .deep.a import build as run\n"
                    "    return run()\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "from .c import impl\n",
                "net/deep/c.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            _demo_updater(repo, ingestor, None).run(force=True)
            _write_files(
                repo,
                {
                    "use.py": (
                        "import net\n\n"
                        "def start():\n"
                        "    # edited\n"
                        "    return net.run()\n"
                    )
                },
            )
            force_mtime_after_cache(repo, repo / "use.py")
            updater = _demo_updater(repo, ingestor, None)
            if reingest:
                updater.reingest(["use.py"])
            else:
                updater.run()
            synced = _canonical_lines(ingestor, repo)

        fresh = _fresh_demo_index(repo, tmp_path)
        assert _call_targets(fresh, "demo.use.start") == ['"demo.net.deep.c.impl"']
        assert not difference(fresh, synced)

    @pytest.mark.parametrize(
        ("initial_deep", "expected_before"),
        [
            pytest.param(
                "from .a import build as run\n",
                '"demo.net.deep.a.build"',
                id="same_name_submodule",
            ),
            pytest.param(
                "from .run import run\n",
                '"demo.net.deep.run.run"',
                id="reexport_from_same_name_submodule",
            ),
        ],
    )
    @pytest.mark.parametrize("reingest", [False, True], ids=["sync", "reingest"])
    def test_retarget_chained_export_with_same_named_submodule(
        self,
        tmp_path: Path,
        reingest: bool,
        initial_deep: str,
        expected_before: str,
    ) -> None:
        repo = tmp_path / "repo"
        key = "net/deep/__init__.py"
        _write_files(
            repo,
            {
                "net/__init__.py": "from .deep import run\n",
                key: initial_deep,
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def build():\n    return 2\n",
                "net/deep/run.py": (
                    "def run():\n    return 3\n\ndef submodule_only():\n    return 4\n"
                ),
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            _demo_updater(repo, ingestor, None).run(force=True)
            before = _canonical_lines(ingestor, repo)
            _write_files(repo, {key: "from .b import build as run\n"})
            force_mtime_after_cache(repo, repo / key)
            updater = _demo_updater(repo, ingestor, None)
            if reingest:
                updater.reingest([key])
            else:
                updater.run()
            synced = _canonical_lines(ingestor, repo)

        fresh = _fresh_demo_index(repo, tmp_path)
        assert _call_targets(before, "demo.use.start") == [expected_before]
        assert _call_targets(fresh, "demo.use.start") == ['"demo.net.deep.b.build"']
        assert not difference(fresh, synced)

    def test_alias_reads_most_recent_export(self, tmp_path: Path) -> None:
        after_star = _index_edges(
            tmp_path / "after_star",
            {
                "net/__init__.py": (
                    "from .deep.a import build as impl\n"
                    "from .deep.b import *\n"
                    "run = impl\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "__all__ = ['impl']\ndef impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert after_star == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.impl",
                cs.EdgeResolution.EXACT,
            )
        ]

        before_star = _index_edges(
            tmp_path / "before_star",
            {
                "net/__init__.py": (
                    "from .deep.a import build as impl\n"
                    "run = impl\n"
                    "from .deep.b import *\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "__all__ = ['impl']\ndef impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert before_star == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.build",
                cs.EdgeResolution.EXACT,
            )
        ]

        empty_all = _index_edges(
            tmp_path / "empty_all",
            {
                "net/__init__.py": (
                    "from .deep.a import build as impl\n"
                    "from .deep.b import *\n"
                    "run = impl\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "__all__ = []\ndef impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert empty_all == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.build",
                cs.EdgeResolution.EXACT,
            )
        ]

        attr_shadowed = _index_edges(
            tmp_path / "attr_shadowed",
            {
                "net/__init__.py": (
                    "from .deep import a as mod\n"
                    "from .deep.b import *\n"
                    "run = mod.build\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/c.py": "def build():\n    return 2\n",
                "net/deep/b.py": "__all__ = ['mod']\nfrom . import c as mod\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert attr_shadowed == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.c.build",
                cs.EdgeResolution.EXACT,
            )
        ]

        chained_dynamic = _index_edges(
            tmp_path / "chained_dynamic",
            {
                "net/__init__.py": (
                    "from .deep.a import build as impl\n"
                    "from .deep.b import *\n"
                    "run = impl\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "from .c import *\n",
                "net/deep/c.py": "impl = make_impl()\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert all(
            res != cs.EdgeResolution.EXACT for _, _, _, res in chained_dynamic
        ), chained_dynamic

    def test_optional_star_does_not_force_default(self, tmp_path: Path) -> None:
        ambiguous = {
            "try_star": (
                "from .deep.a import *\n"
                "try:\n    from .deep.b import *\n"
                "except ImportError:\n    pass\n"
            ),
            "if_star": (
                "from .deep.a import impl\nif COND:\n    from .deep.b import *\n"
            ),
            "swapped_star_order": (
                "if COND:\n    from .deep.a import *\n    from .deep.b import *\n"
                "else:\n    from .deep.b import *\n    from .deep.a import *\n"
            ),
        }
        for case, init_src in ambiguous.items():
            edges = _index_edges(
                tmp_path / case,
                {
                    "net/__init__.py": init_src,
                    "net/deep/__init__.py": "",
                    "net/deep/a.py": "def impl():\n    return 1\n",
                    "net/deep/b.py": "__all__ = ['impl']\ndef impl():\n    return 2\n",
                    "use.py": "import net\n\ndef start():\n    return net.impl()\n",
                },
            )
            assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in edges), (
                case,
                edges,
            )

        excluded = _index_edges(
            tmp_path / "excluded_by_all",
            {
                "net/__init__.py": (
                    "from .deep.a import *\n"
                    "try:\n    from .deep.b import *\n"
                    "except ImportError:\n    pass\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def impl():\n    return 1\n",
                "net/deep/b.py": (
                    "__all__ = ['other']\n"
                    "def impl():\n    return 2\n"
                    "def other():\n    return 3\n"
                ),
                "use.py": "import net\n\ndef start():\n    return net.impl()\n",
            },
        )
        assert excluded == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.impl",
                cs.EdgeResolution.EXACT,
            )
        ]

        settled = _index_edges(
            tmp_path / "settled_after_star",
            {
                "net/__init__.py": (
                    "from .deep.a import *\n"
                    "try:\n    from .deep.b import *\n"
                    "except ImportError:\n    pass\n"
                    "from .deep.c import impl\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def impl():\n    return 1\n",
                "net/deep/b.py": "__all__ = ['impl']\ndef impl():\n    return 2\n",
                "net/deep/c.py": "def impl():\n    return 3\n",
                "use.py": "import net\n\ndef start():\n    return net.impl()\n",
            },
        )
        assert settled == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.c.impl",
                cs.EdgeResolution.EXACT,
            )
        ]

    def test_optional_backend_with_suppress(self, tmp_path: Path) -> None:
        variants = {
            "from_suppress": (
                "from contextlib import suppress\n"
                "from .deep.a import build as impl\n"
                "with suppress(ImportError):\n"
                "    from .deep.b import impl\n"
            ),
            "module_suppress": (
                "import contextlib as ctx\n"
                "from .deep.a import build as impl\n"
                "with ctx.suppress(ImportError):\n"
                "    from .deep.b import impl\n"
            ),
            "multi_stmt_intermediate_write": (
                "from contextlib import suppress\n"
                "from .deep.a import build as impl\n"
                "with suppress(ImportError):\n"
                "    from .deep.b import impl\n"
                "    from .deep.a import build as impl\n"
            ),
        }
        for case, init_src in variants.items():
            edges = _index_edges(
                tmp_path / case,
                {
                    "net/__init__.py": init_src,
                    "net/deep/__init__.py": "",
                    "net/deep/a.py": "def build():\n    return 1\n",
                    "net/deep/b.py": (
                        "from . import missing_backend\ndef impl():\n    return 2\n"
                    ),
                    "use.py": "import net\n\ndef start():\n    return net.impl()\n",
                },
            )
            assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in edges), (
                case,
                edges,
            )

    def test_unrelated_guards_do_not_rescan_module(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tree_sitter import Node

        from codebase_rag.parsers import import_processor as ip_mod

        parsers, queries = load_parsers()
        lang = cs.SupportedLanguage.PYTHON
        ip = ip_mod.ImportProcessor(tmp_path, _DEMO_PROJECT)
        orig_scan = ip_mod._scan_python_scope_bindings
        calls = 0

        def counting_scan(body: Node, *, track_all: bool = False) -> object:
            nonlocal calls
            calls += 1
            return orig_scan(body, track_all=track_all)

        monkeypatch.setattr(ip_mod, "_scan_python_scope_bindings", counting_scan)

        unrelated = b"import sys\nENABLED = True\n" + 200 * b"if ENABLED:\n    pass\n"
        tree = parsers[lang].parse(unrelated)
        ip.parse_imports(
            tree.root_node, "demo.unrelated", lang, queries, defer_edges=False
        )
        assert calls == 0

        aliased = (
            b"from typing import TYPE_CHECKING as TC\n"
            b"TC = True\n" + 200 * b"if TC:\n    pass\n"
        )
        tree_tc = parsers[lang].parse(aliased)
        ip.parse_imports(
            tree_tc.root_node, "demo.aliased", lang, queries, defer_edges=False
        )
        assert calls == 1

    def test_repoint_preserves_sharing_across_deferred_wildcard_aliases(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from collections.abc import Callable

        from codebase_rag.parsers.python_runtime_exports import PythonRuntimeExports

        orig_repoint = PythonRuntimeExports.repoint
        callback_counts: list[int] = []

        def counting_repoint(
            self: PythonRuntimeExports, repoint_fn: Callable[[str], str]
        ) -> PythonRuntimeExports:
            count = 0

            def wrapped(target: str) -> str:
                nonlocal count
                count += 1
                return repoint_fn(target)

            result = orig_repoint(self, wrapped)
            callback_counts.append(count)
            return result

        monkeypatch.setattr(PythonRuntimeExports, "repoint", counting_repoint)
        edges = _index_edges(
            tmp_path,
            {
                "net/__init__.py": (
                    "from .deep.b import *\n"
                    + "".join(f"alias{i} = impl\n" for i in range(16))
                ),
                "net/deep/__init__.py": "",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.alias0()\n",
            },
        )
        assert edges == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.impl",
                cs.EdgeResolution.EXACT,
            )
        ]
        assert callback_counts
        assert max(callback_counts) <= 16

    def test_long_acyclic_reexport_chain_stays_iterative(self, tmp_path: Path) -> None:
        hops = 300
        files = {f"net/m{i}.py": f"from .m{i + 1} import run\n" for i in range(hops)}
        files.update(
            {
                f"net/m{hops}.py": "def run():\n    return 2\n",
                "net/__init__.py": "from .m0 import run\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            }
        )
        edges = _index_edges(tmp_path, files)
        assert edges == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                f"proj.net.m{hops}.run",
                cs.EdgeResolution.EXACT,
            )
        ]

    def test_loop_carried_alias_does_not_force_initial_binding(
        self, tmp_path: Path
    ) -> None:
        edges = _index_edges(
            tmp_path / "two_step",
            {
                "net/__init__.py": (
                    "from .deep.a import build as run\n"
                    "from .deep.a import build as helper\n"
                    "from .deep.a import build as steady\n"
                    "from .deep.b import impl\n"
                    "for _ in range(2):\n"
                    "    run = helper\n"
                    "    helper = impl\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": (
                    "import net\n\n"
                    "def start():\n    return net.run()\n\n"
                    "def keep_steady():\n    return net.steady()\n"
                ),
            },
        )
        assert not any(
            caller == "proj.use.start"
            and target == "proj.net.deep.a.build"
            and res == cs.EdgeResolution.EXACT
            for caller, _, target, res in edges
        ), edges
        assert (
            "proj.use.keep_steady",
            cs.RelationshipType.CALLS,
            "proj.net.deep.a.build",
            cs.EdgeResolution.EXACT,
        ) in edges

        shifts = (
            "".join(f"    v{i} = v{i + 1}\n" for i in range(11)) + "    v11 = impl\n"
        )
        inits = "".join(f"from .deep.a import build as v{i}\n" for i in range(12))
        deep_shift = _index_edges(
            tmp_path / "deep_shift",
            {
                "net/__init__.py": inits
                + "from .deep.b import impl\nfor _ in range(12):\n"
                + shifts,
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.v0()\n",
            },
        )
        assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in deep_shift), (
            deep_shift
        )

        break_exit = _index_edges(
            tmp_path / "break_exit",
            {
                "net/__init__.py": (
                    "from .deep.a import build as run\n"
                    "for _ in items:\n"
                    "    from .deep.b import impl as run\n"
                    "    if STOP:\n"
                    "        break\n"
                    "    from .deep.a import build as run\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert all(res != cs.EdgeResolution.EXACT for _, _, _, res in break_exit), (
            break_exit
        )

    def test_partial_multi_item_import_preserves_earlier_binding(
        self, tmp_path: Path
    ) -> None:
        partial = _index_edges(
            tmp_path / "partial",
            {
                "net/__init__.py": (
                    "from .deep.a import build as run\n"
                    "try:\n"
                    "    from .deep.b import impl as run, missing\n"
                    "except ImportError:\n"
                    "    from .deep.a import build as other\n"
                    "else:\n"
                    "    from .deep.a import build as run\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert not any(
            target == "proj.net.deep.a.build" and res == cs.EdgeResolution.EXACT
            for _, _, target, res in partial
        ), partial

        restored = _index_edges(
            tmp_path / "restored_control",
            {
                "net/__init__.py": (
                    "from .deep.a import build as run\n"
                    "try:\n"
                    "    from .deep.b import impl as run, missing\n"
                    "except ImportError:\n"
                    "    from .deep.a import build as run\n"
                    "else:\n"
                    "    from .deep.a import build as run\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert restored == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.build",
                cs.EdgeResolution.EXACT,
            )
        ]

        flipped = _index_edges(
            tmp_path / "flipped_order",
            {
                "net/__init__.py": (
                    "from .deep.a import build as run\n"
                    "try:\n"
                    "    from .deep.b import missing, impl as run\n"
                    "except ImportError:\n"
                    "    from .deep.a import build as other\n"
                    "else:\n"
                    "    from .deep.a import build as run\n"
                ),
                "net/deep/__init__.py": "",
                "net/deep/a.py": "def build():\n    return 1\n",
                "net/deep/b.py": "def impl():\n    return 2\n",
                "use.py": "import net\n\ndef start():\n    return net.run()\n",
            },
        )
        assert flipped == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.a.build",
                cs.EdgeResolution.EXACT,
            )
        ]

    @pytest.mark.parametrize("transfer", ["break", "continue"])
    def test_try_finally_runs_before_loop_transfer(
        self, tmp_path: Path, transfer: str
    ) -> None:
        base_files = {
            "net/deep/__init__.py": "",
            "net/deep/a.py": "def build():\n    return 1\n",
            "net/deep/b.py": "def impl():\n    return 2\n",
            "net/deep/c.py": "def other():\n    return 3\n",
            "use.py": "import net\n\ndef start():\n    return net.run()\n",
        }
        variants = {
            "try_body": (
                "from .deep.a import build as run\n"
                "for _ in range(1):\n"
                "    try:\n"
                f"        {transfer}\n"
                "    finally:\n"
                "        from .deep.b import impl as run\n"
            ),
            "handler_and_else": (
                "from .deep.a import build as run\n"
                "for _ in range(1):\n"
                "    try:\n"
                "        from .deep.c import other\n"
                "    except ImportError:\n"
                f"        {transfer}\n"
                "    else:\n"
                f"        {transfer}\n"
                "    finally:\n"
                "        from .deep.b import impl as run\n"
            ),
        }
        for case, init_src in variants.items():
            edges = _index_edges(
                tmp_path / case,
                {**base_files, "net/__init__.py": init_src},
            )
            assert not any(
                target == "proj.net.deep.a.build" and res == cs.EdgeResolution.EXACT
                for _, _, target, res in edges
            ), (case, transfer, edges)

        settled = _index_edges(
            tmp_path / "settled_after_loop",
            {
                **base_files,
                "net/__init__.py": (
                    variants["try_body"] + "from .deep.b import impl as run\n"
                ),
            },
        )
        assert settled == [
            (
                "proj.use.start",
                cs.RelationshipType.CALLS,
                "proj.net.deep.b.impl",
                cs.EdgeResolution.EXACT,
            )
        ]

    def test_try_finally_runs_before_escaping_exception_and_supersedes_transfer(
        self, tmp_path: Path
    ) -> None:
        base_files = {
            "net/deep/__init__.py": "",
            "net/deep/a.py": "def build():\n    return 1\n",
            "net/deep/b.py": "def impl():\n    return 2\n",
            "use.py": "import net\n\ndef start():\n    return net.run()\n",
        }
        variants = {
            "escaping_exception": (
                "from .deep.a import build as run\n"
                "try:\n"
                "    try:\n"
                "        raise ImportError\n"
                "    finally:\n"
                "        from .deep.b import impl as run\n"
                "except ImportError:\n"
                "    pass\n"
            ),
            "finally_break_supersedes_continue": (
                "from .deep.a import build as run\n"
                "for _ in range(2):\n"
                "    try:\n"
                "        continue\n"
                "    finally:\n"
                "        from .deep.b import impl as run\n"
                "        break\n"
                "else:\n"
                "    from .deep.a import build as run\n"
            ),
            "finally_break_supersedes_raise": (
                "from .deep.a import build as run\n"
                "for _ in range(1):\n"
                "    try:\n"
                "        raise ImportError\n"
                "    finally:\n"
                "        from .deep.b import impl as run\n"
                "        break\n"
                "else:\n"
                "    from .deep.a import build as run\n"
            ),
        }
        for case, init_src in variants.items():
            edges = _index_edges(
                tmp_path / case,
                {**base_files, "net/__init__.py": init_src},
            )
            assert not any(
                target == "proj.net.deep.a.build" and res == cs.EdgeResolution.EXACT
                for _, _, target, res in edges
            ), (case, edges)

        superseded_break = _index_edges(
            tmp_path / "finally_continue_supersedes_break",
            {
                **base_files,
                "net/__init__.py": (
                    "from .deep.a import build as run\n"
                    "from .deep.a import build as seen\n"
                    "for _ in range(2):\n"
                    "    seen = run\n"
                    "    try:\n"
                    "        break\n"
                    "    finally:\n"
                    "        from .deep.b import impl as run\n"
                    "        continue\n"
                ),
                "use.py": "import net\n\ndef start():\n    return net.seen()\n",
            },
        )
        assert not any(
            target == "proj.net.deep.a.build" and res == cs.EdgeResolution.EXACT
            for _, _, target, res in superseded_break
        ), superseded_break

    def test_nested_try_finally_deduplicates_identical_entry_states(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tree_sitter import Node

        from codebase_rag.parsers import import_processor as ip_mod
        from codebase_rag.parsers import python_runtime_exports as pre_mod

        parsers, queries = load_parsers()
        lang = cs.SupportedLanguage.PYTHON
        ip = ip_mod.ImportProcessor(tmp_path, _DEMO_PROJECT)
        orig_eval_stmt = pre_mod._eval_statement
        import_visits = 0

        def counting_eval_stmt(
            stmt: Node,
            paths: list[pre_mod.RuntimePath],
            ctx: pre_mod._EvalCtx,
            flow: pre_mod._FlowCollectors,
        ) -> list[pre_mod.RuntimePath]:
            nonlocal import_visits
            if stmt.type == cs.TS_PY_IMPORT_STATEMENT:
                import_visits += 1
            return orig_eval_stmt(stmt, paths, ctx, flow)

        monkeypatch.setattr(pre_mod, "_eval_statement", counting_eval_stmt)

        def build_nested(depth: int, body_template: str, *, wrapped: bool) -> bytes:
            lines = ["from contextlib import nullcontext"]
            base_indent = "    " if wrapped else ""
            if wrapped:
                lines.append("try:")
            for i in range(depth):
                indent = base_indent + "    " * i
                lines.append(f"{indent}try:")
                lines.append(f"{indent}    {body_template.format(i=i)}")
                lines.append(f"{indent}finally:")
            lines.append(f"{base_indent}{'    ' * depth}import sys")
            if wrapped:
                lines.append("except Exception:")
                lines.append("    pass")
            return ("\n".join(lines) + "\n").encode()

        cases = [
            ("cleanup_top", build_nested(14, "close{i}()", wrapped=False), 1),
            ("cleanup_wrapped", build_nested(14, "close{i}()", wrapped=True), 1),
            ("pass_wrapped", build_nested(14, "pass", wrapped=True), 1),
            ("mutating_wrapped", build_nested(14, "x{i} = 1", wrapped=True), 8),
        ]
        for name, src, max_visits in cases:
            import_visits = 0
            tree = parsers[lang].parse(src)
            ip.parse_imports(
                tree.root_node, f"demo.{name}", lang, queries, defer_edges=False
            )
            assert 1 <= import_visits <= max_visits, (name, import_visits)


@pytest.mark.parametrize("frontend", tuple(cs.PythonFrontend))
@pytest.mark.parametrize("import_last", (True, False))
@pytest.mark.parametrize("via_package", (True, False))
def test_package_member_obeys_python_definition_and_import_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frontend: cs.PythonFrontend,
    import_last: bool,
    via_package: bool,
) -> None:
    from codebase_rag import graph_updater

    monkeypatch.setattr(graph_updater.settings, "PYTHON_FRONTEND", frontend)
    definition = "def helper(value):\n    return value\n"
    rebound = "from .elsewhere import helper\n"
    files = {
        "net/__init__.py": "from .inner import helper\n",
        "net/inner.py": (definition + rebound if import_last else rebound + definition),
        "net/elsewhere.py": definition,
        "use.py": (
            (
                "import net as subject\n"
                if via_package
                else "import net.inner as subject\n"
            )
            + "\ndef run():\n    return subject.helper(2)\n"
        ),
    }
    edges = _index_edges(tmp_path, files)
    runtime_module = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            "from use import subject; print(subject.helper.__module__)",
        ],
        cwd=tmp_path,
        text=True,
    ).strip()
    assert runtime_module == ("net.elsewhere" if import_last else "net.inner")
    assert edges == [
        (
            "proj.use.run",
            cs.RelationshipType.CALLS,
            f"proj.{runtime_module}.helper",
            cs.EdgeResolution.EXACT,
        )
    ]


@pytest.mark.parametrize("via_package", (True, False))
def test_definition_not_displaced_by_local_or_typing_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    via_package: bool,
) -> None:
    from codebase_rag import graph_updater

    monkeypatch.setattr(
        graph_updater.settings, "PYTHON_FRONTEND", cs.PythonFrontend.HEURISTIC
    )
    variants = {
        "local": "def install():\n    from .elsewhere import helper\n    return helper(1)\n",
        "typing": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from .elsewhere import helper\n"
        ),
    }
    for case, suffix in variants.items():
        edges = _index_edges(
            tmp_path / case,
            {
                "net/__init__.py": "from .inner import helper\n",
                "net/inner.py": "def helper(value):\n    return value\n" + suffix,
                "net/elsewhere.py": "def helper(value):\n    return value\n",
                "use.py": (
                    (
                        "import net as subject\n"
                        if via_package
                        else "import net.inner as subject\n"
                    )
                    + "\ndef run():\n    return subject.helper(2)\n"
                ),
            },
        )
        assert edges == [
            (
                "proj.use.run",
                cs.RelationshipType.CALLS,
                "proj.net.inner.helper",
                cs.EdgeResolution.EXACT,
            )
        ], case


def test_definition_rebound_to_external_does_not_emit_stale_local_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codebase_rag import graph_updater

    monkeypatch.setattr(
        graph_updater.settings, "PYTHON_FRONTEND", cs.PythonFrontend.HEURISTIC
    )
    edges = _index_edges(
        tmp_path,
        {
            "net/__init__.py": "from .inner import helper\n",
            "net/inner.py": (
                "def helper(value):\n    return value\n"
                "from external_pkg import helper\n"
            ),
            "use.py": (
                "import net.inner as subject\n\n"
                "def run():\n    return subject.helper(2)\n"
            ),
        },
    )
    assert not any(
        target == "proj.net.inner.helper" and res == cs.EdgeResolution.EXACT
        for _, _, target, res in edges
    ), edges


@pytest.mark.parametrize("via_package", (True, False))
@pytest.mark.parametrize("reingest", (False, True), ids=("sync", "reingest"))
def test_rebound_definition_survives_incremental_rehydration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    via_package: bool,
    reingest: bool,
) -> None:
    from codebase_rag import graph_updater

    monkeypatch.setattr(
        graph_updater.settings, "PYTHON_FRONTEND", cs.PythonFrontend.HEURISTIC
    )
    repo = tmp_path / "repo"
    import_line = (
        "import net as subject\n" if via_package else "import net.inner as subject\n"
    )
    _write_files(
        repo,
        {
            "net/__init__.py": "from .inner import helper\n",
            "net/inner.py": (
                "def helper(value):\n    return value\nfrom .elsewhere import helper\n"
            ),
            "net/elsewhere.py": "def helper(value):\n    return value\n",
            "use.py": f"{import_line}\ndef run():\n    return subject.helper(2)\n",
        },
    )
    with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
        _demo_updater(repo, ingestor, None).run(force=True)
        _write_files(
            repo,
            {
                "use.py": (
                    f"{import_line}\ndef run():\n    # edited\n    return subject.helper(2)\n"
                )
            },
        )
        force_mtime_after_cache(repo, repo / "use.py")
        updater = _demo_updater(repo, ingestor, None)
        if reingest:
            updater.reingest(["use.py"])
        else:
            updater.run()
        synced = _canonical_lines(ingestor, repo)

    fresh = _fresh_demo_index(repo, tmp_path)
    assert _call_targets(fresh, "demo.use.run") == ['"demo.net.elsewhere.helper"']
    assert not difference(fresh, synced)
