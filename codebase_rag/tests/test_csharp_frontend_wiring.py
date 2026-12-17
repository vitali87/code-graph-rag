# C# Roslyn hybrid frontend (issue #738), phase B1: the opt-in semantic layer
# corrects INHERITS-vs-IMPLEMENTS where the parse-time I-prefix heuristic is
# wrong. The wiring decides which path runs, gated on CSHARP_FRONTEND + a
# discoverable .csproj + a usable dotnet toolchain.


from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers.csharp_frontend import (
    csharp_frontend_available,
    run_csharp_frontend,
)
from codebase_rag.parsers.csharp_frontend.frontend import (
    _parse_payload,
    find_csharp_project,
)
from codebase_rag.tests.conftest import get_relationships, run_updater

SKIP = "c_sharp"


_TYPES = """
namespace N;

public interface Renderer { void Render(); }

public class IWidget { public int Handle; }

public class Button : IWidget, Renderer
{
    public void Render() { }
}
"""


_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net8.0</TargetFramework>
    <Nullable>enable</Nullable>
  </PropertyGroup>
</Project>
"""


def _write_project(root: Path) -> None:
    root.mkdir()
    (root / "Types.cs").write_text(_TYPES, encoding="utf-8")
    (root / "Sample.csproj").write_text(_CSPROJ, encoding="utf-8")


def _pairs(mock_ingestor: MagicMock, rel_type: str) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, rel_type)
    }


def _has(pairs: set[tuple[str, str]], child_suffix: str, parent_suffix: str) -> bool:
    return any(
        ch.endswith(child_suffix) and pa.endswith(parent_suffix) for ch, pa in pairs
    )


_SLNX = """<Solution>
  <Project Path="Sample.csproj" />
</Solution>
"""


_EMPTY_PAYLOAD = '{"types":[],"calls":[],"partials":[],"queries":[]}'


def test_find_csharp_project_discovers_slnx_solution(temp_repo: Path) -> None:
    # Repos migrated to the XML solution format ship a .slnx and no .sln
    # (e.g. Polly); missing it silently degrades hybrid to one csproj.
    root = temp_repo / "slnxroot"
    _write_project(root)
    (root / "Sample.slnx").write_text(_SLNX, encoding="utf-8")

    found = find_csharp_project(root)

    assert found is not None
    assert found.name == "Sample.slnx"


def test_parse_payload_warns_with_tool_stderr_when_facts_empty() -> None:
    # A zero-fact run (SDK pin mismatch, unloadable solution) must surface
    # the tool's stderr diagnostics instead of looking identical to success.
    from loguru import logger

    records: list[str] = []
    sink_id = logger.add(records.append, level="WARNING")
    try:
        facts = _parse_payload(_EMPTY_PAYLOAD, stderr="[projects] 0")
    finally:
        logger.remove(sink_id)

    assert facts.base_kinds == {}
    assert any("[projects] 0" in r for r in records), records


def test_frontend_off_clears_stale_base_kinds(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A reused updater (watch mode) that ran hybrid must not keep applying the
    # old oracle when a later run has the frontend off: the early return still
    # resets the map to empty so Pass 2 falls back to the heuristic.
    from codebase_rag.parser_loader import load_parsers

    parsers, queries = load_parsers()
    updater = gu.GraphUpdater(
        ingestor=MagicMock(), repo_path=temp_repo, parsers=parsers, queries=queries
    )
    updater.factory.definition_processor.csharp_base_kinds = {
        ("Stale.cs", 1): {"Old": "class"}
    }
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.TREESITTER)

    updater._run_csharp_frontend()

    assert updater.factory.definition_processor.csharp_base_kinds == {}


def test_treesitter_mode_keeps_iprefix_heuristic(temp_repo: Path) -> None:
    root = temp_repo / "defaultproj"
    _write_project(root)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    inherits = _pairs(ingestor, "INHERITS")
    # In tree-sitter mode (the suite-wide test pin) the frontend never
    # runs: the heuristic reads the I-prefixed base class IWidget as an
    # interface, so it is NOT an INHERITS.
    assert not _has(inherits, "N.Button", "N.IWidget"), inherits


def test_roslyn_frontend_corrects_base_classification(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not csharp_frontend_available():
        pytest.skip("dotnet not available")
    root = temp_repo / "roslynproj"
    _write_project(root)

    # Self-gate on the toolchain actually producing facts: a missing SDK
    # workload, offline NuGet, or a build failure yields an empty map, in
    # which case there is nothing to assert (the frontend degraded to
    # tree-sitter, covered by the default-path test above).
    facts = run_csharp_frontend(root)
    if not facts.base_kinds:
        pytest.skip("Roslyn frontend could not build/restore in this environment")

    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.HYBRID)
    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    inherits = _pairs(ingestor, "INHERITS")
    implements = _pairs(ingestor, "IMPLEMENTS")
    # The semantic model fixes both: IWidget is the base class (INHERITS),
    # Renderer is the interface (IMPLEMENTS), the reverse of the heuristic.
    assert _has(inherits, "N.Button", "N.IWidget"), inherits
    assert _has(implements, "N.Button", "N.Renderer"), implements
    assert not _has(implements, "N.Button", "N.IWidget"), implements
    assert not _has(inherits, "N.Button", "N.Renderer"), inherits


def test_auto_mode_falls_back_silently_without_dotnet(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "autofallproj"
    _write_project(root)
    from codebase_rag.parsers.frontends import csharp as csharp_fe

    frontend_runner = MagicMock()
    monkeypatch.setattr(gu.settings, "CSHARP_FRONTEND", cs.CSharpFrontend.AUTO)
    monkeypatch.setattr(csharp_fe, "csharp_frontend_available", lambda: False)
    monkeypatch.setattr(csharp_fe, "run_csharp_frontend", frontend_runner)

    ingestor = MagicMock()
    run_updater(root, ingestor, skip_if_missing=SKIP)

    frontend_runner.assert_not_called()
    inherits = _pairs(ingestor, "INHERITS")
    assert not _has(inherits, "N.Button", "N.IWidget"), inherits
