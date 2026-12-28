"""Roslyn joins interface slots and generated methods back to ingested types."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.csharp_frontend import csharp_frontend_available
from codebase_rag.parsers.csharp_frontend.frontend import _parse_payload
from codebase_rag.parsers.frontends.csharp import _adapt_csharp_semantic_facts
from codebase_rag.services.protobuf_service import ProtobufFileIngestor
from codebase_rag.tests.conftest import _audit_recorded_graph
from codebase_rag.tests.test_csharp_semantic_flow import _CSPROJ
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _index as _sync,
)
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _snapshot,
)
from codec.schema_pb2 import GraphCodeIndex
from evals.cgr_graph import _StatefulIngestor

_DOTNET = pytest.mark.skipif(
    not csharp_frontend_available(), reason="requires a .NET SDK"
)


def _index(
    repo: Path,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
    mode: cs.CSharpFrontend = cs.CSharpFrontend.HYBRID,
) -> MagicMock:
    (repo / "App.cs").write_text(source, encoding="utf-8")
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", mode)
    parsers, queries = load_parsers()
    sink = MagicMock()
    GraphUpdater(
        ingestor=sink,
        repo_path=repo,
        parsers=parsers,
        queries=queries,
        capture=ALL_ENABLED,
    ).run(force=True)
    _audit_recorded_graph(sink)
    return sink


def _edges(sink: MagicMock, kind: str) -> set[tuple[str, str]]:
    return {
        (call.args[0][2], call.args[2][2])
        for call in sink.ensure_relationship_batch.call_args_list
        if call.args[1] == kind
    }


_DISPATCH = """\
namespace App;
public interface IStore<T> { T Load(T data); }
public class Parent {
    public virtual string Load(string input) => input;
    public string Load(int input) => input.ToString();
}
public class Store : Parent, IStore<string> {}
public class Cached : Store {
    public override string Load(string input) => input.Trim();
}
public class Unrelated : Parent {}
"""


@_DOTNET
def test_inherited_implementation_selects_the_matching_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "proj.csproj").write_text(_CSPROJ, encoding="utf-8")
    sink = _index(repo, _DISPATCH, monkeypatch)
    root = "proj.App.App."
    overrides = _edges(sink, "OVERRIDES")
    interface_method = root + "IStore.Load(T)"
    assert (root + "Parent.Load(string)", interface_method) in overrides
    assert (root + "Parent.Load(int)", interface_method) not in overrides
    assert (root + "Cached.Load(string)", root + "Parent.Load(string)") in overrides
    implementations = _edges(sink, "IMPLEMENTS")
    assert (root + "Cached", root + "IStore") in implementations
    assert sum(
        call.args[1] == "IMPLEMENTS"
        for call in sink.ensure_relationship_batch.call_args_list
    ) == len(implementations)
    assert (root + "Parent", root + "IStore") not in implementations
    assert (root + "Unrelated", root + "IStore") not in implementations


_GENERATOR = """\
using Microsoft.CodeAnalysis;
[Generator]
public class Sample : ISourceGenerator {
    public void Initialize(GeneratorInitializationContext context) {}
    public void Execute(GeneratorExecutionContext context) {
        context.AddSource("Members.g.cs", @"namespace App {
public partial class Generated {
    [System.Obsolete] public string Empty() => string.Empty;
    public string Format(string s) => s.Trim();
    public string Format(int i) => i.ToString();
    public partial string Declared() => string.Empty;
}
}");
    }
}
"""

_GENERATOR_PROJECT = """\
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><TargetFramework>netstandard2.0</TargetFramework></PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Microsoft.CodeAnalysis.Common" Version="4.11.0" PrivateAssets="all" />
  </ItemGroup>
</Project>
"""

_USER = """\
namespace App;
public class Décoy {} public partial class Generated {
    public partial string Declared();
    public string Call() => Format("x") + Declared();
}
public class Client {
    public string Execute() => new Generated().Format(3);
}
"""


def _generated_project(tmp_path: Path) -> Path:
    generator = tmp_path / "generator"
    generator.mkdir()
    (generator / "Sample.cs").write_text(_GENERATOR, encoding="utf-8")
    (generator / "gen.csproj").write_text(_GENERATOR_PROJECT, encoding="utf-8")
    subprocess.run(
        ["dotnet", "build", "-o", "out", "-p:NuGetAudit=false"],
        cwd=generator,
        check=True,
        timeout=180,
    )
    repo = tmp_path / "proj"
    repo.mkdir()
    project = _CSPROJ.replace(
        "</Project>",
        '<ItemGroup><Analyzer Include="../generator/out/gen.dll" /></ItemGroup></Project>',
    )
    (repo / "proj.csproj").write_text(project, encoding="utf-8")
    return repo


@_DOTNET
def test_a_removed_generator_takes_its_methods_out_of_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _generated_project(tmp_path)
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.HYBRID)
    (repo / "App.cs").write_text(_USER, encoding="utf-8")
    other = repo / "Other.cs"
    other.write_text("namespace App; public class Other {}\n", encoding="utf-8")
    store = _StatefulIngestor()
    _sync(store, repo, cs.SupportedLanguage.CSHARP, force=True)
    generated = {
        uid for (label, uid), props in store.nodes.items() if props.get("generated")
    }
    assert "proj.App.App.Generated.Empty" in generated

    # The owner's file stays as it was, so the sync does not re-parse it.
    (repo / "proj.csproj").write_text(_CSPROJ, encoding="utf-8")
    other.write_text(
        "namespace App; public class Other { public void Run() {} }\n",
        encoding="utf-8",
    )
    _sync(store, repo, cs.SupportedLanguage.CSHARP, force=False)
    clean = _StatefulIngestor()
    _sync(clean, repo, cs.SupportedLanguage.CSHARP, force=True)
    assert _snapshot(store) == _snapshot(clean)


def _reported(*methods: str) -> str:
    return json.dumps(
        {
            "types": [],
            "invisible_constructs": [
                {
                    "member": {
                        "decl": {"file": "App.cs", "line": 1, "col": 0},
                        "signature": name,
                    },
                    "name": name,
                    "sites": [],
                }
                for name in methods
            ],
            "implements": [],
            "overrides": [],
            "calls": [
                {
                    "file": "App.cs",
                    "line": 1,
                    "col": 40,
                    "name": "Run",
                    "tfile": "App.cs",
                    "tline": 1,
                    "tcol": 21,
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("payload", "left"),
    [
        pytest.param(_reported("Kept"), {"Kept"}, id="one generator left"),
        pytest.param(_reported(), set(), id="no generator left"),
        pytest.param("{}", {"Kept", "Dropped"}, id="failed analysis"),
    ],
)
def test_a_sync_keeps_only_the_generated_methods_still_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str, left: set[str]
) -> None:
    # PR #4233 review: the owner's file did not change, so nothing took the
    # method a removed generator had written.
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "App.cs").write_text(
        "public class Owner { public void Run() { Run(); } }\n", encoding="utf-8"
    )
    other = repo / "Other.cs"
    other.write_text("public class Other {}\n", encoding="utf-8")
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.HYBRID)
    current = [_reported("Kept", "Dropped")]
    monkeypatch.setattr(
        GraphUpdater,
        "_run_semantic_frontend",
        lambda _self, language, **_kwargs: (
            _adapt_csharp_semantic_facts(_parse_payload(current[0]))
            if language == cs.SupportedLanguage.CSHARP
            else None
        ),
    )
    store = _StatefulIngestor()
    _sync(store, repo, cs.SupportedLanguage.CSHARP, force=True)
    current[0] = payload
    other.write_text("public class Other { public void Go() {} }\n", encoding="utf-8")
    _sync(store, repo, cs.SupportedLanguage.CSHARP, force=False)
    owner = "proj.App.Owner."
    assert {
        str(uid).removeprefix(owner)
        for (_label, uid), props in store.nodes.items()
        if props.get("generator") == cs.CSharpFrontend.ROSLYN
    } == left
    assert {
        edge[4].removeprefix(owner)
        for edge in _snapshot(store)[1]
        if edge[2] == "DEFINES_METHOD" and edge[1] == "proj.App.Owner"
    } == left | {"Run"}


@_DOTNET
def test_generated_methods_have_an_owner_and_exact_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _generated_project(tmp_path)
    sink = _index(repo, _USER, monkeypatch)
    owner = "proj.App.App.Generated"
    text, number = owner + ".Format(string)", owner + ".Format(int)"
    methods = {
        call.args[1]["qualified_name"]: call.args[1]
        for call in sink.ensure_node_batch.call_args_list
        if call.args[0] == "Method" and call.args[1].get("generated")
    }
    assert set(methods) == {text, number, owner + ".Empty"}
    assert all(
        method["path"] == "App.cs" and "start_line" not in method
        for method in methods.values()
    )
    assert methods[owner + ".Empty"]["decorators"] == ["System.Obsolete"]
    assert methods[number]["modifiers"] == ["public"]
    out = tmp_path / "snapshot"
    writer = ProtobufFileIngestor(str(out))
    for method in methods.values():
        writer.ensure_node_batch("Method", method)
    writer.flush_all()
    snapshot = GraphCodeIndex.FromString((out / cs.PROTOBUF_INDEX_FILE).read_bytes())
    assert {
        n.method.qualified_name
        for n in snapshot.nodes
        if n.method.generated and n.method.generator == "roslyn"
    } == set(methods)
    assert methods[text]["absolute_path"] == (repo / "App.cs").resolve().as_posix()
    assert {(owner, text), (owner, number)} <= _edges(sink, "DEFINES_METHOD")
    calls = _edges(sink, "CALLS")
    assert {edge for edge in calls if edge[1] in methods} == {
        (owner + ".Call", text),
        ("proj.App.App.Client.Execute", number),
    }
    assert (owner + ".Call", owner + ".Declared") in calls
    lean = _index(repo, _USER, monkeypatch, cs.CSharpFrontend.TREESITTER)
    assert not any(
        call.args[1].get("generated") for call in lean.ensure_node_batch.call_args_list
    )


def test_valid_dispatch_survives_an_unusable_member_row() -> None:
    row = {
        "source": {"decl": {"file": "A.cs", "line": 1, "col": 19}},
        "target": {"decl": {"file": "B.cs", "line": 8, "col": 0}},
    }
    payload = json.dumps(
        {
            "overrides": [row, {"source": None}],
            "invisible_constructs": [{"name": "MissingOwner"}],
        }
    )
    facts = _adapt_csharp_semantic_facts(_parse_payload(payload))
    assert not facts.is_empty()
    assert facts.members is not None
    assert not facts.members.generated
    (pair,) = facts.members.overrides
    assert pair.source.decl.key == ("A.cs", 1, 19)
    assert pair.target.decl.key == ("B.cs", 8, 0)
    assert _adapt_csharp_semantic_facts(_parse_payload("{}")).is_empty()
