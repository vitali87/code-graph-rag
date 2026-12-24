"""C# type qualified names carry the namespace only when it says something the
module path does not (issue #1629).

`src/Serilog/Capturing/PropertyBinder.cs` declaring `namespace
Serilog.Capturing;` used to produce
`proj.src.Serilog.Capturing.PropertyBinder.Serilog.Capturing.PropertyBinder`:
the namespace is a scope in the qualified-name walk, and PSR-4-style layouts
(234 of 265 serilog types) spell it a second time. A namespace the directory
does not carry still distinguishes two same-named types in one file, so it is
kept; either way the declared namespace is recorded on the type node.
"""

from __future__ import annotations

from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

MIRRORED = {
    "src/Serilog/Capturing/PropertyBinder.cs": (
        "namespace Serilog.Capturing;\n\n"
        "public class PropertyBinder\n{\n    public void Bind() { }\n}\n"
    ),
    "src/Serilog/Guard.cs": (
        "namespace Serilog\n{\n    public static class Guard\n    {\n"
        "        public static void AgainstNull() { }\n    }\n}\n"
    ),
    # Nested block namespaces fold as one run.
    "src/Serilog/Capturing/Deep.cs": (
        "namespace Serilog\n{\n    namespace Capturing\n    {\n"
        "        public class Deep { }\n    }\n}\n"
    ),
    # The directory says nothing about this namespace: kept.
    "src/Serilog/Nested.cs": (
        "namespace JetBrains.Annotations\n{\n"
        "    public class NoEnumerationAttribute { }\n}\n"
    ),
    # No namespace at all.
    "src/Serilog/Plain.cs": "public class Plain { }\n",
    # Two same-named types in one file: only the mirrored namespace folds.
    "src/Serilog/Two.cs": (
        "namespace Serilog\n{\n    public class Twin { }\n}\n\n"
        "namespace Other\n{\n    public class Twin { }\n}\n"
    ),
}


EXTENSIONS = {
    "src/N/Widget.cs": (
        "namespace N;\n\npublic class Widget\n{\n"
        "    public void Self() { this.Poke(); }\n}\n\n"
        "public class Decoy\n{\n    public void Poke() { }\n}\n"
    ),
    "src/N/Ext.cs": (
        "namespace N;\n\npublic static class Ext\n{\n"
        "    public static void Poke(this Widget w) { }\n}\n"
    ),
    "src/N/App.cs": (
        "namespace N;\n\npublic class App\n{\n"
        "    public void Run() { var w = new Widget(); w.Poke(); }\n}\n"
    ),
}


FACTORY = {
    "src/Serilog/Events/LogEventProperty.cs": (
        "namespace Serilog.Events;\n\npublic class LogEventProperty\n{\n"
        "    public LogEventProperty(string name, object value) { }\n}\n"
    ),
    "test/Serilog.Tests/Support/Some.cs": (
        "using Serilog.Events;\n\nnamespace Serilog.Tests.Support;\n\n"
        "public static class Some\n{\n"
        "    public static LogEventProperty LogEventProperty()\n"
        '    {\n        return new LogEventProperty("x", 1);\n    }\n}\n'
    ),
    "test/Serilog.Tests/Core/CapturingTests.cs": (
        "using Serilog.Events;\nusing Serilog.Tests.Support;\n\n"
        "namespace Serilog.Tests.Core;\n\npublic class CapturingTests\n{\n"
        '    public void Direct() { var p = new LogEventProperty("a", 1); }\n'
        "    public void Made() { var p = Some.LogEventProperty(); }\n}\n"
    ),
}


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def _index(root: Path, files: dict[str, str]) -> _StatefulIngestor:
    _write(root, files)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,  # type: ignore[arg-type]
        repo_path=root,
        parsers=parsers,
        queries=queries,
    ).run()
    return store


def _qns(store: _StatefulIngestor, label: str) -> set[str]:
    return {qn for node_label, qn in store.nodes if node_label == label}


def _calls(store: _StatefulIngestor) -> set[tuple[str, str]]:
    return {
        (str(source), str(target))
        for _sl, source, rel, _tl, target in store.edges
        if rel == cs.RelationshipType.CALLS.value
    }


class TestNamespaceInTheQualifiedName:
    def test_a_namespace_mirroring_the_directory_is_not_repeated(
        self, tmp_path: Path
    ) -> None:
        store = _index(tmp_path / "proj", MIRRORED)
        classes = _qns(store, cs.NodeLabel.CLASS.value)
        assert "proj.src.Serilog.Capturing.PropertyBinder.PropertyBinder" in classes
        assert "proj.src.Serilog.Guard.Guard" in classes
        assert "proj.src.Serilog.Capturing.Deep.Deep" in classes
        assert not any(".PropertyBinder.Serilog." in qn for qn in classes), classes
        methods = _qns(store, cs.NodeLabel.METHOD.value)
        assert (
            "proj.src.Serilog.Capturing.PropertyBinder.PropertyBinder.Bind" in methods
        )
        assert "proj.src.Serilog.Guard.Guard.AgainstNull" in methods

    def test_a_namespace_the_directory_does_not_carry_is_kept(
        self, tmp_path: Path
    ) -> None:
        store = _index(tmp_path / "proj", MIRRORED)
        classes = _qns(store, cs.NodeLabel.CLASS.value)
        assert (
            "proj.src.Serilog.Nested.JetBrains.Annotations.NoEnumerationAttribute"
            in classes
        )
        assert "proj.src.Serilog.Plain.Plain" in classes
        # Same file, same simple name: the folded and the kept one stay apart.
        assert "proj.src.Serilog.Two.Twin" in classes
        assert "proj.src.Serilog.Two.Other.Twin" in classes


class TestExtensionMethodsAcrossAMirroredNamespace:
    """The extension-method matcher compared namespace-qualified names it
    derived from the qn by stripping the module prefix; with the namespace
    folded out of the qn it reads the declared namespace instead."""

    def test_this_and_instance_receivers_bind_the_extension(
        self, tmp_path: Path
    ) -> None:
        store = _index(tmp_path / "proj", EXTENSIONS)
        calls = _calls(store)
        ext = "proj.src.N.Ext.Ext.Poke(Widget)"
        assert ("proj.src.N.Widget.Widget.Self", ext) in calls, sorted(calls)
        assert ("proj.src.N.App.App.Run", ext) in calls, sorted(calls)


class TestObjectCreationNamesAType:
    def test_a_same_named_factory_method_does_not_capture_the_constructor(
        self, tmp_path: Path
    ) -> None:
        store = _index(tmp_path / "proj", FACTORY)
        calls = _calls(store)
        ctor = "proj.src.Serilog.Events.LogEventProperty.LogEventProperty.LogEventProperty(string, object)"
        assert (
            "proj.test.Serilog.Tests.Core.CapturingTests.CapturingTests.Direct",
            ctor,
        ) in calls, sorted(calls)
        instantiates = {
            (str(source), str(target))
            for _sl, source, rel, _tl, target in store.edges
            if rel == cs.RelationshipType.INSTANTIATES.value
        }
        assert (
            "proj.test.Serilog.Tests.Core.CapturingTests.CapturingTests.Direct",
            "proj.src.Serilog.Events.LogEventProperty.LogEventProperty",
        ) in instantiates, sorted(instantiates)
        # INSIDE the same-named factory too: the enclosing-scope tier found
        # the factory itself and the construction bound nothing (#1997).
        factory = "proj.test.Serilog.Tests.Support.Some.Some.LogEventProperty"
        assert (factory, ctor) in calls, sorted(calls)
        assert (
            factory,
            "proj.src.Serilog.Events.LogEventProperty.LogEventProperty",
        ) in instantiates, sorted(instantiates)
        assert (factory, factory) not in calls, sorted(calls)
        # The control: a plain call of the factory still binds the method.
        assert (
            "proj.test.Serilog.Tests.Core.CapturingTests.CapturingTests.Made",
            "proj.test.Serilog.Tests.Support.Some.Some.LogEventProperty",
        ) in calls, sorted(calls)


class TestWrittenNamespaceQualifiedNames:
    def test_a_qualified_base_list_resolves_to_the_folded_types(
        self, tmp_path: Path
    ) -> None:
        """`class Q : Zeta.BaseC, Zeta.ISink` matched the tail of the base's
        qn; with the mirrored namespace folded out, the declared form is
        looked up instead (bot review)."""
        store = _index(
            tmp_path / "proj",
            {
                "src/Zeta/Base.cs": (
                    "namespace Zeta;\n\npublic interface ISink { }\n\n"
                    "public class BaseC { }\n"
                ),
                "src/App/Q.cs": (
                    "namespace App;\n\npublic class Q : Zeta.BaseC, Zeta.ISink { }\n"
                ),
            },
        )
        edges = {
            (rel, str(source), str(target))
            for _sl, source, rel, _tl, target in store.edges
            if rel in ("INHERITS", "IMPLEMENTS")
        }
        assert ("INHERITS", "proj.src.App.Q.Q", "proj.src.Zeta.Base.BaseC") in edges, (
            edges
        )
        assert (
            "IMPLEMENTS",
            "proj.src.App.Q.Q",
            "proj.src.Zeta.Base.ISink",
        ) in edges, edges

    def test_an_incremental_run_binds_a_base_in_an_unchanged_file(
        self, tmp_path: Path
    ) -> None:
        """The declared-form index is rebuilt from the graph for files an
        incremental run does not re-parse: without it, editing `Q.cs` loses
        `: Zeta.BaseC`, whose folded qn no longer ends with the declared
        name (bot review)."""
        root = tmp_path / "proj"
        q_source = "namespace App;\n\npublic class Q : Zeta.BaseC { }\n"
        _write(
            root,
            {
                "src/Zeta/Base.cs": "namespace Zeta;\n\npublic class BaseC { }\n",
                "src/App/Q.cs": q_source,
            },
        )
        parsers, queries = load_parsers()
        store = _StatefulIngestor()
        for force in (True, False):
            GraphUpdater(
                ingestor=store,  # type: ignore[arg-type]
                repo_path=root,
                parsers=parsers,
                queries=queries,
            ).run(force=force)
            # A trailing comment re-parses Q.cs alone; Base.cs is rehydrated.
            (root / "src/App/Q.cs").write_text(q_source + "// touched\n")
        edge = ("proj.src.App.Q.Q", "proj.src.Zeta.Base.BaseC")
        inherits = {
            (str(source), str(target))
            for _sl, source, rel, _tl, target in store.edges
            if rel == "INHERITS"
        }
        assert edge in inherits, sorted(inherits)


def _twin_widgets(using: str) -> dict[str, str]:
    widget = (
        "namespace {ns};\n"
        "public class Widget {{ public Widget(int n) {{ }} public static void S() {{ }} }}\n"
    )
    return {
        "src/Zeta/Widget.cs": widget.format(ns="Zeta"),
        "src/Other/Widget.cs": widget.format(ns="Other"),
        "src/Zeta/Sub/Widget.cs": widget.format(ns="Zeta.Sub"),
        "src/App/Plain.cs": (
            f"{using}\nnamespace App;\npublic class Plain\n{{\n"
            "    public void Run()\n    {\n"
            "        var w = new Widget(1);\n        Widget.S();\n    }\n}\n"
        ),
    }


class TestAUsingChoosesAmongSameNamedTypes:
    """Same-named types in several namespaces tied on import distance and
    broke on qn order, so a bare `Widget` under `using Zeta;` bound
    `Other.Widget` (issue #2001)."""

    def test_the_callers_own_namespace_wins_over_a_using(self, tmp_path: Path) -> None:
        """C# looks up the caller's namespace before any `using`, so an
        `App.Widget` declared in another file beats `Zeta.Widget` for a
        caller in `namespace App` (bot review)."""
        files = _twin_widgets("using Zeta;")
        files["src/App/Widget.cs"] = (
            "namespace App;\n"
            "public class Widget { public Widget(int n) { } public static void S() { } }\n"
        )
        store = _index(tmp_path / "proj", files)
        run = "proj.src.App.Plain.Plain.Run"
        owner = "proj.src.App.Widget.Widget"
        targets = {target for source, target in _calls(store) if source == run}
        assert targets == {f"{owner}.S", f"{owner}.Widget(int)"}, sorted(targets)

    def test_a_using_static_imports_members_not_a_namespace(
        self, tmp_path: Path
    ) -> None:
        """`using static Other.Widget;` makes Other.Widget's members bare,
        while `using Zeta;` imports only Zeta's types, so a bare `S()` is
        `Other.Widget.S` (bot review)."""
        files = _twin_widgets("using static Other.Widget;\nusing Zeta;")
        files["src/App/Plain.cs"] = (
            "using static Other.Widget;\nusing Zeta;\nnamespace App;\n"
            "public class Plain\n{\n    public void Run() { S(); }\n}\n"
        )
        store = _index(tmp_path / "proj", files)
        run = "proj.src.App.Plain.Plain.Run"
        targets = {target for source, target in _calls(store) if source == run}
        assert targets == {"proj.src.Other.Widget.Widget.S"}, sorted(targets)


class TestAWrittenPathPicksByArity:
    """`Widget` and `Widget<T>` in one namespace share the declared form
    `Zeta.Widget`; the written arity of a typed local picks between them
    (bot review)."""

    def test_each_arity_binds_its_own_type(self, tmp_path: Path) -> None:
        store = _index(
            tmp_path / "proj",
            {
                "src/Zeta/Widget.cs": (
                    "namespace Zeta;\npublic class Widget { public void M() { } }\n"
                ),
                "src/Zeta/GenericWidget.cs": (
                    "namespace Zeta;\npublic class Widget<T> { public void M() { } }\n"
                ),
                "src/App/Use.cs": (
                    "namespace App;\npublic class Use\n{\n"
                    "    public void Plain(Zeta.Widget w) { w.M(); }\n"
                    "    public void Generic(Zeta.Widget<int> g) { g.M(); }\n}\n"
                ),
            },
        )
        calls = _calls(store)
        assert (
            "proj.src.App.Use.Use.Plain(Zeta.Widget)",
            "proj.src.Zeta.Widget.Widget.M",
        ) in calls, sorted(calls)
        assert (
            "proj.src.App.Use.Use.Generic(Zeta.Widget<int>)",
            "proj.src.Zeta.GenericWidget.Widget.M",
        ) in calls, sorted(calls)
