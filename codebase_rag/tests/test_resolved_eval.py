"""Regression checks for the comparison units and compiler contract (#1190)."""

from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import typer
from typer.testing import CliRunner

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.tests.test_csharp_semantic_flow import _CSPROJ
from evals import (
    definition_coverage,
    flow_ground_truth,
    import_resolution,
    inheritance,
    l1_eval,
)
from evals import resolved_edges as grading
from evals.cgr_graph import _CapturingIngestor
from evals.constants import ResolvedLanguage as Language
from evals.constants import ResolvedMetric as Metric
from evals.oracles import OracleUnavailable, resolved
from evals.oracles.resolved import Declaration, ResolvedFacts
from evals.oracles.ruby_oracle import run_ruby_oracle
from evals.resolved_edges import expected, observed, score

_CORPUS = Path(resolved.__file__).parents[1] / "resolved_corpus"
_CALLER = Declaration("app.ts", 1, 0, "render", "App.render")
_FIRST = Declaration("lib.ts", 2, 2, "show", "Red.show")
_OTHER = Declaration("lib.ts", 2, 45, "show", "Blue.show")


def _example() -> tuple[ResolvedFacts, _CapturingIngestor]:
    facts = ResolvedFacts(
        files=frozenset({"app.ts", "lib.ts"}),
        declarations=[_CALLER, _FIRST, _OTHER],
        imports={("app.ts", "lib.ts", False), ("app.ts", "node:path", True)},
        edges={("CALLS", _CALLER.key, _FIRST.key)},
    )
    graph = _CapturingIngestor()
    for d in facts.declarations:
        graph.ensure_node_batch(
            "Method",
            {
                "qualified_name": d.qualified,
                "path": d.file,
                "start_line": d.line,
                "start_col": d.column,
                "name": d.name,
            },
        )
    return facts, graph


def test_wrong_same_line_namesake_is_a_miss_and_an_extra() -> None:
    facts, graph = _example()
    graph.rels.append(("Method", "App.render", "CALLS", "Method", "Blue.show"))
    graph.rels.append(("Module", "App.render", "CALLS", "Method", "Red.show"))
    lang = Language.TYPESCRIPT
    result = score(
        lang, observed(lang, facts, graph), expected(lang, facts), (Metric.CALLS,)
    )
    (row,) = result.rows
    assert (row["tp"], row["fp"], row["fn"]) == (0, 1, 1)
    assert result.diff["qualified-calls"] == {
        "missing": ["App.render (app.ts:1:0) -> Red.show (lib.ts:2:2)"],
        "extra": ["App.render (app.ts:1:0) -> Blue.show (lib.ts:2:45)"],
    }
    graph.rels = [("Method", "App.render", "CALLS", "Method", "Red.show")]
    assert (
        observed(lang, facts, graph)[Metric.CALLS]
        == expected(lang, facts)[Metric.CALLS]
    )


def test_dependency_units_keep_external_packages_and_covered_files_separate() -> None:
    facts, graph = _example()
    for qn, path in (("source", "app.ts"), ("lib", "lib.ts"), ("ignored", "skip.ts")):
        graph.ensure_node_batch("Module", {"qualified_name": qn, "path": path})
    graph.rels.extend(
        [
            ("Module", "source", "IMPORTS", "Module", "lib"),
            ("Module", "source", "IMPORTS", "Module", "lib"),
            ("Module", "ignored", "IMPORTS", "Module", "lib"),
            ("Module", "source", "IMPORTS", "ExternalModule", "java.time"),
            ("Module", "source", "IMPORTS", "ExternalModule", "java.util"),
        ]
    )
    rows = observed(Language.JAVA, facts, graph)
    assert rows[Metric.INTERNAL] == {("app.ts", "lib.ts")}
    assert rows[Metric.EXTERNAL] == {("app.ts", "java.time"), ("app.ts", "java.util")}
    assert len(rows[Metric.IMPORTS]) == 3
    assert not score(Language.JAVA, {}, {}).rows


def test_flow_in_the_wrong_method_is_not_a_hit() -> None:
    facts, graph = _example()
    facts.flow_scopes = frozenset({_FIRST.key, _OTHER.key})
    facts.flows = {(_FIRST.key, "KEY")}
    for scope in ("Blue.show", "App.render"):
        graph.ensure_relationship_batch(
            ("Resource", "qualified_name", "resource::ENV::KEY"),
            "FLOWS_TO",
            ("Resource", "qualified_name", "resource::STDOUT::<dynamic>"),
            {"kind": "resource", "scope": scope},
        )
    lang = Language.CSHARP
    result = score(
        lang, observed(lang, facts, graph), expected(lang, facts), (Metric.FLOW,)
    )
    (row,) = result.rows
    assert (row["tp"], row["fp"], row["fn"]) == (0, 1, 1)


def test_unknown_or_duplicate_declarations_reject_the_oracle() -> None:
    facts, _ = _example()
    selected = set(facts.files)
    facts.check(selected)
    with pytest.raises(OracleUnavailable):
        facts.check({"lib.ts"})
    facts.edges.add(("OVERRIDES", _FIRST.key, "unresolved"))
    with pytest.raises(OracleUnavailable):
        facts.check(selected)
    facts.edges.clear()
    facts.declarations.append(_FIRST)
    with pytest.raises(OracleUnavailable):
        facts.check(selected)


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired("java", 180),
        subprocess.CalledProcessError(1, ["java"], stderr=b"type error"),
        FileNotFoundError("java"),
    ],
)
def test_unavailable_or_broken_compiler_does_not_write_a_grade(
    tmp_path: Path, failure: Exception
) -> None:
    app = typer.Typer()
    app.command()(grading.main)
    with (
        patch.object(resolved, "_command", return_value=(["java"], tmp_path)),
        patch.object(resolved.subprocess, "run", side_effect=failure),
    ):
        result = CliRunner().invoke(
            app,
            [
                "--target",
                str(_CORPUS / "java"),
                "--language",
                "java",
                "--out-dir",
                str(tmp_path),
            ],
        )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert not list(tmp_path.glob("*.csv"))


def test_existing_eval_commands_select_the_new_metrics(tmp_path: Path) -> None:
    facts, graph = _example()
    facts.edges.add(("IMPLEMENTS", _OTHER.key, _FIRST.key))
    facts.edges.add(("OVERRIDES", _CALLER.key, _FIRST.key))
    with (
        patch.object(grading, "run_compiler", return_value=facts),
        patch.object(grading, "_capture", return_value=graph),
    ):
        for main, lang, output, labels, options in [
            (
                import_resolution.main,
                "typescript",
                "imports",
                {"imports", "imports-internal", "imports-external"},
                [],
            ),
            (
                inheritance.main,
                "go",
                "inheritance",
                {"interface-satisfaction", "overrides"},
                [],
            ),
            (
                inheritance.main,
                "java",
                "inheritance",
                {"direct-bases", "overrides"},
                ["--resolved"],
            ),
        ]:
            app = typer.Typer()
            app.command()(main)
            result = CliRunner().invoke(
                app,
                [
                    "--target",
                    str(tmp_path),
                    "--language",
                    lang,
                    "--out-dir",
                    str(tmp_path),
                    *options,
                ],
            )
            assert result.exit_code == 0, result.output
            with (tmp_path / f"{output}_scores.csv").open() as stream:
                assert {r["label"] for r in csv.DictReader(stream)} == labels


def test_hand_labels_include_via_and_each_installed_tier() -> None:
    truth = flow_ground_truth.load_expected()["python"]
    assert {e.via for e in truth} == {"arg:1", "return", None}
    got = flow_ground_truth.cgr_flow_triples(flow_ground_truth.CORPUS_DIR / "python")
    assert got == truth
    cases = definition_coverage.installed_cases()
    assert set(cases) == {
        e.name for e in definition_coverage.language_catalog() if e.installed
    }
    assert all(case.expected for case in cases.values())


@pytest.mark.skipif(
    not os.getenv("CGR_TEST_ORACLES"),
    reason="Requires all four native compiler toolchains",
)
@pytest.mark.parametrize("language", list(Language))
def test_compiler_fixture(language: Language) -> None:
    target = _CORPUS / language.value
    facts = resolved.run_compiler(target, language)
    truth = expected(language, facts)
    assert truth[Metric.INTERNAL]
    assert truth[Metric.EXTERNAL]
    assert truth[Metric.OVERRIDES]
    if language == Language.GO:
        assert len(truth[Metric.SATISFACTION]) == 2
        assert not truth[Metric.BASES]
    else:
        assert truth[Metric.BASES]
    assert len(truth[Metric.CALLS]) == 3
    if language == Language.TYPESCRIPT:
        assert truth[Metric.INTERNAL] == {
            ("app.ts", "lib/types.ts"),
            ("app.ts", "vendor.d.ts"),
        }
        assert truth[Metric.EXTERNAL] == {("app.ts", "platform.labels")}
    if language == Language.JAVA:
        assert truth[Metric.EXTERNAL] == {
            ("app/Child.java", "java.util"),
            ("app/Child.java", "java.time"),
        }
        assert any("lib.Other.label(int)" in b for _, b in truth[Metric.CALLS])
    if language in (Language.GO, Language.CSHARP):
        assert len(facts.flow_scopes) == 2
        assert len(truth[Metric.FLOW]) == 1
        assert next(iter(truth[Metric.FLOW]))[1] == "resource::ENV::API"
    graph = grading._capture(target, "sample", flows=True)
    rows = observed(language, facts, graph)
    assert rows[Metric.CALLS] & truth[Metric.CALLS]
    assert rows[Metric.FLOW] == truth[Metric.FLOW]


_ANONYMOUS = {
    Language.TYPESCRIPT: (
        "app.ts",
        """function target() {}
export function caller() { [1].forEach(() => target()); }
export function named() { const held = () => target(); held(); }
export const box = { run: () => target() };
""",
        {("caller", "target"), ("named", "held"), ("held", "target")},
    ),
    Language.GO: (
        "main.go",
        """package main

func target() {}
func apply(call func()) { call() }
func caller() { apply(func() { target() }) }
func main() { caller() }
""",
        {("caller", "apply"), ("caller", "target"), ("main", "caller")},
    ),
    Language.JAVA: (
        "App.java",
        """class App {
  static void target() {}
  static void apply(Runnable call) { call.run(); }
  static void caller() { apply(() -> target()); }
}
""",
        {("caller", "apply"), ("caller", "target")},
    ),
    Language.CSHARP: (
        "App.cs",
        """using System;
class App {
    static void Target() {}
    static void Apply(Action call) { call(); }
    static void Caller() { Apply(() => Target()); }
}
""",
        {("Caller", "Apply"), ("Caller", "Target")},
    ),
}

_OVERLOADED = """export function show(value: string): void;
export function show(value: number): void;
export function show(value: unknown): void {}
export function main() { show("a"); show(1); }
class Base { put(value: string): void; put(value: unknown): void {} }
class Child extends Base { put(value: unknown): void {} }
"""

_INHERITED = """interface IRoot { void M(); }
interface IChild : IRoot {}
class C : IChild { public virtual void M() {} }
class D : C { public override void M() {} }
"""


def _names(edges: set[tuple[str, ...]]) -> set[tuple[str, str]]:
    def short(identity: str) -> str:
        return identity.partition(" (")[0].partition("(")[0].rpartition(".")[2]

    return {(short(source), short(target)) for source, target in edges}


def _graded(
    root: Path, language: Language, name: str, source: str
) -> tuple[grading.Rows, grading.Rows]:
    if language == Language.GO:
        (root / "go.mod").write_text("module sample.org/demo\n\ngo 1.24\n")
    (root / name).write_text(source, encoding="utf-8")
    facts = resolved.run_compiler(root, language)
    graph = grading._capture(root, "sample", flows=bool(facts.flow_scopes))
    return observed(language, facts, graph), expected(language, facts)


_NATIVE = pytest.mark.skipif(
    not os.getenv("CGR_TEST_ORACLES"),
    reason="Requires all four native compiler toolchains",
)


@_NATIVE
@pytest.mark.parametrize("language", list(Language))
def test_a_call_in_an_anonymous_function_has_one_caller_on_both_sides(
    tmp_path: Path, language: Language
) -> None:
    # PR #4241 review: the graph's edge from the function around the callback
    # was an extra, as the compiler's reader had no caller for it.
    name, source, calls = _ANONYMOUS[language]
    got, truth = _graded(tmp_path, language, name, source)
    assert _names(truth[Metric.CALLS]) == calls
    assert got[Metric.CALLS] == truth[Metric.CALLS]


@_NATIVE
def test_an_overload_call_is_graded_on_its_implementation(tmp_path: Path) -> None:
    # PR #4241 review: the graph holds the implementation alone, and the
    # signatures the compiler selects were two misses and an extra.
    got, truth = _graded(tmp_path, Language.TYPESCRIPT, "app.ts", _OVERLOADED)
    (call,) = truth[Metric.CALLS]
    assert call[1].endswith("(app.ts:3:7)")
    assert got[Metric.CALLS] == truth[Metric.CALLS]
    assert len(truth[Metric.OVERRIDES]) == 1
    assert got[Metric.OVERRIDES] == truth[Metric.OVERRIDES]


@_NATIVE
def test_a_method_fills_the_slot_of_an_inherited_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PR #4241 review: `C.M` fills `IRoot.M`, which only `IChild` brings in.
    monkeypatch.setattr(settings, "CSHARP_FRONTEND", cs.CSharpFrontend.ROSLYN)
    (tmp_path / "App.csproj").write_text(_CSPROJ, encoding="utf-8")
    got, truth = _graded(tmp_path, Language.CSHARP, "App.cs", _INHERITED)
    root = "IRoot.M() (App.cs:1:18)"
    assert {
        source.partition(" ")[0]
        for source, target in truth[Metric.OVERRIDES]
        if target == root
    } == {"C.M()"}
    assert got[Metric.OVERRIDES] == truth[Metric.OVERRIDES]


_GO_FLOWS = """package main

import (
	"fmt"
	"io"
	"os"
)

func Formatted() {
	fmt.Println("constant")
	fmt.Printf("%s", os.Getenv("FORMATTED"))
}
func Format() { fmt.Printf(os.Getenv("FORMAT")) }
func Deferred() {
	fmt.Println("constant")
	defer fmt.Println(os.Getenv("DEFERRED"))
}
func Written() {
	fmt.Println("constant")
	io.WriteString(os.Stdout, os.Getenv("WRITTEN"))
}
func main() { fmt.Println() }
"""


@_NATIVE
def test_go_grades_a_scope_only_when_it_knows_each_call(tmp_path: Path) -> None:
    # PR #4241 review: a scope counted as read after one `fmt.Println`, so the
    # correct flow of the `fmt.Printf` beside it was an extra.
    (tmp_path / "go.mod").write_text("module sample.org/demo\n\ngo 1.24\n")
    (tmp_path / "main.go").write_text(_GO_FLOWS, encoding="utf-8")
    facts = resolved.run_compiler(tmp_path, Language.GO)
    names = {d.key: d.name for d in facts.declarations}
    assert {names[scope] for scope in facts.flow_scopes} == {
        "Formatted",
        "Format",
        "main",
    }
    assert {(names[scope], key) for scope, key in facts.flows} == {
        ("Formatted", "FORMATTED"),
        ("Format", "FORMAT"),
    }
    graph = grading._capture(tmp_path, "sample", flows=True)
    got = observed(Language.GO, facts, graph)[Metric.FLOW]
    assert got == expected(Language.GO, facts)[Metric.FLOW]


def test_ruby_grading_requires_the_structural_tier(tmp_path: Path) -> None:
    with (
        patch.object(l1_eval, "ast_grep_importable", return_value=False),
        pytest.raises(typer.Exit) as exc,
    ):
        l1_eval.run_l1_spec("ruby", tmp_path, "sample", tmp_path / "reports")
    assert exc.value.exit_code == 1


@pytest.mark.skipif(
    not os.getenv("CGR_TEST_ORACLES"),
    reason="Requires Node, Prism and the ast-grep extra",
)
def test_ruby_grading_matches_prism_on_eligible_files(tmp_path: Path) -> None:
    (tmp_path / "app.rb").write_text("class Book\nend\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.rb\n", encoding="utf-8")
    (tmp_path / "ignored.rb").write_text("class Hidden\nend\n", encoding="utf-8")
    out = tmp_path / "reports"
    l1_eval.run_l1_spec("ruby", tmp_path, "sample", out)
    with (out / "ruby_scores.csv").open(encoding="utf-8", newline="") as scores:
        classes = next(
            row
            for row in csv.DictReader(scores)
            if row["category"] == "node" and row["label"] == "Class"
        )
    assert (classes["tp"], classes["fp"], classes["fn"]) == ("1", "0", "0")
    assert (out / "ruby_diff.json").is_file()


@pytest.mark.skipif(
    not os.getenv("CGR_TEST_ORACLES"),
    reason="Requires Node and Prism",
)
def test_prism_class_methods_use_the_class_member_relationship(tmp_path: Path) -> None:
    (tmp_path / "app.rb").write_text(
        "class Book\n  def self.read; end\n  def label; end\nend\ndef open_book; end\n",
        encoding="utf-8",
    )
    graph = run_ruby_oracle(tmp_path)
    assert {
        (e.parent.start_line, e.rel_type, e.child.start_line) for e in graph.edges
    } == {
        (0, "DEFINES", 1),
        (1, "DEFINES_METHOD", 2),
        (1, "DEFINES_METHOD", 3),
        (0, "DEFINES", 5),
    }


def test_unavailable_structural_tier_can_have_no_known_extensions() -> None:
    absent = next(
        entry
        for entry in definition_coverage.language_catalog()
        if entry.name == "Ruby"
    )._replace(extensions=(), installed=False)
    with patch.object(definition_coverage, "language_catalog", return_value=[absent]):
        assert definition_coverage.installed_cases() == {}
