"""End-to-end and edge-case tests for `change_signature` on TypeScript and TSX (#1908)."""

from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.editing.signature import change_signature
from codebase_rag.editing.signature_spec import SignatureRefused
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "sigts"


def _index(
    temp_repo: Path, files: dict[str, str]
) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater.run(force=True)
    return root, store, updater


def test_ts_adds_typed_param_across_ts_and_tsx_callers_with_contract(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "lib/util.ts": (
                "export function greet(name: string, count: number = 1): string {\n"
                "  return name.repeat(count);\n"
                "}\n"
            ),
            "lib/app.ts": (
                "import { greet } from './util';\n\n"
                "export function run(): string {\n"
                "  return greet('hi') + greet('yo', 2);\n"
                "}\n"
            ),
            "lib/view.tsx": (
                "import { greet } from './util';\n\n"
                "export function View() {\n"
                "  const text = greet('ok', 3);\n"
                "  return <span>{text}</span>;\n"
                "}\n"
            ),
        },
    )
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.util.greet",
        ["name", "prefix: string = '>'", "count"],
        {"prefix": "='*'"},
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok
    util_text = (root / "lib/util.ts").read_text(encoding="utf-8")
    assert (
        "export function greet(name: string, prefix: string = '>', count: number = 1): string {"
        in util_text
    )
    app_text = (root / "lib/app.ts").read_text(encoding="utf-8")
    assert "greet('hi', '*')" in app_text
    assert "greet('yo', '*', 2)" in app_text
    tsx_text = (root / "lib/view.tsx").read_text(encoding="utf-8")
    assert "greet('ok', '*', 3)" in tsx_text


def test_ts_optional_param_skipped_middle_and_this_receiver(temp_repo: Path) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "lib/mod.ts": (
                "interface Ctx { tag: string }\n"
                "export function fmt(this: Ctx, label?: string, width: number = 8): string {\n"
                "  return (label ?? this.tag) + String(width);\n"
                "}\n"
                "export function use(c: Ctx): string {\n"
                "  return fmt.bind(c)('a');\n"
                "}\n"
                "export function direct(): string {\n"
                "  return fmt('a');\n"
                "}\n"
            ),
        },
    )
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.mod.fmt",
        ["label", "width", "pad: number = 0"],
        {"pad": "=2"},
    )
    assert report.applied, report.message
    mod_text = (root / "lib/mod.ts").read_text(encoding="utf-8")
    assert (
        "export function fmt(this: Ctx, label?: string, width: number = 8, pad: number = 0): string {"
        in mod_text
    )
    assert "return fmt('a', void 0, 2);" in mod_text


def test_ts_refuses_overloads_constructors_and_invalid_params(temp_repo: Path) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "lib/ov.ts": (
                "export function parse(x: string): number;\n"
                "export function parse(x: number): number;\n"
                "export function parse(x: string | number): number {\n"
                "  return Number(x);\n"
                "}\n"
                "export class Box {\n"
                "  v: number;\n"
                "  constructor(v: number) { this.v = v; }\n"
                "  get value(): number { return this.v; }\n"
                "}\n"
            ),
        },
    )
    with pytest.raises(SignatureRefused, match="overload"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.ov.parse",
            ["x", "radix: number = 10"],
        )
    with pytest.raises(SignatureRefused, match="constructor"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.ov.Box.constructor",
            ["v", "w: number"],
        )
    with pytest.raises(SignatureRefused, match="getter or setter"):
        change_signature(
            root, store.fetch_all, PROJECT, f"{PROJECT}.lib.ov.Box.value", ["x: number"]
        )


def test_ts_refuses_dropped_param_read_in_body_and_renames(temp_repo: Path) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "lib/calc.ts": (
                "export function add(a: number, b: number): number {\n"
                "  return a + b;\n"
                "}\n"
            ),
        },
    )
    with pytest.raises(SignatureRefused, match="still uses `b`"):
        change_signature(
            root, store.fetch_all, PROJECT, f"{PROJECT}.lib.calc.add", ["a"]
        )
    with pytest.raises(
        SignatureRefused, match="renaming is not supported for TypeScript"
    ):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.calc.add",
            ["x: number", "b"],
            {"x": "a"},
        )


def test_ts_refuses_required_after_optional_return_predicate_and_accepts_tsx_jsx_defaults(
    temp_repo: Path,
) -> None:
    root, store, _updater = _index(
        temp_repo,
        {
            "lib/guards.ts": (
                "export function opt(a: number, b?: number): number {\n"
                "  return a + (b ?? 0);\n"
                "}\n"
                "export function isString(x: unknown, unused: number): x is string {\n"
                "  return unused > 0;\n"
                "}\n"
            ),
            "lib/card.tsx": (
                "export function Card(content = <span />) {\n"
                "  return <div>{content}</div>;\n"
                "}\n"
                "export function Page() {\n"
                "  return Card();\n"
                "}\n"
            ),
        },
    )
    # Required parameter after `?` optional parameter must be refused.
    with pytest.raises(SignatureRefused, match="has no default"):
        change_signature(
            root, store.fetch_all, PROJECT, f"{PROJECT}.lib.guards.opt", ["b", "a"]
        )
    # Dropping a parameter referenced by a return type predicate must be refused.
    with pytest.raises(SignatureRefused, match="still uses `x`"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.guards.isString",
            ["unused"],
        )
    # TSX probes JSX defaults and JSX mapped literals with the TSX grammar.
    report = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.card.Card",
        ["content", "badge = <em />"],
        {"badge": "=<b />"},
    )
    assert report.applied, report.message
    card_text = (root / "lib/card.tsx").read_text(encoding="utf-8")
    assert "export function Card(content = <span />, badge = <em />) {" in card_text
    assert "return Card(void 0, <b />);" in card_text


def test_ts_refuses_dropping_effectful_default_but_allows_inert_default(
    temp_repo: Path,
) -> None:
    root, store, updater = _index(
        temp_repo,
        {
            "lib/defaults.ts": (
                "function save(): number { return 1; }\n"
                "export function withEffect(x: number = save()): void {}\n"
                "export function withInert(x: number = 1): void {}\n"
                "export function caller(): void { withEffect(); withInert(); }\n"
            ),
        },
    )
    with pytest.raises(SignatureRefused, match="save\\(\\)"):
        change_signature(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.defaults.withEffect",
            [],
        )
    inert = change_signature(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.defaults.withInert",
        [],
        reingest=updater.reingest,
    )
    assert inert.applied, inert.message
    assert "export function withInert(): void" in (root / "lib/defaults.ts").read_text(
        encoding="utf-8"
    )
