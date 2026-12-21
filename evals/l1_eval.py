"""Shared driver for the per-language L1 structure evals.

Every evals/*_l1.py ran the same program: refuse to run without the language
oracle, extract cgr's graph for the target, extract the oracle's, score the
two against that language's node kinds, then write and render the result.
The languages differ only in their oracle wiring and their message
constants, which they pass in.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, NamedTuple

import typer
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import index_engine
from codebase_rag.parsers.ast_grep_tier import ast_grep_importable
from codebase_rag.utils.path_utils import walk_eligible_files

from . import constants as ec
from . import logs as ls
from .cgr_graph import (
    extract_cgr_csharp_graph,
    extract_cgr_go_graph,
    extract_cgr_java_graph,
    extract_cgr_js_graph,
    extract_cgr_lua_graph,
    extract_cgr_php_graph,
    extract_cgr_ruby_graph,
    extract_cgr_rust_graph,
    extract_cgr_ts_graph,
    restrict_to_files,
)
from .ignore_rules import ignore_rules
from .oracle_guard import oracle_unavailable_exits, require_oracle
from .oracles import (
    csharp_oracle_available,
    csharp_oracle_skip_reason,
    go_available,
    java_available,
    lua_oracle_available,
    lua_oracle_skip_reason,
    php_oracle_available,
    php_oracle_skip_reason,
    run_csharp_oracle,
    run_go_oracle,
    run_java_oracle,
    run_javascript_oracle,
    run_lua_oracle,
    run_php_oracle,
    run_rust_oracle,
    run_typescript_oracle,
    rust_available,
    typescript_available,
    typescript_skip_reason,
)
from .oracles.ruby_oracle import (
    ruby_oracle_available,
    ruby_oracle_skip_reason,
    run_ruby_oracle,
)
from .score import score_structure
from .structure_report import render, write_outputs
from .types_defs import GraphData


class L1Spec(NamedTuple):
    language: str
    title: str
    default_target: str
    available: Callable[[], bool]
    oracle_missing: str
    extract_cgr: Callable[[Path, str], GraphData]
    run_oracle: Callable[[Path], GraphData]
    oracle_binary: str
    scored_node_kinds: tuple[cs.NodeLabel, ...]
    extracting_cgr: str
    cgr_done: str
    extracting_oracle: str
    oracle_done: str
    scores_filename: str
    diff_filename: str
    skip_reason: Callable[[], str | None] | None = None


def _ruby_available() -> bool:
    return ast_grep_importable() and ruby_oracle_available()


def _ruby_skip_reason() -> str | None:
    if not ast_grep_importable():
        return ls.RUBY_TIER_MISSING
    return ruby_oracle_skip_reason()


def _ruby_oracle_for_eligible_files(target: Path) -> GraphData:
    # Prism walks the entire directory. Grade only files the structural tier sees.
    files = {
        rel
        for _, name, rel in walk_eligible_files(target, *ignore_rules(target))
        if name.endswith(ec.RUBY_SUFFIX)
    }
    return restrict_to_files(run_ruby_oracle(target), files)


L1_SPECS: dict[str, L1Spec] = {
    "csharp": L1Spec(
        "C#",
        "cgr L1 structure eval (C# vs Roslyn syntax API)",
        ec.CSHARP_DEFAULT_TARGET,
        csharp_oracle_available,
        ls.CSHARP_ORACLE_MISSING,
        extract_cgr_csharp_graph,
        run_csharp_oracle,
        ec.DOTNET_BIN,
        ec.CSHARP_SCORED_NODE_KINDS,
        ls.CSHARP_EXTRACTING_CGR,
        ls.CSHARP_CGR_DONE,
        ls.CSHARP_EXTRACTING_ORACLE,
        ls.CSHARP_ORACLE_DONE,
        ec.CSHARP_SCORES_FILENAME,
        ec.CSHARP_DIFF_FILENAME,
        csharp_oracle_skip_reason,
    ),
    "go": L1Spec(
        "Go",
        "cgr L1 structure eval (Go vs go/ast)",
        ec.GO_DEFAULT_TARGET,
        go_available,
        ls.GO_ORACLE_MISSING,
        extract_cgr_go_graph,
        run_go_oracle,
        ec.GO_BIN,
        ec.GO_SCORED_NODE_KINDS,
        ls.GO_EXTRACTING_CGR,
        ls.GO_CGR_DONE,
        ls.GO_EXTRACTING_ORACLE,
        ls.GO_ORACLE_DONE,
        ec.GO_SCORES_FILENAME,
        ec.GO_DIFF_FILENAME,
    ),
    "java": L1Spec(
        "Java",
        "cgr L1 structure eval (Java vs JDK Compiler Tree API)",
        ec.GO_DEFAULT_TARGET,
        java_available,
        ls.JAVA_ORACLE_MISSING,
        extract_cgr_java_graph,
        run_java_oracle,
        ec.JAVA_BIN,
        ec.JAVA_SCORED_NODE_KINDS,
        ls.JAVA_EXTRACTING_CGR,
        ls.JAVA_CGR_DONE,
        ls.JAVA_EXTRACTING_ORACLE,
        ls.JAVA_ORACLE_DONE,
        ec.JAVA_SCORES_FILENAME,
        ec.JAVA_DIFF_FILENAME,
    ),
    "js": L1Spec(
        "JavaScript",
        "cgr L1 structure eval (JavaScript vs tsc)",
        ec.GO_DEFAULT_TARGET,
        typescript_available,
        ls.TS_ORACLE_MISSING,
        extract_cgr_js_graph,
        run_javascript_oracle,
        ec.NODE_BIN,
        ec.JS_SCORED_NODE_KINDS,
        ls.JS_EXTRACTING_CGR,
        ls.JS_CGR_DONE,
        ls.JS_EXTRACTING_ORACLE,
        ls.JS_ORACLE_DONE,
        ec.JS_SCORES_FILENAME,
        ec.JS_DIFF_FILENAME,
        typescript_skip_reason,
    ),
    "lua": L1Spec(
        "Lua",
        "cgr L1 structure eval (Lua vs luaparse)",
        ec.GO_DEFAULT_TARGET,
        lua_oracle_available,
        ls.LUA_ORACLE_MISSING,
        extract_cgr_lua_graph,
        run_lua_oracle,
        ec.NODE_BIN,
        ec.LUA_SCORED_NODE_KINDS,
        ls.LUA_EXTRACTING_CGR,
        ls.LUA_CGR_DONE,
        ls.LUA_EXTRACTING_ORACLE,
        ls.LUA_ORACLE_DONE,
        ec.LUA_SCORES_FILENAME,
        ec.LUA_DIFF_FILENAME,
        lua_oracle_skip_reason,
    ),
    "php": L1Spec(
        "PHP",
        "cgr L1 structure eval (PHP vs php-parser)",
        ec.GO_DEFAULT_TARGET,
        php_oracle_available,
        ls.PHP_ORACLE_MISSING,
        extract_cgr_php_graph,
        run_php_oracle,
        ec.NODE_BIN,
        ec.PHP_SCORED_NODE_KINDS,
        ls.PHP_EXTRACTING_CGR,
        ls.PHP_CGR_DONE,
        ls.PHP_EXTRACTING_ORACLE,
        ls.PHP_ORACLE_DONE,
        ec.PHP_SCORES_FILENAME,
        ec.PHP_DIFF_FILENAME,
        php_oracle_skip_reason,
    ),
    "ruby": L1Spec(
        "Ruby",
        "cgr L1 structure eval (Ruby vs Prism)",
        ec.GO_DEFAULT_TARGET,
        _ruby_available,
        ls.RUBY_ORACLE_MISSING,
        extract_cgr_ruby_graph,
        _ruby_oracle_for_eligible_files,
        ec.NODE_BIN,
        ec.RUBY_SCORED_NODE_KINDS,
        ls.RUBY_EXTRACTING_CGR,
        ls.RUBY_CGR_DONE,
        ls.RUBY_EXTRACTING_ORACLE,
        ls.RUBY_ORACLE_DONE,
        "ruby_scores.csv",
        "ruby_diff.json",
        _ruby_skip_reason,
    ),
    "rust": L1Spec(
        "Rust",
        "cgr L1 structure eval (Rust vs syn)",
        ec.GO_DEFAULT_TARGET,
        rust_available,
        ls.RS_ORACLE_MISSING,
        extract_cgr_rust_graph,
        run_rust_oracle,
        ec.CARGO_BIN,
        ec.RS_SCORED_NODE_KINDS,
        ls.RS_EXTRACTING_CGR,
        ls.RS_CGR_DONE,
        ls.RS_EXTRACTING_ORACLE,
        ls.RS_ORACLE_DONE,
        ec.RS_SCORES_FILENAME,
        ec.RS_DIFF_FILENAME,
    ),
    "ts": L1Spec(
        "TypeScript",
        "cgr L1 structure eval (TypeScript vs tsc)",
        ec.GO_DEFAULT_TARGET,
        typescript_available,
        ls.TS_ORACLE_MISSING,
        extract_cgr_ts_graph,
        run_typescript_oracle,
        ec.NODE_BIN,
        ec.TS_SCORED_NODE_KINDS,
        ls.TS_EXTRACTING_CGR,
        ls.TS_CGR_DONE,
        ls.TS_EXTRACTING_ORACLE,
        ls.TS_ORACLE_DONE,
        ec.TS_SCORES_FILENAME,
        ec.TS_DIFF_FILENAME,
        typescript_skip_reason,
    ),
}


def run_l1_eval(
    target: Path,
    project_name: str,
    out_dir: Path,
    *,
    available: Callable[[], bool],
    oracle_missing: str,
    skip_reason: Callable[[], str | None] | None = None,
    extract_cgr: Callable[[Path, str], GraphData],
    run_oracle: Callable[[Path], GraphData],
    oracle_binary: str,
    scored_node_kinds: tuple[cs.NodeLabel, ...],
    extracting_cgr: str,
    cgr_done: str,
    extracting_oracle: str,
    oracle_done: str,
    scores_filename: str,
    diff_filename: str,
    title: str,
) -> None:
    require_oracle(available, oracle_missing, oracle_binary, skip_reason)

    target = target.resolve()
    project = project_name or target.name

    logger.info(extracting_cgr.format(target=target, project=project))
    cgr = extract_cgr(target, project)
    logger.success(cgr_done.format(count=len(cgr.nodes)))

    logger.info(extracting_oracle.format(binary=oracle_binary, target=target))
    with oracle_unavailable_exits():
        oracle = run_oracle(target)
    logger.success(oracle_done.format(count=len(oracle.nodes)))

    result = score_structure(
        cgr, oracle, scored_node_kinds, ec.SCORED_EDGE_TYPES, grade_spans=True
    )
    write_outputs(result, out_dir, scores_filename, diff_filename)
    render(result, title)


def run_l1_spec(
    key: str, target: Path, project_name: str, out_dir: Path, preview: str = ""
) -> None:
    if preview:
        index_engine.PREVIEW = index_engine.parse_preview(preview)
    spec = L1_SPECS[key]
    run_l1_eval(
        target,
        project_name,
        out_dir,
        available=spec.available,
        skip_reason=spec.skip_reason,
        oracle_missing=spec.oracle_missing,
        extract_cgr=spec.extract_cgr,
        run_oracle=spec.run_oracle,
        oracle_binary=spec.oracle_binary,
        scored_node_kinds=spec.scored_node_kinds,
        extracting_cgr=spec.extracting_cgr,
        cgr_done=spec.cgr_done,
        extracting_oracle=spec.extracting_oracle,
        oracle_done=spec.oracle_done,
        scores_filename=spec.scores_filename,
        diff_filename=spec.diff_filename,
        title=spec.title,
    )


def run_l1_cli(key: str, *, allow_preview: bool = False) -> None:
    spec = L1_SPECS[key]
    target_help = f"Directory of {spec.language} sources to evaluate."
    out_help = f"Directory for {spec.scores_filename} and {spec.diff_filename}."

    if allow_preview:

        def _main_preview(
            target: Annotated[Path, typer.Option(help=target_help)] = Path(
                spec.default_target
            ),
            project_name: Annotated[
                str, typer.Option(help="cgr project name; defaults to target dir name.")
            ] = "",
            out_dir: Annotated[Path, typer.Option(help=out_help)] = Path(
                ec.DEFAULT_OUT_DIR
            ),
            preview: Annotated[str, typer.Option(help=ec.PREVIEW_HELP)] = "",
        ) -> None:
            run_l1_spec(key, target, project_name, out_dir, preview)

        typer.run(_main_preview)
        return

    def _main(
        target: Annotated[Path, typer.Option(help=target_help)] = Path(
            spec.default_target
        ),
        project_name: Annotated[
            str, typer.Option(help="cgr project name; defaults to target dir name.")
        ] = "",
        out_dir: Annotated[Path, typer.Option(help=out_help)] = Path(
            ec.DEFAULT_OUT_DIR
        ),
    ) -> None:
        run_l1_spec(key, target, project_name, out_dir)

    typer.run(_main)
