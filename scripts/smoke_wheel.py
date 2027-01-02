# ruff: noqa: T201
"""Smoke the installed wheel against freshly resolved dependencies (issue #1096).

CI otherwise only ever installs from ``uv.lock``, so a dependency that releases
a breaking major inside our declared floor ships to PyPI unnoticed: #964 was a
`pydantic-ai` 2.0 change that broke every fresh install for days while CI stayed
green. This script runs against whatever versions plain resolution picked and
exercises the third-party surfaces the app actually calls.

Run it from a clean environment that has the wheel installed, not from a
lock-synced dev checkout.
"""

from __future__ import annotations

import asyncio
import sys
from importlib.metadata import version


class SmokeFailure(Exception):
    """A dependency surface the application depends on has changed shape."""


def check_package_imports() -> None:
    """The installed wheel must be what imports, never the source checkout.

    Running this from the repo root would otherwise let a working source tree
    mask a wheel that cannot import at all.
    """
    import codebase_rag

    module_file = getattr(codebase_rag, "__file__", None)
    if not module_file:
        raise SmokeFailure("codebase_rag imported without a module file")

    print(f"      codebase_rag imported from {module_file}")
    if "site-packages" not in module_file:
        raise SmokeFailure(
            f"codebase_rag was imported from {module_file}, which is not an "
            "installed package; this smoke must run against the built wheel"
        )


def check_cli_entry_point() -> None:
    from codebase_rag.cli import app

    if app is None:
        raise SmokeFailure("codebase_rag.cli.app is not importable")


def check_mcp_server_lists_tools() -> None:
    """Build the real MCP server and answer ``initialize`` + ``tools/list``.

    Issue #2519: mcp 2.x removed the ``Server.list_tools()`` decorator that
    ``codebase_rag/mcp/server.py`` then registered its handlers with, so
    ``cgr mcp-server`` died on start for every fresh install. Importing the
    module still worked, since the SDK is only called while the server is
    built, so this builds it and performs the handshake a host does, over an
    in-memory transport. Memgraph is only connected when the server is served,
    so the job needs no database.
    """
    from codebase_rag.mcp.server import create_server

    try:
        server, _ = create_server()
    # A removed decorator is an AttributeError, a constructor that no longer
    # takes the `on_*` handlers a TypeError.
    except (AttributeError, TypeError) as exc:
        raise SmokeFailure(
            f"codebase_rag/mcp/server.py cannot register its handlers on this "
            f"SDK: {exc} (mcp {version('mcp')})"
        ) from exc

    # Imported only once the server is built: an SDK that also moved this
    # client helper must still fail on the server's own break, the one a user
    # hits, rather than on a test utility.
    from mcp import Client

    async def list_tool_names() -> list[str]:
        # "legacy" runs the initialize handshake over JSON-RPC streams, as a
        # host does; the default would call the handlers directly.
        async with Client(server, mode="legacy", read_timeout_seconds=30) as client:
            listed = await client.list_tools()
        return [tool.name for tool in listed.tools]

    names = asyncio.run(list_tool_names())
    if not names:
        raise SmokeFailure(
            f"the MCP server answered tools/list with no tools (mcp {version('mcp')})"
        )
    print(f"      mcp {version('mcp')}: initialize + tools/list -> {len(names)} tools")


# The shape of issue #555: a block comment between two tokens of a macro's
# value. The upstream grammars lose what follows (an ERROR, and in C++ the
# function after it); the forks compiled into cgr-graph-rs keep it.
COMMENTED_MACRO = (
    b"#define TEN(x)   \\\n  do {           \\\n    f(x);        \\\n"
    b"    /*comment*/; \\\n  } while (0)\n\nvoid after(void) {}\n"
)
PATCHED_KINDS = ["preproc_function_def", "function_definition"]


def check_c_and_cpp_parse_with_the_crates_grammars() -> None:
    """C and C++ must load from cgr-graph-rs, as the patched forks.

    PyPI cannot install the forks from git, so a PyPI install parsed C and
    C++ with the upstream grammars, which drop what follows a `#define` whose
    value holds a block comment (#555). The parser loader now takes both from
    the grammars compiled into cgr-graph-rs, on every install. This job
    installs the treesitter-full extra, so the upstream packages are present
    too, and any loader that reached for them fails here: by the language
    object's origin, and by how it parses the macro.
    """
    from codebase_rag.crate_grammars import crate_grammar, crate_language
    from codebase_rag.parser_loader import load_parsers

    from codebase_rag import constants as cs

    parsers, queries = load_parsers()
    crate_version = version("cgr-graph-rs")
    # The macro is C's and C++'s; Lean, the other grammar taken from the
    # crate, has a check of its own below.
    for lang in sorted(cs.C_FAMILY_LANGUAGES):
        grammar, compiled = crate_grammar(lang), crate_language(lang)
        if grammar is None or compiled is None:
            raise SmokeFailure(
                f"cgr-graph-rs {crate_version} compiles no {lang} grammar"
            )
        if lang not in queries or queries[lang][cs.QUERY_LANGUAGE] != compiled:
            raise SmokeFailure(
                f"the parser loader did not take {lang} from cgr-graph-rs "
                f"{crate_version}; it would parse with another grammar"
            )
        root = parsers[lang].parse(COMMENTED_MACRO).root_node
        kinds = [child.type for child in root.named_children]
        if root.has_error or kinds != PATCHED_KINDS:
            raise SmokeFailure(
                f"{lang} parsed the commented macro as {kinds}, not "
                f"{PATCHED_KINDS}: not the patched grammar (#555)"
            )
        print(
            f"      {lang}: from cgr-graph-rs {crate_version} "
            f"(fork commit {grammar.pin[:12]}), the macro's function kept"
        )


# A `do` block's two statements are told apart by the grammar's external
# scanner, on indentation alone: a wheel that linked the parser without it
# reads them as one application, when it loads at all.
LEAN_PROGRAM = b'def main : IO Unit := do\n  IO.println "a"\n  IO.println "b"\n'
LEAN_DO_KINDS = ["application", "application"]


def check_lean_parses_with_the_crates_grammar() -> None:
    """Lean 4 must load from cgr-graph-rs, with its layout scanner.

    No grammar package for Lean exists on PyPI, so the copy compiled into
    cgr-graph-rs is the only one an install can have (issue #3838). A wheel
    built without it leaves every `.lean` file a bare File node, and nothing
    else would say so.
    """
    from codebase_rag.parser_loader import load_parsers

    from codebase_rag import constants as cs
    from codebase_rag import crate_grammars

    lang = cs.SupportedLanguage.LEAN
    crate_version = version("cgr-graph-rs")
    grammar = crate_grammars.crate_grammar(lang)
    compiled = crate_grammars.crate_language(lang) if grammar is not None else None
    if grammar is None or compiled is None:
        raise SmokeFailure(f"cgr-graph-rs {crate_version} compiles no {lang} grammar")
    parsers, queries = load_parsers()
    if lang not in queries or queries[lang][cs.QUERY_LANGUAGE] != compiled:
        raise SmokeFailure(
            f"the parser loader did not take {lang} from cgr-graph-rs "
            f"{crate_version}; it would parse with another grammar"
        )
    root = parsers[lang].parse(LEAN_PROGRAM).root_node
    body = (
        root.named_children[0].child_by_field_name("body")
        if root.named_children
        else None
    )
    kinds = [child.type for child in body.named_children] if body else []
    if root.has_error or kinds != LEAN_DO_KINDS:
        raise SmokeFailure(
            f"{lang} parsed a two-line do block as {kinds}, not "
            f"{LEAN_DO_KINDS}: the grammar's layout scanner is not linked in"
        )
    print(
        f"      {lang}: from cgr-graph-rs {crate_version} "
        f"(tree-sitter-lean4 {grammar.pin}), the do block's lines told apart"
    )


# One line of each grammar's own: a regex and a template string, which their
# external scanners read, a type annotation, and JSX.
JS_TS_PROGRAMS = {
    "javascript": b"const a = /x/.test(`${b}`);\n",
    "typescript": b"const a: string = `${b as string}`;\n",
    "tsx": b"const a = <T.B c={d as string}>e</T.B>;\n",
}


def check_js_and_ts_run_on_the_rust_engine() -> None:
    """JavaScript, TypeScript and TSX must index on Rust by default.

    They do since docs/reports/PHASE4_JSTS.md's step 12, and Python parses
    them with the grammars compiled into cgr-graph-rs. A wheel built without
    them would index the three on Python, several times slower, and say
    nothing.
    """
    from codebase_rag.crate_grammars import crate_language
    from codebase_rag.index_engine import parse_index_engine, resolve_index_engines
    from codebase_rag.parser_loader import load_parsers

    from codebase_rag import constants as cs

    crate_version = version("cgr-graph-rs")
    engines = resolve_index_engines(parse_index_engine(cs.IndexEngine.AUTO))
    parsers, queries = load_parsers()
    for name, program in JS_TS_PROGRAMS.items():
        lang = cs.SupportedLanguage(name)
        if engines[lang] != cs.IndexEngine.RUST:
            raise SmokeFailure(f"cgr-graph-rs {crate_version} indexes no {lang}")
        if lang not in queries or queries[lang][cs.QUERY_LANGUAGE] != crate_language(
            lang
        ):
            raise SmokeFailure(
                f"the parser loader did not take {lang} from cgr-graph-rs "
                f"{crate_version}; it would parse with another grammar"
            )
        if parsers[lang].parse(program).root_node.has_error:
            raise SmokeFailure(f"{lang} does not parse {program!r}")
    print(f"      {', '.join(JS_TS_PROGRAMS)}: on cgr-graph-rs {crate_version}")


CHECKS = (
    check_package_imports,
    check_cli_entry_point,
    check_mcp_server_lists_tools,
    check_c_and_cpp_parse_with_the_crates_grammars,
    check_lean_parses_with_the_crates_grammar,
    check_js_and_ts_run_on_the_rust_engine,
)


def main() -> int:
    failures: list[str] = []
    for check in CHECKS:
        try:
            check()
        except Exception as exc:
            failures.append(f"{check.__name__}: {exc}")
            print(f"FAIL  {check.__name__}: {exc}", file=sys.stderr)
        else:
            print(f"ok    {check.__name__}")

    if failures:
        print(
            f"\n{len(failures)} smoke check(s) failed against freshly resolved "
            "dependencies. A dependency released a breaking version inside the "
            "range pyproject.toml declares.",
            file=sys.stderr,
        )
        return 1

    print(f"\nAll {len(CHECKS)} smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
