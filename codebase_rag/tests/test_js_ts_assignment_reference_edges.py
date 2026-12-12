from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

REFERENCES = cs.RelationshipType.REFERENCES.value


def _run_rels(
    tmp_path: Path, name: str, files: dict[str, str], lang_key: str
) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if lang_key not in parsers:
        pytest.skip(f"{lang_key} parser not available")
    repo = tmp_path / name
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(ingestor=mock, repo_path=repo, parsers=parsers, queries=queries).run()
    return {
        (c.args[0][2], str(c.args[1]), c.args[2][2])
        for c in mock.ensure_relationship_batch.call_args_list
    }


def _has(
    rels: set[tuple[str, str, str]], caller_suffix: str, rel: str, callee_suffix: str
) -> bool:
    return any(
        a.endswith(caller_suffix) and r == rel and b.endswith(callee_suffix)
        for a, r, b in rels
    )


def test_js_assignment_export_and_plain_value_reference_edges(tmp_path: Path) -> None:
    rels = _run_rels(
        tmp_path,
        "js_refs",
        {
            "local.js": (
                "function handler(evt) { return evt; }\n"
                "function setup() { const cb = handler; return cb; }\n"
                "function createMockClient(client) {\n"
                "  async function handlePost(url) { return url; }\n"
                "  client.post = handlePost;\n  return client;\n}\n"
            ),
            "callless.js": "function run() { return 1; }\nmodule.exports.run = run;\n",
            "handlers.js": "export function handleEvent(evt) { return evt; }\n",
            "registry.js": (
                "import { handleEvent } from './handlers.js';\n"
                "const registryHandler = handleEvent;\n"
            ),
        },
        "javascript",
    )
    assert _has(rels, "local.setup", REFERENCES, "local.handler")
    assert _has(rels, "local.createMockClient", REFERENCES, "handlePost")
    assert _has(rels, "callless", REFERENCES, "callless.run")
    assert _has(rels, "registry", REFERENCES, "handlers.handleEvent")

    plain = _run_rels(
        tmp_path,
        "plain",
        {
            "m.js": (
                "function setup() {\n"
                "  const limit = 3; const name = 'x'; const copy = limit; return copy;\n}\n"
            )
        },
        "javascript",
    )
    assert not any(r == REFERENCES for _, r, _ in plain)


def test_ts_annotated_and_cast_assignment_reference_edges(tmp_path: Path) -> None:
    rels = _run_rels(
        tmp_path,
        "ts_refs",
        {
            "ann.ts": (
                "type Handler = (evt: string) => string;\n"
                "function handleEvent(evt: string): string { return evt; }\n"
                "const handler: Handler = handleEvent;\n"
            ),
            "mw.ts": (
                "const persistImpl = (config) => build(config)\n"
                "export const persist = persistImpl as unknown as Persist\n"
                "function build(c) { return c }\n"
            ),
            "nn.ts": (
                "function handleEvent() { return 1 }\n"
                "const cb = handleEvent!\n"
                "export function use() { return cb }\n"
            ),
            "obj.ts": (
                "function handler() { return 1 }\n"
                "export function reg() { register({ onEvent: handler as any }) }\n"
                "function register(o: unknown) { return o }\n"
            ),
        },
        "typescript",
    )
    assert _has(rels, "ann", REFERENCES, "ann.handleEvent")
    assert _has(rels, "mw", REFERENCES, "mw.persistImpl")
    assert _has(rels, "nn", REFERENCES, "nn.handleEvent")
    assert any(a.endswith("obj.reg") and b.endswith("obj.handler") for a, _r, b in rels)


def test_logical_default_fallback_references_and_boundaries(tmp_path: Path) -> None:
    # Issue #990: fallback operands of `||`, chained `||`, `??`, right of `&&`,
    # and inline default functions emit REFERENCES; `===`, left of `&&`, and Go
    # boolean `||` do not.
    rels = _run_rels(
        tmp_path,
        "logical",
        {
            "pos.js": (
                "'use strict'\n"
                "function fallback () { return 1 }\n"
                "function defaultFormatter (e) { return String(e) }\n"
                "function viaOr (o) { o.handler = o.handler || fallback; return o }\n"
                "function Context (o, s) {\n"
                "  this.fmt = o.fmt || s.fmt || defaultFormatter\n}\n"
                "function viaNullish (o) { const h = o.handler ?? fallback; return h }\n"
                "function viaAndRight (o) { const h = o.enabled && fallback; return h }\n"
                "function viaInline (done) {\n"
                "  done = done || function fallbackDone (err) { return err }\n"
                "  return done\n}\n"
                "function viaEq (o) { const ok = o.handler === fallback; return ok }\n"
                "function viaAndLeft (o) { const h = fallback && o.other; return h }\n"
                "module.exports = { viaOr, Context, viaNullish, viaAndRight, viaInline, viaEq, viaAndLeft }\n"
            )
        },
        "javascript",
    )
    assert _has(rels, ".viaOr", REFERENCES, ".fallback")
    assert _has(rels, ".Context", REFERENCES, ".defaultFormatter")
    assert _has(rels, ".viaNullish", REFERENCES, ".fallback")
    assert _has(rels, ".viaAndRight", REFERENCES, ".fallback")
    assert _has(rels, ".viaInline", REFERENCES, ".fallbackDone")
    assert not _has(rels, ".viaEq", REFERENCES, ".fallback")
    assert not _has(rels, ".viaAndLeft", REFERENCES, ".fallback")

    go_rels = _run_rels(
        tmp_path,
        "go_bool",
        {
            "a.go": (
                "package m\ntype T struct{}\nfunc (t T) valid() bool { return true }\n"
                "func Run(valid bool, other bool) bool { res := valid || other; return res }\n"
            )
        },
        "go",
    )
    assert not _has(go_rels, ".Run", REFERENCES, ".valid")
