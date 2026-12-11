from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import run_updater

_PARSERS = load_parsers()[0]
JS_AVAILABLE = "javascript" in _PARSERS
TS_AVAILABLE = "typescript" in _PARSERS


def _node_qns(mock_ingestor: MagicMock, label: str) -> list[str]:
    return [
        call[0][1]["qualified_name"]
        for call in mock_ingestor.ensure_node_batch.call_args_list
        if call[0][0] == label
    ]


def _import_rels(mock_ingestor: MagicMock) -> list[object]:
    return [
        call
        for call in mock_ingestor.ensure_relationship_batch.call_args_list
        if call.args[1] == "IMPORTS"
    ]


@pytest.mark.skipif(not JS_AVAILABLE, reason="tree-sitter-javascript not available")
def test_commonjs_imports_exports_and_mixed_modules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "js_cjs"
    nested = proj / "src" / "utils" / "helpers"
    nested.mkdir(parents=True)

    (proj / "imports.js").write_text(
        "const fs = require('fs');\n"
        "const { readFile, writeFile } = require('fs');\n"
        "const { join: pjoin } = require('path');\n"
        "function processFile(p) {\n"
        "  const { dirname } = require('path');\n"
        "  const mod = require(p);\n"
        "  return pjoin(dirname(p), readFile(p), fs.readFileSync(p, 'utf8'), mod);\n"
        "}\n",
        encoding="utf-8",
    )
    (proj / "exports.js").write_text(
        "exports.myHelper = function() { return 'h'; };\n"
        "exports.anotherHelper = () => 'a';\n"
        "exports.$helper = function() { return '$'; };\n"
        "exports._privateHelper = () => '_';\n"
        "exports.helper123 = function() { return '123'; };\n"
        "module.exports.create = function(d) { return d; };\n"
        "module.exports.update = (id, d) => ({ id, ...d });\n",
        encoding="utf-8",
    )
    (proj / "obj_exports.js").write_text(
        "module.exports = {\n"
        "  create: function(d) { return d; },\n"
        "  update: (id, d) => ({ id, ...d }),\n"
        "  delete: function(id) { return { deleted: id }; },\n"
        "};\n",
        encoding="utf-8",
    )
    (proj / "mixed.js").write_text(
        "const { EventEmitter } = require('events');\n"
        "export function createEmitter() { return new EventEmitter(); }\n"
        "exports.legacyCreate = function() { return new EventEmitter(); };\n",
        encoding="utf-8",
    )
    (nested / "string.js").write_text(
        "const { join } = require('path');\n"
        "exports.readAndJoin = function(f, d) { return join(d, f); };\n",
        encoding="utf-8",
    )

    run_updater(proj, mock_ingestor)

    assert len(_import_rels(mock_ingestor)) >= 3
    func_qns = _node_qns(mock_ingestor, "Function")
    for expected in (
        "processFile",
        "myHelper",
        "anotherHelper",
        "$helper",
        "_privateHelper",
        "helper123",
        "create",
        "update",
        "createEmitter",
        "legacyCreate",
        "readAndJoin",
    ):
        assert any(expected in qn for qn in func_qns), expected
    assert len(_node_qns(mock_ingestor, "Module")) >= 5


@pytest.mark.skipif(not JS_AVAILABLE, reason="tree-sitter-javascript not available")
def test_es6_generator_async_and_many_exports(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "js_es6"
    proj.mkdir()

    (proj / "es6.js").write_text(
        "export const add = (a, b) => a + b;\n"
        "export function multiply(a, b) { return a * b; }\n"
        "export function* range(s, e) { for (let i = s; i < e; i++) yield i; }\n"
        "export const handler = function(ev) { return ev; };\n"
        "export const asyncHandler = async function(ev) { return ev; };\n"
        "export async function fetchUsers() { return await fetch('/u'); }\n"
        "exports.legacyFetch = async function() { return await fetch('/l'); };\n"
        "module.exports.anotherFetch = async (u) => await fetch(u);\n",
        encoding="utf-8",
    )
    (proj / "many.js").write_text(
        "\n".join(f"export const func{i} = (x) => x + {i};" for i in range(20)),
        encoding="utf-8",
    )

    run_updater(proj, mock_ingestor)

    func_qns = _node_qns(mock_ingestor, "Function")
    for name in (
        "add",
        "multiply",
        "range",
        "handler",
        "asyncHandler",
        "fetchUsers",
        "legacyFetch",
        "anotherFetch",
    ):
        assert any(name in qn for qn in func_qns), name
    assert sum(1 for qn in func_qns if "many" in qn) >= 20


@pytest.mark.skipif(not JS_AVAILABLE, reason="tree-sitter-javascript not available")
def test_iife_and_minimal_files(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    proj = temp_repo / "js_edge"
    proj.mkdir()

    (proj / "empty.js").write_text("", encoding="utf-8")
    (proj / "comments.js").write_text("// line\n/* block */\n", encoding="utf-8")
    (proj / "imports_only.js").write_text(
        "const fs = require('fs');\nconst { EventEmitter } = require('events');\n",
        encoding="utf-8",
    )
    (proj / "iife.js").write_text(
        "(function() { exports.init = function() { return 'i'; }; })();\n"
        "(() => { exports.setup = () => 's'; })();\n",
        encoding="utf-8",
    )

    run_updater(proj, mock_ingestor)

    assert len(_import_rels(mock_ingestor)) >= 1
    func_qns = _node_qns(mock_ingestor, "Function")
    assert any("init" in qn for qn in func_qns)
    assert any("setup" in qn for qn in func_qns)


@pytest.mark.skipif(not TS_AVAILABLE, reason="tree-sitter-typescript not available")
def test_typescript_exports_classes_interfaces_and_decorators(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    proj = temp_repo / "ts_mod"
    proj.mkdir()

    (proj / "utils.ts").write_text(
        "export interface User { id: string; name: string; }\n"
        "export type UserCreator = (data: Partial<User>) => User;\n"
        "export function greet(name: string): string { return `Hi ${name}`; }\n"
        "export const calculate = (a: number, b: number): number => a + b;\n"
        "export async function fetchData(url: string): Promise<string> {\n"
        "  return fetch(url).then(r => r.text());\n"
        "}\n"
        "export const fetchJson = async <T>(url: string): Promise<T> => {\n"
        "  const res = await fetch(url); return res.json();\n"
        "};\n"
        "export function createUser(d: Partial<User>): User {\n"
        "  return { id: '1', name: 'x', ...d };\n"
        "}\n",
        encoding="utf-8",
    )
    (proj / "service.ts").write_text(
        "function Injectable() { return function(target: any) {}; }\n"
        "@Injectable()\n"
        "export class ApiService {\n"
        "  constructor(private db: any) {}\n"
        "  async getUser(id: string) { return this.db.find(id); }\n"
        "}\n",
        encoding="utf-8",
    )

    run_updater(proj, mock_ingestor)

    func_qns = _node_qns(mock_ingestor, "Function")
    for name in ("greet", "calculate", "fetchData", "fetchJson", "createUser"):
        assert any(name in qn for qn in func_qns), name
    assert any("ApiService" in qn for qn in _node_qns(mock_ingestor, "Class"))
