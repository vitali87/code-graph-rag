"""Node's promise-based fs API and process.stdout/stderr are I/O (issue #2775)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from codebase_rag.capture import resolve_capture
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers

_CONFIG = "resource::FILE::/etc/app/config.json"
_STATE = "resource::FILE::/var/app/state.json"
_STDOUT = "resource::STDOUT::<dynamic>"
_STDERR = "resource::STDERR::<dynamic>"

_STORE = """\
import fs from "node:fs";
import { readFile, writeFile, appendFile, rm } from "node:fs/promises";
import * as fsp from "fs/promises";

export function loadSync() { return fs.readFileSync("/etc/app/config.json", "utf8"); }
export async function loadAsync() { return await readFile("/etc/app/config.json", "utf8"); }
export async function loadViaFsPromises() { return await fs.promises.readFile("/etc/app/config.json", "utf8"); }
export async function loadViaNamespace() { return await fsp.readFile("/etc/app/config.json"); }
export async function save(data) { await writeFile("/var/app/state.json", data); }
export async function log(line) { await appendFile("/var/app/state.json", line); }
export async function wipe() { await rm("/var/app/state.json"); }
export async function openForRead() { return await fsp.open("/etc/app/config.json"); }
export async function openForWrite() { return await fsp.open("/var/app/state.json", "w"); }
export function report(line) { process.stdout.write(line + "\\n"); }
export function complain(line) { process.stderr.write(line + "\\n"); }
export async function echoConfig() { process.stdout.write(await readFile("/etc/app/config.json")); }
"""

_COMMONJS = """\
const fs = require("fs");
const { readFile } = require("fs/promises");

async function loadCjs() { return await readFile("/etc/app/config.json"); }
async function loadCjsMember() { return await fs.promises.readFile("/etc/app/config.json"); }

module.exports = { loadCjs, loadCjsMember };
"""

_LOOK_ALIKES = """\
import { readFile } from "node:fs/promises";

export function shadowed(process, line) { process.stdout.write(line); }
export async function local(line) {
  const readFile = async (p) => p;
  return await readFile("/etc/app/config.json");
}
export function stream(out, line) { out.stdout.write(line); }
"""

_OPEN_FLAGS = """\
import * as fsp from "fs/promises";

export async function openW() { const fh = await fsp.open("/tmp/out", "w"); console.log(fh); }
export async function openA() { const fh = await fsp.open("/tmp/app", "a"); console.log(fh); }
export async function openR() { const fh = await fsp.open("/tmp/in"); console.log(fh); }
export async function openDyn(flags) { const fh = await fsp.open("/tmp/dyn", flags); console.log(fh); }
"""


def _short(src: str) -> str:
    return src if src.startswith("resource::") else src.rsplit(".", 1)[-1]


def _io(edges: set[tuple[str, str, str]], caller: str) -> set[tuple[str, str]]:
    return {(rel, dst) for src, rel, dst in edges if src == caller}


def _collect_io(
    tmp_path_factory: pytest.TempPathFactory, name: str, files: dict[str, str]
) -> set[tuple[str, str, str]]:
    parsers, queries = load_parsers()
    if "javascript" not in parsers:
        pytest.skip("javascript parser not available")
    root = tmp_path_factory.mktemp(name) / "svc"
    root.mkdir()
    for fname, text in files.items():
        (root / fname).write_text(text, encoding="utf-8")
    mock = MagicMock()
    GraphUpdater(
        ingestor=mock,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="svc",
        capture=resolve_capture(["io"]),
    ).run(force=True)
    return {
        (_short(str(c.args[0][2])), str(c.args[1]), str(c.args[2][2]))
        for c in mock.ensure_relationship_batch.call_args_list
        if str(c.args[1]) in ("READS_FROM", "WRITES_TO", "FLOWS_TO")
    }


@pytest.fixture(scope="module")
def edges(tmp_path_factory: pytest.TempPathFactory) -> set[tuple[str, str, str]]:
    return _collect_io(
        tmp_path_factory,
        "io2775",
        {"store.mjs": _STORE, "legacy.js": _COMMONJS, "lookalike.mjs": _LOOK_ALIKES},
    )


@pytest.fixture(scope="module")
def flag_edges(tmp_path_factory: pytest.TempPathFactory) -> set[tuple[str, str, str]]:
    return _collect_io(tmp_path_factory, "io2775f", {"flags.mjs": _OPEN_FLAGS})


def test_promise_fs_cjs_process_streams_and_flows(
    edges: set[tuple[str, str, str]],
) -> None:
    for caller in (
        "loadSync",
        "loadAsync",
        "loadViaFsPromises",
        "loadViaNamespace",
        "openForRead",
        "loadCjs",
        "loadCjsMember",
    ):
        assert _io(edges, caller) == {("READS_FROM", _CONFIG)}, caller

    for caller in ("save", "log", "wipe", "openForWrite"):
        assert _io(edges, caller) == {("WRITES_TO", _STATE)}, caller

    assert _io(edges, "report") == {("WRITES_TO", _STDOUT)}
    assert _io(edges, "complain") == {("WRITES_TO", _STDERR)}
    assert _io(edges, "echoConfig") == {
        ("READS_FROM", _CONFIG),
        ("WRITES_TO", _STDOUT),
    }
    assert (_CONFIG, _STDOUT) in {
        (src, dst) for src, rel, dst in edges if rel == "FLOWS_TO"
    }


def test_look_alikes_are_not_io(edges: set[tuple[str, str, str]]) -> None:
    for caller in ("shadowed", "local", "stream"):
        assert _io(edges, caller) == set(), caller


def test_open_flags_control_read_write_and_flow_sources(
    flag_edges: set[tuple[str, str, str]],
) -> None:
    flows = {src for src, rel, _dst in flag_edges if rel == "FLOWS_TO"}
    assert flows == {"resource::FILE::/tmp/in", "resource::FILE::/tmp/dyn"}
    assert {e for e in _io(flag_edges, "openDyn") if "FILE" in e[1]} == {
        ("READS_FROM", "resource::FILE::/tmp/dyn"),
        ("WRITES_TO", "resource::FILE::/tmp/dyn"),
    }
    assert {e for e in _io(flag_edges, "openR") if "FILE" in e[1]} == {
        ("READS_FROM", "resource::FILE::/tmp/in")
    }
