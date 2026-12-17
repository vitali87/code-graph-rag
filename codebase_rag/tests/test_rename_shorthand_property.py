"""Renaming a JS/TS function keeps the key of a shorthand property (#3252).

`{ pad }` means `{ pad: pad }`: a key and a value, and only the value names
the function. The rename rewrote the token, so `export default { pad }`
became `{ padLeft }` -- the object's key changed under every consumer reading
`tools.pad`, and the program failed while the rename reported `ok`.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import rename
from codebase_rag.tests.test_edit_contract import PROJECT, _real_project
from codebase_rag.tests.test_rename_op import _index, _write

_NODE = shutil.which("node")
needs_node = pytest.mark.skipif(_NODE is None, reason="node is not installed")


def _node(root: Path, entry: str) -> str:
    assert _NODE is not None
    result = subprocess.run(
        [_NODE, entry],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _rename_pad(root: Path, mock: MagicMock, module: str) -> str:
    graph = _index(root, mock)
    report = rename(
        root, graph.fetch_all, graph.project, f"{graph.project}.{module}.pad", "padLeft"
    )
    assert report.applied, report.message
    return report.message


_ESM = {
    "package.json": '{"type": "module"}\n',
    "u.js": 'export function pad(s) { return " " + s; }\n',
    "shorthand.js": (
        'import { pad } from "./u.js";\n'
        "export default { pad, other: 1 };\nexport const api = { pad };\n"
        'export const direct = pad("d");\n'
    ),
    "main.js": (
        'import tools, { api, direct } from "./shorthand.js";\n'
        'console.log(tools.pad("q") + api.pad("r") + direct);\n'
    ),
}


@needs_node
def test_a_shorthand_property_keeps_its_key(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    for rel, text in _ESM.items():
        _write(temp_repo, rel, text)
    before = _node(temp_repo, "main.js")

    _rename_pad(temp_repo, mock_ingestor, "u")

    shorthand = (temp_repo / "shorthand.js").read_text()
    assert "export default { pad: padLeft, other: 1 };" in shorthand, shorthand
    assert "export const api = { pad: padLeft };" in shorthand, shorthand
    # A plain reference is still renamed outright.
    assert 'export const direct = padLeft("d");' in shorthand, shorthand
    assert _node(temp_repo, "main.js") == before


def test_a_typescript_shorthand_property_keeps_its_key(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        "src/u.ts",
        'export function pad(s: string): string { return " " + s; }\n',
    )
    _write(
        temp_repo,
        "src/tools.ts",
        'import { pad } from "./u";\nexport default { pad };\n',
    )

    _rename_pad(temp_repo, mock_ingestor, "src.u")

    assert (temp_repo / "src/tools.ts").read_text() == (
        'import { padLeft } from "./u";\nexport default { pad: padLeft };\n'
    )


@needs_node
def test_a_commonjs_exports_object_renames_its_key_with_its_readers(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: `module.exports = { pad }` is the module's export list, and
    # the readers `require("./u").pad` are linked to the function, so the
    # rename moves the key and every reader together, as it did before.
    # Any other object assigned on it (`module.exports.helpers = { pad }`)
    # is a value like any other and keeps its key.
    files = {
        "u.js": (
            'function pad(s) { return " " + s; }\nmodule.exports = { pad };\n'
            "module.exports.helpers = { pad };\n"
        ),
        "main.js": (
            'const u = require("./u");\nconsole.log(u.pad("q"), u.helpers.pad("h"));\n'
        ),
    }
    for rel, text in files.items():
        _write(temp_repo, rel, text)
    before = _node(temp_repo, "main.js")

    _rename_pad(temp_repo, mock_ingestor, "u")

    u_js = (temp_repo / "u.js").read_text()
    assert "module.exports = { padLeft };" in u_js, u_js
    assert "module.exports.helpers = { pad: padLeft };" in u_js, u_js
    assert 'u.padLeft("q")' in (temp_repo / "main.js").read_text()
    assert _node(temp_repo, "main.js") == before


@needs_node
def test_a_namespace_destructure_renames_with_its_uses(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `const { pad } = U` reads the export `pad` as `import { pad }` does:
    # the key follows the rename and the local is rebound with its uses;
    # `{ pad: p }` keeps its own local `p`.
    files = {
        "package.json": '{"type": "module"}\n',
        "u.js": 'export function pad(s) { return " " + s; }\n',
        "main.js": (
            'import * as U from "./u.js";\nconst { pad } = U;\n'
            "const { pad: p, missing = 1 } = U;\n"
            'console.log(pad("y") + p("z") + missing);\n'
        ),
    }
    for rel, text in files.items():
        _write(temp_repo, rel, text)
    before = _node(temp_repo, "main.js")

    _rename_pad(temp_repo, mock_ingestor, "u")

    assert (temp_repo / "main.js").read_text() == (
        'import * as U from "./u.js";\nconst { padLeft } = U;\n'
        "const { padLeft: p, missing = 1 } = U;\n"
        'console.log(padLeft("y") + p("z") + missing);\n'
    )
    assert _node(temp_repo, "main.js") == before


@needs_node
def test_a_destructure_of_a_shadowing_parameter_keeps_its_key(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: inside `run(U)` the name `U` is the parameter, whatever the
    # module imports as `U`, so its `pad` is the caller's object's key.
    files = {
        "package.json": '{"type": "module"}\n',
        "u.js": 'export function pad(s) { return " " + s; }\n',
        "lib.js": (
            'import * as U from "./u.js";\nexport function run(U) {\n'
            '  const { pad: p } = U;\n  return p("x");\n}\n'
            'export const own = U.pad("w");\n'
        ),
        "main.js": (
            'import { run, own } from "./lib.js";\n'
            'console.log(run({ pad: (s) => "caller:" + s }) + own);\n'
        ),
    }
    for rel, text in files.items():
        _write(temp_repo, rel, text)
    before = _node(temp_repo, "main.js")

    _rename_pad(temp_repo, mock_ingestor, "u")

    lib = (temp_repo / "lib.js").read_text()
    assert "  const { pad: p } = U;\n" in lib, lib
    assert 'export const own = U.padLeft("w");' in lib, lib
    assert _node(temp_repo, "main.js") == before


@needs_node
def test_a_required_module_destructure_renames_its_key(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The same through CommonJS, and `{ pad: p } = require(...)`, whose key
    # the rename used to leave behind.
    files = {
        "u.js": 'function pad(s) { return " " + s; }\nmodule.exports = { pad };\n',
        "main.js": (
            'const U = require("./u");\nconst { pad } = U;\n'
            'const { pad: p } = require("./u");\n'
            'console.log(pad("y") + p("z"));\n'
        ),
    }
    for rel, text in files.items():
        _write(temp_repo, rel, text)
    before = _node(temp_repo, "main.js")

    _rename_pad(temp_repo, mock_ingestor, "u")

    assert "module.exports = { padLeft };" in (temp_repo / "u.js").read_text()
    assert (temp_repo / "main.js").read_text() == (
        'const U = require("./u");\nconst { padLeft } = U;\n'
        'const { padLeft: p } = require("./u");\n'
        'console.log(padLeft("y") + p("z"));\n'
    )
    assert _node(temp_repo, "main.js") == before


@pytest.mark.parametrize(
    "files",
    [
        pytest.param(_ESM, id="shorthand-object"),
        pytest.param(
            {
                "package.json": '{"type": "module"}\n',
                "u.js": 'export function pad(s) { return " " + s; }\n',
                "main.js": (
                    'import * as U from "./u.js";\nconst { pad } = U;\n'
                    'console.log(pad("y"));\n'
                ),
            },
            id="namespace-destructure",
        ),
    ],
)
def test_the_rename_passes_its_postcondition(
    temp_repo: Path, files: dict[str, str]
) -> None:
    # Through the re-index check `cgr rename` runs: `{ pad: padLeft }` links
    # its value as `{ pad }` did, and `padLeft` read out of `U` binds as
    # `pad` did, so no site is lost and nothing is rolled back.
    root = temp_repo / PROJECT
    store, updater = _real_project(root, files)

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.u.pad",
        "padLeft",
        reingest=updater.reingest,
    )

    assert report.applied, report.message
    assert report.verdict is not None
    assert report.verdict.ok, report.verdict.failures


@needs_node
def test_a_parameter_shadowing_a_destructured_name_keeps_its_calls(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Negative: inside `run(pad)` the name `pad` is the parameter, not the
    # module's destructured `pad`, so its call is the caller's function and
    # keeps its name while the module-level use is renamed.
    files = {
        "package.json": '{"type": "module"}\n',
        "u.js": 'export function pad(s) { return " " + s; }\n',
        "main.js": (
            'import * as U from "./u.js";\nconst { pad } = U;\n'
            'function run(pad) { return pad("x"); }\n'
            'console.log(run((s) => "caller:" + s) + pad("y"));\n'
        ),
    }
    for rel, text in files.items():
        _write(temp_repo, rel, text)
    before = _node(temp_repo, "main.js")

    _rename_pad(temp_repo, mock_ingestor, "u")

    assert (temp_repo / "main.js").read_text() == (
        'import * as U from "./u.js";\nconst { padLeft } = U;\n'
        'function run(pad) { return pad("x"); }\n'
        'console.log(run((s) => "caller:" + s) + padLeft("y"));\n'
    )
    assert _node(temp_repo, "main.js") == before
