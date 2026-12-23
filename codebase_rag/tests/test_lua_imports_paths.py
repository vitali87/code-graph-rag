from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import create_and_run_updater


@pytest.mark.parametrize(
    "req,expect_key,expect_target",
    [
        ("local u = require('./utils')", "u", "utils"),
        ("local u = require './utils'", "u", "utils"),
        ("local json = require('json')", "json", "json"),
        ("local mod = require('pkg.mod')", "mod", "pkg.mod"),
        ("local a = require('../lib/alpha')", "a", "lib.alpha"),
    ],
)  # type: ignore
def test_lua_imports_paths(
    temp_repo: Path,
    req: str,
    expect_key: str,
    expect_target: str,
    mock_ingestor: MagicMock,
) -> None:
    """Import mapping for relative and dotted require paths."""
    project = temp_repo / "lua_imports_paths_test"
    (project / "lib").mkdir(parents=True)
    (project / "lib" / "alpha.lua").write_text(encoding="utf-8", data="return {}\n")
    (project / "utils.lua").write_text(
        encoding="utf-8",
        data="local M = {}\nfunction M.func() return 1 end\nreturn M\n",
    )
    (project / "main.lua").write_text(
        encoding="utf-8",
        data=f"""
{req}
return 0
""",
    )

    updater = create_and_run_updater(project, mock_ingestor)

    module_qn = f"{project.name}.main"
    import_map = updater.factory.import_processor.import_mapping.get(module_qn, {})

    assert expect_key in import_map, import_map
    target = import_map[expect_key]
    if expect_target == "utils":
        assert target.endswith("utils"), target
    elif expect_target == "lib.alpha":
        assert target.endswith("lib.alpha"), target
    else:
        assert target.startswith(expect_target), target

    rels = cast(MagicMock, mock_ingestor.ensure_relationship_batch).call_args_list
    imports = [c for c in rels if c.args[1] == "IMPORTS"]
    assert any(module_qn in c.args[0][2] for c in imports), imports


@pytest.mark.parametrize("root", ["", "src", "lua", "lib"])
def test_lua_require_module_and_package(
    temp_repo: Path, mock_ingestor: MagicMock, root: str
) -> None:
    project = temp_repo / "plugin"
    app = project / root / "app"
    (app / "fmt").mkdir(parents=True)
    for name in ("util", "other"):
        (app / f"{name}.lua").write_text(
            f"local {name} = {{}}\nfunction {name}.printout(s) return s end\nreturn {name}\n",
            encoding="utf-8",
        )
    (app / "fmt" / "init.lua").write_text(
        "local fmt = {}\nfunction fmt.pad(s) return s end\nreturn fmt\n",
        encoding="utf-8",
    )
    (app / "main.lua").write_text(
        'local util = require("app.util")\nlocal fmt = require("app.fmt")\n'
        'function run() util.printout(fmt.pad("hello")) end\n',
        encoding="utf-8",
    )
    updater = create_and_run_updater(project, mock_ingestor)
    prefix = ".".join(app.relative_to(temp_repo).parts)
    imports = updater.factory.import_processor.import_mapping[f"{prefix}.main"]
    assert imports["util"] == f"{prefix}.util"
    assert imports["fmt"] == f"{prefix}.fmt.init"
    calls = {
        (call.args[2][2], call.kwargs["properties"]["resolution"])
        for call in mock_ingestor.ensure_relationship_batch.call_args_list
        if call.args[1] == "CALLS" and call.args[0][2] == f"{prefix}.main.run"
    }
    assert calls == {
        (f"{prefix}.util.util.printout", "exact"),
        (f"{prefix}.fmt.init.fmt.pad", "exact"),
    }


def test_lua_require_ambiguous_roots(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "plugin"
    for root in ("lua", "src"):
        (project / root).mkdir(parents=True)
        (project / root / "util.lua").write_text("return {}\n", encoding="utf-8")
    (project / "main.lua").write_text('local u = require("util")\n', encoding="utf-8")
    updater = create_and_run_updater(project, mock_ingestor)
    imports = updater.factory.import_processor.import_mapping["plugin.main"]
    assert imports["u"] == "util"
