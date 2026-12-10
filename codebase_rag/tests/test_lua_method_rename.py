"""Regression tests for Lua colon methods and table functions in rename and resolve (#3065)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import graph_query
from codebase_rag.editing.patcher import Patcher, PatcherError
from codebase_rag.editing.rename import RenameRefused, rename
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PROJECT = "luaoop"

ACCOUNT_LUA = """local Account = {}
Account.__index = Account

function Account.new(balance)
  local self = setmetatable({}, Account)
  self.balance = balance
  return self
end

function Account:deposit(v)
  self.balance = self.balance + v
  return self:fmt()
end

function Account:fmt()
  return tostring(self.balance)
end

return Account
"""

MAIN_LUA = """local Account = require("lib.account")
local a = Account.new(10)
print(a:deposit(5))
print(Account.deposit(a, 2))
"""


def _index_lua(temp_repo: Path) -> tuple[Path, _StatefulIngestor, GraphUpdater]:
    root = temp_repo / PROJECT
    (root / "lib").mkdir(parents=True)
    (root / "lib/account.lua").write_text(ACCOUNT_LUA, encoding="utf-8")
    (root / "main.lua").write_text(MAIN_LUA, encoding="utf-8")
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


def test_lua_colon_method_resolves_by_bare_name_and_qualified_colon_name(
    temp_repo: Path,
) -> None:
    _root, store, _updater = _index_lua(temp_repo)

    by_bare = graph_query.resolve(store.fetch_all, PROJECT, "deposit")
    assert [r["qualified_name"] for r in by_bare] == [
        f"{PROJECT}.lib.account.Account:deposit"
    ]

    by_colon = graph_query.resolve(store.fetch_all, PROJECT, "Account:deposit")
    assert [r["qualified_name"] for r in by_colon] == [
        f"{PROJECT}.lib.account.Account:deposit"
    ]


def test_lua_colon_method_and_table_function_rename_with_contract(
    temp_repo: Path,
) -> None:
    root, store, updater = _index_lua(temp_repo)

    # Colon method: Account:fmt -> format (internal self:fmt() call site)
    fmt_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.account.Account:fmt",
        "format",
        reingest=updater.reingest,
    )
    assert fmt_report.applied, fmt_report.message
    assert fmt_report.verdict is not None
    assert fmt_report.verdict.ok
    account_text = (root / "lib/account.lua").read_text(encoding="utf-8")
    assert "function Account:format()" in account_text
    assert "return self:format()" in account_text

    # Colon method called via both colon (`a:deposit`) and dot (`Account.deposit`)
    dep_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.account.Account:deposit",
        "credit",
        reingest=updater.reingest,
    )
    assert dep_report.applied, dep_report.message
    assert dep_report.verdict is not None
    assert dep_report.verdict.ok
    assert "function Account:credit(v)" in (root / "lib/account.lua").read_text(
        encoding="utf-8"
    )
    main_text = (root / "main.lua").read_text(encoding="utf-8")
    assert "print(a:credit(5))" in main_text
    assert "print(Account.credit(a, 2))" in main_text

    # Table function: Account.new -> create
    new_report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.lib.account.Account.new",
        "create",
        reingest=updater.reingest,
    )
    assert new_report.applied, new_report.message
    assert new_report.verdict is not None
    assert new_report.verdict.ok
    assert "function Account.create(balance)" in (root / "lib/account.lua").read_text(
        encoding="utf-8"
    )
    assert "local a = Account.create(10)" in (root / "main.lua").read_text(
        encoding="utf-8"
    )


def test_stage_patcher_error_raises_rename_refused_not_crash(temp_repo: Path) -> None:
    root, store, _updater = _index_lua(temp_repo)

    with (
        patch.object(
            Patcher,
            "replace_identifier_at",
            side_effect=PatcherError("simulated span mismatch"),
        ),
        pytest.raises(RenameRefused, match="simulated span mismatch"),
    ):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.account.Account:fmt",
            "format",
            dry_run=True,
        )


def test_lua_colon_method_rename_refuses_uncovered_dot_read_reference(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    (root / "lib").mkdir(parents=True)
    account_src = ACCOUNT_LUA.replace(
        "return Account\n",
        "local f = Account.fmt\nreturn Account\n",
    )
    (root / "lib/account.lua").write_text(account_src, encoding="utf-8")
    (root / "main.lua").write_text(MAIN_LUA, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)

    with pytest.raises(RenameRefused, match="account.lua"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.lib.account.Account:fmt",
            "format",
            dry_run=False,
        )
    assert (root / "lib/account.lua").read_text(encoding="utf-8") == account_src


def test_lua_plain_function_and_stdlib_member_reads_are_not_blocked(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    (root / "util.lua").write_text(
        "local builtin = string.format\n"
        "local function format(x)\n"
        '  return builtin("%s", x)\n'
        "end\n"
        "return format(1)\n",
        encoding="utf-8",
    )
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

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.util.format",
        "render",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    text = (root / "util.lua").read_text(encoding="utf-8")
    assert "local builtin = string.format" in text
    assert "local function render(x)" in text
    assert "return render(1)" in text


def test_lua_shadowed_stdlib_receiver_refuses_uncovered_dot_read(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    src = (
        "local string = {}\n"
        'function string.fmt() return "ok" end\n'
        "local f = string.fmt\n"
        "return string\n"
    )
    (root / "custom.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)

    with pytest.raises(RenameRefused, match="custom.lua"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.custom.string.fmt",
            "render",
            dry_run=False,
        )
    assert (root / "custom.lua").read_text(encoding="utf-8") == src


def test_lua_unshadowed_stdlib_read_does_not_block_table_method_rename(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    (root / "account.lua").write_text(
        "local Account = {}\n"
        "local builtin = string.format\n"
        'function Account:format() return builtin("%s", "ok") end\n'
        "return Account\n",
        encoding="utf-8",
    )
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

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.account.Account:format",
        "render",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    text = (root / "account.lua").read_text(encoding="utf-8")
    assert "local builtin = string.format" in text
    assert "function Account:render()" in text


def test_lua_param_shadowing_stdlib_receiver_refuses_dot_read(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    src = (
        "local Account = {}\n"
        'function Account:format() return "ok" end\n'
        "local function grab(string)\n"
        "  return string.format\n"
        "end\n"
        "return Account\n"
    )
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)

    with pytest.raises(RenameRefused, match="account.lua"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.account.Account:format",
            "render",
            dry_run=False,
        )
    assert (root / "account.lua").read_text(encoding="utf-8") == src


@pytest.mark.parametrize(
    "shadow_stmt",
    [
        "local string = Account\n",
        "local function bind() string = Account end\n",
        "repeat local string = Account until string.format\n",
    ],
)
def test_lua_local_or_global_rebind_of_stdlib_receiver_refuses_dot_read(
    temp_repo: Path, shadow_stmt: str
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    src = (
        "local Account = {}\n"
        'function Account:format() return "ok" end\n'
        f"{shadow_stmt}"
        "local f = string.format\n"
        "return Account\n"
    )
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)

    with pytest.raises(RenameRefused, match="account.lua"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.account.Account:format",
            "render",
            dry_run=False,
        )
    assert (root / "account.lua").read_text(encoding="utf-8") == src


def test_lua_later_or_block_scoped_local_shadow_does_not_block_earlier_stdlib_read(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    (root / "account.lua").write_text(
        "local Account = {}\n"
        "local builtin = string.format\n"
        'function Account:format() return builtin("%s", "ok") end\n'
        "do\n"
        "  local string = {}\n"
        "  local _ = string\n"
        "end\n"
        "local after = string.format\n"
        "local string = {}\n"
        "return Account, after, string\n",
        encoding="utf-8",
    )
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

    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.account.Account:format",
        "render",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    text = (root / "account.lua").read_text(encoding="utf-8")
    assert "local builtin = string.format" in text
    assert "local after = string.format" in text
    assert "function Account:render()" in text


def test_lua_global_env_table_dot_read_refuses_while_global_env_stdlib_passes(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    root.mkdir(parents=True)
    src = (
        "Account = {}\n"
        'function Account:format() return "ok" end\n'
        "local f = _G.Account.format\n"
        "return Account, f\n"
    )
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)

    with pytest.raises(RenameRefused, match="account.lua"):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.account.Account:format",
            "render",
            dry_run=False,
        )
    assert (root / "account.lua").read_text(encoding="utf-8") == src

    # `_G.string.format` still resolves to stdlib even when a local `string` exists.
    safe_src = (
        "Account = {}\n"
        "local string = {}\n"
        "local builtin = _G.string.format\n"
        'function Account:format() return builtin("%s", "ok") end\n'
        "return Account, string\n"
    )
    (root / "account.lua").write_text(safe_src, encoding="utf-8")
    store2 = _StatefulIngestor()
    updater2 = GraphUpdater(
        ingestor=store2,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    )
    updater2.run(force=True)
    report = rename(
        root,
        store2.fetch_all,
        PROJECT,
        f"{PROJECT}.account.Account:format",
        "render",
        reingest=updater2.reingest,
    )
    assert report.applied, report.message
    assert "local builtin = _G.string.format" in (root / "account.lua").read_text(
        encoding="utf-8"
    )


def test_lua_global_env_stdlib_write_retains_refusal_evidence(tmp_path: Path) -> None:
    src = (
        "local Account = {}\n"
        'function Account:format() return "ok" end\n'
        "_G.string = Account\n"
        "local f = _G.string.format\n"
        "return Account, f\n"
    )
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    with pytest.raises(RenameRefused):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.account.Account:format",
            "render",
            dry_run=False,
        )
    assert (root / "account.lua").read_text(encoding="utf-8") == src


def test_lua_colon_method_with_nested_same_named_function_renames_outer_method(
    tmp_path: Path,
) -> None:
    src = (
        "local Account = {}\n"
        "function Account:fmt()\n"
        '  local function fmt() return "nested" end\n'
        "  return fmt()\n"
        "end\n"
        "return Account\n"
    )
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.account.Account:fmt",
        "render",
    )
    assert report.applied, report.message
    updated = (root / "account.lua").read_text(encoding="utf-8")
    assert "function Account:render()" in updated
    assert '  local function fmt() return "nested" end' in updated


def test_lua_local_g_parameter_write_does_not_block_stdlib_exemption(
    tmp_path: Path,
) -> None:
    src = (
        "local Account = {}\n"
        "local function build(_G) _G.string = {} end\n"
        "local builtin = string.format\n"
        'function Account:format() return builtin("%s", "ok") end\n'
        "return Account, build\n"
    )
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "account.lua").write_text(src, encoding="utf-8")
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
    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.account.Account:format",
        "render",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    updated = (root / "account.lua").read_text(encoding="utf-8")
    assert "function Account:render()" in updated
    assert "local builtin = string.format" in updated


def test_lua_local_g_alias_of_global_env_retains_refusal_evidence(
    tmp_path: Path,
) -> None:
    src = (
        "local _G = _G\n"
        "local Account = {}\n"
        'function Account:format() return "ok" end\n'
        "_G.string = Account\n"
        "local f = string.format\n"
        "return Account, f\n"
    )
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    with pytest.raises(RenameRefused):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.account.Account:format",
            "render",
            dry_run=False,
        )
    assert (root / "account.lua").read_text(encoding="utf-8") == src


def test_lua_inner_shadowed_g_assignment_does_not_invalidate_outer_fresh_table(
    tmp_path: Path,
) -> None:
    src = (
        "local _G = {}\n"
        "local function reset(_G) _G = {} end\n"
        "_G.string = {}\n"
        "local Account = {}\n"
        "local builtin = string.format\n"
        'function Account:format() return builtin("%s", "ok") end\n'
        "return Account, reset\n"
    )
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "account.lua").write_text(src, encoding="utf-8")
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
    report = rename(
        root,
        store.fetch_all,
        PROJECT,
        f"{PROJECT}.account.Account:format",
        "render",
        reingest=updater.reingest,
    )
    assert report.applied, report.message
    updated = (root / "account.lua").read_text(encoding="utf-8")
    assert "function Account:render()" in updated
    assert "local builtin = string.format" in updated


def test_lua_reassigned_outer_local_g_retains_refusal_evidence(
    tmp_path: Path,
) -> None:
    src = (
        "local env = _G\n"
        "local _G = {}\n"
        "local function leak() _G = env end\n"
        "leak()\n"
        "local Account = {}\n"
        'function Account:format() return "ok" end\n'
        "_G.string = Account\n"
        "local f = string.format\n"
        "return Account, f\n"
    )
    root = tmp_path / PROJECT
    root.mkdir()
    (root / "account.lua").write_text(src, encoding="utf-8")
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
    ).run(force=True)
    with pytest.raises(RenameRefused):
        rename(
            root,
            store.fetch_all,
            PROJECT,
            f"{PROJECT}.account.Account:format",
            "render",
            dry_run=False,
        )
    assert (root / "account.lua").read_text(encoding="utf-8") == src
