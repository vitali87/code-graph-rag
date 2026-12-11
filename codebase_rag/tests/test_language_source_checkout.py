"""`cgr language` grammar commands only ever touch a code-graph-rag source checkout."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner
from loguru import logger
from typer.testing import CliRunner as TyperCliRunner

from codebase_rag import constants as cs
from codebase_rag.cli import app
from codebase_rag.language_spec import LanguageSpec
from codebase_rag.tools import language
from codebase_rag.tools.language import cli

LANG = "mylang"
GRAMMAR_PATH = f"grammars/tree-sitter-{LANG}"
EMPTY_SPECS = "LANGUAGE_SPECS = {\n}\n"
UNPATCHABLE_SPECS = "LANGUAGE_SPECS = dict()\n"
REFUSAL_MARKER = "source checkout"
_THIS_CHECKOUT = Path(language.__file__).resolve().parents[2]


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in cs.GIT_LOCATION_ENV_VARS}
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
    ).stdout


def _commit_all(repo: Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")


@pytest.fixture(autouse=True)
def _offline_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    empty_config = tmp_path / "gitconfig"
    empty_config.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "cgr-test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "cgr-test@example.com")


@pytest.fixture
def error_logs() -> Iterator[list[str]]:
    records: list[str] = []
    sink_id = logger.add(lambda m: records.append(m.record["message"]), level="ERROR")
    yield records
    logger.remove(sink_id)


@pytest.fixture
def grammar_url(tmp_path: Path) -> str:
    repo = tmp_path / "remote" / "github.com" / "tree-sitter" / f"tree-sitter-{LANG}"
    (repo / "src").mkdir(parents=True)
    (repo / "tree-sitter.json").write_text(
        json.dumps({"grammars": [{"name": LANG, "file-types": ["ml"]}]}),
        encoding="utf-8",
    )
    (repo / "src" / "node-types.json").write_text(
        json.dumps(
            [
                {
                    "type": "declaration",
                    "subtypes": [
                        {"type": "function_declaration"},
                        {"type": "class_declaration"},
                        {"type": "call_expression"},
                    ],
                },
                {"type": "source_file", "root": True},
            ]
        ),
        encoding="utf-8",
    )
    _commit_all(repo)
    return repo.as_uri()


def _make_checkout(
    base: Path,
    monkeypatch: pytest.MonkeyPatch,
    specs: str = EMPTY_SPECS,
    *,
    project_name: str = "code-graph-rag",
    tracked_gitmodules: bool = True,
) -> Path:
    root = base / "code-graph-rag"
    (root / "codebase_rag").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{project_name}"\n', encoding="utf-8"
    )
    (root / "codebase_rag" / "language_spec.py").write_text(specs, encoding="utf-8")
    if tracked_gitmodules:
        (root / ".gitmodules").write_text("", encoding="utf-8")
    _commit_all(root)
    monkeypatch.setattr(
        language, "_package_dir", lambda: root / "codebase_rag", raising=False
    )
    return root


def _spec(name: str) -> LanguageSpec:
    return LanguageSpec(
        language=name,
        file_extensions=(f".{name}",),
        function_node_types=("function_definition",),
        class_node_types=("class_definition",),
        module_node_types=("module",),
    )


def _modules(repo: Path, path: str) -> Path:
    return repo / _git(repo, "rev-parse", "--git-path", f"modules/{path}").strip()


def test_installed_package_and_other_projects_refuse_mutating_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    grammar_url: str,
    error_logs: list[str],
) -> None:
    if (_THIS_CHECKOUT / ".git").exists():
        assert language._source_checkout_root() == _THIS_CHECKOUT

    package = tmp_path / "site-packages" / "codebase_rag"
    package.mkdir(parents=True)
    (package / "language_spec.py").write_text(EMPTY_SPECS, encoding="utf-8")
    monkeypatch.setattr(language, "_package_dir", lambda: package, raising=False)

    user_repo = tmp_path / "myproject"
    user_repo.mkdir()
    (user_repo / "app.py").write_text("print(1)\n", encoding="utf-8")
    _commit_all(user_repo)
    monkeypatch.chdir(user_repo)

    # add-grammar, remove-language, cleanup-orphaned-modules all refuse without touching user_repo; list-languages works.
    res = TyperCliRunner().invoke(
        app,
        ["language", "add-grammar", LANG, "--grammar-url", grammar_url],
        prog_name="cgr",
    )
    assert (
        res.exit_code == 1
        and res.output.count(REFUSAL_MARKER) == 1
        and error_logs == []
    )
    assert (
        _git(user_repo, "status", "--porcelain") == ""
        and not (user_repo / "grammars").exists()
    )

    res_rm = TyperCliRunner().invoke(
        app, ["language", "remove-language", "python"], prog_name="cgr"
    )
    assert res_rm.exit_code == 1 and REFUSAL_MARKER in res_rm.output
    assert (package / "language_spec.py").read_text(encoding="utf-8") == EMPTY_SPECS

    orphan = user_repo / ".git" / "modules" / "grammars" / "tree-sitter-x"
    orphan.mkdir(parents=True)
    res_cl = CliRunner().invoke(cli, ["cleanup-orphaned-modules"])
    assert res_cl.exit_code == 1 and REFUSAL_MARKER in res_cl.output and orphan.is_dir()

    res_ls = CliRunner().invoke(cli, ["list-languages"])
    assert res_ls.exit_code == 0 and "Supported Languages" in res_ls.output

    # Outside any git repo refuses cleanly; vendored package in another project also refuses.
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    res_plain = CliRunner().invoke(
        cli, ["add-grammar", LANG, "--grammar-url", grammar_url]
    )
    assert (
        res_plain.exit_code == 1
        and isinstance(res_plain.exception, SystemExit)
        and list(plain.iterdir()) == []
    )

    other = _make_checkout(tmp_path / "other", monkeypatch, project_name="someone-else")
    monkeypatch.chdir(other)
    res_other = CliRunner().invoke(
        cli, ["add-grammar", LANG, "--grammar-url", grammar_url]
    )
    assert (
        res_other.exit_code == 1
        and REFUSAL_MARKER in res_other.output
        and _git(other, "status", "--porcelain") == ""
    )


def test_source_checkout_add_remove_git_env_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    grammar_url: str,
    error_logs: list[str],
) -> None:
    user_repo = tmp_path / "user"
    user_repo.mkdir()
    (user_repo / "a.py").write_text("1\n", encoding="utf-8")
    _commit_all(user_repo)

    # Checkout found from package even when cwd & exported GIT_DIR/GIT_WORK_TREE point elsewhere; GIT_AUTHOR_NAME kept.
    root = _make_checkout(tmp_path / "ok", monkeypatch)
    monkeypatch.chdir(user_repo)
    with monkeypatch.context() as mp:
        mp.setenv("GIT_DIR", str(user_repo / ".git"))
        mp.setenv("GIT_WORK_TREE", str(user_repo))
        mp.setenv("GIT_INDEX_FILE", str(user_repo / ".git" / "index"))
        res = CliRunner().invoke(
            cli, ["add-grammar", LANG, "--grammar-url", grammar_url]
        )
    assert res.exit_code == 0, res.output
    assert _git(user_repo, "status", "--porcelain") == ""
    status = _git(root, "status", "--porcelain").splitlines()
    assert f"A  {GRAMMAR_PATH}" in status and "M  .gitmodules" in status
    spec_text = (root / "codebase_rag" / "language_spec.py").read_text(encoding="utf-8")
    assert f'"{LANG}": LanguageSpec(' in spec_text and "'.ml'" in spec_text

    with monkeypatch.context() as mp:
        mp.setenv("GIT_AUTHOR_NAME", "Hook Author")
        assert language._run_git(root, "var", "GIT_AUTHOR_IDENT").stdout.startswith(
            "Hook Author "
        )

    # remove-language --keep-submodule removes spec entry.
    monkeypatch.chdir(root)
    monkeypatch.setattr(language, "LANGUAGE_SPECS", {LANG: _spec(LANG)})
    res_rm = CliRunner().invoke(cli, ["remove-language", LANG, "--keep-submodule"])
    assert res_rm.exit_code == 0 and f'"{LANG}"' not in (
        root / "codebase_rag" / "language_spec.py"
    ).read_text(encoding="utf-8")

    # Config failure rolls back newly added submodule (with or without tracked .gitmodules), but keeps pre-existing submodule.
    for tracked in (True, False):
        error_logs.clear()
        r = _make_checkout(
            tmp_path / f"rb_{tracked}",
            monkeypatch,
            UNPATCHABLE_SPECS,
            tracked_gitmodules=tracked,
        )
        monkeypatch.chdir(r)
        res = CliRunner().invoke(
            cli, ["add-grammar", LANG, "--grammar-url", grammar_url]
        )
        assert (
            res.exit_code == 1
            and res.output.count("Could not find LANGUAGE_SPECS") == 1
            and error_logs == []
        )
        assert _git(r, "status", "--porcelain") == "" and not (r / "grammars").exists()
        assert not (r / ".git" / "modules" / GRAMMAR_PATH).exists()

    r_keep = _make_checkout(tmp_path / "rb_keep", monkeypatch, UNPATCHABLE_SPECS)
    _git(r_keep, "submodule", "add", "-q", grammar_url, GRAMMAR_PATH)
    _git(r_keep, "commit", "-q", "-m", "grammar")
    monkeypatch.chdir(r_keep)
    assert (
        CliRunner()
        .invoke(cli, ["add-grammar", LANG, "--grammar-url", grammar_url])
        .exit_code
        == 1
    )
    assert (r_keep / GRAMMAR_PATH / "tree-sitter.json").is_file() and _git(
        r_keep, "status", "--porcelain"
    ) == ""

    # Failed https clone & existing non-git directory exit cleanly without destroying user files.
    r_err = _make_checkout(tmp_path / "err", monkeypatch)
    monkeypatch.chdir(r_err)
    error_logs.clear()
    res_clone = CliRunner().invoke(cli, ["add-grammar", LANG])
    assert (
        res_clone.exit_code == 1
        and isinstance(res_clone.exception, SystemExit)
        and error_logs == []
    )
    assert (
        res_clone.output.count("transport 'https' not allowed") == 1
        and not (r_err / "grammars").exists()
    )

    squatter = r_err / GRAMMAR_PATH / "notes.txt"
    squatter.parent.mkdir(parents=True)
    squatter.write_text("mine\n", encoding="utf-8")
    res_sq = CliRunner().invoke(
        cli, ["add-grammar", LANG, "--grammar-url", grammar_url]
    )
    assert (
        res_sq.exit_code == 1
        and "already exists and is not a valid git repo" in res_sq.output
    )
    assert squatter.read_text(encoding="utf-8") == "mine\n"


def test_cleanup_and_grammar_ops_in_plain_worktree_and_submodule_checkouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grammar_url: str
) -> None:
    # Plain checkout removes only orphaned modules.
    plain = _make_checkout(tmp_path / "plain", monkeypatch)
    _git(plain, "submodule", "add", "-q", grammar_url, GRAMMAR_PATH)
    _git(plain, "commit", "-q", "-m", "grammar")
    orphan = plain / ".git" / "modules" / "grammars" / "tree-sitter-orphan"
    orphan.mkdir(parents=True)
    res = CliRunner().invoke(cli, ["cleanup-orphaned-modules"], input="y\n")
    assert (
        res.exit_code == 0
        and not orphan.exists()
        and (plain / ".git" / "modules" / GRAMMAR_PATH).is_dir()
    )

    # Linked worktree: cleanup removes worktree orphan, ignores main's tracked grammar, rollback & remove clean worktree git dir.
    main_wt = _make_checkout(tmp_path / "wt", monkeypatch)
    _git(main_wt, "submodule", "add", "-q", grammar_url, GRAMMAR_PATH)
    _git(main_wt, "commit", "-q", "-m", "grammar")
    worktree = tmp_path / "wt" / "linked"
    _git(main_wt, "worktree", "add", "-q", "-b", "linked", str(worktree))
    # Remove submodule from worktree branch so main's grammar is not in worktree .gitmodules.
    _git(worktree, "rm", "-q", GRAMMAR_PATH)
    _git(worktree, "commit", "-q", "-m", "drop")
    monkeypatch.setattr(
        language, "_package_dir", lambda: worktree / "codebase_rag", raising=False
    )
    wt_orphan = _modules(worktree, "grammars/tree-sitter-orphan")
    wt_orphan.mkdir(parents=True)
    (wt_orphan / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    res_wt = CliRunner().invoke(cli, ["cleanup-orphaned-modules"], input="y\n")
    assert (
        res_wt.exit_code == 0
        and not wt_orphan.exists()
        and _modules(main_wt, GRAMMAR_PATH).is_dir()
    )

    (worktree / "codebase_rag" / "language_spec.py").write_text(
        UNPATCHABLE_SPECS, encoding="utf-8"
    )
    monkeypatch.chdir(worktree)
    assert (
        CliRunner()
        .invoke(cli, ["add-grammar", LANG, "--grammar-url", grammar_url])
        .exit_code
        == 1
    )
    assert not _modules(worktree, GRAMMAR_PATH).exists()

    (worktree / "codebase_rag" / "language_spec.py").write_text(
        f'LANGUAGE_SPECS = {{\n    "{LANG}": LanguageSpec(language="{LANG}"),\n}}\n',
        encoding="utf-8",
    )
    _git(worktree, "submodule", "add", "-q", grammar_url, GRAMMAR_PATH)
    _git(worktree, "commit", "-q", "-m", "add")
    monkeypatch.setattr(language, "LANGUAGE_SPECS", {LANG: _spec(LANG)})
    assert CliRunner().invoke(cli, ["remove-language", LANG]).exit_code == 0
    assert (
        not _modules(worktree, GRAMMAR_PATH).exists()
        and not (worktree / GRAMMAR_PATH).exists()
    )

    # Checkout cloned as a submodule finds & removes its orphan under parent/.git/modules.
    source = _make_checkout(tmp_path / "sub_src", monkeypatch)
    parent = tmp_path / "parent"
    parent.mkdir()
    _git(parent, "init", "-q")
    _git(parent, "submodule", "add", "-q", source.as_uri(), "cgr")
    checkout = parent / "cgr"
    monkeypatch.setattr(
        language, "_package_dir", lambda: checkout / "codebase_rag", raising=False
    )
    sub_orphan = _modules(checkout, "grammars/tree-sitter-orphan")
    sub_orphan.mkdir(parents=True)
    assert (
        CliRunner().invoke(cli, ["cleanup-orphaned-modules"], input="y\n").exit_code
        == 0
    )
    assert not sub_orphan.exists()
