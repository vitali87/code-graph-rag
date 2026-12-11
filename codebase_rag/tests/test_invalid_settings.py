"""One invalid setting must not take every `cgr` command down with it (#2474)."""

import os
import subprocess
import sys
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from unittest.mock import patch

import click
import pytest
from dotenv import load_dotenv
from pydantic import ValidationError
from pydantic_settings import EnvSettingsSource
from typer.testing import CliRunner

from codebase_rag import cli, config
from codebase_rag import constants as cs

_CLI = "from codebase_rag.cli import app; app()"
_TIMEOUT_SECONDS = 120
_LIST_SETTINGS = (
    "SHELL_COMMAND_ALLOWLIST",
    "SHELL_READ_ONLY_COMMANDS",
    "SHELL_SAFE_GIT_SUBCOMMANDS",
    "SHELL_NONINTERACTIVE_READ_COMMANDS",
)
_VARIABLES = (
    *_LIST_SETTINGS,
    "MEMGRAPH_HOST",
    "MEMGRAPH_PORT",
    "MEMGRAPH_BATCH_SIZE",
    "CGR_SKIP_EMBEDDINGS",
    "CPP_FRONTEND",
    "GRAPH_BACKEND",
    "QDRANT_BATCH_SIZE",
    "CGR_INDEX_ENGINE",
)
_A_COMMAND = ("delete-project", "--name", "demo")
_NOT_JSON = '\'ls,cat\' is not a JSON list, such as ["ls", "cat"].'
_WINDOWS_VARIABLE_LIMIT = 32_767
_WINDOWS_REFUSAL = (
    f"the environment variable is longer than {_WINDOWS_VARIABLE_LIMIT} characters"
)
_TOO_LONG_FOR_WINDOWS = "[" * 100_000
_TOO_DEEP = "[" * 30_000
_NESTED_TOO_DEEPLY = (
    "'[[[[[[[[[[[[...[[[[[[[[[[[[[' is nested too deeply to read as a JSON "
    'list, such as ["ls", "cat"].'
)
_CLI_WITH_WINDOWS_LIMIT = f"""
import os
_store = os._Environ.__setitem__
def _refuse_like_windows(environ, key, value):
    if len(key) + 1 + len(value) > {_WINDOWS_VARIABLE_LIMIT}:
        raise ValueError({_WINDOWS_REFUSAL!r})
    _store(environ, key, value)
os._Environ.__setitem__ = _refuse_like_windows
{_CLI}
"""
_SCRATCH = (
    "CGR_TEST_DOTENV_FIRST",
    "CGR_TEST_DOTENV_REFUSED",
    "CGR_TEST_DOTENV_LAST",
    "CGR_TEST_DOTENV_BARE",
    "PYTHON_DOTENV_DISABLED",
)


def _cgr(
    cwd: Path,
    *args: str,
    env: dict[str, str] | None = None,
    dotenv: str | None = None,
    script: str = _CLI,
) -> subprocess.CompletedProcess[str]:
    if dotenv is not None:
        (cwd / ".env").write_text(f"{dotenv}\n", encoding="utf-8")
    elif (cwd / ".env").exists():
        (cwd / ".env").unlink()
    child_env = {k: v for k, v in os.environ.items() if k.upper() not in _VARIABLES}
    child_env.update(env or {})
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=cwd,
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_TIMEOUT_SECONDS,
        check=False,
    )


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def scratch_environ(clean_env: Path) -> Iterator[Path]:
    with patch.dict(os.environ):
        for name in _SCRATCH:
            os.environ.pop(name, None)
        yield clean_env


@pytest.fixture
def windows_sized_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    store = type(os.environ).__setitem__

    def refuse_like_windows(
        environ: MutableMapping[str, str], key: str, value: str
    ) -> None:
        if len(key) + 1 + len(value) > _WINDOWS_VARIABLE_LIMIT:
            raise ValueError(_WINDOWS_REFUSAL)
        store(environ, key, value)

    monkeypatch.setattr(type(os.environ), "__setitem__", refuse_like_windows)


def _write_dotenv(directory: Path, *lines: str) -> Path:
    path = directory / ".env"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def test_cli_starts_for_meta_flags_and_reports_invalid_settings(
    tmp_path: Path,
) -> None:
    version = _cgr(tmp_path, "--version", dotenv="MEMGRAPH_PORT=76 87")
    assert version.returncode == 0, version.stderr
    assert "code-graph-rag version" in version.stdout

    usage = _cgr(tmp_path, "--help", env={"MEMGRAPH_PORT": "abc"})
    assert usage.returncode == 0, usage.stderr
    assert "Usage" in usage.stdout

    cmd = _cgr(tmp_path, *_A_COMMAND, dotenv="MEMGRAPH_PORT=76 87")
    assert cmd.returncode == 2
    assert cmd.stderr.strip() == (
        "Error: Invalid value for MEMGRAPH_PORT in ./.env: "
        "'76 87' is not a valid integer."
    )
    assert "Traceback" not in cmd.stdout + cmd.stderr

    # Exported value wins over .env and is traced to the environment.
    env_wins = _cgr(
        tmp_path,
        *_A_COMMAND,
        env={"MEMGRAPH_PORT": "abc"},
        dotenv="MEMGRAPH_PORT=76 87",
    )
    assert env_wins.returncode == 2
    assert env_wins.stderr.strip() == (
        "Error: Invalid value for MEMGRAPH_PORT in the environment: "
        "'abc' is not a valid integer."
    )

    multi = _cgr(
        tmp_path,
        *_A_COMMAND,
        env={"MEMGRAPH_PORT": "abc", "CGR_SKIP_EMBEDDINGS": "maybe"},
    )
    assert multi.returncode == 2
    lines = multi.stderr.strip().splitlines()
    assert len(lines) == 2
    assert any("MEMGRAPH_PORT" in ln for ln in lines)
    assert any("CGR_SKIP_EMBEDDINGS" in ln for ln in lines)

    for env, expected in [
        (
            {"MEMGRAPH_BATCH_SIZE": "0"},
            "Error: Invalid value for MEMGRAPH_BATCH_SIZE in the environment: "
            "0 is not in the range x>=1.",
        ),
        (
            {"CGR_INDEX_ENGINE": "go=fortran"},
            "Error: Invalid value for CGR_INDEX_ENGINE in the environment: "
            "'fortran' is not an engine; use one of auto, python, rust.",
        ),
        (
            {"SHELL_COMMAND_ALLOWLIST": "ls,cat"},
            "Error: Invalid value for SHELL_COMMAND_ALLOWLIST in the environment: "
            f"{_NOT_JSON}",
        ),
    ]:
        res = _cgr(tmp_path, *_A_COMMAND, env=env)
        assert res.returncode == 2
        assert res.stderr.strip() == expected
        assert "Traceback" not in res.stdout + res.stderr

    # Deeply nested JSON list and OS-refused env length both allow --version/--help.
    for dotenv_val, expected_msg in [
        (
            f"SHELL_COMMAND_ALLOWLIST={_TOO_DEEP}",
            f"Error: Invalid value for SHELL_COMMAND_ALLOWLIST in ./.env: {_NESTED_TOO_DEEPLY}",
        ),
        (
            f"SHELL_COMMAND_ALLOWLIST={_TOO_LONG_FOR_WINDOWS}\nMEMGRAPH_PORT=7688",
            "Error: Invalid value for SHELL_COMMAND_ALLOWLIST in ./.env: "
            f"the operating system refused it ({_WINDOWS_REFUSAL}).",
        ),
    ]:
        v = _cgr(
            tmp_path, "--version", dotenv=dotenv_val, script=_CLI_WITH_WINDOWS_LIMIT
        )
        c = _cgr(
            tmp_path, *_A_COMMAND, dotenv=dotenv_val, script=_CLI_WITH_WINDOWS_LIMIT
        )
        assert v.returncode == 0, v.stderr
        assert c.returncode == 2, c.stderr
        assert c.stderr.strip() == expected_msg
        assert "Traceback" not in v.stdout + v.stderr + c.stdout + c.stderr


def test_merge_dotenv_semantics_and_os_refusals(
    scratch_environ: Path,
    windows_sized_environ: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Normal load.
    dotenv = _write_dotenv(
        scratch_environ, "CGR_TEST_DOTENV_FIRST=one", "CGR_TEST_DOTENV_LAST=two"
    )
    assert config.merge_dotenv(dotenv) == {}
    assert os.environ["CGR_TEST_DOTENV_FIRST"] == "one"
    assert os.environ["CGR_TEST_DOTENV_LAST"] == "two"

    # Existing exported var is not overridden and interpolation reads it; matches load_dotenv.
    for disabled in (None, "true"):
        for k in _SCRATCH:
            os.environ.pop(k, None)
        if disabled is not None:
            monkeypatch.setenv("PYTHON_DOTENV_DISABLED", disabled)
        monkeypatch.setenv("CGR_TEST_DOTENV_FIRST", "exported")
        dotenv = _write_dotenv(
            scratch_environ,
            "CGR_TEST_DOTENV_FIRST=from-file",
            'CGR_TEST_DOTENV_LAST="quoted ${CGR_TEST_DOTENV_FIRST} caf\u00e9"',
            "CGR_TEST_DOTENV_BARE",
        )
        with patch.dict(os.environ):
            load_dotenv(dotenv)
            expected = dict(os.environ)
        config.merge_dotenv(dotenv)
        assert dict(os.environ) == expected
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)

    # Windows length refusal and universal NUL byte refusal keep surrounding variables.
    for k in _SCRATCH:
        os.environ.pop(k, None)
    long_dotenv = _write_dotenv(
        scratch_environ,
        "CGR_TEST_DOTENV_FIRST=one",
        f"CGR_TEST_DOTENV_REFUSED={'x' * _WINDOWS_VARIABLE_LIMIT}",
        "CGR_TEST_DOTENV_LAST=two",
    )
    refused = config.merge_dotenv(long_dotenv)
    assert refused == {
        "CGR_TEST_DOTENV_REFUSED": (
            "Invalid value for CGR_TEST_DOTENV_REFUSED in ./.env: "
            f"the operating system refused it ({_WINDOWS_REFUSAL})."
        )
    }
    assert "CGR_TEST_DOTENV_REFUSED" not in os.environ
    assert (
        os.environ["CGR_TEST_DOTENV_FIRST"],
        os.environ["CGR_TEST_DOTENV_LAST"],
    ) == ("one", "two")

    for k in _SCRATCH:
        os.environ.pop(k, None)
    nul_dotenv = _write_dotenv(
        scratch_environ,
        "CGR_TEST_DOTENV_FIRST=one",
        "CGR_TEST_DOTENV_REFUSED=a\x00b",
        "CGR_TEST_DOTENV_LAST=two",
    )
    refused_nul = config.merge_dotenv(nul_dotenv)
    assert list(refused_nul) == ["CGR_TEST_DOTENV_REFUSED"]
    assert refused_nul["CGR_TEST_DOTENV_REFUSED"].startswith(
        "Invalid value for CGR_TEST_DOTENV_REFUSED in ./.env: "
        "the operating system refused it ("
    )
    assert "a\x00b" not in refused_nul["CGR_TEST_DOTENV_REFUSED"]
    assert "CGR_TEST_DOTENV_REFUSED" not in os.environ
    assert os.environ["CGR_TEST_DOTENV_LAST"] == "two"


def test_empty_host_values_use_default(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMGRAPH_HOST", "")
    assert config.AppConfig().MEMGRAPH_HOST == "localhost"

    monkeypatch.delenv("MEMGRAPH_HOST")
    (clean_env / ".env").write_text("MEMGRAPH_HOST=\n", encoding="utf-8")
    assert config.AppConfig().MEMGRAPH_HOST == "localhost"

    monkeypatch.setenv("MEMGRAPH_HOST", "db.internal")
    assert config.AppConfig().MEMGRAPH_HOST == "db.internal"


def test_load_settings_fallbacks_aliases_and_refusals(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMGRAPH_PORT", "7688")
    monkeypatch.setenv("MEMGRAPH_BATCH_SIZE", "1")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert errors == ()
    assert loaded.MEMGRAPH_PORT == 7688
    assert loaded.MEMGRAPH_BATCH_SIZE == 1

    # Partial invalid keeps other valid settings.
    monkeypatch.setenv("MEMGRAPH_PORT", "abc")
    monkeypatch.setenv("MEMGRAPH_HOST", "db.internal")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert loaded.MEMGRAPH_PORT == 7687
    assert loaded.MEMGRAPH_HOST == "db.internal"
    assert errors == (
        "Invalid value for MEMGRAPH_PORT in the environment: "
        "'abc' is not a valid integer.",
    )
    monkeypatch.delenv("MEMGRAPH_PORT")
    monkeypatch.delenv("MEMGRAPH_HOST")

    # Dotenv-only error traces to ./.env.
    (clean_env / ".env").write_text("MEMGRAPH_PORT=76 87\n", encoding="utf-8")
    _, errors = config.load_settings(frozenset(os.environ))
    assert errors == (
        "Invalid value for MEMGRAPH_PORT in ./.env: '76 87' is not a valid integer.",
    )
    (clean_env / ".env").unlink()

    # Alias variable named & reset.
    monkeypatch.setenv("CGR_SKIP_EMBEDDINGS", "maybe")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert loaded.SKIP_EMBEDDINGS is False
    assert errors == (
        "Invalid value for CGR_SKIP_EMBEDDINGS in the environment: "
        "'maybe' is not a valid boolean.",
    )
    monkeypatch.delenv("CGR_SKIP_EMBEDDINGS")

    # Every kind of validator refusal reads like a flag error.
    for name, value, problem in [
        ("CPP_FRONTEND", "bogus", "'bogus' is not one of 'treesitter', "),
        ("QDRANT_BATCH_SIZE", "0", "0 is not in the range x>0."),
        ("MEMGRAPH_BATCH_SIZE", "-3", "-3 is not in the range x>=1."),
        ("GRAPH_BACKEND", "bogus", "GRAPH_BACKEND must be one of "),
        ("CGR_INDEX_ENGINE", "go=fortran", "'fortran' is not an engine; "),
    ]:
        monkeypatch.setenv(name, value)
        _, errs = config.load_settings(frozenset(os.environ))
        monkeypatch.delenv(name)
        assert len(errs) == 1
        assert errs[0].startswith(f"Invalid value for {name} in the environment: ")
        assert problem in errs[0]


def test_os_refused_and_non_json_list_settings(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os_msg = (
        "Invalid value for SHELL_COMMAND_ALLOWLIST in ./.env: "
        f"the operating system refused it ({_WINDOWS_REFUSAL})."
    )
    default_allowlist = config.AppConfig.model_fields[
        "SHELL_COMMAND_ALLOWLIST"
    ].get_default(call_default_factory=True)

    # OS-refused reported once even when .env value is also invalid.
    _write_dotenv(
        clean_env,
        f"SHELL_COMMAND_ALLOWLIST={_TOO_LONG_FOR_WINDOWS}",
        "MEMGRAPH_HOST=db.internal",
    )
    loaded, errors = config.load_settings(
        frozenset(os.environ), {"SHELL_COMMAND_ALLOWLIST": os_msg}
    )
    assert errors == (os_msg,)
    assert loaded.MEMGRAPH_HOST == "db.internal"

    # OS-refused valid .env falls back to default and coexists with other validation errors.
    _write_dotenv(clean_env, 'SHELL_COMMAND_ALLOWLIST=["ls"]')
    monkeypatch.setenv("MEMGRAPH_PORT", "abc")
    loaded, errors = config.load_settings(
        frozenset(os.environ), {"SHELL_COMMAND_ALLOWLIST": os_msg}
    )
    assert loaded.SHELL_COMMAND_ALLOWLIST == default_allowlist
    assert loaded.MEMGRAPH_PORT == 7687
    assert errors == (
        os_msg,
        "Invalid value for MEMGRAPH_PORT in the environment: 'abc' is not a valid integer.",
    )
    monkeypatch.delenv("MEMGRAPH_PORT")
    (clean_env / ".env").unlink()

    # Non-JSON list setting in env & .env keeps other settings and coexists with other errors.
    monkeypatch.setenv("SHELL_COMMAND_ALLOWLIST", "ls,cat")
    monkeypatch.setenv("MEMGRAPH_PORT", "abc")
    monkeypatch.setenv("MEMGRAPH_HOST", "db.internal")
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert loaded.MEMGRAPH_HOST == "db.internal"
    assert loaded.MEMGRAPH_PORT == 7687
    assert loaded.SHELL_COMMAND_ALLOWLIST == default_allowlist
    assert sorted(e.split(" in ")[0] for e in errors) == [
        "Invalid value for MEMGRAPH_PORT",
        "Invalid value for SHELL_COMMAND_ALLOWLIST",
    ]
    for name in ("SHELL_COMMAND_ALLOWLIST", "MEMGRAPH_PORT", "MEMGRAPH_HOST"):
        monkeypatch.delenv(name)

    _write_dotenv(
        clean_env, "SHELL_COMMAND_ALLOWLIST=ls,cat", "MEMGRAPH_HOST=db.internal"
    )
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert loaded.MEMGRAPH_HOST == "db.internal"
    assert errors == (
        f"Invalid value for SHELL_COMMAND_ALLOWLIST in ./.env: {_NOT_JSON}",
    )

    # Deeply nested JSON list falls back; decodable nested list fails type check.
    _write_dotenv(
        clean_env,
        f"SHELL_COMMAND_ALLOWLIST={_TOO_DEEP}",
        "MEMGRAPH_HOST=db.internal",
    )
    loaded, errors = config.load_settings(frozenset(os.environ))
    assert errors == (
        f"Invalid value for SHELL_COMMAND_ALLOWLIST in ./.env: {_NESTED_TOO_DEEPLY}",
    )
    assert loaded.SHELL_COMMAND_ALLOWLIST == default_allowlist
    assert loaded.MEMGRAPH_HOST == "db.internal"
    (clean_env / ".env").unlink()

    monkeypatch.setenv("SHELL_COMMAND_ALLOWLIST", '[["ls"]]')
    _, errors = config.load_settings(frozenset(os.environ))
    assert len(errors) == 1
    assert _NESTED_TOO_DEEPLY not in errors[0]
    monkeypatch.delenv("SHELL_COMMAND_ALLOWLIST")

    # All complex list settings match _LIST_SETTINGS and honour valid JSON lists + Python lists.
    source = EnvSettingsSource(config.AppConfig)
    list_settings = {
        name
        for name, field in config.AppConfig.model_fields.items()
        if source.field_is_complex(field)
    }
    assert list_settings == set(_LIST_SETTINGS)
    for name in _LIST_SETTINGS:
        monkeypatch.setenv(name, '["ls", "cat"]')
        loaded, errors = config.load_settings(frozenset(os.environ))
        monkeypatch.delenv(name)
        assert errors == ()
        assert getattr(loaded, name) == frozenset({"ls", "cat"})
    assert config.AppConfig(SHELL_COMMAND_ALLOWLIST=["ls"]).SHELL_COMMAND_ALLOWLIST == (
        frozenset({"ls"})
    )


def test_strict_app_config_and_cli_gates(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMGRAPH_PORT", "abc")
    with pytest.raises(ValidationError, match="MEMGRAPH_PORT"):
        config.AppConfig()
    monkeypatch.delenv("MEMGRAPH_PORT")

    monkeypatch.setenv("SHELL_COMMAND_ALLOWLIST", "ls,cat")
    with pytest.raises(ValueError, match="SHELL_COMMAND_ALLOWLIST"):
        config.AppConfig()
    monkeypatch.delenv("SHELL_COMMAND_ALLOWLIST")

    runner = CliRunner()
    flag_err = runner.invoke(
        cli.app, ["start", "--batch-size", "0"], env={"COLUMNS": "200"}
    )
    assert flag_err.exit_code == 2
    plain = " ".join(click.unstyle(flag_err.output).replace("\u2502", " ").split())
    assert "greater than or equal to 1" in plain

    with patch.object(cli, "settings_errors", ()):
        ok = runner.invoke(cli.app, ["delete-project", "--name", " "])
    assert ok.exit_code == 1
    assert cs.CLI_ERR_PROJECT_NAME_REQUIRED in ok.output

    errors = ("Invalid value for MEMGRAPH_PORT in ./.env: 'x' is not valid.",)
    with patch.object(cli, "settings_errors", errors):
        help_res = runner.invoke(cli.app, ["help", "start"])
        cmd_res = runner.invoke(cli.app, list(_A_COMMAND))
    assert help_res.exit_code == 0
    assert "--batch-size" in click.unstyle(help_res.output)
    assert cmd_res.exit_code == 2
    assert f"Error: {errors[0]}" in cmd_res.output
