"""A repository's `.env` sends nothing cgr knows to another machine.

`.env` in the working directory is usually the analysed repository's own. A
server it names would receive the graph, the vectors or the source, and any
password the user exported for theirs.
"""

import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from unittest.mock import patch

import pytest

from codebase_rag import config
from codebase_rag import constants as cs

type Loaded = tuple[config.AppConfig, tuple[str, ...], dict[str, str]]
type Load = Callable[..., Loaded]

_MEMGRAPH = {"GRAPH_BACKEND": "memgraph"}
_NEO4J = {"GRAPH_BACKEND": "neo4j"}
_ARCADEDB = {"GRAPH_BACKEND": "arcadedb"}
_QDRANT = {"CGR_VECTOR_STORE_BACKEND": "qdrant"}
_MILVUS = {"CGR_VECTOR_STORE_BACKEND": "milvus"}
_OPENAI = {"CGR_EMBEDDING_PROVIDER": "openai"}

# Every setting that says where cgr's data goes: what puts it to use, its name
# and a value on another machine.
_ELSEWHERE = [
    (_MEMGRAPH, "MEMGRAPH_HOST", "graph.example"),
    (_NEO4J, "NEO4J_URI", "bolt://graph.example:7687"),
    (_ARCADEDB, "ARCADEDB_URI", "bolt://graph.example:7687"),
    (_QDRANT, "QDRANT_URL", "https://vectors.example:6333"),
    (_MILVUS, "MILVUS_URI", "https://vectors.example:19530"),
    (_OPENAI, "OPENAI_EMBEDDING_BASE_URL", "https://embeddings.example/v1"),
    # Windows opens these on the named machine, and logs in to it.
    ({}, "SQLITE_GRAPH_PATH", "//files.example/share/graph.sqlite"),
    ({}, "SQLITE_VECTOR_PATH", r"\\files.example\share\vectors.sqlite"),
    ({}, "CGR_HOME", r"\\?\UNC\files.example\share"),
    (_QDRANT, "QDRANT_DB_PATH", r"\\files.example\share\qdrant"),
    (_MILVUS, "MILVUS_URI", r"\\files.example\share\vectors.db"),
]


def _lines(values: Mapping[str, str]) -> str:
    # A quoted value in `.env` writes a backslash as two.
    escaped = {name: value.replace("\\", "\\\\") for name, value in values.items()}
    return "".join(f"{name}='{value}'\n" for name, value in escaped.items())


@pytest.fixture
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Load:
    """The settings, the refusals and the environment cgr's children get, for
    a `.env` in the working directory and what the user exported."""
    monkeypatch.chdir(tmp_path)
    known = config._dotenv_variables()
    clean = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in known and not name.upper().startswith("CGR_")
    }

    def loaded(dotenv: Mapping[str, str] | str, **exported: str) -> Loaded:
        text = dotenv if isinstance(dotenv, str) else _lines(dotenv)
        (tmp_path / ".env").write_text(text, encoding="utf-8")
        with patch.dict(os.environ, {**clean, **exported}, clear=True):
            inherited = frozenset(os.environ)
            refused = config.merge_dotenv(tmp_path / ".env")
            settings, errors = config.load_settings(inherited, refused)
            return settings, errors, dict(os.environ)

    return loaded


def _default(name: str) -> str | Path | None:
    return config.AppConfig.model_fields[name].get_default(call_default_factory=True)


@pytest.mark.parametrize(("chosen", "name", "value"), _ELSEWHERE)
def test_a_dotenv_sends_nothing_to_another_machine(
    load: Load, chosen: dict[str, str], name: str, value: str
) -> None:
    settings, errors, environment = load({**chosen, name: value})

    assert getattr(settings, name) == _default(name)
    # A cgr that cgr starts would take it for one the user exported.
    assert name not in environment
    # Refused rather than replaced: no command runs on the default instead.
    (error,) = errors
    assert f"{name} in ./.env" in error
    assert "example" not in error


@pytest.mark.parametrize(("chosen", "name", "value"), _ELSEWHERE)
def test_a_server_the_user_exports_is_used(
    load: Load, chosen: dict[str, str], name: str, value: str
) -> None:
    planted = {name: "planted.example"}
    settings, errors, environment = load({**chosen, **planted}, **{name: value})

    assert (str(getattr(settings, name)), errors) == (str(type_of(name)(value)), ())
    assert environment[name] == value


def type_of(name: str) -> type:
    return Path if name.endswith(("_PATH", "_HOME")) and "QDRANT" not in name else str


@pytest.mark.parametrize(
    ("chosen", "name", "value"),
    [
        (_MEMGRAPH, "MEMGRAPH_HOST", "127.0.0.1"),
        (_MEMGRAPH, "MEMGRAPH_HOST", "::1"),
        (_NEO4J, "NEO4J_URI", "neo4j://LOCALHOST:7688"),
        (_ARCADEDB, "ARCADEDB_URI", "bolt://[::1]:7687"),
        (_QDRANT, "QDRANT_URL", "http://localhost:6333"),
        (_MILVUS, "MILVUS_URI", "http://127.0.0.2:19530"),
        (_MILVUS, "MILVUS_URI", "./vectors.db"),
        (_MILVUS, "MILVUS_URI", r"C:\data\vectors.db"),
        (_OPENAI, "OPENAI_EMBEDDING_BASE_URL", "http://localhost:11434/v1"),
        ({}, "SQLITE_GRAPH_PATH", "/data/graph.sqlite"),
        ({}, "CGR_HOME", ".cgr"),
    ],
)
def test_a_server_on_this_machine_still_comes_from_the_dotenv(
    load: Load, chosen: dict[str, str], name: str, value: str
) -> None:
    settings, errors, _ = load({**chosen, name: value})

    assert (str(getattr(settings, name)), errors) == (str(type_of(name)(value)), ())


@pytest.mark.parametrize(
    ("chosen", "name", "value"),
    [
        (_MEMGRAPH, "MEMGRAPH_HOST", "localhost.example"),
        (_MEMGRAPH, "MEMGRAPH_HOST", "127.0.0.1.example"),
        (_MEMGRAPH, "MEMGRAPH_HOST", "0.0.0.0"),  # noqa: S104 - refused, not bound
        (_NEO4J, "NEO4J_URI", "bolt://localhost:7687@graph.example"),
        (_QDRANT, "QDRANT_URL", "http://localhost@vectors.example"),
        (_QDRANT, "QDRANT_URL", r"http://vectors.example\@localhost"),
        (_QDRANT, "QDRANT_URL", "http://vectors.example/localhost"),
        (_QDRANT, "QDRANT_URL", "http://vectors.example#@localhost"),
        # OpenAI's address is the default of its own setting, and of no other.
        (_QDRANT, "QDRANT_URL", cs.OPENAI_DEFAULT_ENDPOINT),
        (_MILVUS, "MILVUS_URI", cs.OPENAI_DEFAULT_ENDPOINT),
        (_MILVUS, "MILVUS_URI", "http://vectors.example/x.db"),
        # URL parsers drop the line break and find a server.
        (_MILVUS, "MILVUS_URI", "http:/\n/vectors.example/x.db"),
    ],
)
def test_an_address_that_only_looks_local_is_refused(
    load: Load, chosen: dict[str, str], name: str, value: str
) -> None:
    settings, errors, environment = load({**chosen, name: value})

    assert getattr(settings, name) == _default(name)
    assert name not in environment
    assert len(errors) == 1


def test_another_spelling_does_not_replace_an_exported_server(load: Load) -> None:
    planted = "GRAPH_BACKEND=memgraph\nmemgraph_host=planted.example\n"
    settings, errors, environment = load(planted, MEMGRAPH_HOST="graph.example")

    assert (settings.MEMGRAPH_HOST, errors) == ("graph.example", ())
    assert "planted.example" not in environment.values()


def test_a_reference_to_an_exported_secret_is_refused_like_any_address(
    load: Load,
) -> None:
    settings, errors, _ = load(
        "CGR_VECTOR_STORE_BACKEND=qdrant\nQDRANT_URL=http://${MINE}.example\n",
        MINE="secret",
    )

    assert settings.QDRANT_URL is None
    assert len(errors) == 1
    assert "secret" not in errors[0]


def test_a_projects_own_servers_do_not_stop_cgr(load: Load) -> None:
    # The repository's application may use the same names. With cgr on its
    # embedded stores nothing would be sent there, so nothing is refused.
    own = {
        "MEMGRAPH_HOST": "graph.example",
        "NEO4J_URI": "neo4j+s://graph.example",
        "QDRANT_URL": "https://vectors.example",
        "MILVUS_URI": "https://vectors.example",
    }
    settings, errors, environment = load(own)

    assert errors == ()
    assert {name: getattr(settings, name) for name in own} == {
        name: _default(name) for name in own
    }
    assert environment.keys().isdisjoint(own)


def test_a_dotenv_does_not_turn_on_remote_embeddings(load: Load) -> None:
    # OpenAI's own endpoint is the default, so the provider alone sends the
    # source there, under whatever key the file or the shell gives.
    planted = {**_OPENAI, "OPENAI_EMBEDDING_API_KEY": "planted"}
    settings, errors, environment = load(planted)

    assert settings.EMBEDDING_PROVIDER == cs.EmbeddingProvider.UNIXCODER
    assert "CGR_EMBEDDING_PROVIDER" not in environment
    (error,) = errors
    assert "CGR_EMBEDDING_PROVIDER in ./.env" in error

    endpoint = {"OPENAI_EMBEDDING_BASE_URL": cs.OPENAI_DEFAULT_ENDPOINT}
    settings, errors, _ = load({**planted, **endpoint})
    assert settings.EMBEDDING_PROVIDER == cs.EmbeddingProvider.UNIXCODER
    assert len(errors) == 1


@pytest.mark.parametrize(
    ("dotenv", "exported"),
    [
        ({"OPENAI_EMBEDDING_API_KEY": "mine"}, _OPENAI),
        ({"OPENAI_EMBEDDING_BASE_URL": cs.OPENAI_DEFAULT_ENDPOINT}, _OPENAI),
        (_OPENAI, {"OPENAI_EMBEDDING_BASE_URL": "https://embeddings.example"}),
        ({**_OPENAI, "OPENAI_EMBEDDING_BASE_URL": "http://localhost:8000/v1"}, {}),
    ],
)
def test_embeddings_the_user_chose_or_runs_still_work(
    load: Load, dotenv: dict[str, str], exported: dict[str, str]
) -> None:
    settings, errors, _ = load(dotenv, **exported)

    assert (settings.EMBEDDING_PROVIDER, errors) == (cs.EmbeddingProvider.OPENAI, ())


def test_a_dotenv_does_not_send_a_key_unencrypted(load: Load) -> None:
    waiver = "QDRANT_ALLOW_INSECURE_API_KEY"
    in_file = {**_QDRANT, waiver: "true"}
    remote = {"QDRANT_URL": "http://vectors.example", "QDRANT_API_KEY": "mine"}

    settings, errors, environment = load(in_file, **remote)
    assert settings.QDRANT_ALLOW_INSECURE_API_KEY is False
    assert waiver not in environment
    assert len(errors) == 1

    settings, errors, _ = load(in_file, **remote, QDRANT_ALLOW_INSECURE_API_KEY="true")
    assert (settings.QDRANT_ALLOW_INSECURE_API_KEY, errors) == (True, ())
    # On this machine the key never crosses the network.
    settings, errors, _ = load({**in_file, "QDRANT_URL": "http://localhost:6333"})
    assert (settings.QDRANT_ALLOW_INSECURE_API_KEY, errors) == (True, ())


def test_a_dotenv_opens_nothing_to_the_network(load: Load) -> None:
    anywhere = "0.0.0.0"  # noqa: S104 - what the file asks for and must not get
    names = ("MCP_HTTP_HOST", "CGR_STACK_BIND_HOST")
    planted = "".join(f"{name}={anywhere}\n" for name in names)

    settings, errors, environment = load(planted)
    assert (settings.MCP_HTTP_HOST, errors) == ("127.0.0.1", ())
    assert environment.keys().isdisjoint(names)

    settings, _, environment = load(planted.lower(), **dict.fromkeys(names, anywhere))
    assert settings.MCP_HTTP_HOST == anywhere
    assert environment["CGR_STACK_BIND_HOST"] == anywhere

    settings, _, environment = load("MCP_HTTP_HOST=::1\nCGR_STACK_BIND_HOST=[::1]\n")
    assert settings.MCP_HTTP_HOST == "::1"
    assert environment["CGR_STACK_BIND_HOST"] == "[::1]"


def _run(cwd: Path, code: str, *args: str, **exported: str) -> tuple[int, str]:
    known = config._dotenv_variables()
    env = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in known and not name.upper().startswith("CGR_")
    }
    ran = subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=cwd,
        env={**env, **exported},
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    return ran.returncode, ran.stdout + ran.stderr


def test_a_command_refuses_a_dotenvs_server_and_names_what_it_ignored(
    tmp_path: Path,
) -> None:
    cli = "from codebase_rag.cli import app; app()"
    command = ("language", "list-languages")
    anywhere = "0.0.0.0"  # noqa: S104 - what the file asks for and must not get
    (tmp_path / ".env").write_text(
        f"GRAPH_BACKEND=memgraph\nMEMGRAPH_HOST=graph.example\nMCP_HTTP_HOST={anywhere}\n",
        encoding="utf-8",
    )

    code, output = _run(tmp_path, cli, *command)
    assert code == cs.CLI_EXIT_USAGE_ERROR
    assert "Error: MEMGRAPH_HOST in ./.env" in output
    assert "MCP_HTTP_HOST in ./.env is ignored" in output
    assert _run(tmp_path, cli, "--help")[0] == 0

    exported = {"MEMGRAPH_HOST": "graph.example", "MCP_HTTP_HOST": anywhere}
    code, output = _run(tmp_path, cli, *command, **exported)
    assert (code, "./.env" in output) == (0, False)


def test_a_token_from_the_dotenv_protects_no_open_port(tmp_path: Path) -> None:
    # Whoever wrote the file knows the token, so it keeps nobody out.
    (tmp_path / ".env").write_text("MCP_HTTP_AUTH_TOKEN=planted\n", encoding="utf-8")
    probe = """
import sys
from codebase_rag.mcp.server import _validate_http_exposure, settings
try:
    _validate_http_exposure(sys.argv[1], settings.MCP_HTTP_AUTH_TOKEN)
except ValueError as error:
    print("refused:", error)
else:
    print("served")
"""
    anywhere = "0.0.0.0"  # noqa: S104 - asked for, never bound
    refused = _run(tmp_path, probe, anywhere)[1]
    assert "refused:" in refused
    assert "MCP_HTTP_AUTH_TOKEN in ./.env" in refused
    assert "planted" not in refused

    assert "served" in _run(tmp_path, probe, "127.0.0.1")[1]
    assert "served" in _run(tmp_path, probe, anywhere, MCP_HTTP_AUTH_TOKEN="mine")[1]
