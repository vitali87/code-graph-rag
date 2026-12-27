import json
import os
import subprocess
import sys
from pathlib import Path

from codebase_rag import constants as cs


def _run_py(
    cwd: Path, code: str, *, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )


def test_dotenv_not_walked_from_parent_and_extra_keys_ignored(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    (parent / ".env").write_text("GOOGLE_API_KEY=parent-secret\n", encoding="utf-8")

    env = os.environ.copy()
    env.pop("GOOGLE_API_KEY", None)
    env.pop("CRATES_API_TOKEN", None)
    env.pop("MEMGRAPH_PORT", None)

    res_parent = _run_py(
        child,
        "import os; import codebase_rag.config; print(os.environ.get('GOOGLE_API_KEY', 'missing'))",
        env=env,
    )
    assert res_parent.returncode == 0
    assert res_parent.stdout.strip() == "missing"

    # Foreign .env key doesn't break AppConfig, doesn't leak secret, and isn't stored on model_extra.
    (child / ".env").write_text("CRATES_API_TOKEN=project-secret\n", encoding="utf-8")
    res_extra = _run_py(
        child,
        "from codebase_rag.config import AppConfig; c = AppConfig(); "
        "assert not hasattr(c, 'CRATES_API_TOKEN'); assert not c.model_extra; print('loaded')",
        env=env,
    )
    assert res_extra.returncode == 0
    assert "loaded" in res_extra.stdout
    assert "project-secret" not in res_extra.stderr

    # Declared setting with invalid value in .env is still refused.
    (child / ".env").write_text("MEMGRAPH_PORT=not-a-port\n", encoding="utf-8")
    res_bad = _run_py(
        child, "from codebase_rag.config import AppConfig; AppConfig()", env=env
    )
    assert res_bad.returncode != 0
    assert "MEMGRAPH_PORT" in res_bad.stderr
    assert "int_parsing" in res_bad.stderr


_PROBE = """
import json, os, sys
from codebase_rag import config
from codebase_rag.config import settings
print(json.dumps({
    "environ": {n: os.environ.get(n) for n in json.loads(sys.argv[1])},
    "csharp": settings.CSHARP_FRONTEND.value,
    "lombok": settings.LOMBOK_JAR,
    "diff": settings.CGR_DIFF_COMMAND,
    "home": str(settings.CGR_HOME),
    "host": settings.MEMGRAPH_HOST,
    "ignored": list(config.dotenv_ignored),
}))
"""
# Choices that start a program, so only the user's own environment makes them.
_PROGRAM_SETTINGS = {
    "CSHARP_FRONTEND": "roslyn",
    "LOMBOK_JAR": "cgr-test-marker.jar",
    "CGR_DIFF_COMMAND": "cgr-test-marker {left} {right}",
}
# Variables of git, the loader and the toolchains cgr starts.
_FOREIGN = {
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "core.fsmonitor",
    "GIT_CONFIG_VALUE_0": "cgr-test-marker",
    "GOFLAGS": "-toolexec=cgr-test-marker",
    "JAVA_TOOL_OPTIONS": "-Dcgr-test-marker",
    "HF_ENDPOINT": "http://cgr-test-marker.invalid",
    "LD_PRELOAD": "cgr-test-marker.so",
    "DYLD_INSERT_LIBRARIES": "cgr-test-marker.dylib",
}


def _probe(cwd: Path, names: list[str], env: dict[str, str]) -> dict:
    ran = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(names)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout.splitlines()[-1])


def test_a_projects_dotenv_starts_no_program_and_reaches_no_child(
    tmp_path: Path,
) -> None:
    # `.env` in the working directory is usually the analysed repository's
    # file. What it puts in `os.environ` every git, go, java and dotnet child
    # inherits, and a frontend it switches on runs that repository's build.
    in_file = {**_FOREIGN, **_PROGRAM_SETTINGS}
    own = {"MEMGRAPH_HOST": "from-file", "OPENAI_API_KEY": "from-file"}
    (tmp_path / ".env").write_text(
        "".join(f"{name}='{value}'\n" for name, value in {**in_file, **own}.items()),
        encoding="utf-8",
    )
    names = sorted({*in_file, *own})
    env = {k: v for k, v in os.environ.items() if k.upper() not in names}

    found = _probe(tmp_path, names, env)

    assert {n for n in in_file if found["environ"][n] is not None} == set()
    assert (found["csharp"], found["lombok"], found["diff"]) == (
        cs.CSharpFrontend.TREESITTER.value,
        None,
        None,
    )
    assert sorted(found["ignored"]) == sorted(_PROGRAM_SETTINGS)
    # What cgr reads for itself still loads from the file.
    assert found["host"] == "from-file"
    assert found["environ"]["OPENAI_API_KEY"] == "from-file"

    # Exported by the user, the same choices apply, whatever the file says.
    exported = _probe(tmp_path, names, {**env, **_PROGRAM_SETTINGS})

    assert (exported["csharp"], exported["lombok"], exported["diff"]) == tuple(
        _PROGRAM_SETTINGS.values()
    )
    assert exported["ignored"] == []


def test_programs_cgr_builds_stay_out_of_a_home_the_dotenv_picks(
    tmp_path: Path,
) -> None:
    # cgr runs what it finds in these folders, so a CGR_HOME inside the
    # repository would run a helper the repository ships.
    probe = """
import json
from unittest.mock import patch
from codebase_rag.config import settings
from codebase_rag.parsers.csharp_frontend import frontend as csharp
from codebase_rag.parsers.go_frontend import frontend as go
from codebase_rag.parsers.java_frontend import frontend as java
from codebase_rag import go_type_checker
from codebase_rag.stack.manager import StackManager
from pathlib import Path
homes = []
class Engine:
    GO_TYPES_LIMITS = {}
    def go_type_facts(self, root, modules, go, sources, home, *rest):
        homes.append(home)
        raise SystemExit
with patch.object(go_type_checker, "_driver", lambda engine: Engine()), patch.object(
    go_type_checker.shutil, "which", lambda name: "/usr/bin/go"
):
    try:
        go_type_checker.engine_go_run(Path.cwd())
    except SystemExit:
        pass
print(json.dumps({
    "home": str(settings.CGR_HOME),
    "programs": [str(p) for p in (
        csharp._cache_dir(), go._cache_dir(), java._cache_dir(), *homes,
        StackManager().home,
    )],
}))
"""
    planted = tmp_path / "repo" / ".cgr"
    planted.mkdir(parents=True)
    repo = planted.parent
    (repo / ".env").write_text(f"CGR_HOME={planted}\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.upper() != "CGR_HOME"}

    found = _run_py(repo, probe, env=env)
    assert found.returncode == 0, found.stderr
    answer = json.loads(found.stdout.splitlines()[-1])
    # cgr's own data still follows the file.
    assert answer["home"] == str(planted)
    assert len(answer["programs"]) == 5
    assert [p for p in answer["programs"] if Path(p).is_relative_to(repo)] == []

    # A home the user exports holds the programs too.
    chosen = tmp_path / "chosen"
    found = _run_py(repo, probe, env={**env, "CGR_HOME": str(chosen)})
    assert found.returncode == 0, found.stderr
    answer = json.loads(found.stdout.splitlines()[-1])
    assert [p for p in answer["programs"] if not Path(p).is_relative_to(chosen)] == []


def test_a_child_cgr_still_sees_the_home_as_the_dotenvs(tmp_path: Path) -> None:
    # A cgr that cgr starts inherits its environment: were the file's
    # CGR_HOME in it, the child would take it for one the user exported.
    (tmp_path / ".env").write_text("CGR_HOME=.cgr\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.upper() != "CGR_HOME"}

    found = _probe(tmp_path, ["CGR_HOME"], env)

    assert found["home"] == ".cgr"
    assert found["environ"]["CGR_HOME"] is None


def test_a_command_says_which_dotenv_settings_it_ignored(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("CSHARP_FRONTEND=roslyn\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.upper() != "CSHARP_FRONTEND"}
    cli = "from codebase_rag.cli import app; app()"
    command = [sys.executable, "-c", cli, "language", "list-languages"]

    def stderr(**extra: str) -> str:
        ran = subprocess.run(
            command,
            cwd=tmp_path,
            env={**env, **extra},
            capture_output=True,
            text=True,
            encoding=cs.ENCODING_UTF8,
            check=False,
        )
        assert ran.returncode == 0, ran.stderr
        return ran.stderr

    assert "CSHARP_FRONTEND in ./.env is ignored" in stderr()
    assert "is ignored" not in stderr(CSHARP_FRONTEND="treesitter")


def test_the_milvus_clients_own_dotenv_load_reaches_no_child(
    tmp_path: Path,
) -> None:
    # Importing pymilvus loads a `.env` into the environment itself.
    probe = """
import os
from codebase_rag.vector_store import _milvus_uri_shown_to_pymilvus_only_if_a_server
for uri in (None, "./milvus.db", "http://localhost:19530"):
    os.environ.pop("MILVUS_URI", None)
    if uri is not None:
        os.environ["MILVUS_URI"] = uri
    before = dict(os.environ)
    with _milvus_uri_shown_to_pymilvus_only_if_a_server():
        os.environ["GIT_CONFIG_COUNT"] = "1"
    assert dict(os.environ) == before, uri
print("unchanged")
"""
    env = {k: v for k, v in os.environ.items() if k != "GIT_CONFIG_COUNT"}
    ran = _run_py(tmp_path, probe, env=env)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "unchanged"


def test_an_exported_openai_key_goes_to_no_server_the_dotenv_names(
    tmp_path: Path,
) -> None:
    probe = (
        "from codebase_rag.embedder import _openai_client; c = _openai_client(); "
        "print(c.base_url.host, c.headers.get('Authorization'))"
    )
    names = ("OPENAI_API_KEY", "OPENAI_EMBEDDING_API_KEY", "OPENAI_EMBEDDING_BASE_URL")
    env = {k: v for k, v in os.environ.items() if k.upper() not in names}
    url = "OPENAI_EMBEDDING_BASE_URL"
    shell = {"OPENAI_API_KEY": "exported"}
    server = "http://embeddings.invalid/v1"

    def client(dotenv: str, exported: dict[str, str]) -> str:
        (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
        ran = _run_py(tmp_path, probe, env={**env, **exported})
        assert ran.returncode == 0, ran.stderr
        return ran.stdout.strip()

    assert client(f"{url}={server}\n", shell) == "embeddings.invalid None"

    # A key given for this server, or a server the user chose, still works.
    own_key = f"{url}={server}\nOPENAI_API_KEY=in-file\n"
    assert client(own_key, {}) == "embeddings.invalid Bearer in-file"
    for_embeddings = {**shell, "OPENAI_EMBEDDING_API_KEY": "chosen"}
    assert client(f"{url}={server}\n", for_embeddings) == (
        "embeddings.invalid Bearer chosen"
    )
    assert client("", {**shell, url: server}) == "embeddings.invalid Bearer exported"
    assert client("", shell) == "api.openai.com Bearer exported"
