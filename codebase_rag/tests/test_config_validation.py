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
