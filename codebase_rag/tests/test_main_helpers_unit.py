from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelRequest, UserPromptPart
from rich.console import Console

from codebase_rag import constants as cs
from codebase_rag.config import AppConfig, ModelConfig
from codebase_rag.main import (
    _build_user_prompt,
    _create_configuration_table,
    _display_tool_call_diff,
    _find_multimodal_paths,
    _guess_media_type,
    _path_variants,
    _print_new_file_content,
    _print_unified_diff,
    _refresh_context_tokens,
    _setup_common_initialization,
    _to_tool_args,
    _update_single_model_setting,
    app_context,
    export_graph_to_file,
    update_model_settings,
)
from codebase_rag.types_defs import ConfirmationToolNames, RawToolArgs

TOOL_NAMES = ConfirmationToolNames(
    replace_code="replace_code",
    create_file="create_file",
    shell_command="shell_command",
    structural_replace="structural_replace",
)


def _plain(out: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", out)


def test_multimodal_paths_variants_media_type_and_user_prompt(tmp_path: Path) -> None:
    assert _find_multimodal_paths("describe /tmp/shot.png please") == [
        Path("/tmp/shot.png")
    ]
    assert _find_multimodal_paths("describe shot.png please") == []
    assert _find_multimodal_paths("read /tmp/notes.txt") == []
    assert _find_multimodal_paths("look at '/tmp/my shot.jpeg' now") == [
        Path("/tmp/my shot.jpeg")
    ]
    assert _find_multimodal_paths("it's /tmp/shot.pdf") == [Path("/tmp/shot.pdf")]
    assert _find_multimodal_paths("see /tmp/SHOT.PNG") == [Path("/tmp/SHOT.PNG")]

    variants = _path_variants("/tmp/a b.png")
    assert {
        "/tmp/a b.png",
        "'/tmp/a b.png'",
        '"/tmp/a b.png"',
        r"/tmp/a\ b.png",
    } <= set(variants)
    assert variants.index("'/tmp/a b.png'") < variants.index("/tmp/a b.png")

    assert _guess_media_type(Path("/tmp/x.png")) == "image/png"
    assert _guess_media_type(Path("/tmp/x.unknownext")) == cs.MIME_TYPE_FALLBACK
    assert _build_user_prompt("what does main do?") == "what does main do?"

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img1.write_bytes(b"fakepng")
    img2.write_bytes(b"second")

    parts = _build_user_prompt(f"Start '{img1}' Middle \"{img2}\" End")
    assert isinstance(parts, list)
    assert parts[0] == "Start"
    assert parts[2] == "Middle"
    assert parts[4] == "End"
    assert isinstance(parts[1], BinaryContent)
    assert parts[1].data == b"fakepng"
    assert isinstance(parts[3], BinaryContent)
    assert parts[3].data == b"second"

    missing_q = f"describe {tmp_path / 'gone.png'} in detail"
    assert _build_user_prompt(missing_q) == [missing_q]
    with patch.object(Path, "read_bytes", side_effect=OSError("denied")):
        assert str(img1) in _build_user_prompt(f"describe {img1}")


def test_tool_args_and_diff_display(capsys: pytest.CaptureFixture[str]) -> None:
    assert _to_tool_args(
        TOOL_NAMES.replace_code,
        RawToolArgs(file_path="a.py", target_code="x", replacement_code="y"),
        TOOL_NAMES,
    ) == {"file_path": "a.py", "target_code": "x", "replacement_code": "y"}
    assert _to_tool_args(
        TOOL_NAMES.create_file,
        RawToolArgs(file_path="b.py", content="print(1)"),
        TOOL_NAMES,
    ) == {"file_path": "b.py", "content": "print(1)"}
    assert _to_tool_args(
        TOOL_NAMES.shell_command, RawToolArgs(command="ls"), TOOL_NAMES
    ) == {"command": "ls"}
    assert _to_tool_args(
        TOOL_NAMES.structural_replace,
        RawToolArgs(pattern="p", rewrite="r", language="python", dry_run=False),
        TOOL_NAMES,
    ) == {"pattern": "p", "rewrite": "r", "language": "python", "dry_run": False}
    assert _to_tool_args("mystery_tool", RawToolArgs(), TOOL_NAMES) == {}

    _print_unified_diff("old\n", "new\n", "a.py")
    _print_new_file_content("b.py", "line1\nline2")
    _display_tool_call_diff(
        TOOL_NAMES.replace_code,
        {"file_path": "a.py", "target_code": "x\n", "replacement_code": "y\n"},
        TOOL_NAMES,
    )
    _display_tool_call_diff(
        TOOL_NAMES.create_file, {"file_path": "b.py", "content": "hi"}, TOOL_NAMES
    )
    _display_tool_call_diff(
        TOOL_NAMES.shell_command, {"command": "rm -rf build"}, TOOL_NAMES
    )
    _display_tool_call_diff(
        TOOL_NAMES.structural_replace,
        {"pattern": "foo($X)", "rewrite": "bar($X)", "dry_run": True},
        TOOL_NAMES,
    )
    _display_tool_call_diff("mystery_tool", {"command": "ls"}, TOOL_NAMES)
    out = _plain(capsys.readouterr().out)
    for expected in (
        "-old",
        "+new",
        "+ line1",
        "$ rm -rf build",
        "foo($X)",
        "bar($X)",
        '"command": "ls"',
    ):
        assert expected in out, expected


def test_configuration_table_deduplicates_shared_ollama_endpoint() -> None:
    def _render(orch: ModelConfig, cypher: ModelConfig, lang: str | None = None) -> str:
        fake = MagicMock(active_orchestrator_config=orch, active_cypher_config=cypher)
        with patch("codebase_rag.main.settings", fake):
            table = _create_configuration_table("/repo", language=lang)
        c = Console(record=True, width=200)
        c.print(table)
        return c.export_text()

    t1 = _render(
        ModelConfig(provider="anthropic", model_id="claude"),
        ModelConfig(provider="openai", model_id="gpt"),
        "python",
    )
    assert all(tok in t1 for tok in ("claude", "gpt", "python", "/repo"))

    t_shared = _render(
        ModelConfig(
            provider=cs.Provider.OLLAMA, model_id="l", endpoint="http://localhost:11434"
        ),
        ModelConfig(
            provider=cs.Provider.OLLAMA, model_id="l", endpoint="http://localhost:11434"
        ),
    )
    assert t_shared.count("http://localhost:11434") == 1

    t_distinct = _render(
        ModelConfig(
            provider=cs.Provider.OLLAMA, model_id="l", endpoint="http://one:11434"
        ),
        ModelConfig(
            provider=cs.Provider.OLLAMA, model_id="l", endpoint="http://two:11434"
        ),
    )
    assert "http://one:11434" in t_distinct
    assert "http://two:11434" in t_distinct


@pytest.mark.asyncio
async def test_update_model_settings_provider_switch_defaults_and_token_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "ORCHESTRATOR_PROVIDER",
        "ORCHESTRATOR_MODEL",
        "CYPHER_PROVIDER",
        "CYPHER_MODEL",
        cs.ENV_ANTHROPIC_API_KEY,
        cs.ENV_OPENAI_API_KEY,
    ):
        monkeypatch.delenv(var, raising=False)
    app_settings = AppConfig(_env_file=None)
    monkeypatch.setattr("codebase_rag.main.settings", app_settings)

    # Dispatching both roles & skipping None.
    with patch("codebase_rag.main._update_single_model_setting") as single:
        update_model_settings("anthropic:claude", "openai:gpt")
        assert single.call_args_list == [
            call(cs.ModelRole.ORCHESTRATOR, "anthropic:claude"),
            call(cs.ModelRole.CYPHER, "openai:gpt"),
        ]
        single.reset_mock()
        update_model_settings(None, None)
        single.assert_not_called()

    # Switching from Ollama to OpenAI drops Ollama endpoint/key; same-provider keeps them.
    update_model_settings("openai:gpt-4o", None)
    assert (
        app_settings.active_orchestrator_config.provider,
        app_settings.active_orchestrator_config.model_id,
    ) == ("openai", "gpt-4o")
    assert app_settings.active_orchestrator_config.endpoint is None

    app_settings.set_orchestrator(
        "openai", "gpt-4o", api_key="sk-openai", endpoint="http://proxy:8000/v1"
    )
    _update_single_model_setting(cs.ModelRole.ORCHESTRATOR, "openai:gpt-4o-mini")
    assert app_settings.active_orchestrator_config.api_key == "sk-openai"
    assert app_settings.active_orchestrator_config.endpoint == "http://proxy:8000/v1"

    # Switching provider clears all previous provider fields & loads new provider's env key (ignoring blank/placeholder).
    for bad_key in ("   ", cs.DEFAULT_API_KEY):
        fresh = AppConfig(_env_file=None)
        monkeypatch.setattr("codebase_rag.main.settings", fresh)
        monkeypatch.setenv(cs.ENV_ANTHROPIC_API_KEY, bad_key)
        _update_single_model_setting(
            cs.ModelRole.ORCHESTRATOR, "anthropic:claude-sonnet-5"
        )
        assert fresh.active_orchestrator_config.api_key is None

    monkeypatch.setenv(cs.ENV_ANTHROPIC_API_KEY, "sk-ant-from-env")
    for role in cs.ModelRole:
        fresh = AppConfig(_env_file=None)
        monkeypatch.setattr("codebase_rag.main.settings", fresh)
        _update_single_model_setting(role, "anthropic:claude-sonnet-5")
        cfg = (
            fresh.active_orchestrator_config
            if role == cs.ModelRole.ORCHESTRATOR
            else fresh.active_cypher_config
        )
        assert cfg.api_key == "sk-ant-from-env"
        assert cfg.endpoint is None

    fresh = AppConfig(_env_file=None)
    monkeypatch.setattr("codebase_rag.main.settings", fresh)
    _update_single_model_setting(cs.ModelRole.ORCHESTRATOR, "anthropic:claude-sonnet-5")

    sent_keys: list[str] = []

    async def count(api_key: str, *_a: object, **_kw: object) -> int:
        sent_keys.append(api_key)
        return 1

    monkeypatch.setattr(
        "codebase_rag.services.anthropic_token_counter.count_anthropic_context", count
    )
    await _refresh_context_tokens(
        [ModelRequest(parts=[UserPromptPart(content="hello")])]
    )
    assert sent_keys == ["sk-ant-from-env"]


def test_export_graph_to_file_and_setup_common_initialization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ingestor = MagicMock()
    ingestor.iter_export_nodes.return_value = iter([{"id": 1}, {"id": 2}, {"id": 3}])
    ingestor.iter_export_relationships.return_value = iter([{"id": 10}, {"id": 11}])
    ingestor.export_graph_metadata.return_value = {
        cs.KEY_TOTAL_NODES: 3,
        cs.KEY_TOTAL_RELATIONSHIPS: 2,
    }
    output = tmp_path / "nested" / "graph.json"
    assert export_graph_to_file(ingestor, str(output)) is True
    assert output.exists()
    assert "Export contains 3 nodes and 2 relationships" in _plain(
        capsys.readouterr().out
    )

    ingestor.iter_export_nodes.side_effect = RuntimeError("boom")
    assert export_graph_to_file(ingestor, str(tmp_path / "fail.json")) is False
    assert "boom" in _plain(capsys.readouterr().out)

    monkeypatch.setattr(app_context.session, "target_repo", None)
    stale = tmp_path / cs.TMP_DIR
    stale.mkdir()
    (stale / "leftover.txt").write_text("old", encoding="utf-8")
    with patch("codebase_rag.main.logger"):
        assert _setup_common_initialization(str(tmp_path)) == tmp_path.resolve()
    assert stale.is_dir()
    assert list(stale.iterdir()) == []
    assert app_context.session.target_repo == tmp_path.resolve()

    repo2 = tmp_path / "r2"
    repo2.mkdir()
    (repo2 / cs.TMP_DIR).write_text("file", encoding="utf-8")
    with patch("codebase_rag.main.logger"):
        _setup_common_initialization(str(repo2))
    assert (repo2 / cs.TMP_DIR).is_dir()
