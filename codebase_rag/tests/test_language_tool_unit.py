from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from codebase_rag.language_spec import LanguageSpec
from codebase_rag.tools import language
from codebase_rag.tools.language import (
    LanguageInfo,
    NodeCategories,
    SubmoduleResult,
    _add_git_submodule,
    _categorize_node_types,
    _extract_semantic_categories,
    _find_node_types_path,
    _handle_reinstall_failure,
    _parse_node_types_file,
    _parse_tree_sitter_json,
    _prompt_for_language_info,
    _prompt_for_node_categories,
    _update_config_file,
    add_grammar,
    cleanup_orphaned_modules,
    list_languages,
    remove_language,
)


@pytest.fixture(autouse=True)
def _checkout_in_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(language, "_source_checkout_root", Path.cwd)


def _proc_error(stderr: str) -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(1, ["git"], stderr=stderr)


def _node_types_payload() -> str:
    return json.dumps(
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
    )


def _spec(name: str) -> LanguageSpec:
    return LanguageSpec(
        language=name,
        file_extensions=(f".{name}",),
        function_node_types=("function_definition",),
        class_node_types=("class_definition",),
        module_node_types=("module",),
        call_node_types=("call",),
    )


def _top_level_specs_keys(content: str) -> list[str]:
    specs = next(
        node
        for node in ast.parse(content).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "LANGUAGE_SPECS" for t in node.targets
        )
    )
    assert isinstance(specs.value, ast.Dict)
    return [key.value for key in specs.value.keys if isinstance(key, ast.Constant)]


def test_node_type_extraction_categorization_and_tree_sitter_json(
    tmp_path: Path,
) -> None:
    assert _extract_semantic_categories([]) == {}
    sem = _extract_semantic_categories(
        [
            {
                "type": "decl",
                "subtypes": [
                    {"type": "function_definition"},
                    {"type": "function_definition"},
                    {"type": "class_definition"},
                ],
            },
            {"type": "expr", "subtypes": [{"type": "function_call"}]},
            {"type": "identifier"},
        ]
    )
    assert {k: set(v) for k, v in sem.items()} == {
        "decl": {"function_definition", "class_definition"},
        "expr": {"function_call"},
    }

    cats = _categorize_node_types(
        sem, [{"type": "source_file", "root": True}, {"type": "id", "root": False}]
    )
    assert "function_definition" in cats.functions
    assert "function_call" not in cats.functions
    assert "function_call" in cats.calls
    assert "class_definition" in cats.classes
    assert "source_file" in cats.modules

    # _find_node_types_path & _parse_node_types_file.
    nt = tmp_path / "type_script" / "src" / "node-types.json"
    nt.parent.mkdir(parents=True)
    nt.write_text(_node_types_payload(), encoding="utf-8")
    assert _find_node_types_path(str(tmp_path), "type-script") == str(nt)
    assert _find_node_types_path(str(tmp_path), "missing") is None
    parsed_nt = _parse_node_types_file(str(nt))
    assert parsed_nt is not None
    assert "function_declaration" in parsed_nt.functions
    bad_nt = tmp_path / "bad.json"
    bad_nt.write_text("not json", encoding="utf-8")
    assert _parse_node_types_file(str(bad_nt)) is None

    # _parse_tree_sitter_json.
    cfg = tmp_path / "tree-sitter.json"
    cfg.write_text(
        json.dumps({"grammars": [{"name": "python", "file-types": ["py", ".pyw"]}]}),
        encoding="utf-8",
    )
    with patch("click.echo"):
        info = _parse_tree_sitter_json(str(cfg), "tree-sitter-python", None)
        custom = _parse_tree_sitter_json(str(cfg), "tree-sitter-python", "custom")
    assert info == LanguageInfo(name="python", extensions=[".py", ".pyw"])
    assert custom is not None
    assert custom.name == "custom"
    assert _parse_tree_sitter_json("/no/such/file.json", "g", None) is None
    cfg.write_text(json.dumps({"grammars": []}), encoding="utf-8")
    assert _parse_tree_sitter_json(str(cfg), "g", None) is None


def test_git_submodule_add_reinstall_and_prompt_helpers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with patch("codebase_rag.tools.language.subprocess.run") as run:
        assert _add_git_submodule(
            "https://example.com/r.git", "grammars/r", tmp_path
        ) == SubmoduleResult(success=True, grammar_path="grammars/r")
        assert run.call_args.kwargs["cwd"] == tmp_path

    with patch(
        "codebase_rag.tools.language.subprocess.run",
        side_effect=_proc_error("fatal: repository does not exist"),
    ):
        assert (
            _add_git_submodule("https://example.com/r.git", "grammars/r", tmp_path)
            is None
        )
    assert "Repository not found" in capsys.readouterr().err

    with patch(
        "codebase_rag.tools.language.subprocess.run",
        side_effect=[
            _proc_error("already exists in the index"),
            MagicMock(),
            MagicMock(),
            MagicMock(),
        ],
    ):
        assert _add_git_submodule(
            "https://example.com/r.git", "grammars/r", tmp_path
        ) == SubmoduleResult(success=True, grammar_path="grammars/r", newly_added=False)

    assert (
        _handle_reinstall_failure(_proc_error("boom"), "grammars/r", tmp_path) is None
    )
    assert "boom" in capsys.readouterr().err
    assert (
        _handle_reinstall_failure(OSError("disk gone"), "grammars/r", tmp_path) is None
    )
    assert "disk gone" in capsys.readouterr().err

    with patch(
        "codebase_rag.tools.language.click.prompt", side_effect=["mylang", ".ml, .mli"]
    ):
        assert _prompt_for_language_info(None) == LanguageInfo(
            name="mylang", extensions=[".ml", ".mli"]
        )
    with patch(
        "codebase_rag.tools.language.click.prompt",
        side_effect=["fn", "cls", "mod", "call"],
    ):
        assert _prompt_for_node_categories() == NodeCategories(
            ["fn"], ["cls"], ["mod"], ["call"]
        )


def test_update_config_file_handles_tricky_layouts_and_crlf(tmp_path: Path) -> None:
    layouts = (
        "LANGUAGE_SPECS = {\n}\n\n_EXTENSION_TO_SPEC = {}\n",
        '"""LANGUAGE_SPECS docs"""\nLANGUAGE_FQN_SPECS = {}\nLANGUAGE_SPECS = {\n}\n',
        'LANGUAGE_SPECS = {\n    "tsx": LanguageSpec(language="tsx", extras={\n"jsx": "on",\n}),\n}\n',
        'DOC = "\x0c"\nLANGUAGE_SPECS = {\n}\n',
        'LANGUAGE_SPECS = {"a": LanguageSpec()}\n',
        'LANGUAGE_SPECS = {\n    "a": LanguageSpec()  # base\n}\n',
    )
    for i, text in enumerate(layouts):
        cfg = tmp_path / f"spec_{i}.py"
        cfg.write_text(text, encoding="utf-8")
        assert _update_config_file(cfg, "mylang", _spec("mylang")) is True
        content = cfg.read_text(encoding="utf-8")
        compile(content, str(cfg), "exec")
        assert "mylang" in _top_level_specs_keys(content), i

    crlf_cfg = tmp_path / "crlf.py"
    crlf_cfg.write_bytes(b"LANGUAGE_SPECS = {\r\n}\r\n")
    assert _update_config_file(crlf_cfg, "mylang", _spec("mylang")) is True
    assert b"\n" not in crlf_cfg.read_bytes().replace(b"\r\n", b"")

    broken = tmp_path / "broken.py"
    broken.write_text("LANGUAGE_SPECS = broken\n", encoding="utf-8")
    assert _update_config_file(broken, "mylang", _spec("mylang")) is False


def test_add_grammar_and_list_languages_commands() -> None:
    runner = CliRunner()
    assert runner.invoke(list_languages, []).exit_code == 0

    with runner.isolated_filesystem():
        gdir = Path("grammars/tree-sitter-mylang")
        (gdir / "src").mkdir(parents=True)
        (gdir / "tree-sitter.json").write_text(
            json.dumps({"grammars": [{"name": "mylang", "file-types": ["ml"]}]}),
            encoding="utf-8",
        )
        (gdir / "src" / "node-types.json").write_text(
            _node_types_payload(), encoding="utf-8"
        )
        cfg = Path("codebase_rag/language_spec.py")
        cfg.parent.mkdir(parents=True)
        cfg.write_text("LANGUAGE_SPECS = {\n}\n", encoding="utf-8")

        with patch("codebase_rag.tools.language.subprocess.run"):
            res = runner.invoke(add_grammar, ["mylang"])
        assert res.exit_code == 0
        assert '"mylang": LanguageSpec(' in cfg.read_text(encoding="utf-8")

        # Declined custom URL does not run git.
        with patch("codebase_rag.tools.language.subprocess.run") as run:
            declined = runner.invoke(
                add_grammar,
                ["mylang", "--grammar-url", "https://example.com/foo.git"],
                input="n\n",
            )
        assert declined.exit_code == 0
        run.assert_not_called()


def test_remove_language_command_and_safety_guards() -> None:
    runner = CliRunner()
    assert runner.invoke(remove_language, ["definitely-not-a-language"]).exit_code == 1

    with runner.isolated_filesystem():
        cfg = Path("codebase_rag/language_spec.py")
        cfg.parent.mkdir(parents=True)
        cfg.write_text(
            'LANGUAGE_FQN_SPECS = {\n    "foo": LanguageSpec(language="foo"),\n}\n'
            'LANGUAGE_SPECS = {\n    "foo": LanguageSpec(language="foo", file_extensions=(".foo",),\n'
            '        function_node_types=("function_definition",),\n    ),\n}\n',
            encoding="utf-8",
        )
        Path("grammars/tree-sitter-foo").mkdir(parents=True)
        modules = Path(".git/modules/grammars/tree-sitter-foo")
        modules.mkdir(parents=True)

        with (
            patch("codebase_rag.tools.language.LANGUAGE_SPECS", {"foo": _spec("foo")}),
            patch("codebase_rag.tools.language.subprocess.run"),
        ):
            res = runner.invoke(remove_language, ["foo"])
        assert res.exit_code == 0
        assert not modules.exists()
        content = cfg.read_text(encoding="utf-8")
        compile(content, "language_spec.py", "exec")
        assert _top_level_specs_keys(content) == []
        assert 'LANGUAGE_FQN_SPECS = {\n    "foo": LanguageSpec(' in content

        # Invalid removal span never corrupts config file.
        original = 'LANGUAGE_SPECS = {\n    "foo": LanguageSpec(language="foo"),\n}\n'
        cfg.write_text(original, encoding="utf-8")
        with (
            patch("codebase_rag.tools.language.LANGUAGE_SPECS", {"foo": _spec("foo")}),
            patch(
                "codebase_rag.tools.language._specs_entry_spans", return_value=[(0, 18)]
            ),
            patch("codebase_rag.tools.language.subprocess.run") as run,
        ):
            bad = runner.invoke(remove_language, ["foo"])
        assert bad.exit_code == 1
        assert cfg.read_text(encoding="utf-8") == original
        run.assert_not_called()


def test_cleanup_orphaned_modules_command() -> None:
    runner = CliRunner()
    with runner.isolated_filesystem():
        assert runner.invoke(cleanup_orphaned_modules, []).exit_code == 0

        tracked = Path(".git/modules/grammars/tree-sitter-kept")
        orphan = Path(".git/modules/grammars/tree-sitter-orphan")
        tracked.mkdir(parents=True)
        orphan.mkdir(parents=True)
        Path(".gitmodules").write_bytes(
            b'[submodule "grammars/tree-sitter-kept"]\r\n\tpath = grammars/tree-sitter-kept\r\n'
        )

        # Declining keeps orphan; confirming deletes orphan while keeping tracked.
        assert runner.invoke(cleanup_orphaned_modules, [], input="n\n").exit_code == 0
        assert orphan.exists()
        assert tracked.exists()
        assert runner.invoke(cleanup_orphaned_modules, [], input="y\n").exit_code == 0
        assert not orphan.exists()
        assert tracked.exists()
