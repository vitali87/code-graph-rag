# A Rust method in an `impl <ExternalTrait> for Type` block is invoked through
# the external trait's dispatch by code outside the graph (the stdlib calls
# `io::Read::read`, serde calls its `Visitor` methods, the `log` facade calls
# `Log::log`), so no first-party call site can ever prove it live and it
# reported dead: 26 of ripgrep's 221 remaining candidates were these. Flag the
# whole impl block's methods so the dead-code surfaces root them (issue #1048).


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater


def _method_props(mock_ingestor: MagicMock) -> dict[str, dict]:
    # Mirror the ingestor's MERGE ... SET n += props semantics: the deferred
    # overrides_external row merges into the full row ingested during Pass 2.
    props: dict[str, dict] = {}
    for c in mock_ingestor.ensure_node_batch.call_args_list:
        if c.args[0] == cs.NodeLabel.METHOD:
            props.setdefault(c.args[1][cs.KEY_QUALIFIED_NAME], {}).update(c.args[1])
    return props


def _build(root: Path, mock_ingestor: MagicMock, files: dict[str, str]) -> dict:
    root.mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[package]\nname = "fixture"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    src = root / "src"
    src.mkdir()
    for name, text in files.items():
        (src / name).write_text(text, encoding="utf-8")
    create_and_run_updater(root, mock_ingestor, skip_if_missing="rust")
    return _method_props(mock_ingestor)


def _prop(props: dict[str, dict], suffix: str) -> dict:
    # Exactly one match, or the assertion the caller makes is about a node it
    # did not mean: the decoy fixtures turn on selecting the right one.
    matches = [(k, v) for k, v in props.items() if k.endswith(suffix)]
    assert len(matches) == 1, f"{suffix} matched {[k for k, _ in matches]}"
    return matches[0][1]


def _write_workspace(project: Path, files: dict[str, str]) -> None:
    project.mkdir(parents=True)
    for name, text in files.items():
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _workspace_files(printer_dep: str, use_head: str) -> dict[str, str]:
    return {
        "Cargo.toml": '[workspace]\nmembers = ["searcher", "printer"]\n',
        "searcher/Cargo.toml": '[package]\nname = "grep-searcher"\nversion = "0.1.0"\n',
        # Declared in a submodule and re-exported from the crate root, so the
        # importing crate's spelling reaches it through the re-export:
        # exactly ripgrep's grep_searcher::Sink.
        "searcher/src/lib.rs": "pub mod sink;\npub use crate::sink::Sink;\n",
        "searcher/src/sink.rs": "pub trait Sink {\n    fn matched(&mut self) -> u8;\n}\n",
        "printer/Cargo.toml": (
            '[package]\nname = "printer"\nversion = "0.1.0"\n\n'
            f"[dependencies]\n{printer_dep}\n"
        ),
        "printer/src/lib.rs": (
            f"use {use_head}::Sink;\n"
            "\n"
            "pub struct JSON;\n"
            "\n"
            "impl Sink for JSON {\n"
            "    fn matched(&mut self) -> u8 {\n"
            "        1\n"
            "    }\n"
            "}\n"
        ),
    }


def test_scoped_stdlib_trait_impl_is_flagged(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `impl std::io::Read for Reader`: the trait is spelled as a scoped path
    # whose head is the stdlib, and an inherent method on the same type stays
    # an ordinary candidate.
    props = _build(
        temp_repo / "rsstd",
        mock_ingestor,
        {
            "lib.rs": (
                "pub struct Reader;\n"
                "\n"
                "impl std::io::Read for Reader {\n"
                "    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {\n"
                "        Ok(buf.len())\n"
                "    }\n"
                "}\n"
                "\n"
                "impl Reader {\n"
                "    fn helper(&self) -> usize {\n"
                "        0\n"
                "    }\n"
                "}\n"
            )
        },
    )
    read = _prop(props, "Reader.read")
    helper = _prop(props, "Reader.helper")
    assert read.get(cs.KEY_OVERRIDES_EXTERNAL) is True, read
    assert not helper.get(cs.KEY_OVERRIDES_EXTERNAL), helper


def test_generic_external_trait_impl_is_flagged(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A generic trait head (`impl FromIterator<u8> for Seq`) names the same
    # external contract; the type argument must not defeat the match.
    props = _build(
        temp_repo / "rsgeneric",
        mock_ingestor,
        {
            "lib.rs": (
                "pub struct Seq(Vec<u8>);\n"
                "\n"
                "impl FromIterator<u8> for Seq {\n"
                "    fn from_iter<I: IntoIterator<Item = u8>>(it: I) -> Seq {\n"
                "        Seq(it.into_iter().collect())\n"
                "    }\n"
                "}\n"
            )
        },
    )
    assert _prop(props, "Seq.from_iter").get(cs.KEY_OVERRIDES_EXTERNAL) is True


def test_first_party_trait_impl_is_not_flagged(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A trait declared in this project dispatches through OVERRIDES liveness,
    # so flagging its impls would permanently root genuinely dead code.
    props = _build(
        temp_repo / "rsown",
        mock_ingestor,
        {
            "lib.rs": (
                "pub trait Greeter {\n"
                "    fn hi(&self) -> u8;\n"
                "}\n"
                "\n"
                "pub struct En;\n"
                "\n"
                "impl Greeter for En {\n"
                "    fn hi(&self) -> u8 {\n"
                "        1\n"
                "    }\n"
                "}\n"
            )
        },
    )
    hi = _prop(props, "En.hi")
    assert not hi.get(cs.KEY_OVERRIDES_EXTERNAL), hi


def test_workspace_sibling_crate_trait_impl_is_not_flagged(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The trait belongs to another WORKSPACE member, reached by its crate
    # name (`use grep_searcher::Sink`). The name resolves to no registered
    # trait here, but the manifest proves the head first-party, and rooting
    # on unresolvedness alone would permanently hide the impls of every
    # cross-crate trait in a workspace: ripgrep's whole Sink surface.
    project = temp_repo / "rs_ws_trait"
    _write_workspace(
        project,
        _workspace_files('grep-searcher = { path = "../searcher" }', "grep_searcher"),
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    matched = _prop(_method_props(mock_ingestor), "JSON.matched")
    assert not matched.get(cs.KEY_OVERRIDES_EXTERNAL), matched
