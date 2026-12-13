# rusqlite 0.41 pulls in rsqlite-vfs, published from the sqlite-wasm-rs
# workspace without the MIT file the repository keeps at its root, so the
# licence list could not be generated. Its text is taken from a crate of the
# same repository under the same licence, and from nowhere else.

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import generate_rust_licenses as grl

_REPO = "https://github.com/Spxg/sqlite-wasm-rs"
_MIT = "MIT License\n\nCopyright (c) 2024 Spxg"


def _package(root: Path, name: str, licence_file: str | None) -> Path:
    directory = root / name
    directory.mkdir()
    if licence_file is not None:
        (directory / licence_file).write_text(_MIT, encoding=grl.ENCODING)
    return directory


def _text(
    crate: grl.Crate, crates: list[grl.Crate], found: dict[tuple[str, str], grl.Source]
) -> str:
    licence = grl.chosen_licence(crate)
    return grl.licence_text(
        crate, licence, grl.text_directories(crate, licence, crates, found)
    )


def test_a_crate_without_its_file_takes_its_repositorys_text(tmp_path: Path) -> None:
    vfs = grl.Crate("rsqlite-vfs", "0.2.0", "MIT")
    wasm = grl.Crate("sqlite-wasm-rs", "0.6.2", "MIT")
    found = {
        ("rsqlite-vfs", "0.2.0"): grl.Source(_package(tmp_path, "vfs", None), _REPO),
        ("sqlite-wasm-rs", "0.6.2"): grl.Source(
            _package(tmp_path, "wasm", "LICENSE"), _REPO
        ),
    }

    assert _text(vfs, [vfs, wasm], found) == _MIT


def test_a_crate_with_its_own_file_keeps_it(tmp_path: Path) -> None:
    own = _package(tmp_path, "own", "LICENSE-MIT")
    (own / "LICENSE-MIT").write_text("own text", encoding=grl.ENCODING)
    crate = grl.Crate("a", "1.0.0", "MIT OR Apache-2.0")
    sibling = grl.Crate("b", "1.0.0", "MIT")
    found = {
        ("a", "1.0.0"): grl.Source(own, _REPO),
        ("b", "1.0.0"): grl.Source(_package(tmp_path, "b", "LICENSE"), _REPO),
    }

    assert _text(crate, [crate, sibling], found) == "own text"


@pytest.mark.parametrize(
    ("sibling_licence", "sibling_repository"),
    [
        pytest.param("MIT", "https://github.com/someone/else", id="other-repository"),
        pytest.param("Apache-2.0", _REPO, id="other-licence"),
    ],
)
def test_no_text_is_borrowed_from_an_unrelated_crate(
    tmp_path: Path, sibling_licence: str, sibling_repository: str
) -> None:
    crate = grl.Crate("rsqlite-vfs", "0.2.0", "MIT")
    sibling = grl.Crate("other", "1.0.0", sibling_licence)
    found = {
        ("rsqlite-vfs", "0.2.0"): grl.Source(_package(tmp_path, "vfs", None), _REPO),
        ("other", "1.0.0"): grl.Source(
            _package(tmp_path, "other", "LICENSE"), sibling_repository
        ),
    }

    with pytest.raises(SystemExit, match="rsqlite-vfs 0.2.0: no MIT file"):
        _text(crate, [crate, sibling], found)


def test_a_crate_without_a_repository_looks_only_in_its_own_package(
    tmp_path: Path,
) -> None:
    crate = grl.Crate("lonely", "1.0.0", "MIT")
    sibling = grl.Crate("other", "1.0.0", "MIT")
    found = {
        ("lonely", "1.0.0"): grl.Source(_package(tmp_path, "lonely", None), None),
        ("other", "1.0.0"): grl.Source(_package(tmp_path, "other", "LICENSE"), None),
    }

    with pytest.raises(SystemExit, match="lonely 1.0.0: no MIT file"):
        _text(crate, [crate, sibling], found)


def test_a_crate_naming_its_file_in_lower_case_keeps_it(tmp_path: Path) -> None:
    # windows-sys and windows-link, from microsoft/windows-rs, ship
    # `license-mit` and `license-apache-2.0` (issue #3740).
    own = _package(tmp_path, "windows-sys", "license-mit")
    crate = grl.Crate("windows-sys", "0.61.2", "MIT OR Apache-2.0")
    found = {("windows-sys", "0.61.2"): grl.Source(own, None)}

    assert _text(crate, [crate], found) == _MIT


# tree-sitter-lean4 0.3.0 (issue #3838) declares MIT and packages no licence
# file, and its repository keeps none either, so there is no text to copy.
# For the crates named in `WITHOUT_LICENCE_FILE`, and only those, the notice
# is the SPDX text of the declared licence over the crate's own authors.

_LEAN = "tree-sitter-lean4"
_LEAN_REPO = "https://github.com/wvhulle/tree-sitter-lean"
_LEAN_AUTHORS = ("Willem Vanhulle <willemvanhulle@protonmail.com>",)


def _crate_text(
    crate: grl.Crate, crates: list[grl.Crate], found: dict[tuple[str, str], grl.Source]
) -> str:
    return grl.crate_licence_text(crate, grl.chosen_licence(crate), crates, found)


def test_a_crate_known_to_ship_no_licence_file_gets_the_spdx_text(
    tmp_path: Path,
) -> None:
    assert _LEAN in grl.WITHOUT_LICENCE_FILE
    crate = grl.Crate(_LEAN, "0.3.0", "MIT")
    found = {
        (_LEAN, "0.3.0"): grl.Source(
            _package(tmp_path, "lean", None), _LEAN_REPO, _LEAN_AUTHORS
        )
    }

    text = _crate_text(crate, [crate], found)

    assert text.startswith(grl.TEMPLATE_NOTE.format(licence="MIT"))
    assert "Copyright (c) Willem Vanhulle\n" in text
    # The holder's name, not an address to write to.
    assert "@" not in text
    assert "<year>" not in text
    assert "<copyright holders>" not in text
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text


def test_several_authors_are_all_named(tmp_path: Path) -> None:
    crate = grl.Crate(_LEAN, "0.3.0", "MIT")
    found = {
        (_LEAN, "0.3.0"): grl.Source(
            _package(tmp_path, "lean", None),
            _LEAN_REPO,
            ("Julian Berman", "Willem Vanhulle <w@example.org>"),
        )
    }

    text = _crate_text(crate, [crate], found)

    assert "Copyright (c) Julian Berman, Willem Vanhulle\n" in text


def test_a_listed_crate_that_ships_its_licence_keeps_its_own_text(
    tmp_path: Path,
) -> None:
    # The list is a fallback for a missing file, never a replacement for one:
    # a later release that packages its licence is quoted, not templated.
    crate = grl.Crate(_LEAN, "0.4.0", "MIT")
    found = {
        (_LEAN, "0.4.0"): grl.Source(
            _package(tmp_path, "lean", "LICENSE"), _LEAN_REPO, _LEAN_AUTHORS
        )
    }

    assert _crate_text(crate, [crate], found) == _MIT


def test_an_unlisted_crate_without_a_licence_file_is_still_refused(
    tmp_path: Path,
) -> None:
    crate = grl.Crate("someone-elses-grammar", "1.0.0", "MIT")
    found = {
        ("someone-elses-grammar", "1.0.0"): grl.Source(
            _package(tmp_path, "other", None), _LEAN_REPO, ("A. Author",)
        )
    }

    with pytest.raises(SystemExit, match="someone-elses-grammar 1.0.0: no MIT file"):
        _crate_text(crate, [crate], found)


@pytest.mark.parametrize("authors", [(), ("",), ("<only@an.address>",)])
def test_a_listed_crate_that_names_no_author_is_refused(
    tmp_path: Path, authors: tuple[str, ...]
) -> None:
    # A licence notice needs a copyright holder; none is invented.
    crate = grl.Crate(_LEAN, "0.3.0", "MIT")
    found = {
        (_LEAN, "0.3.0"): grl.Source(
            _package(tmp_path, "lean", None), _LEAN_REPO, authors
        )
    }

    with pytest.raises(SystemExit, match="tree-sitter-lean4 0.3.0: no author"):
        _crate_text(crate, [crate], found)


def test_a_listed_crate_under_a_licence_with_no_template_is_refused(
    tmp_path: Path,
) -> None:
    crate = grl.Crate(_LEAN, "0.3.0", "Zlib")
    found = {
        (_LEAN, "0.3.0"): grl.Source(
            _package(tmp_path, "lean", None), _LEAN_REPO, _LEAN_AUTHORS
        )
    }

    with pytest.raises(SystemExit, match="tree-sitter-lean4 0.3.0: no Zlib file"):
        _crate_text(crate, [crate], found)


# tree-sitter-typescript 0.23.2 (docs/reports/PHASE4_JSTS.md, section 3)
# declares MIT and packages no licence file, though its repository keeps one
# at its root. For the releases named in `REPOSITORY_TEXTS`, and only those,
# the notice is that file as the repository holds it at the release's tag.

_TYPESCRIPT = "tree-sitter-typescript"
_TYPESCRIPT_REPO = "https://github.com/tree-sitter/tree-sitter-typescript"
_TYPESCRIPT_AUTHORS = ("Max Brunsfeld <maxbrunsfeld@gmail.com>",)


def _typescript(tmp_path: Path, version: str, licence_file: str | None) -> str:
    crate = grl.Crate(_TYPESCRIPT, version, "MIT")
    found = {
        (_TYPESCRIPT, version): grl.Source(
            _package(tmp_path, "typescript", licence_file),
            _TYPESCRIPT_REPO,
            _TYPESCRIPT_AUTHORS,
        )
    }
    return _crate_text(crate, [crate], found)


def test_a_listed_release_without_its_file_gets_its_repositorys_copy(
    tmp_path: Path,
) -> None:
    copied = grl.REPOSITORY_TEXTS[(_TYPESCRIPT, "0.23.2")]

    text = _typescript(tmp_path, "0.23.2", None)

    assert text == copied.read_text(encoding=grl.ENCODING).strip()
    # The repository's own notice, not a template over the crate's authors.
    assert text.startswith(
        "The MIT License (MIT)\n\nCopyright (c) 2017 Max Brunsfeld\n"
    )
    assert not text.startswith(grl.TEMPLATE_NOTE.format(licence="MIT"))


def test_a_listed_release_that_ships_its_licence_keeps_its_own_text(
    tmp_path: Path,
) -> None:
    assert _typescript(tmp_path, "0.23.2", "LICENSE") == _MIT


def test_another_release_of_a_listed_crate_is_refused_until_looked_at(
    tmp_path: Path,
) -> None:
    # Its repository's file may have changed since the copy was made.
    with pytest.raises(SystemExit, match="tree-sitter-typescript 0.23.3: no MIT"):
        _typescript(tmp_path, "0.23.3", None)


def test_every_repository_copy_is_a_licence_text() -> None:
    for (name, version), copied in grl.REPOSITORY_TEXTS.items():
        text = copied.read_text(encoding=grl.ENCODING)
        assert copied.name == f"{name}-{version}.txt"
        assert "Permission is hereby granted, free of charge" in text
        assert "<copyright holders>" not in text


def test_the_path_crate_standing_in_for_a_runtime_is_not_third_party() -> None:
    # `shims/tree-sitter-0.25` is this project's own code under its own
    # licence; only the tree-sitter Cargo fetched is listed.
    listed = [
        crate.version for crate in grl.linked_crates() if crate.name == "tree-sitter"
    ]
    assert listed == ["0.27.2"]
    assert _LEAN in {crate.name for crate in grl.linked_crates()}


def test_the_committed_licence_file_is_current() -> None:
    assert grl.main(["--check"]) == 0, "run python scripts/generate_rust_licenses.py"


@pytest.mark.parametrize(
    "line",
    [
        "cgr_graph_rs v0.1.20 (/home/user/code-graph-rag/rust/cgr_graph_rs)|MIT",
        # `cargo tree` on Windows prints a path crate's directory with its drive.
        r"tree-sitter v0.25.10 (D:\a\code-graph-rag\rust\cgr_graph_rs\shims\tree-sitter-0.25)|MIT",
        r"cgr_graph_rs v0.1.20 (C:/work/code-graph-rag/rust/cgr_graph_rs)|MIT",
        r"cgr_graph_rs v0.1.20 (\\?\D:\a\code-graph-rag\rust\cgr_graph_rs)|MIT",
    ],
)
def test_a_crate_built_from_a_path_is_this_projects_own(line: str) -> None:
    match = grl.TREE_LINE.match(line.partition("|")[0])
    assert match is not None
    assert match["local"]


@pytest.mark.parametrize(
    "line",
    [
        "tree-sitter v0.27.2|MIT",
        # A git dependency is fetched, not this project's: third party.
        "tree-sitter-c v0.24.1 (https://github.com/vitali87/tree-sitter-c?rev=fa327ad#fa327ad9)|MIT",
    ],
)
def test_a_fetched_crate_is_third_party(line: str) -> None:
    # Negative.
    match = grl.TREE_LINE.match(line.partition("|")[0])
    assert match is not None
    assert not match["local"]
