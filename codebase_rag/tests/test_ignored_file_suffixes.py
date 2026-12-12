"""Vendored minified bundles must not enter the graph (#1636).

Indexing a repository that ships generated API documentation pulled the
documentation's vendored JavaScript in with it. On Alamofire, `jquery.min.js`
alone contributed 1192 `Function` nodes against 1385 for the whole Swift
library, and every `CALLS` edge in the project came from the docs tree. The
node names are whatever the minifier left behind (`v`, `y`, `ce`, `fe`), so
they are unsearchable and they outnumber the real symbols.

`IGNORE_SUFFIXES` is the list that already exists for this category, but it was
consumed under two different rules. `watch.CodeChangeEventHandler._is_relevant` tests
`path.name.endswith(suffix)`, which honours a compound ending; both
`path_utils` sites tested `path.suffix`, and `Path("jquery.min.js").suffix` is
`".js"`, never `".min.js"`. Two consequences, both covered below:

* Adding `".min.js"` to the frozenset alone would have matched NOTHING. A test
  asserting `".min.js" in IGNORE_SUFFIXES` passes against exactly that broken
  change, so every test here drives the production walk instead.
* The `"~"` entry was already dead for the indexer while live for the watcher,
  so the two disagreed about which files belong in the graph.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from watchdog.events import FileModifiedEvent

import codebase_rag.constants.languages as cs
from codebase_rag.utils.path_utils import should_skip_rel_file, walk_eligible_files
from codebase_rag.watch import CodeChangeEventHandler

# Kept out of the graph: machine-generated, never hand-edited.
SKIPPED = (
    "docs/js/jquery.min.js",
    "docs/css/site.min.css",
    "src/notes.py~",
    "src/stale.pyc",
)
# Kept in. The last three are near-misses that share the letters "min" without
# the compound ending, which is the axis that decides whether the new rule is
# an `endswith` on the filename or a sloppy substring test.
INDEXED = (
    "src/app.js",
    "src/site.css",
    "Sources/Model.swift",
    "src/min.js",
    "src/admin.js",
    "src/jquery.min.js.map",
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "Alamofire"
    for rel in (*SKIPPED, *INDEXED):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("function f() {}\n", encoding="utf-8")
    return repo


def _walked(repo: Path) -> set[str]:
    return {rel for _dirpath, _fname, rel in walk_eligible_files(repo)}


def test_minified_bundles_and_whole_name_suffix_rules(
    repo: Path, tmp_path: Path
) -> None:
    for part in ("docs", "js", "css", "src", "Sources"):
        assert part not in cs.IGNORE_PATTERNS
    assert _walked(repo) == set(INDEXED)

    # Stemless endings (`~`, `.min.js`, `.min.css`) are skipped; real sources kept.
    stemless = tmp_path / "stemless"
    (stemless / "src").mkdir(parents=True)
    for name in ("~", ".min.js", ".min.css"):
        (stemless / "src" / name).write_text("x\n", encoding="utf-8")
    (stemless / "src" / "real.py").write_text("x = 1\n", encoding="utf-8")
    assert _walked(stemless) == {"src/real.py"}

    # Directory named like a bundle is still walked; object endings exact-match.
    dir_repo = tmp_path / "dir_bundle"
    (dir_repo / "assets.min.js").mkdir(parents=True)
    (dir_repo / "assets.min.js" / "app.js").write_text("x\n", encoding="utf-8")
    (dir_repo / "assets.min.js" / "vendor.min.js").write_text("x\n", encoding="utf-8")
    for name in ("main.rs", "Foo.java", "data.aa", "cargo.toml", "libx.a", "x.o"):
        (dir_repo / name).write_text("x\n", encoding="utf-8")
    assert _walked(dir_repo) == {
        "assets.min.js/app.js",
        "main.rs",
        "Foo.java",
        "data.aa",
        "cargo.toml",
    }


def test_unignore_precedence_for_bundles_and_compiled_output(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "build" / "js").mkdir(parents=True)
    (repo / "build" / "js" / "jquery.min.js").write_text("x\n", encoding="utf-8")
    (repo / "build" / "js" / "hand.js").write_text("x\n", encoding="utf-8")
    (repo / "build" / "out.pyc").write_text("x\n", encoding="utf-8")

    # Built-in `build` hides everything without `!`.
    assert not list(walk_eligible_files(repo))

    # Unignoring the directory rescues hand.js but not jquery.min.js or out.pyc.
    assert {
        rel
        for _d, _f, rel in walk_eligible_files(
            repo, unignore_paths=frozenset({"build"})
        )
    } == {"build/js/hand.js"}

    # Exact `!` rescues `.min.js` but never compiled output `.pyc`.
    assert {
        rel
        for _d, _f, rel in walk_eligible_files(
            repo,
            unignore_paths=frozenset(
                {"build", "build/js/jquery.min.js", "build/out.pyc"}
            ),
        )
    } == {"build/js/hand.js", "build/js/jquery.min.js"}


def test_indexer_and_watcher_agree_on_suffixes_unignores_and_repo_location(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Watcher and indexer agree on every skipped and indexed fixture file.
    walked = _walked(repo)
    rel_handler = CodeChangeEventHandler(updater=MagicMock())
    for rel in (*SKIPPED, *INDEXED):
        assert rel_handler._is_relevant(rel) == (rel in walked), rel

    # Rescued bundle agrees between walk, _is_relevant, and dispatch (by path & bare name).
    rel = "docs/js/jquery.min.js"
    target = tmp_path / "watched" / rel
    target.parent.mkdir(parents=True)
    target.write_text("x\n", encoding="utf-8")
    w_root = tmp_path / "watched"

    unignore = frozenset({rel})
    assert not should_skip_rel_file(rel, ("docs", "js"), unignore_paths=unignore)

    for patterns, expected in (
        (unignore, True),
        (frozenset({"jquery.min.js"}), True),
        (None, False),
    ):
        updater = MagicMock()
        updater.unignore_paths = patterns
        updater.repo_path = w_root
        h = CodeChangeEventHandler(updater=updater, debounce_seconds=0)
        assert h._is_relevant(str(target)) is expected, patterns
        seen: list[object] = []
        monkeypatch.setattr(h, "_process_change", seen.append)
        h.dispatch(FileModifiedEvent(str(target)))
        assert bool(seen) is expected, patterns

    # Ignored components above the repo root do not hide repo files, while ones inside do.
    nested_repo = tmp_path / "tmp" / "node_modules" / "repo"
    (nested_repo / "src").mkdir(parents=True)
    source = nested_repo / "src" / "app.py"
    source.write_text("x\n", encoding="utf-8")
    inside = nested_repo / "node_modules" / "dep.js"
    inside.parent.mkdir()
    inside.write_text("x\n", encoding="utf-8")
    loc_updater = MagicMock()
    loc_updater.unignore_paths = None
    loc_updater.repo_path = nested_repo
    loc_handler = CodeChangeEventHandler(updater=loc_updater)
    assert loc_handler._is_relevant(str(source))
    assert not loc_handler._is_relevant(str(inside))
