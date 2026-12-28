from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag.parsers.cpp_frontend import (
    cpp_frontend_available,
    run_cpp_frontend,
    run_cpp_frontend_hybrid,
)
from codebase_rag.tests.conftest import get_nodes, get_relationships
from codebase_rag.types_defs import PropertyDict

pytestmark = pytest.mark.skipif(
    not cpp_frontend_available(),
    reason="libclang not available",
)


_GEOMETRY_H = """\
#ifndef GEOMETRY_H
#define GEOMETRY_H
#define AREA(w, h) ((w) * (h))
int rect_area(int w, int h);
#endif
"""


_SCALE_H = "#define SCALE 2\n"


_GEOMETRY_SRC = """\
#include "geometry.h"
#include "scale.h"
int rect_area(int w, int h) { return AREA(w, h) * SCALE; }
"""


def _entry(directory: Path, source: str, *flags: str) -> dict[str, str | list[str]]:
    return {
        "directory": str(directory),
        "file": source,
        "arguments": ["c++", "-std=c++17", *flags, "-c", source],
    }


def _write_geometry(root: Path, relative: bool) -> None:
    # `-Iinc` is relative too: scale.h is only reachable through it.
    root.mkdir()
    (root / "inc").mkdir()
    (root / "geometry.h").write_text(_GEOMETRY_H, encoding="utf-8")
    (root / "inc" / "scale.h").write_text(_SCALE_H, encoding="utf-8")
    (root / "geometry.cpp").write_text(_GEOMETRY_SRC, encoding="utf-8")
    if relative:
        entry = _entry(root, "geometry.cpp", "-Iinc")
    else:
        entry = _entry(root, str(root / "geometry.cpp"), f"-I{root / 'inc'}")
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")


def _functions(ingestor: MagicMock) -> dict[str, PropertyDict]:
    return {
        c.args[1][cs.KEY_QUALIFIED_NAME]: c.args[1]
        for c in get_nodes(ingestor, cs.NodeLabel.FUNCTION)
    }


def _imports(ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(ingestor, cs.RelationshipType.IMPORTS)
    }


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # cgr invoked with --repo-path from a directory unrelated to the repo
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def test_libclang_relative_compdb_entry_indexes_from_another_cwd(
    temp_repo: Path, elsewhere: Path
) -> None:
    root = temp_repo / "cpppure"
    _write_geometry(root, relative=True)
    ingestor = MagicMock()
    covered = run_cpp_frontend(ingestor, root, root.name, root)

    assert "geometry.cpp" in covered, sorted(covered)
    functions = _functions(ingestor)
    assert "cpppure.geometry.rect_area" in functions, sorted(functions)
    assert functions["cpppure.geometry.rect_area"][cs.KEY_ABSOLUTE_PATH] == (
        (root / "geometry.cpp").resolve().as_posix()
    )
    calls = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }
    assert ("cpppure.geometry.rect_area", "cpppure.geometry.h.AREA") in calls, sorted(
        calls
    )


def test_same_relative_name_in_two_directories_stays_two_files(
    temp_repo: Path, elsewhere: Path
) -> None:
    # Each TU spells its own files `main.cpp` and `./local.h`: resolved per
    # entry directory, a's include must not be taken for b's.
    root = temp_repo / "twodirs"
    root.mkdir()
    entries = []
    for name in ("a", "b"):
        sub = root / name
        sub.mkdir()
        (sub / "local.h").write_text(
            f"#define {name.upper()}_LIMIT 1\n", encoding="utf-8"
        )
        (sub / "main.cpp").write_text(
            f'#include "local.h"\nint {name}_main() {{ return {name.upper()}_LIMIT; }}\n',
            encoding="utf-8",
        )
        entries.append(_entry(sub, "main.cpp"))
    (root / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")
    ingestor = MagicMock()
    pending, _ = run_cpp_frontend_hybrid(ingestor, root, root.name, root)

    imports = _imports(ingestor)
    assert ("twodirs.a.main", "twodirs.a.local") in imports, sorted(imports)
    assert ("twodirs.b.main", "twodirs.b.local") in imports, sorted(imports)
    assert ("twodirs.b.main", "twodirs.a.local") not in imports, sorted(imports)
    assert {(p.rel_path, p.callee_qn) for p in pending} == {
        ("a/main.cpp", "twodirs.a.local.A_LIMIT"),
        ("b/main.cpp", "twodirs.b.local.B_LIMIT"),
    }, pending


def test_unloadable_translation_unit_is_reported_not_silent(
    temp_repo: Path, elsewhere: Path
) -> None:
    # A TU that genuinely cannot load (its source is gone) still skips, but
    # says which file it skipped instead of reporting success.
    root = temp_repo / "cppgone"
    _write_geometry(root, relative=True)
    (root / "geometry.cpp").unlink()
    messages: list[str] = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        pending, _ = run_cpp_frontend_hybrid(MagicMock(), root, root.name, root)
    finally:
        logger.remove(handler)
    assert pending == []
    assert any("geometry.cpp" in m for m in messages), messages


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows resolves `..` by text before following a link, so there "
    "`objdir/../main.cpp` names `cpplink/main.cpp` for clang and Python alike",
)
def test_parent_of_a_symlinked_directory_is_the_link_targets_parent(
    temp_repo: Path, elsewhere: Path
) -> None:
    # `objdir` points at `pkg/obj`, so the entry's `../main.cpp` is
    # `pkg/main.cpp`, the file clang loads, not a `main.cpp` at the root.
    root = temp_repo / "cpplink"
    (root / "pkg" / "obj").mkdir(parents=True)
    (root / "pkg" / "main.cpp").write_text(
        "int linked_main() { return 1; }\n", encoding="utf-8"
    )
    (root / "objdir").symlink_to(root / "pkg" / "obj", target_is_directory=True)
    entry = _entry(root / "objdir", "../main.cpp")
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")
    ingestor = MagicMock()
    covered = run_cpp_frontend(ingestor, root, root.name, root)

    assert "pkg/main.cpp" in covered, sorted(covered)
    functions = _functions(ingestor)
    assert "cpplink.pkg.main.linked_main" in functions, sorted(functions)
    assert functions["cpplink.pkg.main.linked_main"][cs.KEY_ABSOLUTE_PATH] == (
        (root / "pkg" / "main.cpp").resolve().as_posix()
    )


@pytest.mark.parametrize(
    "flags",
    [
        ("-MD", "-MF", "{out}", "-MT", "x"),
        ("-MMD", "-MF", "{out}"),
        ("-Wp,-MD,{out}",),
        (
            "-Xclang",
            "-dependency-file",
            "-Xclang",
            "{out}",
            "-Xclang",
            "-MT",
            "-Xclang",
            "x",
        ),
        ("-MJ", "{out}"),
    ],
    ids=["md", "mmd", "wp", "xclang", "mj"],
)
def test_output_options_in_a_compdb_entry_write_no_file(
    tmp_path: Path, elsewhere: Path, flags: tuple[str, ...]
) -> None:
    # Parsing needs only the options that change how the source reads; a
    # build's dependency and output files are not cgr's to write.
    root = tmp_path / "cppout"
    _write_geometry(root, relative=True)
    out = tmp_path / "dep.d"
    entry = _entry(root, "geometry.cpp", "-Iinc", *(f.format(out=out) for f in flags))
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")
    ingestor = MagicMock()
    covered = run_cpp_frontend(ingestor, root, root.name, root)

    assert not out.exists(), out.read_text(encoding="utf-8")
    assert "geometry.cpp" in covered, sorted(covered)
    assert "cppout.geometry.rect_area" in _functions(ingestor)


def test_separate_include_and_define_options_still_reach_the_parser(
    tmp_path: Path, elsewhere: Path
) -> None:
    # scale.h is reachable only through `-I inc`, and `scaled_area` exists
    # only when `-D WITH_SCALE` is given: both in the separate-value form.
    root = tmp_path / "cppflags"
    _write_geometry(root, relative=True)
    (root / "geometry.cpp").write_text(
        _GEOMETRY_SRC
        + "#ifdef WITH_SCALE\nint scaled_area(int w) { return SCALE * w; }\n#endif\n",
        encoding="utf-8",
    )
    entry = _entry(
        root, "geometry.cpp", "-I", "inc", "-D", "WITH_SCALE", "-o", "geometry.o"
    )
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")
    ingestor = MagicMock()
    run_cpp_frontend(ingestor, root, root.name, root)

    functions = _functions(ingestor)
    assert "cppflags.geometry.scaled_area" in functions, sorted(functions)
    calls = {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(ingestor, cs.RelationshipType.CALLS)
    }
    assert ("cppflags.geometry.scaled_area", "cppflags.inc.scale.SCALE") in calls, (
        sorted(calls)
    )
    assert not (root / "geometry.o").exists()


def test_code_for_a_target_feature_is_still_parsed(
    tmp_path: Path, elsewhere: Path
) -> None:
    root = tmp_path / "cpptarget"
    _write_geometry(root, relative=True)
    (root / "geometry.cpp").write_text(
        _GEOMETRY_SRC + "#ifdef __AVX2__\nint wide_area(int w) { return w; }\n#endif\n",
        encoding="utf-8",
    )
    entry = _entry(
        root, "geometry.cpp", "-Iinc", "-target", "x86_64-linux-gnu", "-mavx2"
    )
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")
    ingestor = MagicMock()
    run_cpp_frontend(ingestor, root, root.name, root)

    functions = _functions(ingestor)
    assert "cpptarget.geometry.wide_area" in functions, sorted(functions)


def test_an_msvc_entry_is_refused_rather_than_parsed_without_its_options(
    tmp_path: Path, elsewhere: Path
) -> None:
    # Its `/I` and `/D` are not kept, so what clang made of the file would
    # lack every header and macro they name.
    root = tmp_path / "cppmsvc"
    _write_geometry(root, relative=True)
    entry = {
        "directory": str(root),
        "file": "geometry.cpp",
        "arguments": ["cl.exe", "/nologo", "/TP", "/Iinc", "-c", "geometry.cpp"],
    }
    (root / "compile_commands.json").write_text(json.dumps([entry]), encoding="utf-8")
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        covered = run_cpp_frontend(MagicMock(), root, root.name, root)
    finally:
        logger.remove(sink)

    assert "geometry.cpp" not in covered
    assert any("could not parse" in message for message in messages), messages
