"""How the rename cross-check reads which module an import names (#2564).

A module's last name does not say which module it is (`pkg.cache`,
`vendor.cache`, `pkg2.cache`), so an import is resolved to the module's
repo-relative path, from the importing file where the language says how.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from codebase_rag import constants as cs
from codebase_rag.editing.import_paths import (
    _RUST_GROUP,
    ImportReader,
    _expand_group,
    _go_specs,
    _python_from_parts,
    module_key,
    resolves_above,
    resolves_to,
    spelled_length,
    unique_match,
)
from codebase_rag.editing.occurrences import _WILDCARD_IMPORT


def _write(root: Path, *paths: str) -> None:
    for rel in paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def _named(
    root: Path,
    importer: str,
    language: cs.SupportedLanguage,
    statement: str,
    target: str,
) -> bool:
    paths = ImportReader(root, importer, language).read(statement).paths
    key = module_key(target)
    length = spelled_length(root, target)
    return any(resolves_to(path, key, length) for path in paths)


def test_import_path_resolution_across_languages(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "pkg/sub/__init__.py", "src/lib.rs")
    cases = [
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from pkg.cache import x",
            "pkg/cache.py",
            True,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from vendor.cache import x",
            "pkg/cache.py",
            False,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from pkg2.cache import x",
            "pkg/cache.py",
            False,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from cache import x",
            "pkg/cache.py",
            False,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "import pkg.cache as c",
            "pkg/cache.py",
            True,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from pkg import cache",
            "pkg/cache.py",
            True,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "pkg/use.py",
            "from .cache import x",
            "pkg/cache.py",
            True,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "pkg/sub/use.py",
            "from ..cache import x",
            "pkg/cache.py",
            True,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from .cache import x",
            "pkg/cache.py",
            False,
        ),
        (
            cs.SupportedLanguage.JS,
            "src/app/use.js",
            "import { x } from '../cache.js';",
            "src/cache.js",
            True,
        ),
        (
            cs.SupportedLanguage.JS,
            "src/use.js",
            "import { x } from './lib/cache.js';",
            "src/cache.js",
            False,
        ),
        (
            cs.SupportedLanguage.JS,
            "src/use.js",
            "import * as c from './cache';",
            "src/cache/index.js",
            True,
        ),
        (
            cs.SupportedLanguage.JS,
            "src/use.js",
            "import { x } from 'cache';",
            "src/cache.js",
            False,
        ),
        (
            cs.SupportedLanguage.RUST,
            "src/cmd/get.rs",
            "use crate::cache::make;",
            "src/cache.rs",
            True,
        ),
        (
            cs.SupportedLanguage.RUST,
            "src/cmd/get.rs",
            "use super::cache::make;",
            "src/cmd/cache.rs",
            True,
        ),
        (
            cs.SupportedLanguage.RUST,
            "src/cmd/get.rs",
            "use super::cache::make;",
            "src/cache.rs",
            False,
        ),
        (
            cs.SupportedLanguage.RUST,
            "src/cmd/get.rs",
            "use crate::{frame, cache::make};",
            "src/cache.rs",
            True,
        ),
        (
            cs.SupportedLanguage.JAVA,
            "src/main/java/c/Use.java",
            "import a.Greeter;",
            "src/main/java/a/Greeter.java",
            True,
        ),
        (
            cs.SupportedLanguage.JAVA,
            "src/main/java/c/Use.java",
            "import b.Greeter;",
            "src/main/java/a/Greeter.java",
            False,
        ),
        (
            cs.SupportedLanguage.GO,
            "cmd/main.go",
            'import "example.com/proj/pkg/cache"',
            "pkg/cache/cache.go",
            True,
        ),
        (
            cs.SupportedLanguage.GO,
            "cmd/main.go",
            'import "example.com/vendor/cache"',
            "pkg/cache/cache.go",
            False,
        ),
    ]
    for language, importer, statement, target, named in cases:
        assert _named(tmp_path, importer, language, statement, target) is named, (
            language,
            statement,
        )


def test_python_standalone_and_stub_packages(tmp_path: Path) -> None:
    assert _named(
        tmp_path,
        "scripts/run.py",
        cs.SupportedLanguage.PYTHON,
        "from cache import x",
        "scripts/cache.py",
    )
    _write(tmp_path, "stubpkg/__init__.pyi")
    for statement, named in [
        ("from stubpkg.cache import x", True),
        ("from cache import x", False),
    ]:
        assert (
            _named(
                tmp_path,
                "app/use.py",
                cs.SupportedLanguage.PYTHON,
                statement,
                "stubpkg/cache.pyi",
            )
            is named
        )


def test_package_above_module_and_import_bindings(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "src/lib.rs")
    for language, importer, statement, name, above in [
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from pkg import Cache",
            "Cache",
            True,
        ),
        (
            cs.SupportedLanguage.PYTHON,
            "app/use.py",
            "from cachetools import Cache",
            "Cache",
            False,
        ),
        (
            cs.SupportedLanguage.RUST,
            "src/cmd/get.rs",
            "use crate::Parse;",
            "Parse",
            True,
        ),
    ]:
        target = (
            "pkg/cache.py"
            if language is cs.SupportedLanguage.PYTHON
            else "src/parse.rs"
        )
        bound = (
            ImportReader(tmp_path, importer, language).read(statement).bindings[name]
        )
        key = module_key(target)
        length = spelled_length(tmp_path, target)
        assert any(resolves_above(path, key, length) for path in bound) is above
        assert not any(resolves_to(path, key, length) for path in bound)

    reader = ImportReader(tmp_path, "app/use.py", cs.SupportedLanguage.PYTHON)
    assert sorted(reader.read("from pkg import cache as c, other").bindings) == [
        "c",
        "other",
    ]
    assert [p.segments for p in reader.read("import pkg.cache").bindings["pkg"]] == [
        ("pkg",)
    ]
    assert [
        p.segments for p in reader.read("import pkg.cache as pc").bindings["pc"]
    ] == [("pkg", "cache")]


def test_unique_match_disambiguates_multiple_roots(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "src/pkg/__init__.py", "pkg2/__init__.py")
    reader = ImportReader(tmp_path, "pkg/use.py", cs.SupportedLanguage.PYTHON)
    for statement, twin, verdict in [
        ("from pkg.cache import Cache", False, True),
        ("from pkg.cache import Cache", True, False),
        ("from .cache import Cache", True, True),
        ("from pkg2.cache import Cache", False, False),
        ("from vendor.cache import Cache", False, None),
    ]:
        rivals = ("pkg2/cache.py", "src/pkg/cache.py") if twin else ("pkg2/cache.py",)
        modules = (
            (
                module_key("pkg/cache.py"),
                spelled_length(tmp_path, "pkg/cache.py"),
                True,
            ),
            *(
                (module_key(path), spelled_length(tmp_path, path), False)
                for path in rivals
            ),
        )
        paths = reader.read(statement).bindings["Cache"]
        assert unique_match(paths, modules) is verdict


def test_import_statement_parsers_and_wildcards(tmp_path: Path) -> None:
    for statement, parts in [
        ("from pkg.cache import x", ("", "pkg.cache", "x")),
        ("  from\tpkg  import  x, y", ("", "pkg", "x, y")),
        ("from .cache import Cache as C", (".", "cache", "Cache as C")),
        ("from .. import (a,\n    b)", ("..", "", "(a,\n    b)")),
        ("import pkg.cache", None),
        ("from pkg import", None),
        ("from .import x", None),
    ]:
        assert _python_from_parts(statement) == parts

    for statement, specs in [
        ('"a/b"', [("", "a/b")]),
        ('f "a/b"', [("f", "a/b")]),
        (
            'import (\n\t_ "a"\n\tx "b/c"\n\t"d"\n)',
            [("_", "a"), ("x", "b/c"), ("", "d")],
        ),
        ('f""', []),
    ]:
        assert list(_go_specs(statement)) == specs

    for statement, expanded in [
        (
            "use crate::{Parse, frame::Frame as F};",
            "use crate::Parse crate::frame::Frame as F;",
        ),
        ("use a :: b :: {c};", "use a :: b :: c;"),
        ("use a::b;", "use a::b;"),
    ]:
        assert _RUST_GROUP.sub(_expand_group, statement) == expanded

    reader = ImportReader(tmp_path, "src/use.rs", cs.SupportedLanguage.RUST)
    assert [p.segments for p in reader.read("use a :: b . c;").paths] == [
        ("a", "b", "c")
    ]

    for source, spans in [
        (b"from pkg import *", [(9, 17)]),
        (b"use crate::util::*;", [(15, 18)]),
        (b"from pkg import x", []),
        (b"reimport *", []),
    ]:
        assert [found.span() for found in _WILDCARD_IMPORT.finditer(source)] == spans


_LONG = 50_000


def test_a_long_statement_is_read_without_backtracking() -> None:
    cases: list[tuple[Callable[[Any], object], str | bytes, object]] = [
        (_python_from_parts, "from" + " " * _LONG + "!", None),
        (_python_from_parts, "from " + "." * _LONG + "!", None),
        (lambda text: list(_go_specs(text)), "a" * _LONG, []),
        (partial(_RUST_GROUP.sub, _expand_group), "a::" * _LONG, "a::" * _LONG),
        (_WILDCARD_IMPORT.findall, b"import" + b" " * _LONG, []),
    ]
    for read, text, expected in cases:
        assert read(text) == expected
