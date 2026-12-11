# Try-with-resources variables and catch parameters are never typed by the
# default Java frontend (issue #3341): a call through one gets no CALLS edge,
# while the same declaration as a plain local binds `exact`. Every test here
# asserts the CALLS edge a typed variable produces, with a same-named decoy
# method on another class so an unqualified fallback cannot pass it.
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.tests.conftest import create_and_run_updater, get_relationships


def _write_pkg(root: Path, files: dict[str, str]) -> None:
    pkg = root / "com" / "example"
    pkg.mkdir(parents=True)
    for name, text in files.items():
        (pkg / name).write_text(text, encoding="utf-8")


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2]) for c in get_relationships(mock_ingestor, "CALLS")
    }


def _assert_calls(
    calls: set[tuple[str, str]],
    caller_suffix: str,
    target_suffix: str,
    decoy_suffix: str,
) -> None:
    assert any(
        f.endswith(caller_suffix) and t.endswith(target_suffix) for f, t in calls
    ), sorted(t for f, t in calls if f.endswith(caller_suffix))
    assert not any(
        f.endswith(caller_suffix) and t.endswith(decoy_suffix) for f, t in calls
    ), f"call wrongly bound to the decoy {decoy_suffix}"


_RES = "package com.example;\npublic class Res { public int read() { return 1; } }\n"
_OTHER = (
    "package com.example;\npublic class Other { public int read() { return 0; } }\n"
)
_APP_ERROR = (
    "package com.example;\n"
    "public class AppError extends RuntimeException {\n"
    '  public String detail() { return "a"; }\n'
    "}\n"
)
_OTHER_ERROR = (
    "package com.example;\n"
    "public class OtherError extends RuntimeException {\n"
    '  public String detail() { return "o"; }\n'
    "}\n"
)
_ERROR_DECOY = (
    "package com.example;\npublic class ErrorDecoy {\n"
    '  public String detail() { return "d"; }\n'
    "}\n"
)


def _run_pkg(root: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    _write_pkg(root, files)
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="java")
    return _calls(mock)


def _run_raw(root: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    mock = MagicMock()
    create_and_run_updater(root, mock, skip_if_missing="java")
    return _calls(mock)


def test_try_with_resources_explicit_var_final_multiple_and_factory(
    temp_repo: Path,
) -> None:
    calls = _run_pkg(
        temp_repo / "jtwr_basic",
        {
            "Res.java": (
                "package com.example;\n"
                "public class Res {\n"
                "  public int read() { return 1; }\n"
                "  public Wrap wrap() { return new Wrap(); }\n"
                "}\n"
            ),
            "Wrap.java": (
                "package com.example;\n"
                "public class Wrap { public int read() { return 2; } }\n"
            ),
            "Factory.java": (
                "package com.example;\n"
                "public class Factory { public Res make() { return new Res(); } }\n"
            ),
            "Other.java": _OTHER,
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  int twr() throws Exception {\n"
                "    try (Res r = new Res()) { return r.read(); }\n"
                "  }\n"
                "  int twrVar() throws Exception {\n"
                "    try (var r = new Res()) { return r.read(); }\n"
                "  }\n"
                "  int twrFinal() throws Exception {\n"
                "    try (final Res r = new Res()) { return r.read(); }\n"
                "  }\n"
                "  int two() throws Exception {\n"
                "    try (Res a = new Res(); Res b = new Res()) {\n"
                "      return a.read() + b.read();\n"
                "    }\n"
                "  }\n"
                "  int chained() throws Exception {\n"
                "    try (Res a = new Res(); var b = a.wrap()) { return b.read(); }\n"
                "  }\n"
                "  int factoryMade() throws Exception {\n"
                "    Factory f = new Factory();\n"
                "    try (Res r = f.make()) { return r.read(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    for caller in (
        ".Main.twr()",
        ".Main.twrVar()",
        ".Main.twrFinal()",
        ".Main.factoryMade()",
    ):
        _assert_calls(calls, caller, ".Res.read()", ".Other.read()")
    two_targets = {
        t for f, t in calls if f.endswith(".Main.two()") and t.endswith(".read()")
    }
    assert len(two_targets) == 1 and next(iter(two_targets)).endswith(".Res.read()")
    _assert_calls(calls, ".Main.chained()", ".Wrap.read()", ".Other.read()")


def test_try_with_resources_bare_nested_and_field_shadowing(temp_repo: Path) -> None:
    calls = _run_pkg(
        temp_repo / "jtwr_scope",
        {
            "Res.java": _RES,
            "Other.java": _OTHER,
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  Other r = new Other();\n"
                "  int bare() throws Exception {\n"
                "    Res local = new Res();\n"
                "    try (local) { return local.read(); }\n"
                "  }\n"
                "  int shadowed() throws Exception {\n"
                "    try (Res r = new Res()) { return r.read(); }\n"
                "  }\n"
                "  int nested() throws Exception {\n"
                "    try (Res a = new Res()) {\n"
                "      try (Res b = new Res()) { return a.read() + b.read(); }\n"
                "    }\n"
                "  }\n"
                "  int nestedShadowed() throws Exception {\n"
                "    try (Res a = new Res()) {\n"
                "      try (Res r = new Res()) { return r.read(); }\n"
                "    }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    for caller in (".Main.bare()", ".Main.shadowed()", ".Main.nestedShadowed()"):
        _assert_calls(calls, caller, ".Res.read()", ".Other.read()")
    nested_targets = {
        t for f, t in calls if f.endswith(".Main.nested()") and t.endswith(".read()")
    }
    assert len(nested_targets) == 1 and next(iter(nested_targets)).endswith(
        ".Res.read()"
    )


def test_catch_parameters_modifiers_multiple_and_imports(temp_repo: Path) -> None:
    calls = _run_pkg(
        temp_repo / "jcatch_basic",
        {
            "AppError.java": _APP_ERROR,
            "OtherError.java": _OTHER_ERROR,
            "ErrorDecoy.java": _ERROR_DECOY,
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  String caught() {\n"
                "    try { throw new AppError(); } catch (AppError e) { return e.detail(); }\n"
                "  }\n"
                "  String caughtMod() {\n"
                "    try { throw new AppError(); }\n"
                "    catch (final @Deprecated AppError e) { return e.detail(); }\n"
                "  }\n"
                "  String second() {\n"
                "    try { throw new OtherError(); } catch (OtherError e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    _assert_calls(calls, ".Main.caught()", ".AppError.detail()", ".ErrorDecoy.detail()")
    _assert_calls(
        calls, ".Main.caughtMod()", ".AppError.detail()", ".ErrorDecoy.detail()"
    )
    _assert_calls(
        calls, ".Main.second()", ".OtherError.detail()", ".ErrorDecoy.detail()"
    )

    # Explicit import wins over same-package class with same simple name.
    imp_calls = _run_raw(
        temp_repo / "jcatch_imp",
        {
            "com/example/AppError.java": _APP_ERROR,
            "other/AppError.java": (
                "package other;\n"
                "public class AppError extends RuntimeException {\n"
                '  public String detail() { return "ext"; }\n'
                "}\n"
            ),
            "com/example/Main.java": (
                "package com.example;\n"
                "import other.AppError;\n"
                "public class Main {\n"
                "  String imported() {\n"
                "    try { throw new AppError(); } catch (AppError e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    targets = {
        t
        for f, t in imp_calls
        if f.endswith(".Main.imported()") and t.endswith(".detail()")
    }
    assert any(".other.AppError." in t for t in targets), sorted(targets)
    assert not any(".example.AppError." in t for t in targets), sorted(targets)


def test_catch_parameter_shadows_field_in_outer_and_nested_try(
    temp_repo: Path,
) -> None:
    calls = _run_pkg(
        temp_repo / "jcatch_shadow",
        {
            "Res.java": _RES,
            "AppError.java": _APP_ERROR,
            "Other.java": (
                "package com.example;\n"
                'public class Other { public String detail() { return "other"; } }\n'
            ),
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  Other e = new Other();\n"
                "  String shadowedCatch() {\n"
                "    try { throw new AppError(); } catch (AppError e) { return e.detail(); }\n"
                "  }\n"
                "  String nestedCatchShadowed() throws Exception {\n"
                "    try (Res a = new Res()) {\n"
                "      try { throw new AppError(); } catch (AppError e) { return e.detail(); }\n"
                "    }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    _assert_calls(
        calls, ".Main.shadowedCatch()", ".AppError.detail()", ".Other.detail()"
    )
    _assert_calls(
        calls, ".Main.nestedCatchShadowed()", ".AppError.detail()", ".Other.detail()"
    )


def test_multi_catch_common_supertype_and_unrelated_negative(
    temp_repo: Path,
) -> None:
    base_calls = _run_pkg(
        temp_repo / "jmulti_common",
        {
            "BaseError.java": (
                "package com.example;\n"
                "public class BaseError extends RuntimeException {\n"
                '  public String detail() { return "base"; }\n'
                "}\n"
            ),
            "AppError.java": "package com.example;\npublic class AppError extends BaseError {}\n",
            "OtherError.java": "package com.example;\npublic class OtherError extends BaseError {}\n",
            "ErrorDecoy.java": _ERROR_DECOY,
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  String multi() {\n"
                "    try { throw new AppError(); }\n"
                "    catch (AppError | OtherError e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    _assert_calls(
        base_calls, ".Main.multi()", ".BaseError.detail()", ".ErrorDecoy.detail()"
    )

    unrelated_calls = _run_pkg(
        temp_repo / "jmulti_unrelated",
        {
            "AppError.java": _APP_ERROR,
            "OtherError.java": _OTHER_ERROR,
            "ErrorDecoy.java": _ERROR_DECOY,
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  String multiUnrelated() {\n"
                "    try { throw new AppError(); }\n"
                "    catch (AppError | OtherError e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    targets = {
        t
        for f, t in unrelated_calls
        if f.endswith(".Main.multiUnrelated()") and t.endswith(".detail()")
    }
    assert targets == set(), sorted(targets)


def test_multi_catch_qualified_nested_layouts_and_package_variants(
    temp_repo: Path,
) -> None:
    def _nested_files(
        pkg: str, outer_file: str, outer_mod: str = "public "
    ) -> dict[str, str]:
        return {
            "BaseError.java": (
                f"package {pkg};\n"
                "public class BaseError extends RuntimeException {\n"
                '  public String detail() { return "base"; }\n'
                "}\n"
            ),
            outer_file: (
                f"package {pkg};\n"
                f"{outer_mod}class Outer {{\n"
                "  public static class A extends BaseError {}\n"
                "  public static class B extends BaseError {}\n"
                "}\n"
            ),
            "ErrorDecoy.java": (
                f"package {pkg};\n"
                'public class ErrorDecoy { public String detail() { return "d"; } }\n'
            ),
            "Main.java": (
                f"package {pkg};\n"
                "public class Main {\n"
                "  String multi() {\n"
                "    try { throw new Outer.A(); }\n"
                f"    catch ({pkg}.Outer.A | {pkg}.Outer.B e) {{ return e.detail(); }}\n"
                "  }\n"
                "}\n"
            ),
        }

    # Standard nested, uppercase package, Maven layout, and flat `com.acme.java` package.
    layouts = [
        ("std", "com/example", "com.example", "Outer.java", "public ", {}),
        ("upper", "com/Example", "com.Example", "Outer.java", "public ", {}),
        (
            "maven",
            "src/main/java/com/example",
            "com.example",
            "Outer.java",
            "public ",
            {},
        ),
        ("flatjava", "com/acme/java", "com.acme.java", "Errors.java", "", {}),
        (
            "longmod",
            "com/example",
            "com.example",
            "Helpers.java",
            "",
            {
                "com/example/Helpers/Outer.java": "package com.example.Helpers;\npublic class Outer {}\n"
            },
        ),
    ]
    for name, rel_dir, pkg, outer_file, outer_mod, extra in layouts:
        files = {
            f"{rel_dir}/{fname}": text
            for fname, text in _nested_files(pkg, outer_file, outer_mod).items()
        }
        files.update(extra)
        calls = _run_raw(temp_repo / f"jmulti_{name}", files)
        _assert_calls(
            calls, ".Main.multi()", ".BaseError.detail()", ".ErrorDecoy.detail()"
        )


def test_multi_catch_qualified_wrong_package_subpackage_and_jdk_negatives(
    temp_repo: Path,
) -> None:
    # Wrong package (`example.Outer.A` vs `com.example.Outer.A`) never binds.
    wrong_pkg = _run_raw(
        temp_repo / "jneg_wrongpkg",
        {
            "com/example/BaseError.java": (
                "package com.example;\n"
                "public class BaseError extends RuntimeException {\n"
                '  public String detail() { return "base"; }\n'
                "}\n"
            ),
            "com/example/Outer.java": (
                "package com.example;\n"
                "public class Outer {\n"
                "  public static class A extends BaseError {}\n"
                "  public static class B extends BaseError {}\n"
                "}\n"
            ),
            "example/Main.java": (
                "package example;\n"
                "public class Main {\n"
                "  String multi() {\n"
                "    try { throw new RuntimeException(); }\n"
                "    catch (example.Outer.A | example.Outer.B e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    assert not {
        t
        for f, t in wrong_pkg
        if f.endswith(".Main.multi()") and t.endswith(".detail()")
    }

    # Subpackage stem with sibling `sub.java` never binds `com.example.Outer.A`.
    sub_pkg = _run_raw(
        temp_repo / "jneg_subpkg",
        {
            "com/example/sub/BaseError.java": (
                "package com.example.sub;\n"
                "public class BaseError extends RuntimeException {\n"
                '  public String detail() { return "base"; }\n'
                "}\n"
            ),
            "com/example/sub/Outer.java": (
                "package com.example.sub;\n"
                "class A extends BaseError {}\n"
                "class B extends BaseError {}\n"
            ),
            "com/example/sub.java": "package com.example;\npublic class sub {}\n",
            "com/example/Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  String multi() {\n"
                "    try { throw new RuntimeException(); }\n"
                "    catch (com.example.Outer.A | com.example.Outer.B e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    assert not {
        t for f, t in sub_pkg if f.endswith(".Main.multi()") and t.endswith(".detail()")
    }

    # Qualified JDK multi-catch never binds same-named first-party classes.
    jdk_trap = _run_pkg(
        temp_repo / "jneg_jdk",
        {
            "BaseError.java": (
                "package com.example;\n"
                "public class BaseError extends RuntimeException {\n"
                '  public String detail() { return "base"; }\n'
                "}\n"
            ),
            "IOException.java": (
                "package com.example;\n"
                'public class IOException extends BaseError { public String detail() { return "io"; } }\n'
            ),
            "SQLException.java": (
                "package com.example;\n"
                'public class SQLException extends BaseError { public String detail() { return "sql"; } }\n'
            ),
            "Main.java": (
                "package com.example;\n"
                "public class Main {\n"
                "  String jdkPair() {\n"
                "    try { throw new RuntimeException(); }\n"
                "    catch (java.io.IOException | java.sql.SQLException e) { return e.detail(); }\n"
                "  }\n"
                "}\n"
            ),
        },
    )
    assert not {
        t
        for f, t in jdk_trap
        if f.endswith(".Main.jdkPair()") and t.endswith(".detail()")
    }
