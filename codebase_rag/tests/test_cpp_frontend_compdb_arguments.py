from __future__ import annotations

import os

import pytest

from codebase_rag.parsers.cpp_frontend.compdb_args import parse_arguments


def test_dependency_and_output_options_go_with_their_values() -> None:
    arguments = [
        "-MD",
        "-MF",
        "/home/user/dep.d",
        "-MT",
        "first\nsecond",
        "-MQ",
        "quoted",
        "-MMD",
        "-MP",
        "-MJ",
        "fragment.json",
        "-c",
        "geometry.cpp",
        "-o",
        "geometry.o",
    ]
    assert parse_arguments(arguments, "geometry.cpp") == ["geometry.cpp"]


def test_parse_options_are_kept_in_both_value_forms() -> None:
    arguments = [
        "--driver-mode=g++",
        "-I",
        "inc",
        "-Iother",
        "-D",
        "SCALE=2",
        "-DWITH_SCALE",
        "-U",
        "NDEBUG",
        "-isystem",
        "sys",
        "-iquote",
        "quoted",
        "-idirafter",
        "after",
        "-include",
        "prefix.h",
        "-imacros",
        "macros.h",
        "-std=c++17",
        "-x",
        "c++",
        "-target",
        "x86_64-linux-gnu",
        "--sysroot",
        "/sysroot",
        "-nostdinc++",
        "-stdlib=libc++",
        "-fno-exceptions",
        "-fms-extensions",
        "-Wall",
        "-Wno-unused",
        "-O2",
        "-c",
        "geometry.cpp",
    ]
    assert parse_arguments(arguments, "geometry.cpp") == [
        "--driver-mode=g++",
        "-Iinc",
        "-Iother",
        "-DSCALE=2",
        "-DWITH_SCALE",
        "-UNDEBUG",
        "-isystemsys",
        "-iquotequoted",
        "-idirafterafter",
        "-includeprefix.h",
        "-imacrosmacros.h",
        "-std=c++17",
        "-xc++",
        "--target=x86_64-linux-gnu",
        "--sysroot=/sysroot",
        "-nostdinc++",
        "-stdlib=libc++",
        "-fno-exceptions",
        "-fms-extensions",
        "-Wall",
        "-Wno-unused",
        "-O2",
        "geometry.cpp",
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        ["-Xclang", "-dependency-file", "-Xclang", "dep.d"],
        ["-Wp,-MD,dep.d"],
        ["-Wl,-rpath,lib"],
        ["-Xpreprocessor", "-MD"],
        ["-Xlinker", "-Map=map.txt"],
        ["-mllvm", "-info-output-file=out.txt"],
        ["-fplugin=plugin.so"],
        ["-fpass-plugin=pass.so"],
        ["-fprofile-generate=profiles"],
        ["-fcrash-diagnostics-dir=crashes"],
        ["-ftime-trace", "-ftime-trace-granularity=1"],
        ["-fmodules", "-fmodules-cache-path=cache"],
        ["-fmodule-file=prebuilt.pcm"],
        ["-fmemory-profile=profiles"],
        ["-fdepscan=daemon", "-fdepscan-daemon=/tmp/daemon"],
        ["-fcas-plugin-path=plugin.so"],
        ["-fsome-later-option=out.txt"],
        ["-mllvm=-load=plugin.so"],
        ["-mthread-model", "single"],
        ["-module-dependency-dir", "deps"],
        ["--config=other.cfg"],
        ["-save-temps=obj"],
        ["--serialize-diagnostics", "diag.dia"],
        ["-include-pch", "prefix.pch"],
        ["-isystem-after", "late"],
        ["-working-directory", "/elsewhere"],
        ["--driver-mode=cpp"],
        ["@response.rsp"],
    ],
)
def test_options_that_write_or_load_are_dropped(arguments: list[str]) -> None:
    assert parse_arguments([*arguments, "-c", "a.c"], "a.c") == ["a.c"]


def test_feature_options_with_a_value_that_matters_are_kept() -> None:
    arguments = [
        "-ftemplate-depth=2048",
        "-fms-compatibility-version=19.30",
        "-fsanitize=address,undefined",
        "-fvisibility=hidden",
    ]
    assert parse_arguments([*arguments, "-c", "a.c"], "a.c") == [*arguments, "a.c"]


def test_target_features_are_kept() -> None:
    arguments = ["-mavx2", "-mno-sse4.2", "-m32", "-mfloat-abi=hard"]
    assert parse_arguments([*arguments, "-c", "a.c"], "a.c") == [*arguments, "a.c"]


def test_a_kept_option_never_takes_an_option_as_its_value() -> None:
    # `-I -MD` and an empty `-D ""` would leave clang reading the next
    # argument as an option or as the bare option's value.
    arguments = ["-I", "-MD", "-D", "", "-include", "-o", "-c", "a.c"]
    assert parse_arguments(arguments, "a.c") == ["a.c"]


def test_the_entry_file_replaces_the_inputs_where_the_first_stood() -> None:
    arguments = ["-x", "c++", "src/a.inc", "extra.o", "-x", "none", "--", "b.c"]
    assert parse_arguments(arguments, "src/a.inc") == ["-xc++", "src/a.inc", "-xnone"]


def test_an_entry_file_named_like_an_option_stays_a_file() -> None:
    assert parse_arguments(["-c", "-MD.c"], "-MD.c") == [
        os.path.join(os.curdir, "-MD.c")
    ]


def test_header_search_options_are_kept_in_both_value_forms() -> None:
    arguments = [
        "-iprefix",
        "/project/",
        "-iwithprefixinc",
        "-iwithprefixbefore",
        "first",
        "-iwithsysroot",
        "/usr/include",
        "-cxx-isystem",
        "sys",
        "-stdlib++-isystemlibcxx",
        "-resource-dir",
        "/clang/18",
        "-resource-dir=/clang/19",
    ]
    assert parse_arguments([*arguments, "-c", "a.cpp"], "a.cpp") == [
        "-iprefix/project/",
        "-iwithprefixinc",
        "-iwithprefixbeforefirst",
        "-iwithsysroot/usr/include",
        "-cxx-isystemsys",
        "-stdlib++-isystemlibcxx",
        "-resource-dir=/clang/18",
        "-resource-dir=/clang/19",
        "a.cpp",
    ]


def test_a_value_does_not_turn_its_option_into_a_longer_one() -> None:
    # Joined, clang would read `-iwithprefixbefore` with the value `hand`.
    arguments = ["-iwithprefix", "beforehand", "-c", "a.c"]
    assert parse_arguments(arguments, "a.c") == ["-iwithprefix", "beforehand", "a.c"]


@pytest.mark.parametrize("end", [[], ["--"]])
def test_an_unknown_option_s_value_is_not_taken_for_the_entry_file(
    end: list[str],
) -> None:
    arguments = ["-later-option", "/unused", "-x", "c++", "-c", *end, "src/a.h"]
    assert parse_arguments(arguments, "/project/src/a.h") == [
        "-xc++",
        "/project/src/a.h",
    ]


def test_an_entry_file_the_command_spells_otherwise_goes_last() -> None:
    arguments = ["-later-option", "/unused", "-x", "c++", "-c", "link.h"]
    assert parse_arguments(arguments, "a.h") == ["-xc++", "a.h"]
