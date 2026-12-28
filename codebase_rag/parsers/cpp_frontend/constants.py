from __future__ import annotations

from ... import constants as cs

# libclang CursorKind members are registered dynamically, not static class
# attributes, so they are matched by the stable NAME string that
# `cursor.kind.name` yields at runtime, never via `ci.CursorKind.CLASS_DECL`
# (which trips ty's unresolved-attribute). Same as the eval oracle
# (evals/oracles/cpp_oracle.py).

TEMPLATE_INTEGRAL = "INTEGRAL"
TU_BUDGET_SECONDS = 60.0
KIND_CONSTRUCTOR = "CONSTRUCTOR"
KIND_CONVERSION = "CONVERSION_FUNCTION"
KIND_NAMESPACE = "NAMESPACE"
KIND_DESTRUCTOR = "DESTRUCTOR"
KIND_BASE_SPECIFIER = "CXX_BASE_SPECIFIER"
KIND_TRANSLATION_UNIT = "TRANSLATION_UNIT"
KIND_CALL_EXPR = "CALL_EXPR"
KIND_NEW_EXPR = "CXX_NEW_EXPR"
KIND_MACRO_DEFINITION = "MACRO_DEFINITION"
KIND_MACRO_INSTANTIATION = "MACRO_INSTANTIATION"
KIND_INCLUSION_DIRECTIVE = "INCLUSION_DIRECTIVE"
# clang driver flag: resolve relative paths against this directory
CLANG_WORKING_DIRECTORY_FLAG = "-working-directory"

# Compilation-database arguments libclang is given. A build's command also
# carries options that make the compiler write files (-MD -MF dep.d, -MJ,
# -Wp,-MD,..., -Xclang -dependency-file ...) or load code (-fplugin=), and
# libclang honours several of them while it parses, so only options that
# change how the source parses pass through; everything else is dropped.
CLANG_END_OF_OPTIONS = "--"
CLANG_OPTION_PREFIX = "-"
# Kept with their value, which is either the next argument or joined to the
# option (`-I inc`, `-Iinc`). Each is JoinedOrSeparate in clang's driver.
COMPDB_KEPT_VALUE_OPTIONS: tuple[str, ...] = (
    "-I",
    "-D",
    "-U",
    "-isystem",
    "-iquote",
    "-idirafter",
    "-iframework",
    "-iprefix",
    "-iwithprefix",
    "-iwithprefixbefore",
    "-iwithsysroot",
    "-cxx-isystem",
    "-stdlib++-isystem",
    "-include",
    "-imacros",
    "-isysroot",
    "-F",
    "-x",
)
# Kept with the next argument as their value; clang's driver takes these
# options only in the separate form (the joined forms are listed below).
COMPDB_KEPT_SEPARATE_OPTIONS: frozenset[str] = frozenset(
    {"-target", "--sysroot", "-resource-dir", "-arch"}
)
# clang's driver spells these with `=` too, and the joined form is a single
# argument, so nothing after it can be taken for its value.
COMPDB_JOINED_SPELLINGS: dict[str, str] = {
    "-target": "--target=",
    "--sysroot": "--sysroot=",
    "-resource-dir": "-resource-dir=",
}
# Kept flags with no value. libclang's database loader adds the driver mode
# the compiler's name implies (`c++` -> g++, which parses a .c file as C++).
# `cl` reads options in another syntax, none of which are kept. It stays so
# that libclang still refuses such an entry, with a warning, and leaves the
# file to tree-sitter, rather than parse it without its `/I` and `/D`.
COMPDB_KEPT_FLAGS: frozenset[str] = frozenset(
    {
        "--driver-mode=gcc",
        "--driver-mode=g++",
        "--driver-mode=cl",
        "-nostdinc",
        "-nostdinc++",
        "-nostdlibinc",
        "-nobuiltininc",
        "-undef",
        "-ansi",
        "-pedantic",
        "-pedantic-errors",
        "-pthread",
        "-w",
        "-ObjC",
        "-ObjC++",
    }
)
# Kept single arguments whose value is joined to the option.
COMPDB_KEPT_JOINED_PREFIXES: tuple[str, ...] = (
    "-std=",
    "--std=",
    "-stdlib=",
    "--target=",
    "--sysroot=",
    "-resource-dir=",
    "--gcc-toolchain=",
    "-march=",
    "-mcpu=",
    "-mtune=",
    "-mabi=",
    "-mfpu=",
    "-mfloat-abi=",
    "-mmacos-version-min=",
    "-mmacosx-version-min=",
    "-mios-version-min=",
    "-miphoneos-version-min=",
    "-O",
)
# Target features, such as -mavx2, define macros the source tests for. Kept
# without a value; those that take one are listed above or below.
COMPDB_TARGET_PREFIX = "-m"
# `-module-dependency-dir` writes files, and is no target feature.
COMPDB_DROPPED_TARGET_PREFIXES: tuple[str, ...] = ("-module",)
# Language (-f) and warning (-W) options are kept as a family, minus the
# members below and the -f options with a value that is not listed.
COMPDB_FEATURE_PREFIX = "-f"
COMPDB_WARNING_PREFIX = "-W"
# -Wp, -Wl, -Wa and the like hand the text after the comma to another tool
# (`-Wp,-MD,dep.d` writes a dependency file); no warning name has a comma.
COMPDB_PASSTHROUGH_SEPARATOR = ","
# -f options that load code (plugins), write files (profiles, coverage,
# traces, crash reports, optimization records, module caches and outputs)
# or read prebuilt binary inputs (module files, profiles, ThinLTO indexes).
# None of them changes what the parser sees in the source.
COMPDB_DROPPED_FEATURE_PREFIXES: tuple[str, ...] = (
    "-fplugin",
    "-fpass-plugin",
    "-fprofile",
    "-fcs-profile",
    "-fauto-profile",
    "-fcoverage",
    "-ftest-coverage",
    "-fcrash-diagnostics",
    "-ftime-trace",
    "-ftime-report",
    "-fproc-stat-report",
    "-fsave-optimization-record",
    "-foptimization-record",
    "-fmodule",
    "-fcxx-modules",
    "-fimplicit-module",
    "-fprebuilt-module",
    "-fbuild-session",
    "-fdepfile",
    "-fsanitize-",
    "-fexperimental-sanitize",
    "-fxray",
    "-fthinlto",
    "-fbasic-block-sections",
    "-fstack-usage",
    "-fmemory-profile",
    "-fdepscan",
    "-fcas",
)
# The -f options that take a value and change how the source parses. Any
# other is dropped: a value can name a file to write or a program to start,
# and each clang release adds more of those.
COMPDB_KEPT_FEATURE_VALUES: frozenset[str] = frozenset(
    {
        "-faltivec-src-compat",
        "-fbracket-depth",
        "-fc++-abi",
        "-fcf-protection",
        "-fclang-abi-compat",
        "-fconstexpr-depth",
        "-fconstexpr-steps",
        "-fexcess-precision",
        "-ffp-contract",
        "-ffp-eval-method",
        "-ffp-model",
        "-fgnuc-version",
        "-finput-charset",
        "-flax-vector-conversions",
        "-fmax-type-align",
        "-fms-compatibility-version",
        "-fmsc-version",
        "-fnew-alignment",
        "-fobjc-runtime",
        "-foperator-arrow-depth",
        "-fopenmp",
        "-fopenmp-version",
        "-fpack-struct",
        "-fsanitize",
        "-fstrict-flex-arrays",
        "-ftemplate-depth",
        "-ftrivial-auto-var-init",
        "-fvisibility",
    }
)
# Dropped options whose value is the next argument: their value is dropped
# with them, so `-MF dep.d` or `-o a.o` leaves no stray input behind. The
# entry's own -working-directory goes too: the frontend sets it from the
# entry's `directory`.
COMPDB_DROPPED_SEPARATE_OPTIONS: frozenset[str] = frozenset(
    {
        CLANG_WORKING_DIRECTORY_FLAG,
        "-o",
        "-MF",
        "-MT",
        "-MQ",
        "-MJ",
        "-Xclang",
        "-Xpreprocessor",
        "-Xlinker",
        "-Xassembler",
        "-Xanalyzer",
        "-Xflang",
        "-Xoffload-linker",
        "-Xcuda-fatbinary",
        "-Xcuda-ptxas",
        "-Xopenmp-target",
        "-mllvm",
        "-mmlir",
        "-mthread-model",
        "-meabi",
        "-module-dependency-dir",
        "-include-pch",
        "-dependency-file",
        "-dependency-dot",
        "--serialize-diagnostics",
        "-ivfsoverlay",
        "-isystem-after",
        "-L",
        "-l",
        "-T",
        "-u",
        "-z",
        "-e",
        "-framework",
        "-filelist",
    }
)
# `-Xarch_<arch> <arg>` and `-Xopenmp-target=<triple> <arg>` name their
# target in the option and still take the next argument.
COMPDB_DROPPED_SEPARATE_PREFIXES: tuple[str, ...] = (
    "-Xarch_",
    "-Xopenmp-target=",
)

# class/struct/union and their templated forms -> a Class node (cgr collapses
# struct/class to Class, matching parsers/cpp + the oracle).
CLASS_KIND_NAMES: frozenset[str] = frozenset(
    {"CLASS_DECL", "STRUCT_DECL", "CLASS_TEMPLATE"}
)
# free functions and function templates -> a Function node, UNLESS their
# semantic parent is a class (a templated method is a FUNCTION_TEMPLATE whose
# parent is the class), in which case they are Methods.
FUNCTION_KIND_NAMES: frozenset[str] = frozenset({"FUNCTION_DECL", "FUNCTION_TEMPLATE"})
# members -> a Method node.
METHOD_KIND_NAMES: frozenset[str] = frozenset(
    {"CXX_METHOD", KIND_CONSTRUCTOR, "DESTRUCTOR", KIND_CONVERSION}
)
# `using Alias = T;` (TYPE_ALIAS_DECL) and `typedef T Alias;` (TYPEDEF_DECL)
# -> a Type node, matching how the tree-sitter path maps C++ alias/typedef
# declarations (TS_TYPE_ALIAS_DECLARATION) and Go/Rust type decls.
KIND_TYPEDEF = "TYPEDEF_DECL"
TYPE_KIND_NAMES: frozenset[str] = frozenset({"TYPE_ALIAS_DECL", KIND_TYPEDEF})
TAG_KIND_NAMES = CLASS_KIND_NAMES | {"UNION_DECL", "ENUM_DECL"}

TOKEN_LPAREN = "("
TOKEN_RPAREN = ")"

LABEL_MODULE = cs.NodeLabel.MODULE.value
LABEL_CLASS = cs.NodeLabel.CLASS.value
LABEL_FUNCTION = cs.NodeLabel.FUNCTION.value
LABEL_METHOD = cs.NodeLabel.METHOD.value
LABEL_TYPE = cs.NodeLabel.TYPE.value
