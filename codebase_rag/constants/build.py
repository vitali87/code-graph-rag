# PyInstaller binary build constants.

from enum import StrEnum
from typing import NamedTuple


class PyInstallerPackage(NamedTuple):
    name: str
    collect_all: bool = False
    collect_data: bool = False
    hidden_import: str | None = None


class Architecture(StrEnum):
    X86_64 = "x86_64"
    AARCH64 = "aarch64"
    ARM64 = "arm64"
    AMD64 = "amd64"


BINARY_NAME_TEMPLATE = "code-graph-rag-{system}-{machine}"
BINARY_FILE_PERMISSION = 0o755
DIST_DIR = "dist"
# PyInstaller appends `.exe` to the `--name` it is given on Windows, so the
# built file is not at `dist/<name>` there.
WINDOWS_SYSTEM = "windows"
WINDOWS_EXECUTABLE_SUFFIX = ".exe"
BYTES_PER_MB_FLOAT = 1024 * 1024

PYPROJECT_PATH = "pyproject.toml"
PYPROJECT_KEY_TOOL = "tool"
PYPROJECT_KEY_SETUPTOOLS = "setuptools"
PYPROJECT_KEY_PACKAGE_DIR = "package-dir"
TREESITTER_EXTRA_KEY = "treesitter-full"
TREESITTER_PKG_PREFIX = "tree-sitter-"

PYINSTALLER_CMD = "pyinstaller"
PYINSTALLER_ARG_NAME = "--name"
PYINSTALLER_ARG_ONEFILE = "--onefile"
PYINSTALLER_ARG_NOCONFIRM = "--noconfirm"
PYINSTALLER_ARG_CLEAN = "--clean"
PYINSTALLER_ARG_COLLECT_ALL = "--collect-all"
PYINSTALLER_ARG_COLLECT_DATA = "--collect-data"
PYINSTALLER_ARG_HIDDEN_IMPORT = "--hidden-import"
PYINSTALLER_ARG_EXCLUDE_MODULE = "--exclude-module"
PYINSTALLER_ARG_COPY_METADATA = "--copy-metadata"
PYINSTALLER_ENTRY_POINT = "main.py"
# The one argument that makes the entry point run a single Memgraph probe
# instead of the CLI. On Windows each probe runs in a child process (issue
# #2356), and a frozen build's executable is cgr itself, with no interpreter
# behind it to run `python -m` on.
MGCLIENT_PROBE_CHILD_ARG = "--mgclient-probe-child"
# Same mechanism for the regex text-search worker (#3869): runs regex matching
# in a killable child process both from a normal Python install (`python -P -m`)
# and from a PyInstaller frozen binary (`<binary> --regex-search-child`).
REGEX_SEARCH_CHILD_ARG = "--regex-search-child"

# `readline` is excluded for its licence, not its size. On Linux the
# interpreter's module links GNU Readline (GPL-3.0-or-later), and PyInstaller
# collects it whenever anything imports it (the stdlib `site` and `pdb`,
# `websockets.cli`), which put `libreadline.so.8` inside the MIT-licensed
# one-file binary. Every importer guards the import, and interactive input
# goes through prompt_toolkit, so nothing loses behaviour without it.
# `sqlite3` is bundled: the embedded graph, cgr's default backend, is a
# SQLite file. Its library carries a notice entry (SQLite is public domain).
PYINSTALLER_EXCLUDED_MODULES = ["logfire", "readline"]

# Archive entries a release binary must never carry, matched against the last
# path segment of each TOC name. Checked on the built archive, so a new route
# that pulls the library back in fails the build instead of shipping.
FORBIDDEN_BUNDLE_ENTRY_PATTERNS = (
    r"libreadline\.so(\.\d+)*",
    r"libreadline(\.\d+)*\.dylib",
    r"readline(\.cpython-[^/\\]+|\.abi3)?\.so",
    r"readline(\.cp\d+-[^/\\]+)?\.pyd",
)

TOML_KEY_PROJECT = "project"
TOML_KEY_OPTIONAL_DEPS = "optional-dependencies"

VERSION_SPLIT_GTE = ">="
VERSION_SPLIT_EQ = "=="
VERSION_SPLIT_LT = "<"

PYINSTALLER_PACKAGES: list["PyInstallerPackage"] = [
    PyInstallerPackage(
        name="pydantic_ai",
        collect_all=True,
        collect_data=True,
        hidden_import="pydantic_ai_slim",
    ),
    PyInstallerPackage(name="rich", collect_all=True),
    PyInstallerPackage(name="typer", collect_all=True),
    PyInstallerPackage(name="loguru", collect_all=True),
    PyInstallerPackage(name="protobuf", collect_all=True),
    PyInstallerPackage(name="genai_prices", collect_all=True),
    # The embedded graph's Rust half, loaded by name (embedded_graph/
    # extension.py), so PyInstaller never sees an import of it.
    PyInstallerPackage(name="cgr_graph_rs", collect_all=True),
]
