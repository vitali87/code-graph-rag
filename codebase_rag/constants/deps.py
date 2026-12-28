# Dependency-file names and manifest parsing keys.

EXCLUDED_DEPENDENCY_NAMES = frozenset({"python", "php"})

DEP_FILE_MAVEN = "pom.xml"
DEP_FILE_SBT = "build.sbt"
DEP_FILE_GRADLE_CATALOG = "libs.versions.toml"
GRADLE_BUILD_FILES = frozenset({"build.gradle", "build.gradle.kts"})
JVM_BUILD_SCRIPTS = GRADLE_BUILD_FILES | {DEP_FILE_SBT}

JVM_MANIFESTS = JVM_BUILD_SCRIPTS | {DEP_FILE_MAVEN, DEP_FILE_GRADLE_CATALOG}

DEPENDENCY_FILES = frozenset(
    {
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "cargo.toml",
        "go.mod",
        "gemfile",
        "composer.json",
        "pubspec.yaml",
        *JVM_MANIFESTS,
    }
)
CSPROJ_SUFFIX = ".csproj"

DEP_KEY_DEPENDENCIES = "dependencies"
DEP_KEY_GROUP = "group"
DEP_KEY_VERSION = "version"

# Any `*.txt` whose name contains this, or that sits in a directory of this
# name, is a requirements file (`requirements-dev.txt`, `dev-requirements.txt`,
# `requirements/base.txt`), not only the one named `requirements.txt`.
DEP_REQUIREMENTS_STEM = "requirements"
DEP_REQUIREMENTS_SUFFIX = ".txt"
# `-r other.txt` / `--requirement other.txt` pulls another file in, relative
# to the one being read.
REQUIREMENTS_INCLUDE_FLAG = "-r"
REQUIREMENTS_INCLUDE_LONG_FLAG = "--requirement"
REQUIREMENTS_OPTION_PREFIX = "-"
# As pip reads a comment: at the start of a line or after white space, so the
# `#egg=` of a URL and a `#` inside a file name stay.
REQUIREMENTS_COMMENT_PATTERN = r"(^|\s+)#.*$"
# What may follow a package's name and extras on a requirements line: a
# version, a marker, a URL, an option or a continuation. Prose in a file named
# like a manifest (`Python 3.8 or later`), a `git+https://` URL and a path name
# no package.
REQUIREMENTS_SPEC_STARTS = ("<", ">", "=", "!", "~", ";", "@", "(", "-", "\\")
DEP_FILE_PACKAGE_JSON = "package.json"
PACKAGE_JSON_DEP_KEYS = (
    DEP_KEY_DEPENDENCIES,
    "devDependencies",
    "peerDependencies",
    "optionalDependencies",
)
DEP_FILE_GOMOD = "go.mod"
GO_PACKAGE_MAIN = "main"
GO_MOD_COMMENT_PREFIX = "//"
DEP_FILE_PUBSPEC = "pubspec.yaml"

# pubspec.yaml dependency blocks; a `name: spec` under one of these top-level
# keys is a package, while a nested block (`flutter:\n    sdk: flutter`) has no
# inline version and is recorded name-only.
PUBSPEC_DEP_KEYS = frozenset({"dependencies", "dev_dependencies"})
PUBSPEC_KEY_SEP = ":"

GOMOD_COMMENT_PREFIX = "//"


IMPORT_CACHE_TTL = 3600
IMPORT_CACHE_DIR = ".cache/codebase_rag"
IMPORT_CACHE_FILE = "stdlib_cache.json"
IMPORT_CACHE_KEY = "cache"
IMPORT_TIMESTAMPS_KEY = "timestamps"
