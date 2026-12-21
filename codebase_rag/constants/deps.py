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


DEP_FILE_PACKAGE_JSON = "package.json"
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
