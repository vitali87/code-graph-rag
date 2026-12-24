# Dependency-file names and manifest parsing keys.

EXCLUDED_DEPENDENCY_NAMES = frozenset({"python", "php"})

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
    }
)
CSPROJ_SUFFIX = ".csproj"

DEP_KEY_DEPENDENCIES = "dependencies"


DEP_FILE_PACKAGE_JSON = "package.json"
PACKAGE_JSON_DEP_KEYS = (DEP_KEY_DEPENDENCIES, "devDependencies", "peerDependencies")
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
