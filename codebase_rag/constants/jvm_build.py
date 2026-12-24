import re

COMPILE = "compile"
MAVEN_PLUGIN = "plugin"
MAVEN_PROJECT = "project"
MAVEN_PARENT = "parent"
MAVEN_RELATIVE = "relativePath"
MAVEN_PARENT_DEFAULT = "../pom.xml"
MAVEN_PROPERTIES = "properties"
MAVEN_GROUP = "groupId"
MAVEN_ARTIFACT = "artifactId"
MAVEN_SCOPE = "scope"
MAVEN_DEPENDENCIES = "dependencies/dependency"
MAVEN_MANAGED = "dependencyManagement/dependencies/dependency"
MAVEN_PLUGINS = "build/plugins/plugin/dependencies/dependency"
MAVEN_PROFILES = "profiles/profile"
MAVEN_IMPORT = "import"
MAVEN_COORDINATE_KEYS = (MAVEN_GROUP, MAVEN_ARTIFACT, "version")
MAVEN_FAMILIES = ("project", "pom")
MAVEN_MAX_PARENTS = 16
PROPERTY = re.compile(r"\$\{([^{}]+)\}")
MAX_INTERPOLATIONS = 32
MAX_VERSION_LENGTH = 4096
DOLLAR = "$"
XML_DTD = "Document type declarations are not supported in Maven manifests"

# Keep comments and string literals opaque, including multiline decoys.
SCRIPT_TOKEN = re.compile(
    r'//[^\r\n]*|/\*.*?(?:\*/|\Z)|"{3}.*?(?:"{3}|\Z)|'
    r"'{3}.*?(?:'{3}|\Z)|"
    r""""(?:\\.|[^"\\\n])*+"|'(?:\\.|[^'\\\n])*+'|"""
    r"\w+|%{1,3}|\+{1,2}=|:=|\S",
    re.DOTALL,
)
COMMENTS = ("//", "/*")
QUOTES = ("'", '"')
BLOCK_START = "{"
BLOCK_END = "}"
GRADLE_DIRECTORY = "gradle"
CATALOG_PREFIX = "libs"
CATALOG_LIBRARIES = "libraries"
CATALOG_BUNDLES = "bundles"
CATALOG_VERSIONS = "versions"
CATALOG_REF = "ref"
CATALOG_MODULE = "module"
CATALOG_REQUIRE = "require"
CATALOG_STRICT = "strictly"
CATALOG_ALIAS_SEPARATOR = re.compile(r"[-_.]+")
GRADLE_VARIABLE = re.compile(r"\$(?:\{([\w.]+)\}|(\w+))")
GRADLE_CONFIG = re.compile(
    r"(?:[a-z]\w*)?(?:implementation|api|compile(?:Only(?:Api)?)?|runtime(?:Only)?|"
    r"annotationProcessor|kapt|ksp|classpath|lintChecks|provided|testFixtures)",
    re.IGNORECASE,
)
GRADLE_WRAPPERS = frozenset({"platform", "enforcedPlatform", "testFixtures"})
GRADLE_ADD = "add"
SBT_LIBRARIES = "libraryDependencies"
SBT_ASSIGNMENTS = frozenset({"+=", "++=", ":="})
SBT_COLLECTIONS = frozenset({"Seq", "List", "Vector", "Set"})
SBT_CROSS = frozenset({"%", "%%", "%%%"})
SBT_VERSION = "%"
