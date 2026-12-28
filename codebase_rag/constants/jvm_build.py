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
MAVEN_TYPE = "type"
MAVEN_JAR = "jar"
MAVEN_CLASSIFIER = "classifier"
MAVEN_DEPENDENCIES = "dependencies/dependency"
MAVEN_MANAGED = "dependencyManagement/dependencies/dependency"
MAVEN_PLUGINS = "build/plugins/plugin/dependencies/dependency"
MAVEN_PROFILES = "profiles/profile"
MAVEN_IMPORT = "import"
MAVEN_COORDINATE_KEYS = (MAVEN_GROUP, MAVEN_ARTIFACT, "version")
MAVEN_FAMILIES = ("project", "pom")
MAVEN_MAX_PARENTS = 16
# Managed coordinates that name a property, resolved for one POM: far more
# than a real build has, few enough that a crafted one cannot stall the index.
MAVEN_MAX_TEMPLATED = 20_000
PROPERTY = re.compile(r"\$\{([^{}]+)\}")
MAX_INTERPOLATIONS = 32
MAX_VERSION_LENGTH = 4096
DOLLAR = "$"
XML_DTD = "Document type declarations are not supported in Maven manifests"

UNCLOSED = "unclosed"
# Keep comments and string literals opaque, including multiline decoys.
SCRIPT_TOKEN = re.compile(
    "|".join(
        (
            r"//[^\r\n]*",
            r"/\*.*?(?:\*/|\Z)",
            r'"{3}.*?(?:"{3}|\Z)',
            r"'{3}.*?(?:'{3}|\Z)",
            r'"(?:\\.|[^"\\\n])*+"',
            r"'(?:\\.|[^'\\\n])*+'",
            # One token for a string nobody closes, to the end of its line. Read
            # from each of its escaped quotes again, it would cost the square
            # of its length.
            rf"(?P<{UNCLOSED}>\"(?:\\.|[^\"\\\n])*+|'(?:\\.|[^'\\\n])*+)",
            r"\w+",
            r"%{1,3}|\+{1,2}=|:=",
            r"\S",
        )
    ),
    re.DOTALL,
)
COMMENTS = ("//", "/*")
QUOTES = ("'", '"')
TEMPLATE_QUOTE = '"'
TRIPLE_QUOTES = ("'''", '"""')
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
_GRADLE_CONFIGS = (
    *("implementation", "api", "compile", "compileOnly", "compileOnlyApi"),
    *("runtime", "runtimeOnly", "annotationProcessor", "kapt", "ksp"),
    *("classpath", "lintChecks", "provided", "testFixtures"),
)
# A source set's or a variant's own is prefixed with its name: `testApi`.
GRADLE_CONFIG = re.compile(
    rf"(?:[a-z]\w*)?(?:{'|'.join(_GRADLE_CONFIGS)})", re.IGNORECASE
)
# Blocks that run what they hold as part of the block around them.
GRADLE_FLOW = frozenset(
    {"if", "else", "for", "while", "when", "switch", "try", "finally", "each"}
    | {"forEach", ">"}
)
GRADLE_MAP_KEYS = frozenset({"group", "name", "version", "classifier", "ext"})
GRADLE_WRAPPERS = frozenset({"platform", "enforcedPlatform", "testFixtures"})
GRADLE_ADD = "add"
SBT_LIBRARIES = "libraryDependencies"
SBT_ASSIGNMENTS = frozenset({"+=", "++=", ":="})
SBT_COLLECTIONS = frozenset({"Seq", "List", "Vector", "Set"})
SBT_CROSS = frozenset({"%", "%%", "%%%"})
SBT_VERSION = "%"
SBT_INTERPOLATORS = frozenset({"s", "f", "raw"})

# How a script declares a name, sets one, or binds a parameter.
ASSIGNMENTS = frozenset({"=", "+="})
NOT_ASSIGNED = frozenset({"=", ">"})
DECLARATIONS = frozenset({"val", "var", "def", "final", "String"})
EXTRA = "ext"
PROJECT_PROPERTIES = frozenset({EXTRA, "project", "rootProject"})
FUNCTIONS = frozenset({"fun", "def", "void"})
LOOP = "for"
LOOP_NAME_ENDS = frozenset({"in", ":"})
PARAMETER_ENDS = frozenset({":", ",", ")", "="})
PARAMETER_PUNCTUATION = frozenset({",", ":", "(", ")", "<", ">", "?", "."})
LAMBDA_NAME_ENDS = frozenset({",", ":", ")", "-", "="})
ARROW_STARTS = frozenset({"-", "="})
MAX_PARAMETER_TOKENS = 64
MAX_RECEIVER_PARTS = 4
MAX_BLOCK_DEPTH = 64
PLUS = "+"
NAME_GOES_ON = frozenset({".", "(", "["})
EXPRESSION_GOES_ON = frozenset({".", "-", "*", "?", "to", "as"})
