# CLI/TUI messages, styles, prompts, and interactive display constants.

from enum import StrEnum


class Color(StrEnum):
    GREEN = "green"
    YELLOW = "yellow"
    CYAN = "cyan"
    RED = "red"
    MAGENTA = "magenta"
    BLUE = "blue"


class KeyBinding(StrEnum):
    CTRL_J = "c-j"
    CTRL_E = "c-e"
    ENTER = "enter"
    CTRL_C = "c-c"
    SHIFT_TAB = "s-tab"
    UP = "up"
    DOWN = "down"


class PermissionMode(StrEnum):
    NORMAL = "normal"
    YOLO = "yolo"


class StyleModifier(StrEnum):
    BOLD = "bold"
    DIM = "dim"
    NONE = ""


class FileAction(StrEnum):
    READ = "read"
    EDIT = "edit"


class PruneOutcome(StrEnum):
    """What `cgr prune` did with one candidate (#2479)."""

    PRUNED = "pruned"
    FAILED = "failed"
    # Its root came back, or the graph no longer names the root checked.
    SKIPPED = "skipped"


CLI_ERR_OUTPUT_REQUIRES_UPDATE = (
    "Error: --output/-o option requires --update-graph to be specified."
)
# click's own exit status for a bad parameter value.
CLI_EXIT_USAGE_ERROR = 2
# `--fail-on-found` on check, dead-code and duplicates: the command found what
# it looks for. CI scripts gate on this status.
CLI_EXIT_FOUND = 1
CLI_ERR_OUTPUT_NOT_WRITABLE = "Error: --output cannot be written here: {target}"
# The probe itself failed (a component over the file name limit, a parent
# that cannot be searched); `reason` is the OS's own wording (issue #3688).
CLI_ERR_OUTPUT_UNUSABLE = "Error: --output cannot be used, {reason}: {path}"
CLI_ERR_JSON_REQUIRES_ASK_AGENT = (
    "Error: --output-format json requires --ask-agent/-a; "
    "it only applies to single-query output."
)
CLI_ERR_PROJECT_OWNED_ELSEWHERE = (
    "Error: project '{project_name}' already indexes {root}. Choose another "
    "--project-name, or pass --yes to replace it with this repository."
)
# An owner that cannot be read is not an absent one: syncing anyway would
# replace the root that shows whose project it is (review of PR 2499).
CLI_ERR_PROJECT_OWNER_UNREADABLE = (
    "Error: could not read which repository project '{project_name}' indexes "
    "({error}); nothing was changed. Retry once the graph answers, or pass "
    "--yes to sync this repository into it regardless."
)
CLI_ERR_STARTUP = "Startup Error: {error}"
CLI_REMEDY_DROP_UPDATE_GRAPH = (
    "Drop --update-graph: cgr start syncs the graph before the assistant "
    "starts unless --no-sync is given."
)
# The spellings `--project` replaced on the commands that read or delete one
# project (issue #2415); still accepted, hidden from --help.
CLI_OPT_PROJECT_NAME = "--project-name"
CLI_OPT_NAME = "--name"

MSG_SYNCING_KNOWLEDGE_GRAPH = (
    "[bold cyan]Syncing knowledge graph[/bold cyan] (incremental, --no-sync to skip)"
)
CLI_MSG_SYNC_SKIPPED = "Knowledge graph already in sync for '{project}' ({elapsed:.2f}s, no changes detected)."
CLI_MSG_SYNC_DONE = "Knowledge graph sync done for '{project}' in {elapsed:.2f}s."
CLI_MSG_CALL_PASS_FAILURES = (
    "Call analysis failed in {count} file(s); their CALLS edges may be "
    "incomplete (see the errors above): {files}"
)
CLI_CALL_PASS_FAILURES_SHOWN = 10
CLI_MSG_GO_TYPES_DEGRADED = (
    "Go type check did not finish for {count} module(s); their IMPLEMENTS, "
    "OVERRIDES and calls are matched by name until the next sync reads their "
    "files again (see the warnings above): {modules}"
)
CLI_MSG_AND_MORE = "... {count} more"
CLI_MSG_SYNC_INTERRUPTED = (
    "Interrupted: the graph for '{project}' is incomplete; re-run "
    "'cgr start --update-graph' with the same options to finish it."
)
# 128 + SIGINT: what a shell reports for a command Ctrl+C stopped, so scripts
# can tell an interrupted sync from a failed one (exit 1).
CLI_EXIT_INTERRUPTED = 130
CLI_MSG_CLEANING_DB = "Cleaning database..."
# The CLI sync's incomplete-run marker (issue #2219). One run id for every CLI
# sync of a project, not one per run: a CLI sync never publishes its hash cache
# unless it finishes, so the next successful sync of the project reprocesses
# the interrupted window and is exactly the run that makes the graph whole
# again. Sharing the id lets that run's run-scoped clear remove the marker the
# interrupted one stranded, while MCP runs keep their own ids untouched.
CLI_SYNC_RUN_ID = "cli-sync"
# What tells two process tables apart beyond the hostname, which containers
# with host networking share while each has its own pid namespace: the
# kernel's boot id (per machine and boot) and this process's pid namespace.
# macOS has no pid namespaces and names each boot in a sysctl instead.
# Elsewhere the hostname stands alone.
PROCESS_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
PROCESS_PID_NAMESPACE_PATH = "/proc/self/ns/pid"
MACOS_BOOT_SESSION_SYSCTL = "kern.bootsessionuuid"
MACOS_VIRTUAL_MACHINE_SYSCTL = "kern.hv_vmm_present"
# Holds either value with room to spare; reading a longer one fails.
MACOS_SYSCTL_MAX_BYTES = 128
MACOS_HOST_UUID_BYTES = 16
# At startup the hardware may not have been found yet; past this, go without.
MACOS_HOST_UUID_WAIT_SECONDS = 1
PROCESS_HOST_SEPARATOR = "|"
PROCESS_HOST_PARTS = 3
MACOS_HARDWARE_MARKER = "macos:hw"
WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
# What OpenProcess fails with when no process has the pid.
WINDOWS_ERROR_INVALID_PARAMETER = 87
# GetExitCodeProcess' exit code while the process runs.
WINDOWS_STILL_ACTIVE = 259
# Windows pids are DWORDs; ctypes would truncate a larger one to another pid.
WINDOWS_MAX_PID = 0xFFFFFFFF
# `cgr rename` and `cgr change-signature` plan their call sites from the graph,
# so one a stopped run left partial hides callers the edit then never rewrites
# (Greptile review, PR #2164).
CLI_ERR_EDIT_GRAPH_PARTIAL = (
    "Refusing to edit '{project}': a sync or re-ingest of its graph stopped "
    "part-way, so call sites may be missing from it. Once no sync is running, "
    "re-index it ('cgr start --update-graph', or update_repository on the MCP "
    "server whose run stopped), then retry."
)
CLI_STATUS_SYNC_INCOMPLETE = (
    "sync interrupted or in progress -- re-run if no sync is active"
)
CLI_STATUS_SYNCS_NONE = "syncs:    (no projects in the graph at {endpoint})"
CLI_STATUS_SYNCS_NEED_GRAPH = (
    "syncs:    unknown -- sync times are kept in the graph, and {engine} at "
    "{endpoint} could not be read"
)
# The graph the backend selects, as those lines name it (issue #3676).
CLI_STATUS_GRAPH_ENGINES = {
    "memgraph": "Memgraph",
    "arcadedb": "ArcadeDB",
    "neo4j": "Neo4j",
    "sqlite": "the embedded graph",
}
CLI_STATUS_SYNC_NOT_RECORDED = "last sync not recorded (the next sync records it)"
CLI_MSG_CLEAN_DONE = "Clean completed successfully!"
CLI_MSG_CLEAN_ABORTED = "Aborted: the graph was left untouched."
CLI_MSG_PROJECT_DELETED = "Project '{project_name}' deleted successfully."
CLI_WARN_GLOSSES_NOT_PRUNED = (
    "Warning: the notes (glosses) of project '{project_name}' could not be "
    "removed and remain in the graph unattached; the log has the error."
)
CLI_WARN_DELETE_PROJECT_SHARED_ROOT = (
    "Warning: project(s) {projects} were indexed from the same directory as "
    "'{project_name}' ({root_path}). Only what '{project_name}' owns is "
    "deleted; the Folder and File nodes they also hold are kept."
)
# Deleting never defaults to the current directory (issue #2415).
CLI_ERR_PROJECT_NAME_REQUIRED = (
    "Error: name the project with --project, or pass --repo-path."
)
CLI_ERR_DELETE_PROJECT_FAILED = "Failed to delete project '{project_name}': {error}"
# `cgr prune`'s own incomplete-run marker, put down only when it takes over
# from exited runs' markers (#2479).
PRUNE_RUN_ID_PREFIX = "prune-"
CLI_ERR_PRUNE_RUN_FAILED = "Failed to prune: {error}"
CLI_STATUS_ROOT_MISSING = "(missing)"
CLI_MSG_GRAPH_UPDATED = "Graph update completed!"
CLI_MSG_APP_TERMINATED = "\nApplication terminated by user."
CLI_MSG_DIFF_EMPTY = "No structural delta: the snapshots are equivalent"
CLI_MSG_DIFF_EMPTY_SHARED = "No structural delta in shared capture categories (unshared categories were excluded)"
PACKAGE_NAME = "code-graph-rag"
# How a test spawns the CLI as a subprocess. Shared so the deadline gate in
# test_cli_smoke can assert no other test file spawns it outside that gate
# (issue #1655). Both spellings pay the same startup cost, so both need the
# same deadline: `-m codebase_rag.cli`, and the console scripts in
# [project.scripts].
CLI_MODULE_INVOCATION = "codebase_rag.cli"
CLI_ENTRY_POINT_NAMES: frozenset[str] = frozenset({"cgr", PACKAGE_NAME})
CLI_MSG_VERSION = "{package} version {version}"
# The Credits page on the docs site (issue #2175). A release binary also
# names its notices sidecar, which the build writes beside it as
# `<binary name>.THIRD_PARTY_NOTICES.txt` (`build-binaries.yml`).
CREDITS_URL = "https://docs.code-graph-rag.com/credits/"
CLI_MSG_CREDITS = "Third-party credits: {url}"
# The project's GitHub Sponsors page, named beside the credits by `--version`
# and, on a terminal, after most commands finish.
SPONSOR_URL = "https://github.com/sponsors/vitali87"
CLI_MSG_SPONSOR = "Sponsor development: {url}"
CLI_MSG_SPONSOR_PLEDGE = (
    "Find cgr useful? Pledge your support: {url} (CGR_SPONSOR_PLEDGE=false hides this)"
)
CLI_MSG_CONNECTING_STATS = "Fetching graph statistics..."
CLI_STATS_UNKNOWN = "Unknown"
CHECK_NOT_INDEXED = (
    "Project {project} is not indexed; run 'cgr start --update-graph' at the "
    "base ref first."
)

CLI_DEADCODE_NONE = "No unreachable functions or methods found."
# Printed under a clean report, naming the root rule that produced it
# (issue #2527).
CLI_DEADCODE_RULE_PUBLIC_ROOTS = (
    "(public symbols treated as roots; use --no-public-roots for application code)"
)
CLI_DEADCODE_RULE_NO_PUBLIC_ROOTS = "(public symbols not treated as roots)"
CLI_DEADCODE_WRITTEN = "Wrote {count} candidate(s) to {path}"

CLI_DUPLICATES_LOCATION = "{path}:{start}-{end}"
CLI_DUPLICATES_SIMILARITY_PCT = "{pct:.0f}%"
# Shown only when a similar group holds exact copies: members of one group
# that share a number in it are copies of each other (issue #2473).
CLI_DUPLICATES_COL_EXACT = "Exact"
CLI_DUPLICATES_NONE = "No duplicated functions or methods found."

# `cgr graph` refuses a project or a name the graph does not hold (issue
# #2461); every command that reads one project refuses it the same way
# (issue #2415). Both used to answer `[]` with exit 0, the same as "exists, nothing
# matches", and scripts and agents act on that answer: a function nobody
# calls is safe to delete, a change no test reaches needs no test run. The
# statuses sit above click's 1 (error) and 2 (usage) so a caller can tell
# them apart.
GRAPH_EXIT_UNKNOWN_PROJECT = 3
GRAPH_EXIT_UNKNOWN_TARGET = 4
# A name given in place of a qualified name that names several definitions
# (issue #2861): picking one would answer about a symbol the caller may not
# have meant.
GRAPH_EXIT_AMBIGUOUS_TARGET = 5
GRAPH_AMBIGUOUS_LIST_LIMIT = 10

# Clickable report locations (OSC 8 hyperlinks) and `duplicates --open`.
# A template receives {path} (absolute, URL-quoted for URLs) and {line};
# diff-command templates receive {left} and {right}.
EDITOR_AUTO = "auto"
EDITOR_NONE = "none"
EDITOR_VSCODE = "vscode"
EDITOR_URL_TEMPLATES: dict[str, str] = {
    "vscode": "vscode://file/{path}:{line}",
    "cursor": "cursor://file/{path}:{line}",
    "windsurf": "windsurf://file/{path}:{line}",
    "zed": "zed://file/{path}:{line}",
    "idea": "idea://open?file={path}&line={line}",
    "textmate": "txmt://open?url=file://{path}&line={line}",
}
EDITOR_DIFF_COMMANDS: dict[str, str] = {
    "vscode": "code --diff {left} {right}",
    "cursor": "cursor --diff {left} {right}",
    "windsurf": "windsurf --diff {left} {right}",
}
ENV_TERM_PROGRAM = "TERM_PROGRAM"
# Rich's width override. The one width a user sets on purpose, so a report
# table written to a file or pipe still honours it (issue #2561).
ENV_COLUMNS = "COLUMNS"
ENV_CF_BUNDLE_ID = "__CFBundleIdentifier"
# Substring of the hosting app's macOS bundle identifier -> editor name.
EDITOR_BUNDLE_MARKERS: tuple[tuple[str, str], ...] = (
    ("cursor", "cursor"),
    ("windsurf", "windsurf"),
    ("zed", "zed"),
)
STYLE_LINK = "link {url}"
TEMPLATE_KEY_PATH = "path"
TEMPLATE_KEY_LINE = "line"
TEMPLATE_KEY_LEFT = "left"
TEMPLATE_KEY_RIGHT = "right"

CLI_ERR_DUPLICATES_OPEN_NO_TOOL = (
    "No side-by-side diff command available for editor '{editor}'. Set "
    'CGR_DIFF_COMMAND (e.g. "code --diff {{left}} {{right}}").'
)
DUPLICATES_OPEN_PAIR_SIZE = 2
CLI_ERR_DUPLICATES_DIFF_TEMPLATE_INVALID = (
    "CGR_DIFF_COMMAND {template!r} is invalid ({error}). The command may "
    "use only {{left}} and {{right}}."
)
CLI_MSG_AUTO_EXCLUDE = (
    "Auto-excluding common directories (venv, node_modules, .git, etc.). "
    "Use --interactive-setup to customize."
)

UI_ESCAPED_CHAR = "\\u{code:04x}"
# `cgr start -a` has no operator to ask: what the model is told when it asks
# for an edit or a non-read-only command without --no-confirm (issue #2657).
ASK_AGENT_APPROVAL_DENIED = (
    "Edits and non-read-only commands are disabled in --ask-agent mode; "
    "answer without them. The user can re-run with --no-confirm to allow them."
)
UI_HELP_COMMANDS = """[bold cyan]Available commands:[/bold cyan]
  /model <provider:model> - Switch to a different model
  /model                  - Show current model
  /help                   - Show this help
  exit, quit              - Exit the session"""


class DeadCodeFormat(StrEnum):
    TABLE = "table"
    JSON = "json"


class DuplicatesFormat(StrEnum):
    TABLE = "table"
    JSON = "json"


class QueryFormat(StrEnum):
    TABLE = "table"
    JSON = "json"


# Image file extensions for chat image handling
MULTIMODAL_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")
MIME_TYPE_FALLBACK = "application/octet-stream"
YES_ANSWERS = frozenset({"y", "yes", ""})
NO_ANSWERS = frozenset({"n", "no"})
SHIFT_TAB_ESCAPE = b"\x1b[Z"
DIFF_GIT_HEADER = "diff --git "
MARKDOWN_FENCE = "```"
DIFF_CONTINUATION_PREFIXES = (
    "diff --git ",
    "index ",
    "--- ",
    "+++ ",
    "@@ ",
    "+",
    "-",
    " ",
    "\\ ",
    "new file mode",
    "deleted file mode",
    "old mode",
    "new mode",
    "rename from ",
    "rename to ",
    "similarity index ",
    "Binary files ",
)

EXIT_COMMANDS = frozenset({"exit", "quit"})

MODEL_COMMAND_PREFIX = "/model"
HELP_COMMAND = "/help"

HORIZONTAL_SEPARATOR = "─" * 60


LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {message}"

TMP_DIR = ".tmp"


SESSION_CONTEXT_START = (
    "\n\n[SESSION CONTEXT - Previous conversation in this session]:\n"
)
SESSION_CONTEXT_END = "\n[END SESSION CONTEXT]\n\n"


class DiffMarker:
    ADD = "+"
    DEL = "-"
    HUNK = "@"
    HEADER_ADD = "+++"
    HEADER_DEL = "---"


MSG_CONNECTED_MEMGRAPH = "Successfully connected to Memgraph."
MSG_TOOL_CALL_CANCELLED = "Tool call cancelled by user."

PROMPT_ASK_QUESTION = "Ask a question"
STATUS_BAR_SEPARATOR_CHAR = "─"
STATUS_BAR_SEPARATOR_COLOR = "#666666"
STATUS_BAR_CONFIG_COLOR = "#888888"
STATUS_BAR_CONFIG_LABEL_COLOR = "#5fafd7"
STATUS_BAR_CONFIG_SEPARATOR = "  │  "
STATUS_BAR_CONFIG_LABEL_O = "O"
STATUS_BAR_CONFIG_LABEL_C = "C"
STATUS_BAR_CONFIG_LABEL_EDIT = "edit"
STATUS_BAR_CONFIG_LABEL_INSTRUCTIONS = "instructions"
STATUS_BAR_CONFIG_LABEL_REPO = "repo"
STATUS_BAR_EDIT_ON = "on"
STATUS_BAR_EDIT_OFF = "off"
TOKEN_THRESHOLD_WARNING = 50
TOKEN_THRESHOLD_CRITICAL = 80
# Shown when compaction drops old tool output (#1500). Names the count and
# the saving so the user can tell an intentional compaction from the agent
# simply forgetting, and says the results are re-fetchable rather than lost.
COMPACTION_NOTICE = (
    "[dim]Compacted context: dropped {parts} earlier tool "
    "result(s), freeing ~{tokens:,} tokens. Re-run a tool if you need its "
    "output again; set CGR_CONTEXT_COMPACTION_ENABLED=false to disable.[/dim]"
)


INTERACTIVE_COL_NUM = "#"
INTERACTIVE_PROMPT_KEEP = "Keep"
INTERACTIVE_KEEP_ALL = "all"
INTERACTIVE_KEEP_NONE = "none"
# The mode of a `.cgrignore` the save creates: an ordinary checkout file.
CGRIGNORE_FILE_MODE = 0o644
INTERACTIVE_EXPAND_SUFFIX = "e"
INTERACTIVE_BFS_MAX_DEPTH = 10

MSG_SURGICAL_SUCCESS = "Successfully applied surgical code replacement in: {path}"
# An empty or one-character target can match on every line; the refusal
# names this many of them.
SURGICAL_MATCH_LINES_SHOWN = 10
MSG_CHAT_GRAPH_NOT_UPDATED = (
    " The knowledge graph was NOT updated ({error}): graph queries still "
    "describe the code before this change until `cgr start --update-graph` runs."
)
# Span-preserving patchers (issue #1529).
PATCH_BAD_POSITION = "No such position: line {line}, column {col}"
PATCH_BAD_SPAN = "Span ({start}, {end}) is outside the file or reversed"
PATCH_OVERLAP = "Edit ({start}, {end}) overlaps an earlier edit in the same file"
PATCH_NO_FILE = "No such file to patch: {path}"
PATCH_IDENTIFIER_MISMATCH = (
    "{path}:{line}:{col} holds {found!r}, not the identifier {expected!r}"
)
PATCH_PARSE_FAILED = "{path} no longer parses after the patch"
PATCH_UNENCODABLE = (
    "{path} declares the {codec} encoding, which cannot hold the new text"
)
PATCH_FORMAT_DRIFT = "{path} applied, but {tool} would reformat it"
PATCH_OK = "{path}: {count} edit(s) applied"
# `parses is None` means no grammar was available, so the patch was checked
# by nothing. Reported apart from PATCH_OK because reporting both as OK is
# what turned an unverifiable write into an apparently verified one; the
# write itself is still allowed, since refusing would make edits a silent
# no-op on a base install where Rust and Go grammars are absent (#1580).
# The one wording for "checked by nothing", shared so the two messages that
# carry it cannot drift apart and a caller can match on either.
PATCH_UNVERIFIED_FRAGMENT = "unverified (no parser for it)"
PATCH_UNVERIFIED = "{path}: {count} edit(s) applied, " + PATCH_UNVERIFIED_FRAGMENT
# Both facts, because either alone is misleading here: drift on its own reads
# as "parsed fine, just reformat it", and a language with no grammar is
# exactly the case that also has a formatter installed (Rust, Go).
PATCH_UNVERIFIED_DRIFT = (
    "{path}: {count} edit(s) applied, "
    + PATCH_UNVERIFIED_FRAGMENT
    + "; {tool} would also reformat it"
)
EDIT_RESERVED_PATH = "Path is cgr state, not part of the tree: {path}"
EDIT_CONFLICT = "File changed since it was staged; transaction refused: {path}"
EDIT_NOTHING_STAGED = "Nothing staged; the working tree is untouched"
EDIT_RECOVERED = "Finished an interrupted change; {count} file(s) are as before it"
EDIT_NOT_NEWEST = (
    "Transaction {transaction_id} is not the newest recorded edit ({newest}); "
    "undo the later edit first"
)
EDIT_UNDO_NONE = "No recorded edit transactions to undo"
FILE_OP_NOT_FOUND = "File {path!r} does not exist"
FILE_OP_IS_DIR = "Path {path!r} is a directory, not a regular file"
FILE_OP_AMBIGUOUS_PROJECTS = (
    "Multiple indexed projects match this repository ({projects}); "
    "pass project explicitly"
)
MCP_DIFF_SENSITIVE_REDACTED = "[diff redacted: sensitive path {path!r}]"
EDIT_KEY_AFTER_MODE = "after_mode"
MCP_EDITS_COUNT_INVALID = "count must be at least 1, got {count}"
KEY_REWRITTEN_IMPORTS = "rewritten_imports"
KEY_RESTORED_FILES = "restored_files"
KEY_GRAPH_SYNCED = "graph_synced"
KEY_TRANSACTIONS = "transactions"
KEY_UNDONE = "undone"
KEY_DELTA = "delta"
# Messages every graph-driven edit operation shares.
EDIT_UNKNOWN_DEFINITION = "No definition named {qn} in the graph"
EDIT_NO_DEFINITION = "Could not locate the definition of {qn} in {path}"
EDIT_WRONG_ROOT_CLI = (
    "Project {project} was not indexed from {root}; "
    "pass the --repo-path it was indexed from"
)
# Rename (issue #1532).
RENAME_UNKNOWN = EDIT_UNKNOWN_DEFINITION
RENAME_BAD_NAME = "Not a valid identifier: {name}"
# A plain `def` after a property's accessors replaces the property, and once
# they are renamed it would take the plain qualified name they held, so the
# re-index could not tell the rename from a different definition (bot review
# on PR #2725).
RENAME_PROPERTY_REDEFINED = (
    "{qn} is redefined by a plain def on line {line}, which replaces the "
    "property; rename or remove that def first"
)
# Refused up front with the reason, rather than as a rewrite that "would no
# longer parse" (issue #3225).
RENAME_RESERVED_WORD = "Not a valid identifier: {name} is a reserved word in {language}"
# Python reads an identifier NFKC-normalised, while strings that name it
# (`__all__`, a patch target) keep the spelling, so the two would disagree.
RENAME_PY_NORMALISED_NAME = (
    "Not a valid identifier: {name} is read by Python as {normal}; "
    "rename to {normal} instead"
)
# How many unplanned locations the refusal message spells out; the full list
# is the refusal's `unplanned` sites.
RENAME_UNPLANNED_SHOWN = 10
RENAME_CLI_ALLOW_HEURISTIC = "--allow-heuristic"
RENAME_CLI_ALLOW_EXTERNAL_OVERRIDE = "--allow-external-override"
# The columns of CYPHER_RENAME_OVERRIDE_FACTS that are no node property.
RENAME_FACT_BASES = "bases"
RENAME_FACT_OUTSIDE_SUPERTYPES = "outside_supertypes"
RENAME_FACT_OWNER = "owner"
# The column of CYPHER_RENAME_SUPERTYPES naming the supertype.
RENAME_FACT_SUPERTYPE = "supertype"
# A rename site inside a string that spells the symbol's import path:
# `mock.patch("pkg.core.helper")`, an entry point `"pkg.core:main"` (issue
# #2810). Read in Python sources and in the config files that hold entry
# points; `setup.cfg` and `.ini` spell an entry point without quotes.
RENAME_SITE_KIND_STRING = "string"
RENAME_STRING_SUFFIXES = frozenset({".py", ".toml", ".cfg", ".ini"})
RENAME_BARE_ENTRY_POINT_SUFFIXES = frozenset({".cfg", ".ini", ".toml"})
RENAME_ENTRY_POINT_SEPARATOR = ":"
PY_PACKAGE_INIT = "__init__"
RENAME_UNLOCATABLE_SITE = "{owner}: site cannot be located ({resolution})"
RENAME_RESOLUTION_BAD_POSITION = "position outside its file"
RENAME_RESOLUTION_CLASS_VIA_PARAM = (
    "constructed through parameter {param}; where the class is passed is "
    "not recorded against it"
)
RENAME_WRONG_ROOT = (
    "Project {project} was not indexed from this server's repository; "
    "rename it from the MCP server rooted at its source tree"
)
RENAME_GO_IMPLEMENTERS_UNKNOWN_WHY = {
    "builds": "its method set differs between builds in more ways than cgr tells apart",
    "embeds": "it embeds an interface cgr cannot resolve",
    "constraint": "whether a type implements it rests on a build constraint "
    "cgr cannot read or decide",
}
RENAME_PARSE_FAILED = "Rename rolled back: {files} would no longer parse"
RENAME_ROLLBACK_REFUSED = (
    "Rename failed its postcondition ({reasons}) and was not rolled back "
    "({error}); renamed files may remain modified; check the working tree"
)
RENAME_SITE_STAR_REEXPORT = "through export *"
RENAME_ROLLBACK_UNKNOWN = (
    "Rename kept: its postcondition failed ({reasons}) and its transaction is "
    "no longer in the edit history, so whether it was already reversed cannot "
    "be told from a truncated history; check the working tree"
)
RENAME_ROLLBACK_UNMEASURED = (
    "Rename rolled back after its postcondition failed ({reasons}), but the "
    "graph could not be re-ingested afterwards ({error}); rebuild the graph "
    "before the next graph-backed operation"
)
RENAME_CONTRACT_UNMEASURED = (
    "Rename applied, but its postcondition could not be measured: {error}"
)
SIGNATURE_NO_HEADER = EDIT_NO_DEFINITION
SIGNATURE_BAD_PARAM = (
    "Not a parameter: `{text}` (expected `name`, `name: type`, `name = default` "
    "or `name: type = default`)"
)
SIGNATURE_DUPLICATE_NEW = "Parameter {name} is listed twice"
SIGNATURE_REQUIRED_AFTER_DEFAULT = (
    "Parameter {name} has no default but comes after a defaulted parameter"
)
SIGNATURE_NEW_NAME_TAKEN = (
    "Cannot add parameter {name} to {qn}: `{name}` is already used in its "
    "body, which would start reading the parameter instead"
)
SIGNATURE_SITE_UNREADABLE = "arguments cannot be read positionally: `{text}`"
SIGNATURE_SITE_UNKNOWN_KEYWORD = "passes keyword `{name}`, which is not declared"
SIGNATURE_SITE_DUPLICATE = "passes `{name}` more than once"
SIGNATURE_SITE_TOO_MANY = (
    "passes {given} positional arguments but {declared} are declared"
)
SIGNATURE_SITE_NO_VALUE = "no value for `{name}`; map it or give it a default"
SIGNATURE_SITE_DROPS_EFFECT = (
    "passes `{text}` for a dropped parameter, and leaving it out would skip "
    "the code it runs"
)
SIGNATURE_SITE_EXPLICIT_RECEIVER = (
    "reaches the method through its class and passes the receiver as an "
    "argument (`{text}`); rewrite it by hand"
)
SIGNATURE_SITE_REORDERS_EFFECTS = (
    "its arguments run code, and the new order would run them in another "
    "order: `{text}`"
)
SIGNATURE_JS_HEADER_PROBE = "function _{params} {{}}"
SIGNATURE_JS_CALL_PROBE = "_({args});"
SIGNATURE_JS_UNSUPPORTED_PARAMS = (
    "Cannot change the signature of {qn}: `{text}` is not a plain parameter "
    "(a name, with or without a default), and only those can be remapped"
)
SIGNATURE_JS_CONSTRUCTOR = (
    "Cannot change the signature of {qn}: a constructor is called through `new` "
    "and `super(...)`, which are not listed as its call sites"
)
SIGNATURE_JS_ACCESSOR = (
    "Cannot change the signature of {qn}: a getter or setter is read or "
    "assigned, never called with arguments"
)
SIGNATURE_JS_CALLS_EVAL = (
    "Cannot add or drop a parameter of {qn}: its body uses `eval`, which can "
    "read any parameter through a name written in a string"
)
SIGNATURE_JS_READS_ARGUMENTS = (
    "Cannot change the signature of {qn}: its body reads `arguments`, which "
    "sees every value by position"
)
SIGNATURE_JS_DUPLICATE_PARAM = (
    "Cannot change the signature of {qn}: it declares parameter {name} more "
    "than once, and the body sees only the last of them"
)
SIGNATURE_JS_REORDERS_DEFAULTS = (
    "Cannot change the signature of {qn}: the defaults of {first} and {second} "
    "would run in the other order when a call leaves both out, and one of them "
    "runs code the other can observe"
)
SIGNATURE_JS_DEFAULT_READS_LATER = (
    "Cannot change the signature of {qn}: the default of {name} reads `{later}`, "
    "which is not bound yet when that default runs, so a call leaving {name} "
    "out would throw ReferenceError"
)
SIGNATURE_JS_STRICT_DEFAULTS = (
    "Cannot change the signature of {qn}: its body opens with a 'use strict' "
    "directive, and JavaScript refuses that directive in a function with a "
    "default parameter, so the new header would not load"
)
SIGNATURE_DIALECT_BAD_LITERAL = (
    "The value `{literal}` mapped to {name} is not one {language} expression; "
    "written into a call it would not be exactly one argument"
)
SIGNATURE_DIALECT_BAD_PARAM = (
    "Not one plain {language} parameter: `{text}` (expected {expected})"
)
SIGNATURE_DIALECT_INVALID_HEADER = (
    "The new parameter list of {qn} is not valid {language}: `{text}`"
)
SIGNATURE_RUST_SELF_CONFLICT = (
    "Cannot add parameter `self` to {qn}: `self` is reserved for the method receiver"
)
SIGNATURE_OVERLOAD_COLLISION = (
    "Cannot change the signature of {qn}: another definition `{target}` "
    "already has that parameter signature"
)
SIGNATURE_OVERLOAD_AMBIGUOUS = (
    "Cannot change the signature of {qn}: existing calls could bind to sibling "
    "overload `{sibling}` instead"
)
SIGNATURE_C_PROTOTYPE_UNSAFE = (
    "Cannot change the signature of {qn}: matching declaration at {path}:{line} "
    "({text}) cannot be updated safely"
)
SIGNATURE_CPP_MULTIPLE_DEFAULT_PROTOS = (
    "Cannot add a default argument to {qn}: multiple declarations exist and C++ "
    "forbids redefining default arguments"
)
SIGNATURE_PLANNED = "{count} site(s) would be rewritten, {skipped} left unmapped"
SIGNATURE_STAGE_FAILED = "Cannot stage the signature change: {error}"
SIGNATURE_PARSE_FAILED = "Signature change rolled back: {files} would no longer parse"
SIGNATURE_CONTRACT_FAILED = (
    "Signature change rolled back, postcondition failed: {reasons}"
)
SIGNATURE_ROLLBACK_REFUSED = (
    "Signature change kept: its postcondition failed ({reasons}) but a later "
    "edit was recorded on top of it, so it was not rolled back; undo the later "
    "edit and rerun"
)
SIGNATURE_ROLLBACK_FAILED = (
    "Signature change failed its postcondition ({reasons}) and its rollback "
    "raised ({error}); its files may remain modified, so check the working "
    "tree and rebuild the graph before the next graph-backed operation"
)
SIGNATURE_ROLLBACK_UNMEASURED = (
    "Signature change rolled back after its postcondition failed ({reasons}), "
    "but the graph could not be re-ingested afterwards ({error}); rebuild the "
    "graph before the next graph-backed operation"
)
SIGNATURE_CONTRACT_UNMEASURED = (
    "Signature change applied, but its postcondition could not be measured: {error}"
)
# context slice (issue #1536).
CONTEXT_WHY_TARGET = "target"
# How many of the candidates left out of a context slice it names; the rest
# are only counted in `omitted_count` (issue #3243).
CONTEXT_OMITTED_SAMPLE = 10
# How deep a context slice prints each piece: inside the slice and its
# `pieces` list, each level one MCP_JSON_INDENT more.
CONTEXT_PIECE_DEPTH = 2
# Files whose decoded lines a context slice keeps between quotes of them.
CONTEXT_SOURCE_CACHE_FILES = 256
CONTEXT_WHY_CALLER = "direct caller: the call line"
CONTEXT_WHY_CALLEE = "direct callee: its signature"
CONTEXT_WHY_RETURNS = "type it returns"
CONTEXT_WHY_TEST = "test reaching it at depth {depth} through {through}"
CONTEXT_WHY_DOC = "documentation section whose file links to it"
CONTEXT_RESOLVED_BY_NAME = "name"
CONTEXT_RESOLVED_BY_EMBEDDING = "embedding"
CONTEXT_RESOLVED_BY_LEXICAL = "lexical"
CONTEXT_RESOLVED_BY_HYBRID = "hybrid"
CONTEXT_REASON_NO_EMBEDDING = "no_embedding_search"
CONTEXT_REASON_NO_MATCH = "no_match"
CONTEXT_SOURCE_UNAVAILABLE_WARNING = (
    "source not read: {repo_path} is not the indexed root of {project} ({stored_root})"
)
CONTEXT_TARGET_OVER_BUDGET = (
    "The first line of {target} does not fit in {budget} tokens, so the slice "
    "is empty; raise --budget"
)
# extract and inline (issue #1535).
EXTRACT_UNKNOWN = EDIT_UNKNOWN_DEFINITION
EXTRACT_NO_DEFINITION_TOKEN = EDIT_NO_DEFINITION
EXTRACT_EARLY_EXIT = (
    "The span leaves the function early ({kind} at line {line}) and cannot be one call"
)
EXTRACT_CONTRACT_FAILED = "Extract rolled back, postcondition failed: {reasons}"
EXTRACT_JS_UNSUPPORTED_METHOD = (
    "{qn} is not a method of a named class; extracting from it is not supported"
)
EXTRACT_PY_UNSUPPORTED_METHOD = (
    "{qn} has no receiver the extracted method could be called through"
)
EXTRACT_SHARED_LINE = (
    "The span shares line {line} with code outside it; only statements on "
    "lines of their own can be extracted"
)
# Symbol CRUD edit operations (issue #3867).
CRUD_EMPTY_SOURCE = "Replacement or new symbol source must not be empty"
CRUD_NO_DEFINITION_IN_SOURCE = "Source contains no supported symbol definition to add"
CRUD_UNMEASURED_ROLLED_BACK = (
    "Edit rolled back because re-ingest could not measure the graph ({error})"
)
CRUD_NOT_EDITABLE = (
    "{qn} is a {label}, which cannot be replaced or deleted as a symbol definition"
)
CRUD_NAME_COLLISION = "Target {target!r} already defines {names}; use replace_symbol to update an existing definition"
CRUD_NO_CLASS_BODY = "Could not locate body of container {qn} in {path}"
CRUD_REINGEST_SKIPPED = "Re-ingest skipped edited file(s): {paths}"
CRUD_ADD_PLANNED = "Add symbol into {path}"
CRUD_ADD_PARSE_FAILED = "Add symbol rolled back: {files} would no longer parse"
CRUD_REPLACE_PARSE_FAILED = "Replace symbol rolled back: {files} would no longer parse"
CRUD_DELETE_PARSE_FAILED = "Delete symbol rolled back: {files} would no longer parse"
KEY_USAGES = "usages"
KEY_REMOVED_IMPORTS = "removed_imports"
KEY_ADDED_SYMBOLS = "added_symbols"
EDIT_ROLLBACK_REFUSED = (
    "Edit failed its postcondition ({reasons}) and was not rolled back "
    "({error}); its files may remain modified; check the working tree"
)
EDIT_CLI_WRONG_ROOT = EDIT_WRONG_ROOT_CLI
EDIT_CONTRACT_UNMEASURED = (
    "Edit applied, but its postcondition could not be measured: {error}"
)
EDIT_ROLLBACK_UNMEASURED = (
    "Edit rolled back after its postcondition failed ({reasons}), but the "
    "graph could not be re-ingested afterwards ({error}); rebuild the graph "
    "before the next graph-backed operation"
)
INLINE_NOT_SINGLE_RETURN = "{qn} is not a single-return function; only those inline"
# move (issue #1534).
MOVE_UNKNOWN = EDIT_UNKNOWN_DEFINITION
MOVE_NO_DEFINITION_TOKEN = EDIT_NO_DEFINITION
MOVE_READS_OWN_LOCATION = (
    "{qn} reads {names}, the location of {path}; moved, it would resolve "
    "against {new_path} instead, so the move would change which files it "
    "reads"
)
MOVE_MODULE_NAME_TAKEN = (
    "{path} calls {name} through its module and already uses the name "
    "{local}, so the move cannot import the destination under it"
)
MOVE_PLANNED = "{importers} importer(s) would be rewritten, {unchanged} left unchanged"
MOVE_PARSE_FAILED = "Move rolled back: {files} would no longer parse"
MOVE_CONTRACT_FAILED = "Move rolled back, postcondition failed: {reasons}"
MOVE_CONTRACT_UNMEASURED = (
    "Move applied, but its postcondition could not be measured: {error}"
)
MOVE_WRONG_ROOT = (
    "Project {project} was not indexed from this server's repository; "
    "move from the MCP server rooted at its source tree"
)
MOVE_CLI_WRONG_ROOT = EDIT_WRONG_ROOT_CLI
CONTRACT_OP_CHANGE_SIGNATURE = "change_signature"
CONTRACT_OP_EXTRACT = "extract"
CONTRACT_OP_REPLACE_SYMBOL = "replace_symbol"
CONTRACT_RENAME_MISSING = "{old} was not renamed to {new}"
CONTRACT_CALLERS_MOVED = (
    "call and reference site count changed: {before} before, {after} after"
)
DELTA_PARSE_TOKEN_CHARS = 24
# What declares a definition the broken tree lost, read off its base line:
# the word before the name and the marks between them (`def `, `function* `,
# a Go receiver's `T) `), or nothing but the line's start (a TypeScript
# method). A call left behind (`return f(`) holds neither.
DELTA_DECLARATION_LEAD_PATTERN = rb"(\w+)(\W*)$"
DELTA_DECLARATION_LINE_START_PATTERN = rb"(?m)^[^\w\n]*"
# Node types whose text is no code, in any grammar: a declaration a comment or
# a string spells declares nothing (`comment`, `line_comment`, `string`,
# `string_literal`, `template_string`, ...).
DELTA_NON_CODE_NODE_WORDS = ("comment", "string")
CONTRACT_DANGLING = "dangling callers: {sites}"
# A dangling caller's `line_from` when its line is the base ref's: the call
# could not be moved to where it is in the working tree (issue #3171).
DANGLING_LINE_FROM_BASE = "base"
KEY_LINE_FROM = "line_from"
# The tree-sitter node types, by substring, whose text a dangling call's
# name can be read inside without being a call: a comment's, a string
# literal's (`string_content`, `string_fragment`, ...).
DANGLING_CALL_TEXT_NODE_SUBSTRINGS = ("comment", "string")
CONTRACT_SITES_UNMAPPED = "call sites neither mapped nor listed as unmapped: {sites}"
CONTRACT_HEURISTIC_REWRITTEN = "sites resolved by guesswork were rewritten: {sites}"
CONTRACT_NEW_CYCLE = "new import cycle: {cycles}"
CONTRACT_STALE_IMPORTER = "importers still target the old module: {sites}"
CONTRACT_NEW_DUPLICATE = "new duplicate: {pairs}"
CONTRACT_PARSE_FAILED = "files no longer parse: {files}"
MSG_SURGICAL_FAILED = (
    "Failed to apply surgical replacement in {path}. "
    "Target code not found or patches failed."
)


QUERY_NOT_AVAILABLE = "N/A"
DICT_KEY_RESULTS = "results"
DICT_KEY_ERROR = "error"
# The fields a JSON tool result reports completed work in: an applied rename or
# a deleted project that also carries an error did its work (issue #2802).
DICT_KEY_APPLIED = "applied"
DICT_KEY_SUCCESS = "success"
TIKTOKEN_ENCODING = "cl100k_base"
# Without the encoding's BPE file, which tiktoken downloads on first use, a
# token is estimated as this many bytes of UTF-8: about what cl100k_base
# averages on code and JSON (issue #2914).
TOKEN_ESTIMATE_BYTES_PER_TOKEN = 4
QUERY_SUMMARY_SUCCESS = "Successfully retrieved {count} item(s) from the graph."


class ScopeRefusal(StrEnum):
    """Which check `requires_project_evidence` refused a scoped query on."""

    UNANALYSABLE = "unanalysable"
    NO_RETURN = "no_return"
    TRANSFORMED_TERM = "transformed_term"
    UNBOUND_AGGREGATE = "unbound_aggregate"
    UNRESTRICTED_AGGREGATE = "unrestricted_aggregate"
    UNATTRIBUTED_ENTITY = "unattributed_entity"
    NO_QUALIFIED_NAME = "no_qualified_name"


QUERY_SUMMARY_UNSCOPEABLE_REASONS: dict[ScopeRefusal, str] = {
    ScopeRefusal.UNANALYSABLE: (
        "it uses {subjects}, which the scope check does not analyse. Write it "
        "as MATCH, WHERE, RETURN and LIMIT with plain property reads."
    ),
    ScopeRefusal.NO_RETURN: (
        "it has no RETURN clause, so nothing it produces can be attributed to "
        "a project."
    ),
    ScopeRefusal.TRANSFORMED_TERM: (
        "a returned term is neither a plain property read such as "
        "`n.qualified_name` nor a single aggregate, so it cannot be attributed "
        "to a project. Return plain `<variable>.<property>` values."
    ),
    ScopeRefusal.UNBOUND_AGGREGATE: (
        "an aggregate such as `count(*)` measures no variable, so what it "
        "counts cannot be restricted to the project. Aggregate over a "
        "variable instead, such as `count(n)`, and restrict it with "
        "`n.qualified_name STARTS WITH '{project}.'`."
    ),
    ScopeRefusal.UNRESTRICTED_AGGREGATE: (
        "the aggregate over {subjects} is not restricted to the project, so "
        "its result would span every indexed project. Add {predicates} to the "
        "WHERE clause."
    ),
    ScopeRefusal.UNATTRIBUTED_ENTITY: (
        "the values returned for {subjects} carry no qualified name of their "
        "own, so they cannot be attributed to a project. Return "
        "{qualified_names} as well."
    ),
    ScopeRefusal.NO_QUALIFIED_NAME: (
        "it returns no qualified name, so results cannot be attributed to a "
        "project. Ask for the qualified name in the query."
    ),
}
QUERY_SCOPE_LIST_SEPARATOR = ", "
QUERY_RESULTS_PANEL_TITLE = "[bold blue]Cypher Query Results[/bold blue]"

MSG_SEMANTIC_SOURCE_UNAVAILABLE = (
    "Could not retrieve source code for node ID {id}. "
    "The node may not exist or source file may be unavailable."
)
MSG_SEMANTIC_SOURCE_FORMAT = "Source code for node ID {id}:\n\n```\n{code}\n```"
