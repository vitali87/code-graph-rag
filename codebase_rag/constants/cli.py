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


HELP_ARG = "help"

CLI_ERR_OUTPUT_REQUIRES_UPDATE = (
    "Error: --output/-o option requires --update-graph to be specified."
)
CLI_OPT_CLEAN = "--clean"
CLI_OPT_REPO_PATH = "--repo-path"
CLI_OPT_OUTPUT = "--output"
CLI_OPT_INTERACTIVE_SETUP = "--interactive-setup"
CLI_ERR_WORKSPACE_UPDATE_OPTION = (
    "Error: {option} applies to one repository and cannot be combined with "
    "--workspace --update-graph. Run it with --repo-path <repository> instead."
)
CLI_ERR_WORKSPACE_UPDATE_NO_SYNC = (
    "Error: --no-sync cannot be combined with --workspace --update-graph, "
    "which syncs every repository in the workspace and then opens the "
    "assistant. Drop --no-sync to sync first, or --update-graph to open the "
    "assistant on the graph as it is."
)
CLI_ERR_START_EMPTY_WORKSPACE = (
    "Error: workspace '{name}' has no repositories, so there is nothing to sync "
    "or to scope the assistant to. Add one with `cgr workspace add-repo {name} "
    "PATH`, or leave out --workspace."
)
CLI_ERR_SYNC_HOME_OR_ROOT = (
    "Error: refusing to index {path}: it is your home directory or the "
    "filesystem root, so every file under it would enter the graph. Pass "
    "--repo-path <repository>, or --yes to index it anyway."
)
CLI_ERR_INVALID_SETTING = "Error: {problem}"
# click's own exit status for a bad parameter value.
CLI_EXIT_USAGE_ERROR = 2
# `--fail-on-found` on check, dead-code and duplicates: the command found what
# it looks for. CI scripts gate on this status.
CLI_EXIT_FOUND = 1
# `-o` checks, made before a graph is read or indexed (issue #2410).
CLI_ERR_OUTPUT_IS_DIR = "Error: --output is a directory, not a file: {path}"
CLI_ERR_OUTPUT_PARENT_NOT_DIR = (
    "Error: --output cannot be created, this is not a directory: {parent}"
)
CLI_ERR_OUTPUT_NOT_WRITABLE = "Error: --output cannot be written here: {target}"
# The probe itself failed (a component over the file name limit, a parent
# that cannot be searched); `reason` is the OS's own wording (issue #3688).
CLI_ERR_OUTPUT_UNUSABLE = "Error: --output cannot be used, {reason}: {path}"
# `cgr export` scope and retired options (issue #2410).
CLI_EXPORT_SCOPE = "Scoped to: {projects}"
CLI_ERR_EXPORT_EMPTY_SCOPE = (
    "Error: --project/--workspace named no project. "
    "Leave both out to export the whole graph."
)
CLI_WARN_EXPORT_BATCH_SIZE = (
    "Warning: --batch-size is deprecated and ignored: an export only reads the "
    "graph. It will be removed in a future release."
)
CLI_WARN_EXPORT_JSON = (
    "Warning: --json is deprecated and does nothing: an export is always JSON. "
    "It will be removed in a future release."
)
CLI_ERR_EXPORT_NO_JSON = (
    "Error: --no-json is deprecated: JSON is the only export format. "
    "Leave the option out."
)
CLI_ERR_JSON_REQUIRES_ASK_AGENT = (
    "Error: --output-format json requires --ask-agent/-a; "
    "it only applies to single-query output."
)
CLI_ERR_PATH_NOT_EXISTS = "Error: --repo-path does not exist: {path}"
CLI_ERR_PATH_NOT_DIR = "Error: --repo-path is not a directory: {path}"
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
CLI_ERR_WORKSPACE_PROJECT_NAME = (
    "Error: workspace '{workspace}' cannot be synced. Repo {path}: {error} "
    "Re-add it with `cgr workspace remove-repo {workspace} {path}` and "
    "`cgr workspace add-repo {workspace} {path} --project-name <name>`."
)
CLI_ERR_CAPTURE_UNKNOWN = (
    "unknown capture group or type: {tokens}. Use a group ({groups}), all or "
    "none, or +TYPE/-TYPE with a relationship type such as -CALLS."
)
CLI_WARN_NOT_GIT_REPO = "Warning: --repo-path is not a Git repository: {path}"
CLI_ERR_STARTUP = "Startup Error: {error}"
CLI_ERR_CONFIG = "Configuration Error: {error}"
CLI_ERR_INDEXING = "An error occurred during indexing: {error}"
CLI_ERR_EXPORT_FAILED = "Failed to export graph: {error}"
CLI_ERR_LOAD_GRAPH = "Failed to load graph: {error}"
CLI_ERR_MCP_SERVER = "MCP Server Error: {error}"
# `start --update-graph` syncs and exits before the assistant starts, so an
# option only the assistant reads was accepted and dropped (issue #2478).
CLI_ERR_UPDATE_GRAPH_CONFLICT = (
    "Error: {option} cannot be combined with --update-graph, which syncs the "
    "graph and exits without starting the assistant. {remedy}"
)
CLI_REMEDY_DROP_UPDATE_GRAPH = (
    "Drop --update-graph: cgr start syncs the graph before the assistant "
    "starts unless --no-sync is given."
)
CLI_REMEDY_SYNC_OR_NO_SYNC = (
    "Pass one of them: --update-graph to only sync, or --no-sync to start the "
    "assistant without syncing."
)
CLI_OPT_ASK_AGENT = "--ask-agent"
CLI_OPT_OUTPUT_FORMAT_JSON = "--output-format json"
CLI_OPT_NO_SYNC = "--no-sync"
CLI_OPT_PROJECTS = "--projects"
# The spellings `--project` replaced on the commands that read or delete one
# project (issue #2415); still accepted, hidden from --help.
CLI_OPT_PROJECT_NAME = "--project-name"
CLI_OPT_NAME = "--name"
CLI_ERR_PROJECT_GIVEN_TWICE = (
    "--project {project} and {alias} {other} name different projects; pass one."
)

CLI_MSG_UPDATING_GRAPH = "Updating knowledge graph for: {path}"
CLI_MSG_SYNCING_GRAPH = "Syncing knowledge graph for: {path} (use --no-sync to skip)"
CLI_MSG_WORKSPACE_SYNCING = "Syncing workspace '{name}' ({count} repos)..."
CLI_MSG_WORKSPACE_SYNC_REPO = (
    "[{idx}/{total}] Syncing {path} as project '{project_name}'"
)
CLI_MSG_WORKSPACE_EMPTY = (
    "Workspace '{name}' has no repos (use cgr workspace add-repo)."
)
MSG_SYNCING_KNOWLEDGE_GRAPH = (
    "[bold cyan]Syncing knowledge graph[/bold cyan] (incremental, --no-sync to skip)"
)
MSG_SYNCING_WORKSPACE = (
    "[bold cyan]Syncing workspace '{name}'[/bold cyan] ({count} repos)"
)
CLI_MSG_SYNC_SKIPPED = "Knowledge graph already in sync for '{project}' ({elapsed:.2f}s, no changes detected)."
CLI_MSG_SYNC_DONE = "Knowledge graph sync done for '{project}' in {elapsed:.2f}s."
CLI_MSG_CALL_PASS_FAILURES = (
    "Call analysis failed in {count} file(s); their CALLS edges may be "
    "incomplete (see the errors above): {files}"
)
CLI_CALL_PASS_FAILURES_SHOWN = 10
CLI_STATUS_CALL_FAILURES = "call analysis failed in {count} file(s) ({files})"
CLI_ERR_FAIL_WITHOUT_SYNC = "--fail-on-call-errors cannot be combined with --no-sync."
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
# Linux only; elsewhere the hostname stands alone.
PROCESS_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
PROCESS_PID_NAMESPACE_PATH = "/proc/self/ns/pid"
PROCESS_HOST_SEPARATOR = "|"
# Windows' process probe, which reads a process's exit code through a query
# handle instead of signalling it: `os.kill` terminates the process there.
WINDOWS_KERNEL32 = "kernel32"
WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
# What OpenProcess fails with when no process has the pid.
WINDOWS_ERROR_INVALID_PARAMETER = 87
# GetExitCodeProcess' exit code while the process runs.
WINDOWS_STILL_ACTIVE = 259
# Windows pids are DWORDs; ctypes would truncate a larger one to another pid.
WINDOWS_MAX_PID = 0xFFFFFFFF
CLI_ERR_SYNC_MARKER_FAILED = (
    "Refusing to sync '{project}': the incomplete-run marker could not be "
    "written, so an interrupted sync would leave a partial graph that looks "
    "complete. Check the graph connection and retry."
)
# `cgr watch` ensures the graph's constraints before its first scan, under the
# marker, as `cgr start` does (review of PR 3365).
CLI_ERR_GRAPH_CONSTRAINTS_FAILED = (
    "Error: could not ensure the graph's constraints and indexes before "
    "watching '{project}' ({error}). Nothing was scanned, and the project stays "
    "marked as an unfinished sync until one finishes. Check the graph "
    "connection and retry."
)
# `cgr rename` and `cgr change-signature` plan their call sites from the graph,
# so one a stopped run left partial hides callers the edit then never rewrites
# (Greptile review, PR #2164).
CLI_ERR_EDIT_GRAPH_PARTIAL = (
    "Refusing to edit '{project}': a sync or re-ingest of its graph stopped "
    "part-way, so call sites may be missing from it. Once no sync is running, "
    "re-index it ('cgr start --update-graph', or update_repository on the MCP "
    "server whose run stopped), then retry."
)
CLI_ERR_EDIT_MARKER_UNREADABLE = (
    "Refusing to edit '{project}': could not read whether its last sync "
    "finished ({error}). Check the graph connection and retry."
)
CLI_ERR_EDIT_MARKER_FAILED = (
    "The graph for '{project}' may be partial after this edit, and the "
    "incomplete-run marker that says so could not be written ({error}). Run "
    "'cgr start --update-graph' before the next edit or MCP session."
)
CLI_STATUS_SYNC_INCOMPLETE = (
    "sync interrupted or in progress -- re-run if no sync is active"
)
# `cgr status` lists the projects of the graph it reports on (issue #2444).
CLI_STATUS_SYNCS_HEADER = "syncs:"
CLI_STATUS_SYNCS_NONE = "syncs:    (no projects in the graph at {endpoint})"
CLI_STATUS_SYNCS_NEED_GRAPH = (
    "syncs:    unknown -- sync times are kept in the graph, and {engine} at "
    "{endpoint} could not be read"
)
# The graph the backend selects, as those lines name it (issue #3676).
CLI_STATUS_GRAPH_ENGINES = {
    "memgraph": "Memgraph",
    "neo4j": "Neo4j",
    "sqlite": "the embedded graph",
}
CLI_STATUS_SYNC_ROW = "  - {project}: {detail}"
CLI_STATUS_SYNC_TIME = "last sync {time}"
CLI_STATUS_SYNC_NOT_RECORDED = "last sync not recorded (the next sync records it)"
CLI_STATUS_SYNC_MARKED = "({marker})"
CLI_STATUS_SYNC_ROOT = "({root})"
CLI_MSG_CLEANING_HASH_CACHE = "Removing hash cache: {path}"
CLI_MSG_CLEAN_DONE = "Clean completed successfully!"
CLI_WARN_CLEAN_OTHER_PROJECTS = (
    "--clean deletes EVERY project from the shared graph, not just "
    "'{project_name}'.\n{count} other project(s) would be destroyed: {projects}"
)
CLI_PROMPT_CLEAN_CONFIRM = "Delete all {count} project(s) from the shared graph?"
CLI_ERR_CLEAN_NEEDS_CONFIRMATION = (
    "Refusing to run --clean without a terminal to confirm on. "
    "Re-run with --yes to delete every project in the shared graph, or drop "
    "--clean to update '{project_name}' in place."
)
CLI_ERR_CLEAN_UNKNOWN_PROJECTS = (
    "Refusing to run --clean: the existing projects could not be listed, so "
    "there is no way to show what the wipe would destroy. Fix the graph "
    "connection, or pass --yes to delete everything regardless."
)
CLI_MSG_CLEAN_ABORTED = "Aborted: the graph was left untouched."
CLI_MSG_DELETING_PROJECT = "Deleting project '{project_name}' from the graph..."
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
CLI_MSG_PRUNE_NO_CANDIDATES = "No indexed project has a missing root: nothing to prune."
CLI_MSG_PRUNE_CANDIDATES = "Projects whose root no longer exists:"
CLI_MSG_PRUNE_CANDIDATE = "  - {project_name}: {root}"
CLI_MSG_PRUNE_DRY_RUN = (
    "Dry run: {count} project(s) would be pruned. "
    "Run cgr prune without --dry-run to remove them."
)
CLI_MSG_PRUNING_PROJECT = (
    "Pruning project '{project_name}': root {root} no longer exists..."
)
CLI_MSG_PROJECT_PRUNED = "Pruned project '{project_name}'."
CLI_MSG_PRUNE_DONE = "Pruned {count} project(s)."
CLI_WARN_PRUNE_ROOT_BACK = (
    "Root of '{project_name}' is reachable again -- skipping, it is no longer "
    "a prune candidate."
)
CLI_WARN_PRUNE_ROOT_CHANGED = (
    "'{project_name}' changed while it was being pruned -- its root moved or "
    "a sync of it began writing -- skipping it."
)
# `cgr prune`'s own incomplete-run marker, put down only when it takes over
# from exited runs' markers (#2479).
PRUNE_RUN_ID_PREFIX = "prune-"
CLI_WARN_PRUNE_RUN_WRITING = (
    "A sync of '{project_name}' may still be writing the graph (its "
    "incomplete-run marker is up) -- skipping it. Re-run prune once that sync "
    "has finished."
)
CLI_WARN_PRUNE_VECTORS_KEPT = (
    "Vectors of '{project_name}' could not be deleted and remain in the "
    "vector store -- the graph purge stands; clear the store if the orphans "
    "matter."
)
CLI_ERR_PRUNE_FAILED = "Failed to prune project '{project_name}': {error}"
CLI_ERR_PRUNE_RUN_FAILED = "Failed to prune: {error}"
CLI_ERR_PRUNE_VERIFY_FAILED = (
    "Project '{project_name}' could not be verified as fully removed; it may "
    "still be present in the graph. Inspect it with 'cgr delete-project -p "
    "{project_name}' before retrying."
)
CLI_PROMPT_PRUNE_CONFIRM = (
    "Prune {count} project(s) whose root no longer exists from the graph?"
)
CLI_ERR_PRUNE_NEEDS_CONFIRMATION = (
    "Refusing to prune without a terminal to confirm on. Re-run with --yes "
    "to prune without asking."
)
CLI_MSG_PRUNE_ABORTED = "Aborted: the graph was left untouched."
CLI_STATUS_ROOT_MISSING = "(missing)"
CLI_MSG_EXPORTING_TO = "Exporting project '{project}' to: {path}"
CLI_MSG_GRAPH_UPDATED = "Graph update completed!"
CLI_MSG_APP_TERMINATED = "\nApplication terminated by user."
# What click prints for an aborted prompt (Ctrl+D) in standalone mode.
CLI_MSG_ABORTED = "Aborted!"
CLI_MSG_INDEXING_AT = "Indexing codebase at: {path}"
CLI_MSG_OUTPUT_TO = "Output will be written to: {path}"
CLI_MSG_INDEXING_DONE = "Indexing process completed successfully!"
CLI_MSG_MANIFEST_WRITTEN = "Provenance manifest written to {path}"
CLI_MSG_VERIFY_PROBLEM = "VERIFY FAILED: {problem}"
CLI_MSG_VERIFY_OK = "Index verified against its manifest: {path}"
CLI_MSG_DIFF_WRITTEN = "Graph delta written to {path}"
CLI_MSG_DIFF_EMPTY = "No structural delta: the snapshots are equivalent"
CLI_MSG_CONNECTING_MEMGRAPH = "Connecting to Memgraph to export graph..."
CLI_MSG_EXPORTING_DATA = "Exporting graph data..."
CLI_MSG_OPTIMIZATION_TERMINATED = "\nOptimization session terminated by user."
CLI_MSG_MCP_TERMINATED = "\nMCP server terminated by user."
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
CLI_MSG_CREDITS_NOTICES = "Third-party notices: {name}, beside this binary"
THIRD_PARTY_NOTICES_SUFFIX = ".THIRD_PARTY_NOTICES.txt"
# The project's GitHub Sponsors page, named beside the credits by `--version`
# and, on a terminal, after most commands finish.
SPONSOR_URL = "https://github.com/sponsors/vitali87"
CLI_MSG_SPONSOR = "Sponsor development: {url}"
CLI_MSG_SPONSOR_PLEDGE = (
    "Find cgr useful? Pledge your support: {url} (CGR_SPONSOR_PLEDGE=false hides this)"
)
CLI_MSG_HINT_TARGET_REPO = (
    "\nHint: Make sure TARGET_REPO_PATH environment variable is set."
)
CLI_MSG_GRAPH_SUMMARY = "Graph Summary:"
CLI_MSG_CONNECTING_STATS = "Fetching graph statistics..."
CLI_STATS_NODE_TITLE = "Node Statistics"
CLI_STATS_REL_TITLE = "Relationship Statistics"
CLI_STATS_COL_NODE_TYPE = "Node Type"
CLI_STATS_COL_REL_TYPE = "Relationship Type"
CLI_STATS_COL_COUNT = "Count"
CLI_STATS_TOTAL_NODES = "Total Nodes"
CLI_STATS_TOTAL_RELS = "Total Relationships"
CLI_STATS_UNKNOWN = "Unknown"
CLI_ERR_STATS_FAILED = "Failed to get graph statistics: {error}"
CLI_STATS_SCOPE = "Scoped to: {projects}"
CLI_STATS_PER_PROJECT_TITLE = "Per project:"
CLI_STATS_PER_PROJECT_ROW = (
    "  {project}: {nodes:,} nodes / {relationships:,} relationships"
)
# A `cgr stats`/`cgr export` scope naming projects the graph does not hold.
CLI_ERR_PROJECTS_NOT_INDEXED = "Not indexed: {missing}."
CLI_ERR_STATS_EMPTY_WORKSPACE = (
    "Workspace '{name}' has no repositories, so there is nothing to count. Add "
    "one with `cgr workspace add-repo {name} PATH`, or leave out --workspace to "
    "count every project."
)
CLI_ERR_STATS_EMPTY_PROJECT_NAME = (
    "--project was given without a project name. Name a project, or leave "
    "out -p to count every project."
)
# `cgr check` (issue #1525).
CHECK_GIT_FAILED = "Cannot diff the working tree against {base}: {error}"
CHECK_BAD_BASE = "--base must be a git revision, not an option: {base!r}"
CHECK_BASE_NOT_A_COMMIT = (
    "--base must name one commit to compare the working tree against, "
    "not a range or an unknown revision: {base!r}"
)
CHECK_SCOPE_OF_OTHER_PROJECT = (
    "The exclusion scope stamped in this repository belongs to project {other}, "
    "not {project}; re-index {project} (or check {other}) before running the check"
)
CHECK_SCOPE_OF_UNNAMED_RUN = (
    "The exclusion scope stamped in this repository was written by a run that "
    "named no project, so it cannot stand for project {project}; re-index with "
    "--project-name {project}, or run the check without --project"
)
CHECK_NOT_INDEXED = (
    "Project {project} is not indexed; run 'cgr start --update-graph' at the "
    "base ref first."
)
# --isolated restores the subgraph the re-ingest replaces, and reaches it by
# walking out from the re-parsed modules. A Resource is never on that walk,
# and the endpoint pass deletes every network RESOLVES_TO edge repo-wide
# before rebuilding them from the edited tree, so those edges cannot be put
# back. Refused rather than silently lost (greptile-local, #1718).
CHECK_ISOLATED_GRAPH_HAS_IO = (
    "--isolated cannot restore the IO resource links project {project}'s code "
    "anchors ({groups}): cutting a changed file's subtree can leave a resource "
    "chain unanchored, and the re-ingest's repo-wide resource prune would "
    "delete it. Re-run without --isolated on a graph you can rebuild."
)
CHECK_ISOLATED_CACHE_UNREADABLE = (
    "--isolated cannot run: the hash cache {path} exists but cannot be read, "
    "so it could not be put back after the re-ingest rewrites it."
)
CHECK_ISOLATED_WITH_IO = (
    "--isolated cannot restore IO resource links, which the current capture "
    "({groups}) enables: the endpoint pass rewrites them across the whole "
    "graph, not only the changed files. Re-run with '--capture -io', or "
    "without --isolated on a graph you can rebuild."
)

CLI_DEADCODE_CONNECTING = "Scanning for unreachable functions and methods..."
# With endpoint roots off, a handler is live only through an indexed caller;
# a graph holding one project has no other project to call it from, so the
# report means "no callers indexed", not "dead" (issue #1603).
CLI_DEADCODE_SINGLE_PROJECT_ENDPOINTS = (
    "--no-endpoint-roots with one project indexed: an endpoint reported here "
    "has no callers INDEXED, which is not the same as dead. Index the services "
    "that call it (each with --capture io) before reading it as dead."
)
CLI_DEADCODE_TABLE_TITLE = "Dead Code Candidates ({project_name})"
CLI_DEADCODE_COL_KIND = "Kind"
CLI_DEADCODE_COL_QUALIFIED_NAME = "Qualified Name"
CLI_DEADCODE_COL_PATH = "Path"
CLI_DEADCODE_COL_LINES = "Lines"
CLI_DEADCODE_LINE_RANGE = "{start}-{end}"
CLI_DEADCODE_SUMMARY = "{count} candidate(s) for review."
CLI_DEADCODE_NONE = "No unreachable functions or methods found."
# Printed under a clean report, naming the root rule that produced it
# (issue #2527).
CLI_DEADCODE_RULE_PUBLIC_ROOTS = (
    "(public symbols treated as roots; use --no-public-roots for application code)"
)
CLI_DEADCODE_RULE_NO_PUBLIC_ROOTS = "(public symbols not treated as roots)"
CLI_DEADCODE_WRITTEN = "Wrote {count} candidate(s) to {path}"
CLI_DEADCODE_STRUCTURAL_TIER_SKIPPED = (
    "{count} symbol(s) in structural-tier languages were not analyzed "
    "(no call graph for these languages)."
)
CLI_ERR_DEADCODE_FAILED = "Failed to scan for dead code: {error}"

CLI_DUPLICATES_CONNECTING = "Scanning for structurally duplicated functions..."
CLI_DUPLICATES_TABLE_TITLE = "Duplicate Code Groups ({project_name})"
CLI_DUPLICATES_COL_GROUP = "Group"
CLI_DUPLICATES_COL_SIMILARITY = "Similarity"
CLI_DUPLICATES_COL_KIND = "Kind"
CLI_DUPLICATES_COL_MEMBER = "Member"
CLI_DUPLICATES_COL_LOCATION = "Location"
CLI_DUPLICATES_LOCATION = "{path}:{start}-{end}"
CLI_DUPLICATES_SIMILARITY_EXACT = "100%"
CLI_DUPLICATES_SIMILARITY_PCT = "{pct:.0f}%"
CLI_DUPLICATES_SIMILARITY_RANGE = "{low:.0f}-{high:.0f}%"
# Shown only when a similar group holds exact copies: members of one group
# that share a number in it are copies of each other (issue #2473).
CLI_DUPLICATES_COL_EXACT = "Exact"
CLI_DUPLICATES_SUMMARY = "{groups} duplicate group(s) covering {members} function(s)."
CLI_DUPLICATES_NONE = "No duplicated functions or methods found."
CLI_DUPLICATES_WRITTEN = "Wrote {count} group(s) to {path}"
CLI_DUPLICATES_STRUCTURAL_TIER_SKIPPED = (
    "{count} symbol(s) were not analyzed (no structural fingerprint: "
    "pattern-tier language or bodiless declaration)."
)
CLI_DUPLICATES_STALE_GRAPH = (
    "None of the {count} function(s)/method(s) in this project carry a "
    "structural fingerprint; the graph predates fingerprint stamping. "
    "Re-index the repository (cgr start --update-graph) and rerun."
)
CLI_DUPLICATES_TRUNCATED_NOTICE = (
    "Similar-group enumeration reached its cap; some qualifying groups may "
    "be missing. Raise --threshold or --min-size to narrow the scan."
)
CLI_ERR_DUPLICATES_FAILED = "Failed to scan for duplicates: {error}"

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
CLI_ERR_GRAPH_UNKNOWN_PROJECT = "Project '{project}' is not indexed."
CLI_ERR_GRAPH_INDEXED_PROJECTS = " Indexed projects: {projects}."
CLI_ERR_GRAPH_NOTHING_INDEXED = (
    " No project is indexed yet; run 'cgr start --update-graph' in a repository."
)
CLI_ERR_GRAPH_REPO_NOT_INDEXED = (
    "No project is indexed for {path}; run 'cgr start --update-graph' there "
    "first, or pass --project."
)
CLI_ERR_GRAPH_UNKNOWN_TARGET = "'{qualified_name}' is not in the graph."
CLI_ERR_GRAPH_RESOLVE_HINT = (
    " 'cgr graph resolve NAME' lists the qualified names a name matches."
)
CLI_ERR_GRAPH_AMBIGUOUS_TARGET = (
    "'{target}' names {count} definitions: {names}{more}. "
    "Pass one of their qualified names."
)
CLI_ERR_GRAPH_AMBIGUOUS_MORE = " and {more} more ('cgr graph resolve' lists them all)"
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
# Two-file deep link for a group's side-by-side view. No single-file URL
# scheme can carry a pair, so this is its own scheme; terminals that
# understand it (Croft) open both members, others refuse it like any
# custom URI. Values are fully percent-encoded `path:line`.
DIFF_LINK_TEMPLATE = "diff://open?left={left}&right={right}"
EDITOR_DIFF_COMMANDS: dict[str, str] = {
    "vscode": "code --diff {left} {right}",
    "cursor": "cursor --diff {left} {right}",
    "windsurf": "windsurf --diff {left} {right}",
}
ENV_TERM_PROGRAM = "TERM_PROGRAM"
# Rich's width override. The one width a user sets on purpose, so a report
# table written to a file or pipe still honours it (issue #2561).
ENV_COLUMNS = "COLUMNS"
TERM_PROGRAM_VSCODE = "vscode"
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

CLI_ERR_DUPLICATES_OPEN_UNKNOWN_GROUP = (
    "Group {number} does not exist; the report has {count} group(s)."
)
CLI_ERR_DUPLICATES_OPEN_NO_ROOT = (
    "The graph records no root path for '{project}'; re-index with "
    "'cgr start --update-graph' to enable --open and clickable locations."
)
CLI_ERR_DUPLICATES_OPEN_NO_TOOL = (
    "No side-by-side diff command available for editor '{editor}'. Set "
    'CGR_DIFF_COMMAND (e.g. "code --diff {{left}} {{right}}").'
)
CLI_DUPLICATES_OPENED_DIFF = "Opened {left} and {right} side by side."
DUPLICATES_OPEN_PAIR_SIZE = 2
CLI_DUPLICATES_URL_TEMPLATE_INVALID = (
    "CGR_EDITOR_URL_TEMPLATE {template!r} is invalid ({error}); locations "
    "are shown as plain text. The template may use only {{path}} and "
    "{{line}}."
)
CLI_ERR_DUPLICATES_DIFF_TEMPLATE_INVALID = (
    "CGR_DIFF_COMMAND {template!r} is invalid ({error}). The command may "
    "use only {{left}} and {{right}}."
)
EDITOR_ERR_EMPTY_COMMAND = "command is empty"
EDITOR_ERR_UNSUPPORTED_FIELD = "unsupported placeholder {{{field}}}"
CLI_DUPLICATES_OPEN_EXTRA_MEMBERS = (
    "Group {number} has {count} members; opened the first two side by side."
)
CLI_MSG_AUTO_EXCLUDE = (
    "Auto-excluding common directories (venv, node_modules, .git, etc.). "
    "Use --interactive-setup to customize."
)

UI_DIFF_FILE_HEADER = "[bold cyan]File: {path}[/bold cyan]"
UI_NEW_FILE_HEADER = "[bold cyan]New file: {path}[/bold cyan]"
UI_SHELL_COMMAND_HEADER = "[bold cyan]Shell command:[/bold cyan]"
UI_SENSITIVE_READ_HEADER = (
    "[bold cyan]Read a file that may hold credentials "
    "(its content goes to the model provider):[/bold cyan]"
)
UI_TOOL_APPROVAL = "[bold yellow]⚠️  Tool '{tool_name}' requires approval:[/bold yellow]"
# The repository's .cgr.md, shown before it may reach the system prompt
# (issue #3456). The titles are plain text: the path is not markup.
UI_INSTRUCTIONS_NEW = "{path}: project instructions, not approved yet"
UI_INSTRUCTIONS_CHANGED = "{path}: changed since you approved it"
UI_INSTRUCTIONS_PROMPT = (
    "This file comes from the repository and goes into the agent's system "
    "prompt. Load it"
)
UI_INSTRUCTIONS_SKIPPED = (
    "Continuing without the repository's .cgr.md. You will be asked again next session."
)
# Control characters (ANSI escapes, bidi overrides) are shown escaped, so
# what the user approves is what the model reads.
UI_VISIBLE_WHITESPACE = "\n\t"
UI_ESCAPED_CHAR = "\\u{code:04x}"
UI_FEEDBACK_PROMPT = "Feedback (why rejected, or press Enter to skip)"
# `cgr start -a` has no operator to ask: what the model is told when it asks
# for an edit or a non-read-only command without --no-confirm (issue #2657).
ASK_AGENT_APPROVAL_DENIED = (
    "Edits and non-read-only commands are disabled in --ask-agent mode; "
    "answer without them. The user can re-run with --no-confirm to allow them."
)
UI_OPTIMIZATION_START = (
    "[bold green]Starting {language} optimization session...[/bold green]"
)
UI_OPTIMIZATION_PANEL = (
    "[bold yellow]The agent will analyze your codebase{document_info} and propose specific optimizations."
    " You'll be asked to approve each suggestion before implementation."
    " Type 'exit' or 'quit' to end the session.[/bold yellow]"
)
UI_OPTIMIZATION_INIT = "[bold cyan]Initializing optimization session for {language} codebase: {path}[/bold cyan]"
UI_GRAPH_EXPORT_SUCCESS = (
    "[bold green]Graph exported successfully to: {path}[/bold green]"
)
UI_GRAPH_EXPORT_STATS = "[bold cyan]Export contains {nodes} nodes and {relationships} relationships[/bold cyan]"
UI_ERR_UNEXPECTED = "[bold red]An unexpected error occurred: {error}[/bold red]"
UI_ERR_EXPORT_FAILED = "[bold red]Failed to export graph: {error}[/bold red]"
UI_MODEL_SWITCHED = "[bold green]Model switched to: {model}[/bold green]"
UI_MODEL_CURRENT = "[bold cyan]Current model: {model}[/bold cyan]"
UI_MODEL_SWITCH_ERROR = "[bold red]Failed to switch model: {error}[/bold red]"
UI_MODEL_USAGE = "[bold yellow]Usage: /model <provider:model> (e.g., /model google:gemini-3.1-pro-preview)[/bold yellow]"
# Per-turn token consumption and USD cost line (issue #80). The cost segment is
# appended only for proprietary models with a known price.
UI_TURN_USAGE_TOKENS = "tokens · turn {ti:,}→{to:,} · session {si:,}→{so:,}"
UI_TURN_USAGE_COST = " · ${tc:.4f} turn · ${sc:.4f} session"
# When an earlier turn had no known price (e.g. a local model), the running
# session total understates the true spend, so it is shown as a partial floor.
UI_TURN_USAGE_COST_PARTIAL = " · ${tc:.4f} turn · ${sc:.4f}+ session (partial)"
UI_HELP_COMMANDS = """[bold cyan]Available commands:[/bold cyan]
  /model <provider:model> - Switch to a different model
  /model                  - Show current model
  /help                   - Show this help
  exit, quit              - Exit the session"""
UI_TOOL_ARGS_FORMAT = "    Arguments: {args}"
UI_REFERENCE_DOC_INFO = " using the reference document: {reference_document}"
UI_INPUT_PROMPT_HTML = (
    "<ansigreen><b>{prompt}</b></ansigreen> <ansiyellow>{hint}</ansiyellow>: "
)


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
MIME_TYPE_PDF = "application/pdf"
MIME_TYPE_FALLBACK = "application/octet-stream"
YES_ANSWER = "y"
YES_ANSWERS = frozenset({"y", "yes", ""})
NO_ANSWERS = frozenset({"n", "no"})
SHIFT_TAB_ESCAPE = b"\x1b[Z"
DIFF_GIT_HEADER = "diff --git "
MARKDOWN_FENCE = "```"
MARKDOWN_FENCE_DIFF = "```diff"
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

SESSION_LOG_HEADER = "=== CODE-GRAPH RAG SESSION LOG ===\n\n"

LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {message}"

TMP_DIR = ".tmp"
SESSION_LOG_PREFIX = "session_"
SESSION_LOG_EXT = ".log"

SESSION_PREFIX_USER = "USER: "
SESSION_PREFIX_ASSISTANT = "ASSISTANT: "

SESSION_CONTEXT_START = (
    "\n\n[SESSION CONTEXT - Previous conversation in this session]:\n"
)
SESSION_CONTEXT_END = "\n[END SESSION CONTEXT]\n\n"

CONFIRM_ENABLED = "Enabled"
CONFIRM_DISABLED = "Disabled (YOLO Mode)"

DIFF_LABEL_BEFORE = "before"
DIFF_LABEL_AFTER = "after"
DIFF_FALLBACK_PATH = "file"


class DiffMarker:
    ADD = "+"
    DEL = "-"
    HUNK = "@"
    HEADER_ADD = "+++"
    HEADER_DEL = "---"


TABLE_COL_CONFIGURATION = "Configuration"
TABLE_COL_VALUE = "Value"

TABLE_ROW_TARGET_LANGUAGE = "Target Language"
TABLE_ROW_ORCHESTRATOR_MODEL = "Orchestrator Model"
TABLE_ROW_CYPHER_MODEL = "Cypher Model"
TABLE_ROW_OLLAMA_ENDPOINT = "Ollama Endpoint"
TABLE_ROW_OLLAMA_ORCHESTRATOR = "Ollama Endpoint (Orchestrator)"
TABLE_ROW_OLLAMA_CYPHER = "Ollama Endpoint (Cypher)"
TABLE_ROW_EDIT_CONFIRMATION = "Edit Confirmation"
TABLE_ROW_TARGET_REPOSITORY = "Target Repository"

MSG_CONNECTED_MEMGRAPH = "Successfully connected to Memgraph."
MSG_THINKING_CANCELLED = "Thinking cancelled."
MSG_TOOL_CALL_CANCELLED = "Tool call cancelled by user."
MSG_CHAT_INSTRUCTIONS = (
    "Ask questions about your codebase graph. Type 'exit' or 'quit' to end."
)

DEFAULT_TABLE_TITLE = "Code-Graph-RAG Initializing..."
OPTIMIZATION_TABLE_TITLE = "Optimization Session Configuration"
PROMPT_ASK_QUESTION = "Ask a question"
PROMPT_YOUR_RESPONSE = "Your response"
MULTILINE_INPUT_HINT = (
    "(Press Ctrl+J or Ctrl+E to submit, Enter for new line, Shift+Tab to toggle mode)"
)
PERMISSION_MODE_NORMAL_LABEL = "● Normal mode (asks before destructive)"
PERMISSION_MODE_YOLO_LABEL = "● YOLO mode (auto-approve, allowlist off)"
PERMISSION_MODE_TOGGLED = "Permission mode: {label}"
STATUS_BAR_BRANCH_CLEAN_HTML = (
    '<style bg="ansigreen" fg="ansiblack"> ⎇ {branch} </style>'
)
STATUS_BAR_BRANCH_DIRTY_HTML = (
    '<style bg="ansiyellow" fg="ansiblack"> ⎇ {branch} ± </style>'
)
STATUS_BAR_BRANCH_CLEAN_PLAIN = " ⎇ {branch} "
STATUS_BAR_BRANCH_DIRTY_PLAIN = " ⎇ {branch} ± "
STATUS_BAR_BRANCH_RICH_TEXT = " ⎇ {branch}{marker} "
STATUS_BAR_CLEAN_STYLE = "black on green"
STATUS_BAR_DIRTY_STYLE = "black on yellow"
STATUS_BAR_DIRTY_MARKER = " ±"
STATUS_BAR_SPINNER = "dots"
STATUS_BAR_SEPARATOR_CHAR = "─"
STATUS_BAR_SEPARATOR_COLOR = "#666666"
STATUS_BAR_TOKEN_HTML = '  <style fg="{color}">{used} / {max_ctx} ({pct})</style>'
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

TOKEN_COLOR_OK = "green"
TOKEN_COLOR_WARNING = "yellow"
TOKEN_COLOR_CRITICAL = "red"

INTERACTIVE_TITLE_GROUPED = "Detected Directories (will be excluded unless kept)"
INTERACTIVE_TITLE_NESTED = "Nested paths in '{pattern}'"
INTERACTIVE_COL_NUM = "#"
INTERACTIVE_COL_PATTERN = "Pattern"
INTERACTIVE_COL_NESTED = "Nested"
INTERACTIVE_COL_PATH = "Path"
INTERACTIVE_STYLE_DIM = "dim"
INTERACTIVE_STATUS_DETECTED = "auto-detected"
INTERACTIVE_STATUS_CLI = "--exclude"
INTERACTIVE_STATUS_CGRIGNORE = ".cgrignore"
INTERACTIVE_NESTED_SINGULAR = "{count} dir"
INTERACTIVE_NESTED_PLURAL = "{count} dirs"
INTERACTIVE_INSTRUCTIONS_GROUPED = (
    "These directories would normally be excluded. "
    "Options: 'all' (keep all), 'none' (keep none), "
    "numbers like '1,3' (keep groups), or '1e' to expand group 1"
)
INTERACTIVE_INSTRUCTIONS_NESTED = (
    "Select paths to keep from '{pattern}'. "
    "Options: 'all', 'none', or numbers like '1,3'"
)
INTERACTIVE_PROMPT_KEEP = "Keep"
INTERACTIVE_KEEP_ALL = "all"
INTERACTIVE_KEEP_NONE = "none"
# Saving keeps from interactive setup (issue #2448).
CGRIGNORE_UNIGNORE_PREFIX = "!"
CGRIGNORE_KEEPS_HEADER = "# Kept by `cgr --interactive-setup`"
# The mode of a `.cgrignore` the save creates: an ordinary checkout file.
CGRIGNORE_FILE_MODE = 0o644
INTERACTIVE_PROMPT_SAVE_KEEPS = (
    "Save {lines} to .cgrignore so every later sync keeps them too?"
)
INTERACTIVE_MSG_KEEPS_SAVED = "Saved {lines} to {file}; every later sync keeps them."
# A kept path `.cgrignore` itself excludes: its excludes beat its `!` lines,
# so keeping it means removing that line (review of PR 2510).
INTERACTIVE_PROMPT_SAVE_KEEPS_LIFTING = (
    "Save {lines} to .cgrignore and remove its {lifted} exclusion, so every "
    "later sync keeps them too?"
)
INTERACTIVE_MSG_KEEPS_SAVED_LIFTING = (
    "Saved {lines} to {file} and removed its {lifted} exclusion; every later "
    "sync keeps them."
)
INTERACTIVE_MSG_KEEPS_STILL_EXCLUDED = (
    "{lifted} is still excluded: {file} excludes it, and its exclusions win "
    "over any keep. To keep it, remove that line from {file}."
)
INTERACTIVE_MSG_KEEPS_THIS_RUN = (
    "Kept for this run only: the next sync without --interactive-setup excludes "
    "them again. To keep them, add {lines} to {file}."
)
INTERACTIVE_MSG_KEEPS_NOT_SAVED = (
    "Could not write {file} ({error}); the choice is kept for this run only."
)
# A kept path another exclusion still matches: a `!` line cannot keep it, and
# saving one would report a keep that never happens (review of PR 2510).
INTERACTIVE_MSG_KEEPS_BLOCKED = (
    "Not kept: {blocked}. Each is still excluded by the line shown in "
    ".cgrignore or .gitignore, and an exclusion wins over any keep. To keep "
    "one, narrow or remove that line."
)
INTERACTIVE_BLOCKED_KEEP = "{path} (excluded by {patterns})"
INTERACTIVE_EXPAND_SUFFIX = "e"
INTERACTIVE_BFS_MAX_DEPTH = 10
INTERACTIVE_DEFAULT_GROUP = "."

MSG_SURGICAL_SUCCESS = "Successfully applied surgical code replacement in: {path}"
MSG_SURGICAL_AMBIGUOUS = (
    "Failed to apply surgical replacement in {path}: the target code occurs "
    "{count} times, starting on lines {lines}. The file was not changed; "
    "include enough surrounding code for the target to match once."
)
# An empty or one-character target can match on every line; the refusal
# names this many of them.
SURGICAL_MATCH_LINES_SHOWN = 10
SURGICAL_MORE_LINES = ", ..."
# Appended to a chat write tool's result by its re-ingest (issue #2916).
MSG_CHAT_GRAPH_UPDATED = (
    " The knowledge graph now reflects this change: re-ingested {files} "
    "file(s) and {dependents} dependent file(s)."
)
MSG_CHAT_GRAPH_NOT_UPDATED = (
    " The knowledge graph was NOT updated ({error}): graph queries still "
    "describe the code before this change until `cgr start --update-graph` runs."
)
# Span-preserving patchers (issue #1529).
PATCH_BAD_POSITION = "No such position: line {line}, column {col}"
PATCH_BAD_OFFSET = "Byte offset {offset} is outside the file"
PATCH_BAD_SPAN = "Span ({start}, {end}) is outside the file or reversed"
PATCH_OVERLAP = "Edit ({start}, {end}) overlaps an earlier edit in the same file"
PATCH_OUTSIDE_ROOT = "Path is outside the repository: {path}"
PATCH_NO_FILE = "No such file to patch: {path}"
PATCH_IDENTIFIER_MISMATCH = (
    "{path}:{line}:{col} holds {found!r}, not the identifier {expected!r}"
)
PATCH_NOT_AN_IDENTIFIER = "{path}:{line}:{col} is not a whole identifier"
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
# Edit transactions (issue #1528).
EDIT_NOT_A_FILE = "Staged path is not a regular file: {path}"
EDIT_RESERVED_PATH = "Path is cgr state, not part of the tree: {path}"
EDIT_TRANSACTION_FINISHED = "This transaction has already been committed or rolled back"
EDIT_CONFLICT = "File changed since it was staged; transaction refused: {path}"
EDIT_NOTHING_STAGED = "Nothing staged; the working tree is untouched"
EDIT_NOT_NEWEST = (
    "Transaction {transaction_id} is not the newest recorded edit ({newest}); "
    "undo the later edit first"
)
EDIT_VERIFICATION_FAILED = (
    "Verification failed; the working tree is untouched: {reason}"
)
EDIT_VERIFIER_RAISED = "verifier raised {error!r}"
EDIT_VERIFIER_FALSE = "verifier returned False"
EDIT_APPLIED = "Applied {count} file(s)"
EDIT_UNDO_NONE = "No recorded edit transactions to undo"
EDIT_UNDO_DONE = "Undid transaction {tx} ({count} file(s))"
EDIT_UNDO_STOPPED = "Stopped at transaction {tx}: {reason}"
# The undo follows the restored files into the graph (issue #2515).
EDIT_UNDO_GRAPH_SYNCED = (
    "Re-ingested {count} restored file(s) into the graph ({project})"
)
EDIT_UNDO_GRAPH_NOT_INDEXED = (
    "No graph to update: project {project} is not indexed "
    "(pass --project if the edit was made under another name)"
)
# MCP file lifecycle & undo operations (issue #3868).
FILE_OP_OUTSIDE_ROOT = "Path {path!r} is outside the repository root"
FILE_OP_RESTRICTED = "Refusing to modify restricted or sensitive path {path!r}"
FILE_OP_NOT_FOUND = "File {path!r} does not exist"
FILE_OP_IS_DIR = "Path {path!r} is a directory, not a regular file"
FILE_OP_SAME_PATH = "Source and destination paths are identical: {path!r}"
FILE_OP_DEST_INSIDE_SOURCE = "Destination {dest!r} cannot be inside source path {src!r}"
FILE_OP_DEST_EXISTS = (
    "Destination {path!r} already exists; pass overwrite=true to replace it"
)
FILE_OP_DELETE_HAS_USAGES = "Refusing to delete {path!r}: {count} live usage(s) remain; pass force=true to delete anyway"
FILE_OP_DELETE_PLANNED = "Delete file {path!r}"
FILE_OP_MOVE_PLANNED = "Move {src!r} -> {dst!r}"
FILE_OP_MOVE_PARSE_FAILED = (
    "Move aborted: rewriting imports would leave {files} unparsable"
)
FILE_OP_MOVE_UNREWRITABLE_IMPORTS = (
    "Move aborted: cannot safely retarget import(s) in {sites}; "
    "update them manually or pass rewrite_imports=false"
)
FILE_OP_MOVE_UNVERIFIABLE_PY_IMPORT = (
    "Move aborted: cannot verify Python import path for {src!r} -> {dst!r}; "
    "update imports manually or pass rewrite_imports=false"
)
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
KEY_USAGES = "usages"
KEY_DELTA = "delta"
EDIT_UNDO_GRAPH_STALE = (
    "The files are restored but the graph was not updated ({error}); it still "
    "describes the undone edit. Run '{command}' to bring it in line."
)
EDIT_UNDO_RESYNC_COMMAND = "cgr start --repo-path {repo} --update-graph"
EDIT_UNDO_RESYNC_PROJECT = " --project-name {project}"
EDIT_SHOW_NONE = "No recorded edit transactions"
EDIT_SHOW_HEADER = "{tx}  {at}  {count} file(s)  verification={ok}"
EDIT_SHOW_PROJECT = "  project={project}"
# Messages every graph-driven edit operation shares.
EDIT_UNKNOWN_DEFINITION = "No definition named {qn} in the graph"
EDIT_NO_DEFINITION = "Could not locate the definition of {qn} in {path}"
EDIT_WRONG_ROOT_CLI = (
    "Project {project} was not indexed from {root}; "
    "pass the --repo-path it was indexed from"
)
# Rename (issue #1532).
RENAME_UNKNOWN = EDIT_UNKNOWN_DEFINITION
RENAME_NO_DEFINITION_TOKEN = "Could not locate the name of {qn} in {path}"
RENAME_DEFINITION_UNREADABLE = (
    "Cannot rename {qn}: its file {path} cannot be read ({error}). "
    "The index names a file the tree no longer has; re-index and retry."
)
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
# A word the definition may take, but some of its uses may not: `fetch(1)`
# inside an async function would become `await(1)`.
RENAME_RESERVED_AT_SITES = (
    "Not a valid identifier: {name} is a reserved word in {language} where "
    "{count} use(s) sit ({locations})"
)
# Python reads an identifier NFKC-normalised, while strings that name it
# (`__all__`, a patch target) keep the spelling, so the two would disagree.
RENAME_PY_NORMALISED_NAME = (
    "Not a valid identifier: {name} is read by Python as {normal}; "
    "rename to {normal} instead"
)
# `{option}` is the opt-in as the caller spells it: `--allow-heuristic` on the
# command line, `allow_heuristic` in MCP (issue #2886).
RENAME_AMBIGUOUS = (
    "Refusing to rename {qn}: {count} site(s) were resolved heuristically, by overload "
    "fan-out, or only by a trace; pass {option} to rewrite through them"
)
RENAME_UNPLANNED = (
    "Refusing to rename {qn}: {count} occurrence(s) of {name} in code have no site in "
    "the graph ({locations}), so renaming only the sites it knows would leave them "
    "under the old name. The index may have missed them, or they may belong to a "
    "symbol it does not model; review them and pass {option} to rewrite them as "
    "guessed sites"
)
RENAME_UNPLANNED_RECEIVER_UNKNOWN = (
    ". {count} of them may name another symbol (a call through an object the source "
    "does not show to be of its class, or a name an import may bring in from a module "
    "it does not resolve), which {option} does not rewrite: check those by hand"
)
RENAME_RECEIVER_UNKNOWN = (
    "Refusing to rename {qn}: {count} use(s) of {name} may name another symbol "
    "({locations}), and the graph has no site for them: a call through an object the "
    "source does not show to be of its class, or a name an import may bring in from a "
    "module it does not resolve. {option} does not rewrite them: check them by hand"
)
RENAME_UNPLANNED_ALSO_GUESSED = (
    ". {count} graph site(s) were also resolved heuristically, by overload fan-out, "
    "or only by a trace"
)
# How many unplanned locations the refusal message spells out; the full list
# is the refusal's `unplanned` sites.
RENAME_UNPLANNED_SHOWN = 10
RENAME_UNPLANNED_MORE = "{shown}, and {more} more"
RENAME_CLI_ALLOW_HEURISTIC = "--allow-heuristic"
# A method that overrides or implements something the project does not define
# stops doing so when renamed, and nothing at a call site shows it (issue
# #3226). `{option}` is spelled as for RENAME_AMBIGUOUS.
RENAME_EXTERNAL_OVERRIDE = (
    "Refusing to rename {qn}: {reasons}. The renamed method would no longer "
    "override it, and nothing would call it in its place; pass {option} to "
    "rename it anyway"
)
RENAME_CLI_ALLOW_EXTERNAL_OVERRIDE = "--allow-external-override"
RENAME_OVERRIDES_EXTERNAL = "{qn} overrides a method outside the project"
RENAME_PROTOCOL_METHOD = "{qn} is the Python protocol method {name}"
RENAME_UNMATCHED_OVERRIDE = (
    "{qn} is marked {marker} but overrides no method in the project"
)
RENAME_OVERRIDE_ALSO_OUTSIDE = (
    "{qn} is marked {marker} and its class also extends or implements "
    "{supertypes}, outside the project, which may declare it"
)
RENAME_IMPLEMENTS_OUTSIDE = (
    "{qn} implements {name} of {supertypes}, outside the project"
)
RENAME_INHERITED_IMPLEMENTS_OUTSIDE = (
    "{qn} is inherited by {subclass}, which implements {name} of {supertypes}, "
    "outside the project, through it"
)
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
RENAME_SITELESS = (
    "Cannot rename {qn}: {count} graph-known site(s) carry no rewrite location, "
    "so the rename would leave them under the old name"
)
# A token one translation unit binds to the target and another to a namesake
# (two headers' `#define LIMIT`, review of PR #3002).
RENAME_SHARED_SITE = (
    "Refusing to rename {qn}: {count} site(s) also name another definition of "
    "{name} the graph binds there ({locations}); rewriting them would leave "
    "that definition's users without the name"
)
# Go reads an identifier's first letter as its visibility (issue #2813).
RENAME_GO_UNEXPORTS = (
    "Refusing to rename {qn} to {name}: a Go name starting with a lower-case "
    "letter is private to its package, and {count} site(s) are in another "
    "package, where {name} would be undefined; keep the first letter upper-case "
    "or move those uses into the package first"
)
RENAME_WRONG_ROOT = (
    "Project {project} was not indexed from this server's repository; "
    "rename it from the MCP server rooted at its source tree"
)
RENAME_GO_IMPLEMENTERS_UNKNOWN = (
    "Refusing to rename {qn}: Go interface {interface} declares {name}, and cgr "
    "cannot tell which types implement it ({why}). A type that satisfies it "
    "through {name}, or the interface itself, could be left under the old name "
    "and stop compiling. Rename it by hand and run `go build ./...` and "
    "`go vet ./...` for each build"
)
RENAME_GO_IMPLEMENTERS_UNKNOWN_WHY = {
    "builds": "its method set differs between builds in more ways than cgr tells apart",
    "embeds": "it embeds an interface cgr cannot resolve",
    "constraint": "whether a type implements it rests on a build constraint "
    "cgr cannot read or decide",
}
RENAME_GO_IMPLEMENTERS_UNKNOWN_WHY_OTHER = "its implementers are unknown"
RENAME_STRUCTURAL_UNLOCATABLE = (
    "Cannot rename {qn}: {count} structural edge(s) (inherits, accepts, returns) "
    "carry no rewrite site, so the rename would leave them pointing at the old name"
)
RENAME_TWIN_BOUND_IMPORT = (
    "Cannot rename {qn}: the import of `{name}` in {paths} also binds the "
    "same-named type, which that file uses; rewriting the import would leave "
    "the type unbound"
)
RENAME_PLANNED = "{count} site(s) would be rewritten"
RENAME_PARSE_FAILED = "Rename rolled back: {files} would no longer parse"
RENAME_CONTRACT_FAILED = "Rename rolled back, postcondition failed: {reasons}"
RENAME_ROLLBACK_REFUSED = (
    "Rename failed its postcondition ({reasons}) and was not rolled back "
    "({error}); renamed files may remain modified; check the working tree"
)
# A JS/TS use bound through a barrel's `export *`: the rename cannot reach
# the importer's statement through the star, so no leave makes it safe
# (issue #2464).
RENAME_STAR_REEXPORT = (
    "Cannot rename {qn}: {count} site(s) import it through an `export *` in "
    "{barrels}, which the rename cannot follow; their imports would keep naming "
    "what the barrel no longer exports"
)
RENAME_SITE_STAR_REEXPORT = "through export *"
RENAME_ROLLBACK_UNKNOWN = (
    "Rename kept: its postcondition failed ({reasons}) and its transaction is "
    "no longer in the edit history, so whether it was already reversed cannot "
    "be told from a truncated history; check the working tree"
)
RENAME_ROLLBACK_ALREADY_UNDONE = (
    "Rename rolled back: its postcondition failed ({reasons}) and its "
    "transaction had already been reversed by another actor, so the files "
    "were restored without this rollback doing it"
)
RENAME_ROLLBACK_UNMEASURED = (
    "Rename rolled back after its postcondition failed ({reasons}), but the "
    "graph could not be re-ingested afterwards ({error}); rebuild the graph "
    "before the next graph-backed operation"
)
RENAME_CONTRACT_UNMEASURED = (
    "Rename applied, but its postcondition could not be measured: {error}"
)
# Change signature (issue #1533).
SIGNATURE_PARAM_PROBE = "def _({text}): pass"
SIGNATURE_CLI_WRONG_ROOT = (
    "Project {project} was not indexed from {root}; "
    "pass the --repo-path it was indexed from"
)
SIGNATURE_UNSUPPORTED_LANGUAGE = (
    "Cannot change the signature of {qn}: {path} is in a language it does not "
    "support yet; Python, JavaScript, TypeScript, Go, Rust, Java, C#, C and "
    "C++ are supported (issue #{issue})"
)
SIGNATURE_DEFINITION_UNREADABLE = (
    "Cannot change the signature of {qn}: its file {path} cannot be read "
    "({error}). The index names a file the tree no longer has; re-index and retry."
)
SIGNATURE_NO_HEADER = EDIT_NO_DEFINITION
SIGNATURE_UNSUPPORTED_PARAMS = (
    "Cannot change the signature of {qn}: `{text}` is not a plain "
    "positional-or-keyword parameter, and only those can be remapped"
)
SIGNATURE_UNUSUAL_RECEIVER = (
    "Cannot change the signature of {qn}: its first parameter `{name}` is not "
    "self or cls, so the receiver cannot be told from the parameters; rename "
    "it to self or cls first"
)
SIGNATURE_STAGE_FAILED = "Cannot stage the signature change: {error}"
SIGNATURE_SOURCE_CHANGED = (
    "Cannot stage the signature change: {files} changed on disk after the "
    "change was planned; retry once the tree is settled"
)
SIGNATURE_BAD_PARAM = (
    "Not a parameter: `{text}` (expected `name`, `name: type`, `name = default` "
    "or `name: type = default`)"
)
SIGNATURE_DUPLICATE_NEW = "Parameter {name} is listed twice"
SIGNATURE_REQUIRED_AFTER_DEFAULT = (
    "Parameter {name} has no default but comes after a defaulted parameter"
)
SIGNATURE_INVALID_HEADER = (
    "The new parameter list of {qn} is not valid Python ({error}): `{text}`"
)
SIGNATURE_BODY_REBINDS = (
    "Cannot rename parameter {old} of {qn} to {new}: `{old}` is used inside a "
    "nested scope, or re-bound by a global, nonlocal or import statement, in "
    "its body; rename it by hand first"
)
SIGNATURE_DEFAULT_REFERENCES_RENAMED = (
    "Cannot rename parameter {old} of {qn} to {new}: the default of `{param}` "
    "reads `{old}`, which is evaluated at definition time and would raise "
    "NameError; rewrite that default by hand first"
)
SIGNATURE_DROPPED_STILL_READ = (
    "Cannot drop parameter {name} of {qn}: its body still reads `{name}`, "
    "which would raise NameError when called; remove that use by hand first"
)
SIGNATURE_BODY_NAME_TAKEN = (
    "Cannot rename parameter {old} of {qn} to {new}: `{new}` is already used "
    "in its body"
)
SIGNATURE_NEW_NAME_TAKEN = (
    "Cannot add parameter {name} to {qn}: `{name}` is already used in its "
    "body, which would start reading the parameter instead"
)
SIGNATURE_HIERARCHY_MISMATCH = (
    "Cannot change the signature of {qn}: its override {member} declares "
    "({theirs}) where {qn} declares ({ours}); make the hierarchy agree first"
)
SIGNATURE_GUESSED_HIERARCHY = (
    "Cannot change the signature of {qn}: its override hierarchy includes "
    "guessed member(s) ({members}); pass allow_heuristic to rewrite them"
)
SIGNATURE_MAPPING_UNKNOWN_NEW = (
    "The mapping names {name}, which is not a new parameter ({names})"
)
SIGNATURE_MAPPING_UNKNOWN_OLD = (
    "The mapping feeds {name} from `{source}`, which is neither an old parameter "
    "({names}), an index into them, nor a `=literal`"
)
SIGNATURE_MAPPING_BAD_INDEX = (
    "The mapping feeds {name} from index {index}, but only {count} old "
    "parameter(s) exist"
)
SIGNATURE_MAPPING_EMPTY_LITERAL = "The mapping gives {name} an empty literal"
SIGNATURE_MAPPING_DUPLICATE = (
    "Old parameter {old} cannot feed both {first} and {second}"
)
SIGNATURE_LITERAL_MISMATCH = (
    "{literal} does not fit the declared type of {name} ({annotation})"
)
SIGNATURE_BAD_MAP = "Mapping entries take the form NEW=SOURCE, got `{entry}`"
SIGNATURE_SITE_NO_LOCATION = "site carries no location ({resolution})"
SIGNATURE_SITE_GUESSED = (
    "site was resolved by {resolution}; pass allow_heuristic to rewrite it"
)
SIGNATURE_SITE_OTHER_LANGUAGE = "{path} is not in the definition's language"
SIGNATURE_SITE_UNREADABLE_FILE = "file cannot be read ({error})"
SIGNATURE_SITE_NO_CALL = "no call found at the recorded position"
SIGNATURE_SITE_UNREADABLE = "arguments cannot be read positionally: `{text}`"
SIGNATURE_SITE_UNKNOWN_KEYWORD = "passes keyword `{name}`, which is not declared"
SIGNATURE_SITE_DUPLICATE = "passes `{name}` more than once"
SIGNATURE_SITE_TOO_MANY = (
    "passes {given} positional arguments but {declared} are declared"
)
SIGNATURE_SITE_NO_VALUE = "no value for `{name}`; map it or give it a default"
SIGNATURE_SITE_OVERLAPS = "its arguments overlap another edit of this change"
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
SIGNATURE_JS_BAD_LITERAL = (
    "The value `{literal}` mapped to {name} is not one JavaScript expression; "
    "written into a call it would not be exactly one argument"
)
SIGNATURE_JS_UNSUPPORTED_PARAMS = (
    "Cannot change the signature of {qn}: `{text}` is not a plain parameter "
    "(a name, with or without a default), and only those can be remapped"
)
SIGNATURE_JS_BAD_PARAM = (
    "Not one plain parameter: `{text}` (expected `name` or `name = default`)"
)
SIGNATURE_JS_INVALID_HEADER = (
    "The new parameter list of {qn} is not valid JavaScript: `{text}`"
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
SIGNATURE_JS_RENAME = (
    "Cannot rename parameter {old} of {qn} to {new}: renaming is not supported "
    "for JavaScript yet (issue #{issue})"
)
SIGNATURE_JS_DROPPED_STILL_READ = (
    "Cannot drop parameter {name} of {qn}: its body still uses `{name}`, which "
    "would then reach an outer name or throw ReferenceError; remove that use by "
    "hand first"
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
SIGNATURE_DIALECT_RENAME = (
    "Cannot rename parameter {old} of {qn} to {new}: renaming is not supported "
    "for {language} yet (issue #{issue})"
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
SIGNATURE_DIALECT_DROPPED_STILL_READ = (
    "Cannot drop parameter {name} of {qn}: its body still uses `{name}`; "
    "remove that use by hand first"
)
SIGNATURE_TS_OVERLOADED = (
    "Cannot change the signature of {qn}: it has TypeScript overload "
    "declarations whose parameter lists must be updated together"
)
SIGNATURE_TS_DROPPED_EFFECTFUL_DEFAULT = (
    "Cannot drop parameter {name} of {qn}: its default `{default}` may run "
    "code when callers omit `{name}`; remove that side effect by hand first"
)
SIGNATURE_GO_RECEIVER_CONFLICT = (
    "Cannot add parameter {name} to {qn}: its receiver is already named `{name}`"
)
SIGNATURE_GO_RETURN_CONFLICT = (
    "Cannot add parameter {name} to {qn}: a named result is already named `{name}`"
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
SIGNATURE_C_SHARED_PRIVATE_PROTO = (
    "Cannot change the signature of {qn}: private declaration in shared header "
    "`{path}` is also included by `{other}`"
)
SIGNATURE_CPP_MULTIPLE_DEFAULT_PROTOS = (
    "Cannot add a default argument to {qn}: multiple declarations exist and C++ "
    "forbids redefining default arguments"
)
SIGNATURE_C_PARAM_ORDER = (
    "Cannot reorder parameter `{name}` of {qn} before `{dep}`: `{name}` "
    "references `{dep}` in its declaration"
)
SIGNATURE_C_DUPLICATE_PROTO_PARAM = (
    "Cannot change the signature of {qn}: prototype at {path}:{line} "
    "declares `{name}` more than once"
)
SIGNATURE_DIALECT_OPERATOR = (
    "Cannot change the signature of {qn}: an operator overload has fixed arity"
)
SIGNATURE_PLANNED = "{count} site(s) would be rewritten, {skipped} left unmapped"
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
CONTEXT_WHY_ACCEPTS = "type it accepts"
CONTEXT_WHY_TEST = "test reaching it at depth {depth} through {through}"
CONTEXT_WHY_DOC = "documentation section whose file links to it"
CONTEXT_UNRESOLVED = "Nothing in the graph matches {target}"
CONTEXT_UNRESOLVED_REASON = "Nothing in the graph matches {target} (reason: {reason})"
CONTEXT_RESOLVED_BY_NAME = "name"
CONTEXT_RESOLVED_BY_EMBEDDING = "embedding"
CONTEXT_RESOLVED_BY_LEXICAL = "lexical"
CONTEXT_RESOLVED_BY_HYBRID = "hybrid"
CONTEXT_REASON_NO_EMBEDDING = "no_embedding_search"
CONTEXT_REASON_NO_MATCH = "no_match"
CONTEXT_SOURCE_UNAVAILABLE_WARNING = (
    "source not read: {repo_path} is not the indexed root of {project} ({stored_root})"
)
CONTEXT_SOURCE_UNAVAILABLE_NO_ROOT = (
    "source not read: no local repository root matched {project} ({stored_root})"
)
CONTEXT_SOURCE_FILE_MISSING_WARNING = (
    "source not read: {path} is missing or unreadable under {repo_path} for {project}"
)
CONTEXT_AMBIGUOUS = "Ambiguous target {target}; specify one of: {candidates}"
CONTEXT_TARGET_OVER_BUDGET = (
    "The first line of {target} does not fit in {budget} tokens, so the slice "
    "is empty; raise --budget"
)
# extract and inline (issue #1535).
EXTRACT_UNKNOWN = EDIT_UNKNOWN_DEFINITION
EXTRACT_NO_GRAMMAR = "No grammar for {path}; the span cannot be extracted"
EXTRACT_NO_DEFINITION_TOKEN = EDIT_NO_DEFINITION
EXTRACT_SPLITS_STATEMENT = "The span cuts through the statement at lines {line}-{end}; extract whole statements"
EXTRACT_EMPTY_SPAN = "No statement of the function lies within lines {start}-{end}"
EXTRACT_EARLY_EXIT = (
    "The span leaves the function early ({kind} at line {line}) and cannot be one call"
)
EXTRACT_PLANNED = (
    "{inputs} input(s) become parameters, {outputs} output(s) are returned"
)
EXTRACT_PARSE_FAILED = "Extract rolled back: {files} would no longer parse"
EXTRACT_CONTRACT_FAILED = "Extract rolled back, postcondition failed: {reasons}"
EXTRACT_NOT_CALLABLE = (
    "{qn} is a {label}, not a function or method; only a function body can be extracted"
)
EXTRACT_AWAITS = (
    "The span awaits (`{token}` at line {line}); a synchronous helper cannot hold it"
)
EXTRACT_JS_CONTEXT = (
    "The span uses `{word}` at line {line}, which the extracted function would not see"
)
EXTRACT_JS_UNSUPPORTED_METHOD = (
    "{qn} is not a method of a named class; extracting from it is not supported"
)
EXTRACT_MAYBE_UNBOUND = (
    "The span may leave `{name}` unchanged, and `{name}` may be unbound before "
    "it; the extracted function could neither take it nor hand it back"
)
EXTRACT_SHARED_NAME = (
    "The span writes `{name}`, which the function declares {keyword}; the "
    "extracted function would bind a local of its own"
)
EXTRACT_SHARED_DECLARATION = (
    "The span holds the {keyword} declaration at line {line}, which the rest of "
    "the function would lose"
)
EXTRACT_PY_UNSUPPORTED_METHOD = (
    "{qn} has no receiver the extracted method could be called through"
)
EXTRACT_TS_UNTYPED_INPUT = (
    "The span reads `{name}`, whose type is not declared; the extracted "
    "function's parameter would be an implicit any"
)
EXTRACT_JS_OUTER_WRITE = (
    "The span writes `{name}`, which the function does not declare; the "
    "extracted function would write a local of its own instead"
)
EXTRACT_SHADOWED_NAME = (
    "The function already binds `{name}`; a call to the extracted function by "
    "that name would reach that binding instead"
)
EXTRACT_EXISTING_NAME = (
    "The enclosing scope already defines `{name}`; extracting a helper with "
    "that name would overwrite or collide with it"
)
EXTRACT_SHARED_LINE = (
    "The span shares line {line} with code outside it; only statements on "
    "lines of their own can be extracted"
)
EXTRACT_STALE_CLOSURE = (
    "A function defined in the span reads `{name}`, which later code rebinds; "
    "moved out, it would keep reading the old value"
)
# Symbol CRUD edit operations (issue #3867).
CRUD_EMPTY_SOURCE = "Replacement or new symbol source must not be empty"
CRUD_NO_DEFINITION_IN_SOURCE = "Source contains no supported symbol definition to add"
CRUD_STRICT_REQUIRES_REINGEST = (
    "strict=True requires a re-ingest callback to verify postconditions before writing"
)
CRUD_DELETE_CAPTURE_INCOMPLETE = (
    "Refusing safe delete in {project!r}: index omitted usage relationships "
    "({relationships}; re-index with {groups}) or pass force"
)
CRUD_DELETE_IMPORTER_UNREMOVABLE = (
    "Refusing to delete {qn}: importer(s) could not be cleaned safely ({sites}); "
    "pass force to delete anyway"
)
CRUD_UNMEASURED_ROLLED_BACK = (
    "Edit rolled back because re-ingest could not measure the graph ({error})"
)
CRUD_UNMEASURED_ROLLBACK_REFUSED = (
    "Edit remains on disk because re-ingest failed ({error}) and rollback was "
    "refused ({rollback_error}); rebuild the graph and check the working tree"
)
CRUD_TARGET_UNKNOWN = (
    "No module, class, or file matches {target!r} in project {project!r}"
)
CRUD_TARGET_AMBIGUOUS = (
    "Target {target!r} matches multiple definitions ({candidates}); "
    "pass a qualified name to disambiguate"
)
CRUD_TARGET_NOT_CONTAINER = "{target!r} is a {label}; add_symbol requires a class, interface, enum, module, or file path"
CRUD_TARGET_OUTSIDE_ROOT = "Target path {path!r} is outside the repository root"
CRUD_TARGET_RESTRICTED = "Refusing to edit restricted or sensitive path {path!r}"
CRUD_UNSUPPORTED_EXTENSION = "No parser grammar for {path!r}; unsupported source file"
CRUD_NOT_EDITABLE = (
    "{qn} is a {label}, which cannot be replaced or deleted as a symbol definition"
)
CRUD_NAME_COLLISION = "Target {target!r} already defines {names}; use replace_symbol to update an existing definition"
CRUD_NO_CLASS_BODY = "Could not locate body of container {qn} in {path}"
CRUD_LATE_CJS_BINDING = (
    "Cannot safely move late CommonJS binding {binding!r} before an eager reference "
    "without changing module initialization order"
)
CRUD_REINGEST_SKIPPED = "Re-ingest skipped edited file(s): {paths}"
CRUD_ADD_PLANNED = "Add symbol into {path}"
CRUD_ADD_PARSE_FAILED = "Add symbol rolled back: {files} would no longer parse"
CRUD_ADD_CONTRACT_FAILED = "Add symbol rolled back, postcondition failed: {reasons}"
CRUD_REPLACE_PLANNED = "Replace {qn} in {path}"
CRUD_REPLACE_PARSE_FAILED = "Replace symbol rolled back: {files} would no longer parse"
CRUD_REPLACE_CONTRACT_FAILED = (
    "Replace symbol rolled back, postcondition failed: {reasons}"
)
CRUD_DELETE_PLANNED = "Delete {qn} from {path}"
CRUD_DELETE_HAS_USAGES = (
    "Refusing to delete {qn}: {count} live usage(s) remain; pass force to delete anyway"
)
CRUD_DELETE_PARSE_FAILED = "Delete symbol rolled back: {files} would no longer parse"
CRUD_DELETE_CONTRACT_FAILED = (
    "Delete symbol rolled back, postcondition failed: {reasons}"
)
KEY_USAGES = "usages"
KEY_REMOVED_IMPORTS = "removed_imports"
KEY_ADDED_SYMBOLS = "added_symbols"
CLI_ERR_CRUD_SOURCE_REQUIRED = (
    "Error: pass either --source or --source-file to supply the symbol source."
)
CLI_ERR_CRUD_SOURCE_BOTH = (
    "Error: pass only one of --source or --source-file, not both."
)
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
INLINE_GUESSED_CALLERS = (
    "Refusing to inline: callers resolved by guesswork or trace only: {sites}"
)
INLINE_PLANNED = "{count} call site(s) would be inlined; definition removed: {removed}"
INLINE_PARSE_FAILED = "Inline rolled back: {files} would no longer parse"
INLINE_CONTRACT_FAILED = "Inline rolled back, postcondition failed: {reasons}"
INLINE_REFUSED_ASYNC = (
    "{qn} is async; inlining would replace its coroutine or promise with a bare value"
)
INLINE_REFUSED_GENERATOR = (
    "{qn} is a generator; inlining would replace its iterator with a bare value"
)
INLINE_REFUSED_IMPLICIT = (
    "{qn} reads `{name}`, which would bind to the call site instead of the callee"
)
INLINE_REFUSED_DECORATED = (
    "{qn} is decorated; inlining would replace the decorated call with its bare body"
)
INLINE_REFUSED_TYPE_PARAMETER = (
    "{qn} returns an expression naming its type parameter `{name}`, which no "
    "call site declares"
)
INLINE_REFUSED_PARAMETER = "{qn} has a parameter inlining cannot bind: {parameter}"
INLINE_REFUSED_OVERRIDDEN = (
    "{qn} overrides or is overridden by {others}; a call may dispatch to "
    "another body at runtime"
)
# move (issue #1534).
MOVE_UNKNOWN = EDIT_UNKNOWN_DEFINITION
MOVE_METHOD = "{qn} is a method; move its class instead"
MOVE_SAME_MODULE = "{path} already holds the definition"
MOVE_NO_GRAMMAR = "No grammar for {path}; the definition cannot be moved"
MOVE_NO_DEFINITION_TOKEN = EDIT_NO_DEFINITION
MOVE_CYCLE = "Refusing to move: it would create the import cycle {cycle}"
MOVE_IMPORT_COLLISION = (
    "{path} already binds {name}; the import the moved definition needs would rebind it"
)
MOVE_MAYBE_UNBOUND = (
    "{names} may be unbound in {path}: it is set under a module-level if, "
    "try or loop that does not bind it on every path, so the moved "
    "definition cannot import it safely"
)
MOVE_SPLIT_GLOBAL = (
    "{names} is a variable of {path} rebound through a global statement; "
    "the destination would import it as a separate copy, so the moved "
    "definition and {path} would stop seeing each other's updates"
)
MOVE_ASSIGNS_IMPORT = (
    "{names} is a variable of {path} that the moved definition assigns; "
    "imported into the destination it is a read-only binding, so the "
    "assignment would throw"
)
MOVE_WILDCARD_IMPORTER = (
    "{importers} import(s) everything from {path} with *, and would no "
    "longer get {name} from it; pass keep_alias to keep {path} exporting it"
)
MOVE_STAR_PROVIDED = (
    "{names} reaches {path} only through a star import from {modules}; "
    "the destination would not bind it, so the moved definition would "
    "raise NameError; import it by name in {path} first"
)
MOVE_FUTURE_ANNOTATIONS = (
    "{enabled} enables from __future__ import annotations and {disabled} "
    "does not; the move would change how the annotations in {changed} "
    "evaluate"
)
MOVE_RELATIVE_IMPORT_ESCAPES = (
    "{statement} in {qn} climbs above the top-level package of {path}, so "
    "the move cannot respell it for the destination"
)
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
MOVE_SOURCE_CHANGED = (
    "Cannot stage the move: {files} changed on disk after the move was "
    "planned; retry once the tree is settled"
)
MOVE_CONTRACT_FAILED = "Move rolled back, postcondition failed: {reasons}"
MOVE_CONTRACT_UNMEASURED = (
    "Move applied, but its postcondition could not be measured: {error}"
)
MOVE_ROLLBACK_UNMEASURED = (
    "Move rolled back after its postcondition failed ({reasons}), but the "
    "graph could not be re-ingested afterwards ({error}); rebuild the graph "
    "before the next graph-backed operation"
)
MOVE_WRONG_ROOT = (
    "Project {project} was not indexed from this server's repository; "
    "move from the MCP server rooted at its source tree"
)
MOVE_CLI_WRONG_ROOT = EDIT_WRONG_ROOT_CLI
# Postcondition contract (issue #1531).
CONTRACT_OP_RENAME = "rename"
CONTRACT_OP_CHANGE_SIGNATURE = "change_signature"
CONTRACT_OP_MOVE = "move"
CONTRACT_OP_EXTRACT = "extract"
CONTRACT_OP_INLINE = "inline"
CONTRACT_OP_ADD_SYMBOL = "add_symbol"
CONTRACT_OP_REPLACE_SYMBOL = "replace_symbol"
CONTRACT_OP_DELETE_SYMBOL = "delete_symbol"
CONTRACT_RENAME_MISSING = "{old} was not renamed to {new}"
CONTRACT_RENAME_UNEXPECTED = "unexpected rename: {pairs}"
CONTRACT_SYMBOLS_MOVED = "symbol set changed: added {added}; removed {removed}"
CONTRACT_CALLERS_MOVED = (
    "call and reference site count changed: {before} before, {after} after"
)
# A touched file that no longer parses (issue #3232).
DELTA_PARSE_ERROR = "{path}:{line}:{col}: {detail}"
DELTA_PARSE_MISSING = "missing {token!r}"
DELTA_PARSE_UNEXPECTED = "syntax error at {token!r}"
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
CONTRACT_DANGLING_IMPORTERS = "dangling importers: {sites}"
CONTRACT_ADDED_MISSING = "expected added symbol(s) missing from graph: {names}"
# A dangling caller's `line_from` when its line is the base ref's: the call
# could not be moved to where it is in the working tree (issue #3171).
DANGLING_LINE_FROM_BASE = "base"
KEY_LINE_FROM = "line_from"
# What a dangling call's text starts with before the callee's name: a `new`
# and any qualifier chain (`self.`, `util::`, `obj->`, `a?.`, Lua's `t:`).
DANGLING_CALL_QUALIFIER_PATTERN = r"(?:new\s+)?(?:[\w$]+(?:\.|::|->|\?\.|:))*"
DANGLING_CALL_NAME_END_PATTERN = r"(?![\w$])"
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

GREP_SUGGESTION = " Use 'rg' instead of 'grep' for text searching."

QUERY_NOT_AVAILABLE = "N/A"
DICT_KEY_RESULTS = "results"
DICT_KEY_ERROR = "error"
# The fields a JSON tool result reports completed work in: an applied rename or
# a deleted project that also carries an error did its work (issue #2802).
DICT_KEY_APPLIED = "applied"
DICT_KEY_SUCCESS = "success"
DICT_KEY_QUERY_USED = "query_used"
TIKTOKEN_ENCODING = "cl100k_base"
# Without the encoding's BPE file, which tiktoken downloads on first use, a
# token is estimated as this many bytes of UTF-8: about what cl100k_base
# averages on code and JSON (issue #2914).
TOKEN_ESTIMATE_BYTES_PER_TOKEN = 4
QUERY_SUMMARY_SUCCESS = "Successfully retrieved {count} item(s) from the graph."
QUERY_SUMMARY_TRUNCATED = (
    "Results truncated: showing {kept} of {total} items (~{tokens} tokens, limit {max_tokens}). "
    "Refine your query for more specific results."
)
QUERY_SUMMARY_TRANSLATION_FAILED = (
    "I couldn't translate your request into a database query. Error: {error}"
)
QUERY_SUMMARY_DB_ERROR = "There was an error querying the database: {error}"


class ScopeRefusal(StrEnum):
    """Which check `requires_project_evidence` refused a scoped query on."""

    UNANALYSABLE = "unanalysable"
    NO_RETURN = "no_return"
    TRANSFORMED_TERM = "transformed_term"
    UNBOUND_AGGREGATE = "unbound_aggregate"
    UNRESTRICTED_AGGREGATE = "unrestricted_aggregate"
    UNATTRIBUTED_ENTITY = "unattributed_entity"
    NO_QUALIFIED_NAME = "no_qualified_name"


# Refused rather than answered unscoped: a scoped query whose rows cannot be
# attributed to a project cannot honour the requested scope. One message per
# refusal (issue #2197): a shared one claimed a missing qualified name
# whatever the check was, and an agent that followed its advice was refused
# again.
QUERY_SUMMARY_UNSCOPEABLE_PREFIX = (
    "This query cannot be scoped to project {project!r}: "
)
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
QUERY_SCOPE_SUBJECT = "`{name}`"
QUERY_SCOPE_RESTRICTION = "`{name}.qualified_name STARTS WITH '{project}.'`"
QUERY_SCOPE_QUALIFIED_NAME = "`{name}.qualified_name`"
QUERY_SCOPE_LIST_SEPARATOR = ", "
QUERY_SCOPE_AND_SEPARATOR = " AND "
QUERY_SUMMARY_TIMEOUT = (
    "Query exceeded the {timeout:.1f}s timeout and was cancelled. "
    "Avoid unbounded traversals; add depth bounds or use a graph-algorithm procedure."
)
QUERY_RESULTS_PANEL_TITLE = "[bold blue]Cypher Query Results[/bold blue]"
# C0 and C1 control characters other than tab and newline. A graph value is
# printed to the operator's terminal, so an ESC or OSC sequence stored in a
# docstring or annotation must be shown, not obeyed (#2260).
QUERY_CELL_CONTROL_CHARS = r"[\x00-\x08\x0b-\x1f\x7f-\x9f]"
QUERY_CELL_CONTROL_ESCAPE = "\\x{code:02x}"

MSG_SEMANTIC_NO_RESULTS = (
    "No semantic matches found for query: '{query}'. This could mean:\n"
    "1. No functions match this description\n"
    "2. Semantic search dependencies are not installed\n"
    "3. No embeddings have been generated yet"
)
MSG_SEMANTIC_SOURCE_UNAVAILABLE = (
    "Could not retrieve source code for node ID {id}. "
    "The node may not exist or source file may be unavailable."
)
MSG_SEMANTIC_SOURCE_FORMAT = "Source code for node ID {id}:\n\n```\n{code}\n```"
MSG_SEMANTIC_RESULT_HEADER = "Found {count} semantic matches for '{query}':\n\n"
MSG_SEMANTIC_RESULT_FOOTER = (
    "\n\nUse the qualified names or node IDs above with get_function_source or "
    "other tools to get more details or source code."
)
SEMANTIC_BATCH_SIZE = 100
SEMANTIC_TYPE_UNKNOWN = "Unknown"

MSG_DOC_NO_CANDIDATES = "No valid text found in response candidates."
MSG_DOC_NO_CONTENT = "No text content received from the API."
# Newer typer generations vendor click here for click 8.3+ compatibility;
# commands and exceptions then descend from these classes instead of the
# real click's.
TYPER_VENDORED_CLICK_EXCEPTIONS_MODULE = "typer._click.exceptions"
MIME_TYPE_DEFAULT = "application/octet-stream"
DOC_PROMPT_PREFIX = (
    "Based on the document provided, please answer the following question: {question}"
)
