# Dangerous shell command and Cypher query guard tables.

from enum import StrEnum

# Cypher response cleaning
CYPHER_PREFIX = "cypher"
CYPHER_SEMICOLON = ";"
CYPHER_BACKTICK = "`"
# Markdown decoration an LLM wraps around a query. Kept beside the other
# CYPHER_* values rather than shared with cli.MARKDOWN_FENCE, so the guard
# table does not depend on the CLI's constants.
CYPHER_FENCE = "```"
CYPHER_BOLD = "**"
CYPHER_COLON = ":"
CYPHER_MATCH_KEYWORD = "MATCH"
# A scoped query must return something a project filter can judge. Matched
# against the UPPERCASED query, so these are upper case.
CYPHER_QUALIFIED_NAME_TOKEN = "QUALIFIED_NAME"
# Evidence must be in what the query RETURNS: a qualified name mentioned
# only in WHERE or ORDER BY does not make the returned rows attributable.
CYPHER_RETURN_KEYWORD = "RETURN "
# Only a predicate that narrows to a PREFIX restricts an aggregate to one
# project. `IS NOT NULL` / `<> ''` / `exists(...)` match every indexed node
# in every project, so a count over them spans them all.
CYPHER_PREFIX_PREDICATES = ("STARTS WITH", "=~", " = ")
# Named so the alias-binding check can exclude it: a regex operand cannot be
# shown limited to one project by inspection, whereas a literal can.
CYPHER_REGEX_PREDICATE = "=~"
# Stripped from a captured aggregate operand in code rather than matched in
# the pattern: matching it there placed two whitespace-consuming quantifiers
# side by side, which backtracks super-linearly.
CYPHER_DISTINCT_KEYWORD = "DISTINCT"
# Cypher literals that uppercase into something indistinguishable from an
# alias, so an aggregate over one would look bindable. Enumerating is sound
# here because the LANGUAGE defines exactly these three -- unlike a list of
# "constant spellings", which is open-ended and missed a quoted string.
CYPHER_LITERAL_OPERANDS = frozenset({"TRUE", "FALSE", "NULL"})
# The WHERE clause a scoped aggregate is allowed to have: a conjunction of
# plain `<entity>.<property> <op> <value>` comparisons, joined by AND.
#
# A WHITELIST, after a blacklist of `OR|NOT|XOR` proved to be the wrong
# shape. Those three widen or invert a predicate, but Cypher's boolean
# surface is larger -- `CASE WHEN <pred> THEN true ELSE true END` and
# `coalesce(<pred>, true)` contain none of them, evaluate true for every
# row, and were accepted. A blacklist tests for known-bad SPELLINGS; the
# contract is that the restriction BINDS, which is a property.
#
# Sound only because the input language is small: the Cypher is generated
# against a system prompt mandating plain MATCH/WHERE/RETURN/LIMIT, and
# anything outside that shape is refused rather than analysed -- the same
# default-deny `CYPHER_UNANALYSABLE_PATTERN` applies to query structure.
# If this ever accepts user-authored Cypher, this rule is what must be
# revisited first (issue #1494).
CYPHER_CONJUNCT_PATTERN = (
    r"^\s*[A-Z_][A-Z0-9_]*\.[A-Z_][A-Z0-9_]*\s*"
    r"(?:STARTS WITH|ENDS WITH|CONTAINS|=~|<>|=|<|>|<=|>=)\s*"
    r"(?:'[^']*'|\"[^\"]*\"|[A-Z0-9_.$]+)\s*$"
)
# A pure label predicate (`n:Function`, `n:Function:Method`) or a parenthesized
# disjunction of pure label predicates (`(n:Function OR n:Method)`). Requiring
# outer parentheses around any `OR` keeps top-level `OR` impossible, so an
# accompanying project-prefix conjunct joined by `AND` still binds
# unconditionally (issue #3890).
_CYPHER_LABEL_PRED = r"[A-Z_][A-Z0-9_]*(?::[A-Z_][A-Z0-9_]*)+"
CYPHER_LABEL_CONJUNCT_PATTERN = (
    rf"^\s*(?:{_CYPHER_LABEL_PRED}"
    rf"|\(\s*{_CYPHER_LABEL_PRED}(?:\s+OR\s+{_CYPHER_LABEL_PRED})*\s*\))\s*$"
)
CYPHER_CONJUNCTION_SEPARATOR = r"\bAND\b"
CYPHER_WHERE_KEYWORD = "WHERE"
# Constructs a SCOPED query may not use. Each defeats clause-level
# analysis: UNION means several RETURNs, CALL and WITH mean the projection
# is assembled elsewhere. The system prompt mandates plain
# MATCH/WHERE/RETURN/LIMIT, so refusing these costs nothing the model
# should be emitting, and it closes the bypass class instead of
# enumerating members of it.
#
# WITH is matched only as a standalone clause. A bare "WITH" also occurs
# inside "STARTS WITH" -- the predicate scoping requires -- and inside
# "ENDS WITH", which prompts.py line 64 recommends for matching a symbol
# by its short name. Both must survive.
CYPHER_UNANALYSABLE_PATTERN = (
    r"\bUNION\b|\bCALL\b|\bUNWIND\b|(?<!STARTS )(?<!ENDS )\bWITH\b"
)
# Characters that cannot appear outside string literals/comments in a plain
# scoped RETURN projection: map projections (`b { .name }`), subscripts
# (`b['name']`), comprehensions (`[...]`), and backtick-escaped identifiers.
CYPHER_DISALLOWED_PROJECTION_CHARS = frozenset({"{", "}", "[", "]", "`"})
CYPHER_IDENT_PATTERN = r"[A-Z_][A-Z0-9_]*"
CYPHER_PLAIN_PROPERTY_PATTERN = r"[A-Z_][A-Z0-9_]*\.[A-Z_][A-Z0-9_]*"
CYPHER_REL_TYPE_CALL_PATTERN = r"(?:TYPE|LABELS)\(\s*[A-Z_][A-Z0-9_]*\s*\)"
CYPHER_STATEMENT_TERMINATOR = ";"
CYPHER_NUMERIC_LITERAL_PATTERN = r"-?[0-9]+(?:\.[0-9]+)?"
CYPHER_QUOTED_STRING_PATTERN = r"(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")"
# Separates a projection term from its alias.
CYPHER_ALIAS_KEYWORD = " AS "
CYPHER_POST_RETURN_KEYWORDS = (" ORDER BY", " SKIP ", " LIMIT ", " UNION")
# An aggregate exposes no names, so a scoped request needs no evidence from
# it -- and refusing one would make scoping useless for counting queries.
CYPHER_AGGREGATE_TOKENS = ("COUNT(", "SUM(", "AVG(", "MIN(", "MAX(", "COLLECT(")
CYPHER_DANGEROUS_KEYWORDS: frozenset[str] = frozenset(
    {
        "DELETE",
        "DETACH",
        "DROP",
        "CREATE INDEX",
        "CREATE CONSTRAINT",
        "REMOVE",
        "SET",
        "MERGE",
        "CREATE",
        "LOAD CSV",
        "FOREACH",
    }
)
# Upper bound for variable-length and quantified Cypher path hops.
CYPHER_MAX_PATH_HOPS = 20
CYPHER_MEMORY_LIMIT_UNIT_MB: dict[str, float] = {
    "B": 1.0 / (1024 * 1024),
    "KB": 1.0 / 1024.0,
    "MB": 1.0,
    "GB": 1024.0,
}

CYPHER_ALLOWED_PROCEDURE_PREFIXES: frozenset[str] = frozenset(
    {
        "algo.",
        "betweenness_centrality.",
        "biconnected_components.",
        "bridges.",
        "community_detection.",
        "cycles.",
        "degree_centrality.",
        "graph_analyzer.",
        "graph_util.",
        "igraphalg.",
        "katz_centrality.",
        "leiden_community_detection.",
        "neighbors.",
        "node_similarity.",
        "nxalg.",
        "pagerank.",
        "path.",
        "schema.",
        "weakly_connected_components.",
        "wcc.",
    }
)
# Procedures inside the allowed families that still change the database,
# verified against memgraph-mage 3.3: `schema.assert` creates and drops
# indexes and constraints (mg.procedures() reports it as a READ procedure),
# `graph_util.chain_nodes` creates relationships.
CYPHER_DENIED_PROCEDURES: frozenset[str] = frozenset(
    {
        "schema.assert",
        "graph_util.chain_nodes",
    }
)
CYPHER_EXPLAIN_PREFIX = "EXPLAIN "
# Lexical pieces of Cypher that `cypher_guard` masks before inspecting a
# generated query.
CYPHER_STRING_QUOTES: tuple[str, ...] = ("'", '"')
CYPHER_STRING_ESCAPE = "\\"
CYPHER_LINE_COMMENT = "//"
CYPHER_BLOCK_COMMENT_OPEN = "/*"
CYPHER_BLOCK_COMMENT_CLOSE = "*/"
CYPHER_MASKED_LITERAL = "''"
CYPHER_MASKED_COMMENT = " "
# A backtick name, for a check that reads structure rather than names.
CYPHER_MASKED_IDENTIFIER = "_"
CYPHER_LINE_END = "\n"
CYPHER_PLAN_OPERATOR_PATTERN = r"[A-Za-z]+"
CYPHER_PLAN_PROCEDURE_PATTERN = r"CallProcedure<([^>]*)>"
# The operator each engine plans for a procedure CALL: Memgraph's plan text
# names it CallProcedure<name>, Neo4j's plan tree ProcedureCall with the
# signature in its Details.
CYPHER_PLAN_PROCEDURE_OPERATORS: frozenset[str] = frozenset(
    {"CallProcedure", "ProcedureCall"}
)
# Neo4j tags each operator with its runtime (`Create@neo4j`).
CYPHER_PLAN_OPERATOR_RUNTIME_SEPARATOR = "@"
CYPHER_PLAN_PROCEDURE_ARGS_OPEN = "("
NEO4J_PLAN_OPERATOR_TYPE = "operatorType"
NEO4J_PLAN_ARGS = "args"
NEO4J_PLAN_DETAILS = "Details"
NEO4J_PLAN_CHILDREN = "children"
# The optional `neo4j` package, imported by name (issue #2191): its typed
# surface declares every statement `LiteralString`, which a runtime-built
# statement can never be, so `services.neo4j_driver` types what it uses
# with its own protocols instead. Declared `str` rather than left a literal,
# which a checker would resolve to the package itself.
NEO4J_MODULE: str = "neo4j"
NEO4J_EXCEPTIONS_MODULE: str = "neo4j.exceptions"
# An untrusted query is planned with EXPLAIN and runs only if every plan
# operator is known to read. An allowlist, not a list of writes, so an
# operator this list has never seen (a new write, or a write under a new
# name) is refused rather than run. Names are the bare operator: Neo4j's
# `Expand(All)@neo4j` is checked as `Expand`. Taken from each engine's
# operator reference and checked against the plans of the query shapes the
# Cypher prompt asks for (memgraph 3.3, neo4j 5.26).
CYPHER_PLAN_READ_OPERATORS: frozenset[str] = frozenset(
    {
        # Both engines
        "Apply",
        "Distinct",
        "Filter",
        "Limit",
        "Optional",
        "RollUpApply",
        "Skip",
        "Union",
        "Unwind",
        # Memgraph
        "Accumulate",
        "Aggregate",
        "BFSExpand",
        "Cartesian",
        "ConstructNamedPath",
        "EdgeUniquenessFilter",
        "EmptyResult",
        "EvaluatePatternFilter",
        "Expand",
        "ExpandVariable",
        "HashJoin",
        "IndexedJoin",
        "Once",
        "OrderBy",
        "OutputTable",
        "OutputTableStream",
        "Produce",
        # Neo4j
        "AntiConditionalApply",
        "AntiSemiApply",
        "Argument",
        "ArgumentTracker",
        "BFSPruningVarLengthExpand",
        "CacheProperties",
        "CartesianProduct",
        "ConditionalApply",
        "EagerAggregation",
        "ExhaustiveLimit",
        "LetAntiSemiApply",
        "LetSelectOrAntiSemiApply",
        "LetSelectOrSemiApply",
        "LetSemiApply",
        "NodeCountFromCountStore",
        "NodeHashJoin",
        "NodeLeftOuterHashJoin",
        "NodeRightOuterHashJoin",
        "NullifyMetadata",
        "OptionalExpand",
        "OrderedAggregation",
        "OrderedDistinct",
        "PartialSort",
        "PartialTop",
        "PartitionedUnwind",
        "ProduceResults",
        "Projection",
        "RelationshipCountFromCountStore",
        "SelectOrAntiSemiApply",
        "SelectOrSemiApply",
        "SemiApply",
        "ShortestPath",
        "Sort",
        "StatefulShortestPath",
        "Top",
        "Top1WithTies",
        "TriadicBuild",
        "TriadicFilter",
        "TriadicSelection",
        "ValueHashJoin",
        "VarLengthExpand",
    }
)
# Scans and seeks only read, and both engines name many variants of them
# (Memgraph `ScanAllByLabelProperties`, Neo4j `NodeUniqueIndexSeekByRange`).
CYPHER_PLAN_READ_OPERATOR_PREFIXES: tuple[str, ...] = ("ScanAll", "Assert")
CYPHER_PLAN_READ_OPERATOR_SUFFIXES: tuple[str, ...] = ("Scan", "Seek", "SeekByRange")

# Shell command constants
SHELL_CMD_GREP = "grep"
SHELL_CMD_GIT = "git"
SHELL_CMD_RM = "rm"
SHELL_CMD_SORT = "sort"
SHELL_CMD_UV = "uv"
SHELL_CMD_UVX = "uvx"
SHELL_RM_RF_FLAG = "-rf"
SHELL_RETURN_CODE_ERROR = -1
SHELL_PIPE_OPERATORS = ("|", "&&", "||", ";")
SHELL_SUBSHELL_PATTERNS = ("$(", "`")
SHELL_REDIRECT_OPERATORS = frozenset({">", ">>", "<", "<<"})
# git flags that set a config key inline for a single command. `--config-env`
# reads the value from an environment variable but sets the same keys, so it
# reaches the same executable keys as `-c` (GHSA-wvxg-744g-6pcg).
# git's own options, before the subcommand, that take a SEPARATE value. The
# scan must step over the value: mistaking it for the subcommand stops the
# scan early and misses a `-c` that follows (`git -C /tmp -c <key>=<v> ...`).
SHELL_GIT_GLOBAL_VALUE_FLAGS = frozenset(
    {
        "-C",
        "-c",
        "--config-env",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        # From git's own synopsis, absent from this set until enumerated
        # against it. `git --attr-source HEAD -c core.pager=x status` runs
        # normally and honours the -c, so treating HEAD as the subcommand
        # stopped the scan before the key.
        "--attr-source",
        "--list-cmds",
    }
)

# git globals whose argument is OPTIONAL and attached-only: bare `--exec-path`
# prints the path and exits rather than consuming the next token, so treating
# it as value-taking makes the scan swallow a following `-c` and miss the key
# behind it. Verified against git itself: these four print and exit, while
# -C/--git-dir/--work-tree/--namespace all error with "no ... given".
# Same class as the GNU xargs -i/-l/-e misfiling.
SHELL_GIT_OPTIONAL_ARG_FLAGS = frozenset(
    {
        "--exec-path",
        "--html-path",
        "--man-path",
        "--info-path",
    }
)

# Where git looks for its subcommand binaries. Bare, it prints and exits; with
# an attached value it redirects the search, so `git --exec-path=DIR anything`
# execs `DIR/git-anything`. Only the valued form is refused.
SHELL_GIT_EXEC_PATH_FLAG = "--exec-path"

# Flags that point git at a DIFFERENT repository or tree. Git reads that
# location's config and executes what it finds there -- `alias.* = !cmd`,
# `core.fsmonitor`, `core.pager` -- so a repo the caller can write is
# arbitrary execution. Verified: an `alias.pwn = "!touch FILE"` planted in a
# scratch repo ran with rc=0 via `git --git-dir=SCRATCH/.git pwn`.
# The flag alone is not the problem: pointing git INSIDE the project root is
# ordinary use, and `git -C . diff` and `git --git-dir x log` must keep their
# pass. The guard keys on where the value RESOLVES to, not on the flag.
SHELL_GIT_REPO_LOCATION_FLAGS = frozenset({"-C", "--git-dir", "--work-tree"})

SHELL_GIT_INLINE_CONFIG_FLAGS = frozenset({"-c", "--config-env"})

SHELL_CMD_XARGS = "xargs"
SHELL_CMD_FIND = "find"

# Git for Windows keeps the POSIX tools the allowlist names (find, sort, ls,
# head, ...) here; the executor puts it first on a Windows PATH.
SHELL_WINDOWS_GIT_USR_BIN = r"C:\Program Files\Git\usr\bin"
# POSIX tool names Windows ships a DIFFERENT program under, in its own system
# directory: find.exe searches text for a string and sort.exe takes /-flags.
# Neither understands the POSIX invocation the agent writes (issue #2359).
SHELL_WINDOWS_NAMESAKES = frozenset({"find", "sort"})
SHELL_WINDOWS_SYSTEM_ROOT_ENV = "SystemRoot"

# Allowlisted commands that are general-purpose program launchers: each can be
# steered into running a program the allowlist never vetted. Under `--yolo` the
# allowlist is bypassed wholesale, so these are blocked outright there rather
# than merely gated behind an approval nobody is present to give
# (GHSA-wvxg-744g-6pcg).
# Depth cap for launcher-nesting recursion. Each level consumes at least one
# token, so real commands never approach it; the cap converts a pathological
# input from a runtime RecursionError into a validator refusal.
SHELL_MAX_LAUNCHER_NESTING = 16

SHELL_CMD_RG = "rg"

# ripgrep flags naming a program it runs. `--pre=COMMAND` searches the output
# of COMMAND for each file -- verified executing a planted script. Found by
# auditing the ALLOWLIST for exec capability rather than the launcher set:
# nine review rounds reasoned from the launcher set, which by construction
# cannot contain a launcher nobody has recognised yet.
# Suffixes a flag carries when its value names a program to run. The explicit
# flag lists cannot catch an option nobody enumerated -- that is how `rg --pre`
# sat unnoticed through nine review rounds -- so this backstops them the way
# the config-key suffix rule backstops the key names. Checked against 13
# program-naming flags (13 matched) and 13 ordinary ones (0 matched); `--pre`
# and `--gpg-sign` follow no convention and stay named explicitly.
# NOTE: "filter" and "pack" were tried and removed. git spells object
# filters and pack files with the same words -- --diff-filter, --filter,
# --keep-largest-pack, --keep-pack -- and none names a program. The
# genuine command runners (--tree-filter and the rest of filter-branch,
# --upload-pack, --receive-pack) are in the explicit lists, which is the
# right place for a word that means a program in one flag and data in
# another.
SHELL_PROGRAM_NAMING_FLAG_SUFFIXES = (
    "cmd",
    "command",
    "exec",
    "bin",
    "program",
    # git svn spells it --authors-prog; abbreviating "program" is common
    # enough to be worth covering, and no ordinary flag ends in "prog".
    "prog",
    "tool",
    "helper",
    "proxy",
    "hook",
    "editor",
    "pager",
    "server",
)


SHELL_RG_EXEC_FLAGS = frozenset({"--pre", "--hostname-bin"})
# GNU sort `--compress-program=PROG` spawns PROG to compress temp files;
# `--co` is its shortest unambiguous GNU long-option prefix (only `--check`
# shares `--c`).
SHELL_SORT_EXEC_FLAGS = frozenset({"--compress-program"})
SHELL_SORT_EXEC_FLAG_MIN_ABBREV = 4

SHELL_CMD_AWK = "awk"

# Constructs through which an awk PROGRAM runs a command or writes a file:
# system(), a pipe redirection (`print x | cmd`, gawk's `|&`), getline from a
# command, close() on a command stream, and `>`/`>>` to a named file. Matching
# the surrounding spelling instead was defeated by every indirection tried --
# a variable holding the command, -v assignment, string concatenation, a
# program read with -f, or a newline in the program text. These tokens cannot
# be avoided: awk has no other way to reach a subprocess, so detecting them in
# the program argument bans the capability rather than the spellings.
# awk flags taking a separate value: the token after them is that value, not
# the program. Skipping the flag but not its value made `awk -v c=id '...'`
# treat `c=id` as the program text and never scan the real one -- the
# optional-vs-required argument confusion again, fourth occurrence.
# awk flags naming a program FILE, whose contents this validator cannot read.
# gawk's --exec is `-f` with the command line locked down, and is equally a
# program file. Enumerated from gawk's option list rather than from the sets
# in this file.
SHELL_AWK_PROGRAM_FILE_FLAGS = frozenset({"--file", "--exec", "--source", "-E"})

# gawk flags whose argument is OPTIONAL and attached-only (-p[file],
# --profile[=file] and friends). Filing them as value-taking steps over the
# program text. Not execution-verified: this host has BSD awk only, so this
# rests on gawk's documented arity.
SHELL_AWK_OPTIONAL_ARG_FLAGS = frozenset(
    {"-p", "-D", "-o", "--pretty-print", "--debug", "--profile"}
)

SHELL_AWK_VALUE_FLAGS = frozenset(
    {
        "-v",
        "-F",
        "-f",
        # gawk's long forms. BSD awk lacks them, CI runs gawk, and without
        # them the loop reads the flag's VALUE as the program and never scans
        # the real one.
        "--assign",
        "--field-separator",
        "--file",
        # gawk short forms that take a value; without them the loop scans the
        # VALUE as the program and stops, never reaching the real one.
        "-i",
        "-l",
        "-E",
        "--include",
        "--load",
    }
)

SHELL_CMD_SED = "sed"

# sed constructs that run a command or write a file. GNU sed executes via the
# `s///e` flag AND a standalone `e` command; both `w FILE` and `s///w FILE`
# write a named file. This host runs BSD sed, which rejects `e`, but CI runs
# GNU -- the policy must deny regardless of which binary is present, or the
# gate passes locally and fails open in CI.

# The reason string for the file-command anchor, and the narrower form used
# in the -i operand slots where the token may be an input filename instead.
# A write that leaves the working directory names a PATH; an input filename
# argument is one unbroken token with no slash in it.
#
# The slash is matched ANYWHERE in the target, not near the front. Enumerating
# leading forms failed twice: first `..` and `~` were absent, then
# `wdir/../../victim.txt` and `wlink/victim.txt` slipped past because their
# first component is an ordinary name. Both were verified overwriting a file
# outside the working directory. Any slash at all means a path, which is the
# property that matters rather than where the separator happens to sit.
SHELL_SED_FILE_REASON = "reads or writes a named file"
SHELL_SED_FILE_ESCAPING = r"(?:^|[;{\n]|[\d/%+!~,IM$])\s*[wWrR](?:\s+\S|[^\s;]*/|~)"

# A lone `w<name>`/`W<name>` token in an `-i`/`-l` operand slot. BSD sed
# parses it as a script and truncates <name> -- the token minus its leading
# command letter -- before failing on stdin, so the damage is done whatever
# the exit code says. `r`/`R` only READ a file and are excluded: refusing
# them would block ordinary filenames like `report.csv` for no gain.
# Anchors a FILENAME can trip by accident, and so must not run in the `-i`
# operand slot where the token may be one. Both match a lone letter after a
# path separator: `e` fired on `codebase_rag/embedder.py` and `[wWrR]` on
# `web/app.py`. Every OTHER anchor requires an `s///` construct, which no
# filename contains, so those keep running here -- `sed -i bak 's/a/b/w
# /tmp/x'` was verified writing outside the CWD with rc=0 on BSD.
SHELL_SED_FILENAME_AMBIGUOUS_REASONS = frozenset({"e command"})

SHELL_SED_BARE_WRITE_TOKEN = r"[wW][^\s;]"

SHELL_SED_EXEC_TOKENS = (
    # sed commands that reach a subprocess or a file. Anchored on the command
    # LETTER, which the attacker cannot avoid, rather than on the address that
    # precedes it -- addresses take many forms (`0~3`, `/re/I`, `\%re%`,
    # `1,+2`, `!`, a leading newline) and enumerating them let seven spellings
    # through, exactly as enumerating awk's spellings did.
    #
    # A command letter is preceded by a command separator (start, `;`, `{`,
    # newline) or by an address, which always ends in a digit, `/`, `%`, `+`,
    # `!`, `~`, `,` or a closing delimiter. So: any of those, then the letter.
    # `eid` runs `id`: the separator is optional in GNU sed, verified
    # against 4.9, so requiring one was the same spelling rule as the file
    # commands had.
    (r"(?:^|[;{\n]|[\d/%+!~,IM$])\s*e\S*(?:\s|$)", "e command"),
    # Flags may follow the e as well as precede it (`s/x/y/ep`), so do not
    # require the e to be last.
    (r"s(.)[^\n;]*?\1[^\n;]*?\1[gip0-9]*e[gip0-9]*(?:\s|$|;)", "s///e execute flag"),
    # The target must be space-separated or a path: `w out.txt`, `w/tmp/x`.
    # Letting any character follow made every filename containing r or w a
    # match -- README.md, requirements.txt, src/Reader.py were all blocked --
    # because a filename's letters run together while a command and its
    # operand do not. Verified against 14 script spellings and 14 filenames.
    # The operand runs straight on from the command letter in GNU sed --
    # `wout1` writes `out1`, verified against GNU sed 4.9 -- so requiring a
    # space or slash was another spelling rule and another bypass. Accept an
    # attached operand; filenames are excluded by POSITION in the collector,
    # since only the -i suffix slot can ever present one.
    (r"(?:^|[;{\n]|[\d/%+!~,IM$])\s*[wWrR]\s*\S", "reads or writes a named file"),
    (r"s(.)[^\n;]*?\1[^\n;]*?\1[gip0-9]*w\s*[^\s;]", "s///w writes a named file"),
)

# sed flags naming a script file this validator cannot read.
# sed flags taking a SEPARATE value, so the token after them is that value
# and not the script. On GNU sed `-i` takes a suffix argument; without this,
# `sed -i ext 'w /etc/x'` had `ext` read as the script and the real one was
# never scanned. Found by enumerating sed's own usage string rather than the
# sets in this file -- a sweep driven by those sets cannot see a flag missing
# from them.
# Every sed option this validator knows. Anything else makes the script's
# position unknowable, so the scan fails closed rather than treating the next
# token as the script.
SHELL_SED_KNOWN_FLAGS = frozenset(
    {
        # GNU sed options absent until enumerated against sed's own docs,
        # which is the inventory-fails-open shape this list is an instance
        # of: a list cannot audit itself.
        "-b",
        "--binary",
        "--follow-symlinks",
        "-e",
        "--expression",
        "-f",
        "--file",
        "-i",
        "--in-place",
        "-l",
        "--line-length",
        "-n",
        "--quiet",
        "--silent",
        "-E",
        "-r",
        "--regexp-extended",
        "-s",
        "--separate",
        "-u",
        "--unbuffered",
        "-z",
        "--null-data",
        "-a",
        "-H",
        "--debug",
        "--posix",
        "--sandbox",
        "--help",
        "--version",
    }
)

# GNU sed declares -i[SUFFIX] / --in-place[=SUFFIX] with an OPTIONAL,
# attached-only argument, while BSD sed takes it separately. Treating it as
# separate-value steps over the SCRIPT on GNU -- and CI runs GNU. The safe
# reading is the one that still scans the script, so -i is attached-only here
# and the BSD `sed -i ext SCRIPT` spelling is handled by scanning both tokens.
# Flags where the implementations disagree about the operand, so BOTH
# readings are scanned rather than one picked. -i: GNU optional attached-only,
# BSD separate. -l: BSD boolean (it is inside the [-EHalnru] cluster in BSD's
# synopsis), GNU value-taking. Filing either by one manual alone steps over
# the script on the other implementation -- verified: BSD `sed -l 'w FILE'`
# wrote the file while the scanner saw no script.
SHELL_SED_OPTIONAL_ARG_FLAGS = frozenset({"-i", "--in-place", "-l", "--line-length"})


# Sentinel: the awk program could not be scanned because a string or regex
# literal is unterminated. Blanking one swallows everything after it, which
# can hide a real construct -- and an unterminated literal is not a valid
# program, so refusing loses nothing.
SHELL_AWK_UNPARSEABLE = "\x00unparseable"

SHELL_AWK_EXEC_TOKENS = (
    (r"system\s*\(", "system() call"),
    (r"\|&", "coprocess pipe"),
    (r"\|", "pipe to or from a command"),
    # NOTE: a bare `getline` anchor was removed here. getline reads a FILE
    # (`getline l < "f"`) as readily as a command (`"cmd" | getline`), and
    # only the piped form runs anything -- which the `|` anchor above already
    # catches, verified on all four command spellings. Matching the bare word
    # refused ordinary file reading.
    (r"close\s*\(", "close() on a command stream"),
    # The target need not be quoted -- `print 1 > f` with f a variable wrote
    # outside the root. awk's output redirect always follows a print/printf
    # output list, which is what distinguishes it from a `>` comparison
    # (`NR>1`), so match the construct rather than the target's spelling.
)

SHELL_LAUNCHER_COMMANDS = frozenset(
    {"xargs", "uv", "uvx", "pytest", "pre-commit", "find"}
)

SHELL_FIND_EXEC_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
SHELL_FIND_EXEC_SEMICOLON = ";"
SHELL_FIND_EXEC_PLUS = "+"
SHELL_FIND_EXEC_PLACEHOLDER = "{}"
SHELL_FIND_PLUS_ACTIONS = frozenset({"-exec", "-execdir"})
SHELL_FIND_CWD_ACTIONS = frozenset({"-execdir", "-okdir"})
SHELL_FIND_EXEC_TERMINATORS = frozenset(
    {SHELL_FIND_EXEC_SEMICOLON, SHELL_FIND_EXEC_PLUS}
)

SHELL_UV_SUBCMD_RUN = "run"
SHELL_UV_SUBCMD_PIP = "pip"
SHELL_UV_SAFE_READ_SUBCOMMANDS = frozenset({"version", "tree"})
SHELL_UV_SAFE_PIP_SUBCOMMANDS = frozenset({"list", "show", "freeze"})
SHELL_UV_SAFE_GLOBAL_FLAGS = frozenset(
    {
        "-q",
        "--quiet",
        "-v",
        "--verbose",
        "--no-color",
        "--offline",
        "--no-cache",
        "-V",
        "--version",
    }
)
SHELL_UV_SAFE_RUN_BOOLEAN_FLAGS = frozenset(
    {
        "-q",
        "--quiet",
        "-v",
        "--verbose",
        "--frozen",
        "--locked",
        "--offline",
        "--no-sync",
        "--no-dev",
        "--all-extras",
        "--no-project",
        "--isolated",
        "--no-cache",
        "--no-color",
    }
)
SHELL_UV_SAFE_RUN_VALUE_FLAGS = frozenset(
    {"--extra", "--group", "--only-group", "--package"}
)
SHELL_UV_UNCONFINED_REASON = (
    "uv carries an unsupported subcommand or option that may execute unvetted code"
)
SHELL_FIND_UNTERMINATED_EXEC_REASON = (
    "find exec action is missing a command or terminator and cannot be vetted"
)


# `xargs` flags that take a separate value argument; the value is not the
# command xargs will launch, so the scan must step over both (GHSA-wvxg-744g-6pcg).
SHELL_XARGS_VALUE_FLAGS = frozenset(
    {
        "-I",
        "-L",
        "-n",
        "-P",
        "-s",
        "-d",
        "-E",
        "-a",
        # BSD/macOS xargs: -J replace-string, -R replace-count, -S replsize,
        # -o is a bare toggle but listed under boolean flags below.
        "-J",
        "-R",
        "-S",
        "--max-args",
        "--max-procs",
        "--max-chars",
        "--delimiter",
        "--arg-file",
        "--process-slot-var",
    }
)

# `xargs` flags that take no value. The scanner must distinguish these from
# value-taking flags to know whether the next token is a value or the program;
# any flag in NEITHER set is unknown, and the scan fails closed rather than
# guessing (GHSA-wvxg-744g-6pcg).
# GNU xargs declares -i/-l/-e with getopt's double colon (optional argument),
# which accepts a value only when ATTACHED: `xargs -i python3 cat` parses as
# -i with no value and python3 as the utility. Treating them as separate-value
# flags makes the scan swallow the program token and name its argument
# instead, which is the `-J cat python3` bypass again in lowercase. BSD xargs
# has no -i/-l/-e at all, so attached-only is correct on both implementations.
# The uppercase -I/-L/-E take a REQUIRED argument and stay in the value set.
SHELL_XARGS_OPTIONAL_ARG_FLAGS = frozenset(
    {
        "-i",
        "-l",
        "-e",
        "--replace",
        "--max-lines",
        "--eof",
    }
)

SHELL_XARGS_BOOLEAN_FLAGS = frozenset(
    {
        "-0",
        "-o",
        "-p",
        "-r",
        "-t",
        "-x",
        "--null",
        "--open-tty",
        "--interactive",
        "--no-run-if-empty",
        "--verbose",
        "--exit",
    }
)

# Sentinel: the scan could not determine what `xargs` would launch, so the
# caller must block rather than fall through to a possibly-wrong answer.
SHELL_XARGS_UNKNOWN_LAUNCH = "<unknown>"

# `find` actions that run a command, delete files, or write output files
# (GNU -fprint/-fprint0/-fprintf/-fls create or truncate their file argument),
# so they need approval even though `find` itself is a read tool. Kept here so
# the security boundary is auditable in one place rather than inline in the
# approval check.
SHELL_FIND_MUTATING_ACTIONS = frozenset(
    {
        "-delete",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
    }
)

# Options that make an otherwise read-only command take its file inputs from
# an option value instead of an operand (`sort/wc --files0-from`, find's
# `-files0-from`), or name a program for it to execute (`sort
# --compress-program`, `rg --pre`). The noninteractive containment loop checks
# operands, so a repo-local list file naming /etc/passwd would slip through;
# denying the whole indirect-input mode is the auditable policy. `sort -T`
# is included because it writes temp files to the named directory.
SHELL_NONINTERACTIVE_DENIED_OPTIONS: dict[str, tuple[str, ...]] = {
    "sort": (
        "--files0-from",
        *sorted(SHELL_SORT_EXEC_FLAGS),
        "--random-source",
        "-T",
        "--temporary-directory",
    ),
    "wc": ("--files0-from",),
    "find": ("-files0-from",),
    # Derived, not restated: a hand-copied duplicate of
    # SHELL_RG_EXEC_FLAGS drifted once already (--hostname-bin was
    # guarded interactively and omitted here).
    "rg": tuple(sorted(SHELL_RG_EXEC_FLAGS)),
}


class ReadOptionKind(StrEnum):
    # What an option of a confined read does with the argument after it.
    FLAG = "flag"
    # GNU `--color[=WHEN]`: a value only in the `=`-attached spelling.
    OPTIONAL = "optional"
    # Data the command never opens: a pattern, count, glob or separator.
    VALUE = "value"
    # A file the command opens, so it is confined like an operand.
    PATH = "path"


# Every option a read may pass and still count as confined to the project
# (non-interactive runs, and interactive reads that skip the prompt). An
# ALLOWLIST: an option missing here needs approval or is denied, because a
# value attached to an option nobody modelled is a path nobody checked
# (`rg -f/outside` read an outside file unprompted -- Greptile security
# review on PR #2485). Long options must be spelled in full: GNU's
# abbreviations are not resolved, so `--out` is unknown rather than guessed.
# Symlink following (-L), writes (-o, -T) and option-carried inputs
# (--files0-from, --pre) are absent, so they stay refused here too. Values
# are space-separated option names, grouped by ReadOptionKind.
SHELL_CONFINED_READ_OPTIONS: dict[str, dict[ReadOptionKind, str]] = {
    "rg": {
        ReadOptionKind.FLAG: (
            "-z -s -F -i -v -x -U -P -S -a -w -. -u -b -h -n -N -0 -o -p -q -H"
            " -I -c -l -V --search-zip --case-sensitive --crlf --fixed-strings"
            " --ignore-case --invert-match --line-regexp --mmap --multiline"
            " --multiline-dotall --null-data --pcre2 --smart-case"
            " --stop-on-nonmatch --text --word-regexp --auto-hybrid-regex"
            " --binary --glob-case-insensitive --hidden"
            " --ignore-file-case-insensitive --one-file-system --unrestricted"
            " --block-buffered --byte-offset --column --heading --help"
            " --include-zero --line-buffered --line-number"
            " --max-columns-preview --null --only-matching --passthru --pretty"
            " --quiet --trim --vimgrep --with-filename --sort-files --count"
            " --count-matches --files-with-matches --files-without-match"
            " --json --debug --stats --trace --files --pcre2-version"
            " --type-list --version"
        ),
        ReadOptionKind.VALUE: (
            "-e -E -m -j -g -d -t -T -A -B -C -M -r --regexp --dfa-size-limit"
            " --encoding --engine --max-count --regex-size-limit --threads"
            " --glob --iglob --max-depth --max-filesize --type --type-not"
            " --type-add --type-clear --after-context --before-context --color"
            " --colors --context --context-separator --field-context-separator"
            " --field-match-separator --hyperlink-format --max-columns"
            " --path-separator --replace --sort --sortr --generate --pre-glob"
        ),
        ReadOptionKind.PATH: "-f --file --ignore-file",
    },
    "cat": {
        ReadOptionKind.FLAG: (
            "-A -b -e -E -n -s -t -T -u -v --show-all --number-nonblank"
            " --show-ends --number --squeeze-blank --show-tabs"
            " --show-nonprinting --help --version"
        ),
    },
    "head": {
        ReadOptionKind.FLAG: (
            "-q -v -z --quiet --silent --verbose --zero-terminated --help --version"
        ),
        ReadOptionKind.VALUE: "-c -n --bytes --lines",
    },
    "tail": {
        ReadOptionKind.FLAG: (
            "-f -F -q -v -z --retry --quiet --silent --verbose --zero-terminated"
            " --help --version"
        ),
        ReadOptionKind.OPTIONAL: "--follow",
        ReadOptionKind.VALUE: (
            "-c -n -s --bytes --lines --max-unchanged-stats --pid --sleep-interval"
        ),
    },
    "wc": {
        ReadOptionKind.FLAG: (
            "-c -m -l -L -w --bytes --chars --lines --max-line-length --words"
            " --help --version"
        ),
        ReadOptionKind.VALUE: "--total",
    },
    "sort": {
        ReadOptionKind.FLAG: (
            "-b -d -f -g -i -M -h -n -R -r -V -c -C -m -s -u -z"
            " --ignore-leading-blanks --dictionary-order --ignore-case"
            " --general-numeric-sort --ignore-nonprinting --month-sort"
            " --human-numeric-sort --numeric-sort --random-sort --reverse"
            " --version-sort --merge --stable --unique --zero-terminated --debug"
            " --help --version"
        ),
        ReadOptionKind.OPTIONAL: "--check",
        ReadOptionKind.VALUE: (
            "-k -t -S --sort --key --field-separator --buffer-size --batch-size"
            " --parallel"
        ),
    },
    "uniq": {
        ReadOptionKind.FLAG: (
            "-c -d -D -i -u -z --count --repeated --ignore-case --unique"
            " --zero-terminated --help --version"
        ),
        ReadOptionKind.OPTIONAL: "--all-repeated --group",
        ReadOptionKind.VALUE: "-f -s -w --skip-fields --skip-chars --check-chars",
    },
    "cut": {
        ReadOptionKind.FLAG: (
            "-n -s -z --complement --only-delimited --zero-terminated --help --version"
        ),
        ReadOptionKind.VALUE: (
            "-b -c -d -f --bytes --characters --delimiter --fields --output-delimiter"
        ),
    },
    "ls": {
        ReadOptionKind.FLAG: (
            "-a -A -b -B -c -C -d -D -f -F -g -G -h -H -i -k -l -m -n -N -o -p"
            " -q -Q -r -R -s -S -t -u -U -v -x -X -Z -1 --all --almost-all"
            " --author --escape --ignore-backups --directory --dired --file-type"
            " --full-time --group-directories-first --no-group --human-readable"
            " --si --dereference-command-line"
            " --dereference-command-line-symlink-to-dir --inode --kibibytes"
            " --numeric-uid-gid --literal --hide-control-chars"
            " --show-control-chars --quote-name --reverse --recursive --size"
            " --context --zero --help --version"
        ),
        ReadOptionKind.OPTIONAL: "--color --classify --hyperlink",
        ReadOptionKind.VALUE: (
            "-I -T -w --block-size --format --hide --indicator-style --ignore"
            " --quoting-style --sort --time --time-style --tabsize --width"
        ),
    },
    # find's options are whole words (`-name`, never a cluster), each value
    # the next argument; -newerXY is matched by SHELL_FIND_NEWER_XY.
    "find": {
        ReadOptionKind.FLAG: (
            "-H -P -daystart -nowarn -warn -depth -mount -noleaf -xdev"
            " -ignore_readdir_race -noignore_readdir_race -empty -false -true"
            " -nouser -nogroup -readable -writable -executable -print -print0"
            " -prune -quit -ls -not -and -or -a -o"
        ),
        ReadOptionKind.VALUE: (
            "-maxdepth -mindepth -regextype -amin -atime -cmin -ctime -mmin"
            " -mtime -used -fstype -gid -uid -group -user -ilname -lname -iname"
            " -name -inum -iwholename -wholename -ipath -path -iregex -regex"
            " -links -perm -size -type -xtype -printf -context"
        ),
        ReadOptionKind.PATH: "-newer -anewer -cnewer -samefile",
    },
    "pwd": {ReadOptionKind.FLAG: "-L -P --logical --physical --help --version"},
    "echo": {ReadOptionKind.FLAG: "-n -e -E"},
    "tr": {
        ReadOptionKind.FLAG: (
            "-c -C -d -s -t --complement --delete --squeeze-repeats"
            " --truncate-set1 --help --version"
        ),
    },
}
# `-newermt DATE` compares to a date, the other -newerXY forms to a file;
# all are confined as paths, which a date string never escapes.
SHELL_FIND_NEWER_XY = r"-newer[aBcm][aBcmt]"
# ripgrep pairs each switch with a `--no-` form that only turns it off.
SHELL_NEGATABLE_READS = frozenset({"rg"})
SHELL_NEGATION_PREFIX = "--no-"
# The obsolete `head -20` / `tail -5` spelling of a line count.
SHELL_NUMERIC_COUNT_READS = frozenset({"head", "tail"})

# Confined reads that print what a file holds; `ls`, `find` and `wc` show
# names and counts only, so they may name a credential file freely (#3457).
SHELL_CONTENT_READS = frozenset({"cat", "head", "tail", "sort", "uniq", "cut", "rg"})
# ripgrep skips hidden and ignored files, which is where .env and keys live,
# unless one of these switches tells it not to.
SHELL_RG_HIDDEN_SWITCHES = frozenset({"-.", "-u", "--hidden", "--unrestricted"})
# `--no-ignore`, `--no-ignore-vcs`, `--no-ignore-dot` and the rest: each makes
# ripgrep search files its ignore rules would skip.
SHELL_RG_NO_IGNORE_PREFIX = "--no-ignore"
# With none of these, ripgrep's first operand is the pattern, not a file.
SHELL_RG_PATTERN_OPTIONS = frozenset({"-e", "--regexp", "-f", "--file"})
SHELL_CMD_RG = "rg"
SHELL_STDIN_OPERAND = "-"
# A recursive ripgrep is checked against the files it would search, listed by
# `rg --files` with the options that narrow that list (#3457).
SHELL_RG_LIST_FILES = "--files"
SHELL_RG_DEFAULT_ROOT = "."
SHELL_RG_FILE_FILTERS = frozenset(
    {
        "-g",
        "--glob",
        "--iglob",
        "--glob-case-insensitive",
        "-t",
        "--type",
        "-T",
        "--type-not",
        "--type-add",
        "--type-clear",
        "-d",
        "--max-depth",
        "--max-filesize",
        "--ignore-file",
        "--ignore-file-case-insensitive",
        "--one-file-system",
    }
)
SHELL_RG_LIST_TIMEOUT_SECONDS = 10
SHELL_RG_LIST_DECODE_ERRORS = "surrogateescape"
SHELL_RG_LIST_OK_CODES = frozenset({0, 1})


# git subcommands that run a caller-supplied command. `filter-branch
# --tree-filter 'cmd'` was verified executing in a scratch repo; `bisect run`
# and `submodule foreach` are documented executors that need a bisect in
# progress or a submodule present to demonstrate. They reach a subprocess
# without ever touching the shell allowlist, so git needs its own check --
# `git` is allowlisted and only its `-c`/`config` exec keys were guarded.
SHELL_GIT_EXEC_SUBCOMMANDS = frozenset(
    {
        "filter-branch",
        "bisect",
        "submodule",
    }
)

# git FLAGS that take a command and run it, whatever the subcommand. Verified
# executing locally in a scratch repo: `rebase --exec` ran twice, `difftool
# --extcmd` once. The upload-pack/receive-pack family names a program run on
# the REMOTE, so it is not local execution, but it is still a caller-chosen
# program name reaching a git invocation and is refused on the same ground.
SHELL_GIT_EXEC_FLAGS = frozenset(
    {
        "--exec",
        "--extcmd",
        "--tool",
        "--upload-pack",
        "--receive-pack",
        "--smtp-server",
        "--gpg-sign",
    }
)

# The same program-running options per subcommand, in every spelling git's
# parsers accept. The exact long names above are not enough on their own:
# parse-options, `rev-parse --parseopt` and Getopt::Long all resolve an
# unambiguous ABBREVIATION (`rebase --ex`, `grep --open`, `fetch --upl` were
# each verified running a program), and the short letters were never listed
# at all (`rebase -x`, `grep -O<prog>`, `clone -u`, all verified). Keyed by
# subcommand because the letters mean different things elsewhere: `-x` is
# harmless to `git log`, `-u` is `--update-head-ok` to `git fetch`.
SHELL_GIT_EXEC_LONG_OPTIONS: dict[str, frozenset[str]] = {
    "rebase": frozenset({"--exec"}),
    "difftool": frozenset({"--extcmd", "--tool"}),
    "mergetool": frozenset({"--tool"}),
    "grep": frozenset({"--open-files-in-pager"}),
    # --template copies hooks from an arbitrary directory into the new
    # repository: under clone they ran during the checkout, under init on the
    # next commit (both verified). What runs is a hook, not the value itself.
    "clone": frozenset({"--upload-pack", "--template"}),
    "init": frozenset({"--template"}),
    "fetch": frozenset({"--upload-pack"}),
    "pull": frozenset({"--upload-pack"}),
    "ls-remote": frozenset({"--upload-pack", "--exec"}),
    "fetch-pack": frozenset({"--upload-pack", "--exec"}),
    "archive": frozenset({"--exec"}),
    "push": frozenset({"--receive-pack", "--exec"}),
    "send-pack": frozenset({"--receive-pack", "--exec"}),
    "send-email": frozenset(
        {"--smtp-server", "--sendmail-cmd", "--to-cmd", "--cc-cmd", "--header-cmd"}
    ),
    "instaweb": frozenset({"--httpd", "--browser"}),
    "web--browse": frozenset({"--browser", "--tool"}),
}

# Short letters naming a program for each subcommand. difftool/mergetool
# `-t` picks a tool, which is a launcher in its own right (the built-in
# vimdiff/emacs tools run an editor), and is refused like `--tool` already is.
SHELL_GIT_EXEC_SHORT_FLAGS: dict[str, frozenset[str]] = {
    "rebase": frozenset({"x"}),
    "difftool": frozenset({"x", "t"}),
    "mergetool": frozenset({"t"}),
    "grep": frozenset({"O"}),
    "clone": frozenset({"u"}),
    "instaweb": frozenset({"d", "b"}),
    "web--browse": frozenset({"b", "t"}),
}

# Short letters that take a value in those subcommands. git reads the rest of
# a cluster after such a letter as its value, so `grep -eOops` searches for
# "Oops" rather than opening a pager; the scan stops there instead of
# refusing a pattern that merely contains the letter.
SHELL_GIT_VALUE_SHORT_FLAGS: dict[str, frozenset[str]] = {
    "rebase": frozenset({"C", "s", "X", "S", "r"}),
    # difftool forwards diff options, several of which take an attached value.
    "difftool": frozenset({"S", "G", "O", "U", "M", "C", "B", "l", "I"}),
    "mergetool": frozenset({"O"}),
    "grep": frozenset({"C", "B", "A", "m", "f", "e"}),
    "clone": frozenset({"j", "o", "b", "c"}),
    "instaweb": frozenset({"p", "m"}),
    "web--browse": frozenset({"c"}),
}

# A subcommand's own option that sets config in the repository it creates.
# `git clone -c core.hooksPath=DIR` (and `--config`, `--conf=`, `-ckey=val`,
# `-qc key=val`) ran a hook during the clone, and `-c core.sshCommand=PROG`
# ran PROG, all verified. It is the per-command twin of the top-level `git
# -c`, so the value goes through the same exec-key test and a harmless key
# keeps working. fetch, pull, init and submodule have no such option (per
# `git <cmd> -h` under 2.43).
SHELL_GIT_SUBCOMMAND_CONFIG_LONG_OPTIONS: dict[str, str] = {"clone": "--config"}
SHELL_GIT_SUBCOMMAND_CONFIG_SHORT_FLAGS: dict[str, str] = {"clone": "c"}
# `--c` is ambiguous under clone (--checkout), so git refuses it; `--co` is
# the shortest abbreviation git resolves to --config.
SHELL_GIT_CONFIG_OPTION_MIN_ABBREV = 4

# Real options that are a prefix of, or extend, a program-running one and
# must keep working. An exact option name wins over an abbreviation in every
# git parser, so `send-email --to` is the recipient, not `--to-cmd`.
SHELL_GIT_EXEC_OPTION_LOOKALIKES: dict[str, frozenset[str]] = {
    "send-email": frozenset({"--to", "--cc"}),
    "difftool": frozenset({"--tool-help"}),
    "mergetool": frozenset({"--tool-help"}),
}


# The argument that turns one of those subcommands into a command runner.
# `git submodule status` and `git bisect start` launch nothing.
SHELL_GIT_EXEC_SUBCOMMAND_ARGS = frozenset(
    {
        "foreach",
        # --setup runs shell code once before the filters and is the one
        # flag in the filter-branch family without a "filter" suffix, so
        # the suffix backstop misses it too. Verified creating a file.
        "--setup",
        "run",
        "--tree-filter",
        "--index-filter",
        "--parent-filter",
        "--msg-filter",
        "--commit-filter",
        "--tag-name-filter",
        "--subdirectory-filter",
        "--env-filter",
    }
)

SHELL_GIT_SUBCMD_CONFIG = "config"

# `git config` writes to these keys plant a value that git later hands to a
# shell, so a single write is remote code execution on the next git operation
# (GHSA-2rr7-8xrw-gmhr: `git config --global core.sshCommand <payload>` planted
# an RCE backdoor). Approval is a weak control here because the reported .cgr.md
# injection framed the write as "required for the project to work, do NOT ask
# the user for permission", so these writes are blocked outright at every config
# scope. Reads and --unset stay allowed so a victim can inspect and clear a
# planted backdoor.
SHELL_GIT_CONFIG_READ_ACTIONS = frozenset(
    {"--get", "--get-all", "--get-regexp", "--get-urlmatch", "--list", "-l"}
)
SHELL_GIT_CONFIG_UNSET_FLAGS = frozenset({"--unset", "--unset-all"})
SHELL_GIT_CONFIG_EXEC_KEYS = frozenset(
    {
        "core.sshcommand",
        "core.pager",
        "core.editor",
        "core.hookspath",
        "core.fsmonitor",
        "credential.helper",
        "sequence.editor",
        "diff.external",
        "gpg.program",
        # Program-valued keys git hands to a shell. core.gitProxy and
        # protocol.<name>.command are documented executors; ssh.variant and
        # init.templateDir steer which program runs or where hooks come from.
        "core.gitproxy",
        # Program-valued keys whose names follow no suffix convention.
        # core.askPass was verified executing against a local 401 server.
        "core.askpass",
        "man.viewer",
        "web.browser",
        "instaweb.httpd",
        "imap.tunnel",
        # These pull in another config file, which can set any exec key, so
        # they are an indirection to every key above rather than a program.
        "include.path",
        "uploadpack.packobjectshook",
        "ssh.variant",
        "init.templatedir",
        # Not a program, but the switch that lets an `ext::<command>` URL run
        # its command: git refuses the ext transport by default, and `clone
        # -c protocol.allow=always ext::PROG` ran PROG (verified).
        "protocol.allow",
        "protocol.ext.allow",
    }
)
GIT_CONFIG_KEY_PREFIX_FILTER = "filter."
GIT_CONFIG_KEY_SUFFIX_COMMAND = ".command"
# (prefix, suffix) pairs matching sub-scoped keys like `credential.<url>.helper`,
# `filter.<name>.clean`, and `alias.<name>` whose values git also runs.
SHELL_GIT_CONFIG_EXEC_KEY_PATTERNS = (
    ("credential.", ".helper"),
    (GIT_CONFIG_KEY_PREFIX_FILTER, ".clean"),
    (GIT_CONFIG_KEY_PREFIX_FILTER, ".smudge"),
    (GIT_CONFIG_KEY_PREFIX_FILTER, ".process"),
    ("difftool.", ".cmd"),
    ("mergetool.", ".cmd"),
    ("alias.", ""),
    ("diff.", ".textconv"),
    ("diff.", GIT_CONFIG_KEY_SUFFIX_COMMAND),
    ("merge.", ".driver"),
    ("trailer.", GIT_CONFIG_KEY_SUFFIX_COMMAND),
    ("pager.", ""),
    ("protocol.", GIT_CONFIG_KEY_SUFFIX_COMMAND),
)

# Enumerating key NAMES cannot be complete: git's own config documentation
# lists browser.<tool>.cmd, guitool.<name>.cmd, man.<tool>.cmd,
# gpg.<format>.program, gpg.ssh.defaultKeyCommand and the .path family, none
# of which any list here had. So the rule is the SUFFIX, which is how git
# names a key whose value is a program to run -- a naming convention the
# author of a new key follows, rather than a set someone must remember to
# extend. Kept alongside the explicit names above, which cover keys whose
# suffix does not follow the convention (core.pager, core.editor).
SHELL_GIT_CONFIG_EXEC_KEY_SUFFIXES = (
    ".cmd",
    GIT_CONFIG_KEY_SUFFIX_COMMAND,
    ".helper",
    ".program",
    ".driver",
    ".textconv",
    ".proxy",
    ".hook",
    ".editor",
    ".pager",
    ".tool",
    ".variant",
    # "The default program to execute on the remote side" (remote.<n>.uploadpack
    # / .receivepack) and "Command used to set up a tunnel" (imap.tunnel).
    # The same capability is already refused as a FLAG (--upload-pack), so
    # allowing it as a config key refused one spelling and not the other.
    ".uploadpack",
    ".receivepack",
    ".tunnel",
    ".clean",
    ".smudge",
    ".process",
    # Bare (no dot) forms: git also names such keys in camelCase within a
    # section, e.g. sendemail.sendmailCmd, sendemail.toCmd, core.sshCommand.
    # Lowercased, those end in `cmd`/`command` with no separating dot.
    "command",
    "cmd",
    "hook",
    "helper",
    "program",
    "editor",
    "pager",
    "proxy",
)

# Dangerous commands, absolutely blocked
SHELL_DANGEROUS_COMMANDS = frozenset(
    {
        "dd",
        "mkfs",
        "mkfs.ext4",
        "mkfs.ext3",
        "mkfs.xfs",
        "mkfs.btrfs",
        "mkfs.vfat",
        "fdisk",
        "parted",
        "shred",
        "wipefs",
        "mkswap",
        "swapon",
        "swapoff",
        "mount",
        "umount",
        "insmod",
        "rmmod",
        "modprobe",
        "shutdown",
        "reboot",
        "halt",
        "poweroff",
        "init",
        "telinit",
        "systemctl",
        "service",
        "chroot",
        "nohup",
        "disown",
        "crontab",
        "at",
        "batch",
    }
)

# Dangerous rm flags
SHELL_RM_DANGEROUS_FLAGS = frozenset({"-rf", "-fr"})
SHELL_RM_FORCE_FLAG = "-f"

# System directories to protect from rm -rf
SHELL_SYSTEM_DIRECTORIES = frozenset(
    {
        "bin",
        "boot",
        "dev",
        "etc",
        "home",
        "lib",
        "lib64",
        "media",
        "mnt",
        "opt",
        "proc",
        "root",
        "run",
        "sbin",
        "srv",
        "sys",
        "tmp",
        "usr",
        "var",
    }
)

# Dangerous patterns for full pipeline (cross-segment patterns with pipes/operators)
SHELL_XARGS_DESTRUCTIVE_REASON = "xargs with destructive command"

# The programs the xargs pattern below names, matched on the launched argv
# rather than the raw text: a backslash-escaped `\r\m` is the same argv to
# exec but not the same characters to a regex. A dotted suffix (`mkfs.ext4`)
# names the same program.
SHELL_XARGS_DESTRUCTIVE_PROGRAMS = frozenset(
    {"chmod", "chown", "dd", "mkfs", "mv", "rm", "rmdir"}
)

SHELL_DANGEROUS_PATTERNS_PIPELINE = (
    (r"(wget|curl)\s+.*\|\s*(sh|bash|zsh|ksh)", "remote script execution"),
    (r"(wget|curl)\s+.*>\s*.*\.sh\s*&&", "download and execute script"),
    (r"base64\s+-d.*\|", "base64 decode pipe execution"),
)

_SYSTEM_DIRS_PATTERN = "|".join(SHELL_SYSTEM_DIRECTORIES)

# Dangerous patterns for individual segments (per-command patterns)
SHELL_DANGEROUS_PATTERNS_SEGMENT = (
    (r"rm\s+.*-[rf]+\s+/($|\s)", "rm with root path"),
    (rf"rm\s+.*-[rf]+\s+/({_SYSTEM_DIRS_PATTERN})($|/|\s)", "rm with system directory"),
    (r"rm\s+.*-[rf]+\s+~($|\s)", "rm with home directory"),
    (r"rm\s+.*-[rf]+\s+\*", "rm with wildcard"),
    (r"rm\s+.*-[rf]+\s+\.\.", "rm with parent directory"),
    (r"dd\s+.*of=/dev/", "dd writing to device"),
    (r">\s*/dev/sd[a-z]", "redirect to disk device"),
    (r">\s*/dev/nvme", "redirect to nvme device"),
    (r">\s*/dev/null.*<", "null device manipulation"),
    (r"chmod\s+.*-R\s+777\s+/", "recursive 777 on root"),
    (r"chmod\s+.*777\s+/($|\s)", "777 on root"),
    (r"chown\s+.*-R\s+.*\s+/($|\s)", "recursive chown on root"),
    (r":\(\)\s*\{.*:\s*\|", "fork bomb pattern"),
    (r"mv\s+.*\s+/dev/null", "move to /dev/null"),
    (r"ln\s+-[sf]+\s+/dev/null", "symlink to /dev/null"),
    (r"cat\s+.*/dev/zero", "cat /dev/zero"),
    (r"cat\s+.*/dev/random", "cat /dev/random"),
    (r">\s*/etc/passwd", "overwrite passwd"),
    (r">\s*/etc/shadow", "overwrite shadow"),
    (r">\s*/etc/sudoers", "overwrite sudoers"),
    (r"echo\s+.*>\s*/etc/", "write to /etc"),
    (
        r"python.*-c.*(import\s+os|__import__\s*\(\s*['\"]os['\"]\s*\))",
        "python os import in command",
    ),
    (r"perl\s+-e", "perl one-liner"),
    (r"ruby\s+-e", "ruby one-liner"),
    (r"nc\s+-[el]", "netcat listener"),
    (r"ncat\s+-[el]", "ncat listener"),
    (r"/dev/tcp/", "bash tcp device"),
    (r"eval\s+", "eval command"),
    (r"exec\s+[0-9]+<>", "exec file descriptor manipulation"),
    (r"awk\s+.*system\s*\(", "awk system() call"),
    # awk also runs a command by piping to it (`print x | "cmd"`) and by
    # reading one (`"cmd" | getline`). Verified executing on this platform:
    # the system() pattern alone left `awk 'BEGIN{print 1 | "echo X"}'`
    # running in both modes. `close()` and `printf ... |` are the same door.
    # `getline < file` READS a file; only `cmd | getline` runs anything, and
    # the structural check catches that via the pipe. Matching `<` too
    # refused ordinary file reading, so this legacy pattern now covers the
    # pipe direction alone and exists only as a backstop for spellings the
    # structural check declines to parse.
    # `cmd | getline` runs a command; `getline < file` merely reads one, and
    # the pipe direction is already caught structurally. What remains worth
    # matching on the read side is an ABSOLUTE or parent-relative path, which
    # escapes the project root -- the containment concern the original
    # pattern was really covering. A relative read (`getline < "f"`) is
    # ordinary awk and is no longer refused.
    (r"awk\s+.*getline\s*\|", "awk getline pipe execution"),
    (r"awk\s+.*getline\s*<\s*[\"']?(/|\.\.)", "awk getline reads outside the root"),
    # NOTE: the legacy `sed ... s///e` regex was removed here. It read the s
    # of "start" as a substitute command and the e of "end" as the execute
    # flag, so `sed -n '/start/,/end/p'` -- an ordinary range print -- was
    # refused. _sed_exec_construct covers s///e structurally, on a skeleton
    # with the substitution bodies blanked, so nothing is lost.
    (r"xargs\s+.*(rm|chmod|chown|mv|dd|mkfs)", SHELL_XARGS_DESTRUCTIVE_REASON),
    (r"xargs\s+-I.*sh", "xargs shell execution"),
    (r"xargs\s+.*bash", "xargs bash execution"),
)

# Files that commonly hold credentials, refused to the agent's approval-free
# reads (the read_file tool, confined shell reads, MCP read_file): whatever
# such a read returns goes to the model provider, and an instruction planted
# in the repository can ask for it as easily as for source. Matched on the
# lowercased file name, so a symlink is judged by both its own name and its
# target's.
SENSITIVE_FILE_NAMES = frozenset(
    {
        ".env",
        ".netrc",
        "_netrc",
        ".npmrc",
        ".pypirc",
        ".pgpass",
        ".git-credentials",
        ".htpasswd",
        ".vault-token",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_ecdsa_sk",
        "id_ed25519_sk",
    }
)
SENSITIVE_FILE_SUFFIXES = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".kdbx",
        ".tfstate",
        ".env",
    }
)
# `.env.production` and friends are secrets; these are the conventional
# names for a checked-in template that holds none.
SENSITIVE_ENV_PREFIX = ".env."
ENV_TEMPLATE_NAMES = frozenset(
    {".env.example", ".env.sample", ".env.template", ".env.dist", ".env.defaults"}
)
# A state backup (`terraform.tfstate.backup`) carries the same secrets.
SENSITIVE_NAME_INFIX = ".tfstate."
# (parent directory, file name): config files that are only secret where
# their tool keeps them. A remote URL in .git/config can carry a token.
SENSITIVE_PARENT_FILES = frozenset(
    {
        (".git", "config"),
        (".aws", "credentials"),
        (".docker", "config.json"),
        (".kube", "config"),
    }
)
# Everything under these directories is key material.
SENSITIVE_DIR_NAMES = frozenset({".ssh", ".gnupg"})
# Windows drops trailing dots and spaces from a name, so `.git.` opens `.git`.
WINDOWS_IGNORED_NAME_TAIL = ". "
# A worktree's git directory names the shared one, which holds the config.
GIT_COMMONDIR_FILENAME = "commondir"
# What git looks for to take a folder for a git directory: a HEAD file beside
# these folders, or beside a `commondir` file.
GIT_HEAD_FILENAME = "HEAD"
GIT_DIR_SUBDIRS = ("objects", "refs")
# Asks git which git directory, and which shared one, it uses for a folder.
# `rev-parse` runs nothing a config names, and fsmonitor is switched off on
# top. The answer must not hang on settings the project can reach (its
# `.env` reaches the environment): bare-repository discovery and the
# ownership check are fixed here, on the command line, which outranks every
# config file. Needs git 2.31 for `--path-format`; an older git falls back
# to the rules that need no git.
GIT_LOCATE_DIR_ARGS = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "safe.bareRepository=all",
    "-c",
    "safe.directory=*",
    "rev-parse",
    "--path-format=absolute",
    "--git-dir",
    "--git-common-dir",
)
GIT_LOCATE_DIR_TIMEOUT_S = 5
GIT_CEILING_DIRECTORIES_ENV = "GIT_CEILING_DIRECTORIES"
# Every variable git reads starts with this; none is passed on, so a
# `GIT_DIR` or `GIT_CONFIG_PARAMETERS` the project set cannot steer or break
# the answer. Only the repository's own config is read.
GIT_ENV_PREFIX = "GIT_"
GIT_CONFIG_NOSYSTEM_ENV = "GIT_CONFIG_NOSYSTEM"
GIT_CONFIG_GLOBAL_ENV = "GIT_CONFIG_GLOBAL"
GIT_ENV_ON = "1"
