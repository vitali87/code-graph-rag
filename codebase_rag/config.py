"""Runtime configuration: settings and environment loading."""

from __future__ import annotations

import errno
import io
import os
import stat
import subprocess
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from dotenv.main import DotEnv
from loguru import logger
from pydantic import Field, ValidationError, field_validator
from pydantic.fields import FieldInfo
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict

from . import constants as cs
from . import exceptions as ex
from . import logs
from .checkout_read import (
    CheckoutFileTooLarge,
    CheckoutPathRejected,
    read_checkout_bytes,
)
from .graph_dialects import DIALECT_SQLITE, available_dialects
from .index_engine import parse_index_engine
from .project_git import project_git
from .types_defs import CgrignorePatterns
from .utils.java_build import (
    GRADLE_GENERATED,
    MAVEN_GENERATED,
    generated_folders,
    reopen_generated_folders,
)
from .utils.path_utils import (
    IgnoreFileRules,
    ignore_file_rules,
    ignore_line_error,
    is_utf8_name,
    ordered_ignore_block,
    should_keep_dir,
    walk_tree,
)

# Taken before `.env` is merged into the environment, so a refused value can be
# traced to the shell that exported it or to the file (#2474).
_INHERITED_ENV = frozenset(os.environ)


def merge_dotenv(path: Path) -> dict[str, str]:
    """Merge `path` into `os.environ` as `load_dotenv(path)` does, without raising.

    `os.environ` raises ValueError for a value the operating system will not
    hold, such as one longer than the 32,767 characters Windows takes in a
    variable or one with a NUL byte. `load_dotenv` let it escape the import of
    this module, so every command failed, `--version` too (#2474). Such a
    variable is left unset and the rest of the file is still loaded.

    Only the variables cgr reads are merged. The working directory's `.env` is
    usually the analysed repository's own, and every git, go, java and dotnet
    process cgr starts inherits this environment, where a variable such as
    `GIT_CONFIG_COUNT` or `JAVA_TOOL_OPTIONS` makes them run a command. An
    address that opens cgr's ports to the network is left out as well.

    Returns the message for each variable left unset, keyed by its name. The
    message names the variable and the reason, not the value.
    """
    switch = os.environ.get(cs.ENV_PYTHON_DOTENV_DISABLED, "").casefold()
    if switch in cs.PYTHON_DOTENV_DISABLED_VALUES:
        return {}
    # `override=False`, as in `load_dotenv`: a variable already set keeps its
    # value, and a reference to it in the file reads that value too.
    values = DotEnv(path, encoding=cs.ENCODING_UTF8, override=False).dict()
    refused: dict[str, str] = {}
    # The file may not set a waiver in any spelling: settings match names
    # without regard to case, so `cgr_allow_sensitive_reads=true` beside an
    # exported `CGR_ALLOW_SENSITIVE_READS=false` won (see load_settings). Nor
    # may it replace any other variable by spelling it differently.
    allowed = _dotenv_variables()
    for name, value in values.items():
        if value is None or not _may_merge(name, value, allowed):
            continue
        if name.upper() in {key.upper() for key in os.environ}:
            continue
        try:
            os.environ[name] = value
        except ValueError as error:
            problem = f"the operating system refused it ({error})."
            refused[name] = ex.SETTING_INVALID.format(
                name=name, origin=cs.SETTING_ORIGIN_DOTENV, problem=problem
            )
    return refused


def normalised_credential(value: str | None) -> str | None:
    """A credential with surrounding whitespace removed, or None if it is blank
    or the placeholder (`cs.DEFAULT_API_KEY`)."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped == cs.DEFAULT_API_KEY:
        return None
    return stripped


class AppConfig(BaseSettings):
    """
    All settings are loaded from environment variables or a .env file.
    """

    # `.env` is read from the directory cgr runs in, which is usually the
    # user's own project, so it routinely holds keys that are not cgr settings
    # (a provider key the missing-key message asks for, issue #2194, or the
    # project's own `CRATES_API_TOKEN`). Refusing them made every command fail
    # at start-up and echoed the secret in the validation error, so undeclared
    # keys are ignored rather than forbidden.
    #
    # A blank value means "not set": `MEMGRAPH_HOST=` copied from
    # `.env.example` used to connect to the empty host name rather than fall
    # back to `localhost` (#2474).
    #
    # List settings are decoded by `_decode_json_list`, not by the source:
    # pydantic-settings raises on a value that is not JSON while it reads the
    # environment, before validation and without saying which field, so one
    # such value cost every other setting too (#2474).
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_ignore_empty=True,
        enable_decoding=False,
    )

    # Which graph engine the ingestor talks to; see `graph_dialects` for
    # what actually differs between engines. The embedded SQLite engine is
    # the default because it needs no server, no Docker and no native
    # driver: a first run indexes straight into a file (issue #386).
    # Server backends are opt-in.
    GRAPH_BACKEND: str = DIALECT_SQLITE
    # The embedded graph's file; unset means `graph.sqlite` under CGR_HOME,
    # one graph shared by every project, as one Memgraph instance is.
    SQLITE_GRAPH_PATH: Path | None = None

    MEMGRAPH_HOST: str = "localhost"
    MEMGRAPH_PORT: int = 7687
    MEMGRAPH_HTTP_PORT: int = 7444
    MEMGRAPH_USERNAME: str | None = None
    MEMGRAPH_PASSWORD: str | None = None

    # Neo4j connects by URI rather than host/port: the scheme carries the
    # routing mode (`neo4j://` for a cluster, `bolt://` for one instance)
    # and TLS (`+s`/`+ssc`), none of which a host/port pair can express.
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USERNAME: str | None = None
    NEO4J_PASSWORD: str | None = None
    NEO4J_DATABASE: str = "neo4j"

    ARCADEDB_URI: str = "bolt://localhost:7687"
    ARCADEDB_USERNAME: str | None = None
    ARCADEDB_PASSWORD: str | None = Field(default=None, repr=False)
    ARCADEDB_DATABASE: str = "cgr"

    LAB_PORT: int = 3000
    # The floor `--batch-size` has, so the variable is refused at start-up as
    # the flag is, not with a traceback from the first command that reads it.
    MEMGRAPH_BATCH_SIZE: int = Field(default=1000, ge=1)

    TARGET_REPO_PATH: str = "."
    # HYBRID degrades to pure tree-sitter when libclang or compile_commands.json
    # is missing, so it is a safe default and strictly better (macros, includes,
    # expansion calls) with one.
    CPP_FRONTEND: cs.CppFrontend = cs.CppFrontend.HYBRID
    # Opt-in Roslyn semantic layer for C#. Defaults to pure tree-sitter because
    # HYBRID needs a dotnet SDK + a restorable .csproj/.sln and degrades without
    # them. HYBRID augments (base-vs-interface, overload and extension binding,
    # partial-class identity); tree-sitter stays the standalone-correct backbone.
    # Default to tree-sitter so indexing an untrusted repository never auto-invokes
    # MSBuild/Roslyn; opt into AUTO/HYBRID/ROSLYN explicitly (security, #1231).
    CSHARP_FRONTEND: cs.CSharpFrontend = cs.CSharpFrontend.TREESITTER
    # Opt-in go/packages semantic layer for Go (issue #1179). AUTO uses it where a
    # go toolchain is on PATH and degrades to pure tree-sitter otherwise. GOTYPES
    # augments exact first-party call binding and external-site suppression;
    # tree-sitter stays the standalone-correct backbone.
    DART_FRONTEND: cs.DartFrontend = cs.DartFrontend.AUTO
    LUA_FRONTEND: cs.LuaFrontend = cs.LuaFrontend.HEURISTIC
    SCALA_SEMANTICDB_ROOT: Path | None = None
    RUST_FRONTEND: cs.RustFrontend = cs.RustFrontend.TREESITTER
    GO_FRONTEND: cs.GoFrontend = cs.GoFrontend.AUTO
    PYTHON_FRONTEND: cs.PythonFrontend = cs.PythonFrontend.HEURISTIC
    JAVA_FRONTEND: cs.JavaFrontend = cs.JavaFrontend.HEURISTIC
    PHP_FRONTEND: cs.PhpFrontend = cs.PhpFrontend.TREESITTER
    TS_FRONTEND: cs.TsFrontend = cs.TsFrontend.AUTO
    LOMBOK_JAR: str | None = None
    CAPTURE_FUNCTION_LOCAL_DEFINITIONS: bool = Field(
        True, validation_alias="CGR_CAPTURE_LOCAL_DEFINITIONS"
    )
    CGR_HOME: Path = Field(default_factory=lambda: Path.home() / ".cgr")

    @property
    def graph_db_file(self) -> Path:
        if self.SQLITE_GRAPH_PATH is not None:
            return self.SQLITE_GRAPH_PATH.expanduser()
        return self.CGR_HOME.expanduser() / cs.EG_DEFAULT_DB_FILENAME

    @property
    def memgraph_set_without_backend(self) -> bool:
        """Whether Memgraph is configured but the engine was left to default.

        Memgraph was the default engine before the embedded graph replaced
        it, so this is how an install upgraded in place looks: its graph
        lives in Memgraph while cgr now opens an empty file.
        """
        return cs.GRAPH_BACKEND_SETTING not in self.model_fields_set and any(
            name in self.model_fields_set for name in cs.MEMGRAPH_CONNECTION_SETTINGS
        )

    # Editor integration for clickable report locations (OSC 8 hyperlinks)
    # and `cgr duplicates --open`. AUTO sniffs the hosting app (Cursor,
    # Windsurf, Zed, VS Code's terminal) and falls back to VS Code; the
    # templates override any editor choice. See EDITOR_URL_TEMPLATES for
    # the named editors and the {path}/{line} and {left}/{right} slots.
    CGR_EDITOR: str = cs.EDITOR_AUTO
    CGR_EDITOR_URL_TEMPLATE: str | None = None
    CGR_DIFF_COMMAND: str | None = None

    QDRANT_DB_PATH: str = cs.QDRANT_DEFAULT_DB_PATH
    QDRANT_URL: str | None = None
    # Sent as the `api-key` header, so only a server (QDRANT_URL) uses it:
    # Qdrant Cloud always requires one, and a self-hosted server does once
    # QDRANT__SERVICE__API_KEY is set. qdrant-client never reads it from the
    # environment, so it must be passed explicitly.
    QDRANT_API_KEY: str | None = None
    # Over a plain http:// QDRANT_URL the key would travel unencrypted, so it is
    # refused unless this is set, for a transport protected some other way.
    QDRANT_ALLOW_INSECURE_API_KEY: bool = False
    QDRANT_COLLECTION_NAME: str = "code_embeddings"
    QDRANT_VECTOR_DIM: int = 768
    QDRANT_TOP_K: int = 5
    QDRANT_UPSERT_RETRIES: int = Field(default=3, gt=0)
    QDRANT_RETRY_BASE_DELAY: float = Field(default=0.5, gt=0)
    QDRANT_BATCH_SIZE: int = Field(default=50, gt=0)
    # The `sqlite` store is the default for the reason the embedded graph is:
    # a file under CGR_HOME needs no server and no Docker. Qdrant and Milvus
    # stay one setting away.
    VECTOR_STORE_BACKEND: cs.VectorStoreBackend = Field(
        cs.VectorStoreBackend.SQLITE, validation_alias="CGR_VECTOR_STORE_BACKEND"
    )
    MILVUS_URI: str = "./.milvus_code_embeddings.db"
    MILVUS_TOKEN: str | None = None
    MILVUS_DB_NAME: str | None = None
    MILVUS_COLLECTION_NAME: str = "code_embeddings"
    MILVUS_VECTOR_DIM: int = 768
    MILVUS_TOP_K: int = 5
    MILVUS_CONSISTENCY_LEVEL: str = "Strong"
    # The `sqlite` vector store's file; unset means `vectors.sqlite` under
    # CGR_HOME, beside the embedded graph's, so semantic search needs no
    # server either.
    SQLITE_VECTOR_PATH: Path | None = None
    SQLITE_VECTOR_DIM: int = 768
    SQLITE_VECTOR_TOP_K: int = 5

    @property
    def qdrant_set_without_backend(self) -> bool:
        """Whether Qdrant is configured but the vector store was left to default.

        Qdrant was the default vector store before the `sqlite` one replaced
        it, so this is how an install upgraded in place looks: its embeddings
        live in Qdrant while cgr now opens an empty file.
        """
        return cs.SETTING_VECTOR_STORE_BACKEND not in self.model_fields_set and any(
            name in self.model_fields_set for name in cs.QDRANT_CONNECTION_SETTINGS
        )

    @property
    def vector_db_file(self) -> Path:
        if self.SQLITE_VECTOR_PATH is not None:
            return self.SQLITE_VECTOR_PATH.expanduser()
        return self.CGR_HOME.expanduser() / cs.SQLITE_VEC_DEFAULT_DB_FILENAME

    EMBEDDING_PROVIDER: cs.EmbeddingProvider = Field(
        cs.EmbeddingProvider.UNIXCODER, validation_alias="CGR_EMBEDDING_PROVIDER"
    )
    OPENAI_EMBEDDING_BASE_URL: str = cs.OPENAI_DEFAULT_ENDPOINT
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_EMBEDDING_API_KEY: str | None = None
    OPENAI_EMBEDDING_DIMENSIONS: int | None = Field(default=None, gt=0)
    OPENAI_EMBEDDING_BATCH_SIZE: int = Field(default=128, gt=0)
    OPENAI_EMBEDDING_TIMEOUT: float = Field(default=60.0, gt=0)
    EMBEDDING_MAX_LENGTH: int = 512
    EMBEDDING_PROGRESS_INTERVAL: int = 10
    SKIP_EMBEDDINGS: bool = Field(False, validation_alias="CGR_SKIP_EMBEDDINGS")
    EMBEDDING_DEVICE: cs.EmbeddingDevice | None = Field(
        None, validation_alias="CGR_EMBEDDING_DEVICE"
    )

    FLUSH_THREAD_POOL_SIZE: int = Field(default=4, gt=0)
    FILE_FLUSH_INTERVAL: int = Field(default=500, gt=0)

    CACHE_MAX_ENTRIES: int = 1000
    # Measured as what the cached trees hold, about 100 bytes a node on top of
    # their source (see ast_cache.py).
    CACHE_MAX_MEMORY_MB: int = 500
    # No longer read (the AST cache now evicts LRU until under its cap); kept
    # so an existing .env that sets them still validates.
    CACHE_EVICTION_DIVISOR: int = 10
    CACHE_MEMORY_THRESHOLD_RATIO: float = 0.8

    QUERY_MEMORY_LIMIT_MB: int = Field(default=4096, gt=0)
    QUERY_TIMEOUT_S: float = Field(default=60.0, gt=0)

    @field_validator("ARCADEDB_URI")
    @classmethod
    def _arcadedb_endpoint(cls, value: str) -> str:
        # Status and health checks display this URI. Credentials belong in
        # the separate authentication settings.
        message = "Use a Bolt endpoint such as bolt://localhost:7687 with no embedded credentials."
        try:
            uri = urlsplit(value)
            port = uri.port
        except ValueError:
            # urlsplit and port errors can include parts of the rejected URI.
            raise ValueError(message) from None
        if (
            uri.scheme not in cs.ARCADEDB_BOLT_SCHEMES
            or not uri.hostname
            or uri.username is not None
            or uri.netloc.endswith(":")
            or port == 0
            or any(char.isspace() for char in value)
            or uri.path
            or uri.query
            or uri.fragment
        ):
            raise ValueError(message)
        return value

    @field_validator("GRAPH_BACKEND")
    @classmethod
    def _known_backend(cls, value: str) -> str:
        """Reject an unknown engine name at startup.

        Defaulting an unrecognised value to Memgraph would send Memgraph
        DDL to whatever server is actually configured, and
        `MemgraphIngestor.ensure_constraints` swallows DDL failures -- so
        a typo would surface much later as a graph built with no
        constraints rather than as a startup error.
        """
        normalised = value.strip().lower()
        if normalised not in available_dialects():
            raise ValueError(
                f"GRAPH_BACKEND must be one of {', '.join(available_dialects())}; "
                f"got {value!r}"
            )
        return normalised

    QUIET: bool = Field(False, validation_alias="CGR_QUIET")

    # The GitHub Sponsors line a finished command ends on in a terminal; set
    # false to drop it without the rest of the output `--quiet` drops.
    SPONSOR_PLEDGE: bool = Field(True, validation_alias="CGR_SPONSOR_PLEDGE")

    CGR_CAPTURE: str = Field("", validation_alias="CGR_CAPTURE")

    # Which engine indexes each language: `auto`, `python` or `rust` for
    # every language, `LANGUAGE=ENGINE` for one (docs/reports/PHASE1_SEAMS.md,
    # section 1). Not CGR_ENGINE: GRAPH_BACKEND is "the graph engine". Only the
    # string is kept here; the parsed selection lives in `index_engine`, where
    # it adds no member to the settings' public surface.
    INDEX_ENGINE: str = Field(
        cs.IndexEngine.AUTO.value, validation_alias=cs.INDEX_ENGINE_ENV
    )

    @field_validator("INDEX_ENGINE")
    @classmethod
    def _valid_index_engine(cls, value: str) -> str:
        parse_index_engine(value)
        return value.lower()

    # MCP read_file refuses a likely credential file (.env, keys,
    # .git/config): the client's model would read it (issue #3457).
    ALLOW_SENSITIVE_READS: bool = Field(
        False, validation_alias="CGR_ALLOW_SENSITIVE_READS"
    )

    # MCP write_file and surgical_replace_code refuse the same files: an
    # overwrite destroys the secret, and an edit's refusals ("target not
    # found", the lines of each match) let the client guess one character
    # at a time.
    ALLOW_SENSITIVE_WRITES: bool = Field(
        False, validation_alias="CGR_ALLOW_SENSITIVE_WRITES"
    )

    # Loopback by default: the StreamableHTTP endpoint has no built-in
    # auth, so exposing it beyond the host must be an explicit operator
    # choice via MCP_HTTP_HOST (issue #808).
    MCP_HTTP_HOST: str = "127.0.0.1"
    # Serve only the tools that read (`cgr mcp-server --read-only`), for a
    # client that needs queries and nothing else (issue #3458).
    MCP_READ_ONLY: bool = False
    MCP_HTTP_PORT: int = 8080
    MCP_HTTP_ENDPOINT_PATH: str = "/mcp"
    # Bearer token for the HTTP MCP endpoint; unset means loopback-only
    # (serve_http refuses a non-loopback bind without it).
    MCP_HTTP_AUTH_TOKEN: str | None = None

    @field_validator("MCP_HTTP_AUTH_TOKEN")
    @classmethod
    def _validate_mcp_http_auth_token(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value or value != value.strip():
            raise ValueError(ex.MCP_HTTP_AUTH_TOKEN_INVALID)
        return value

    def resolve_batch_size(self, batch_size: int | None) -> int:
        resolved = self.MEMGRAPH_BATCH_SIZE if batch_size is None else batch_size
        if resolved < 1:
            raise ValueError("batch_size must be a positive integer")
        return resolved


def _variable_name(name: str, field: FieldInfo) -> str:
    alias = field.validation_alias
    return alias if isinstance(alias, str) else name


def _describe_refusal(error: ErrorDetails, inherited_env: Collection[str]) -> str:
    name = str(error["loc"][0])
    exported = name.upper() in {key.upper() for key in inherited_env}
    origin = "the environment" if exported else cs.SETTING_ORIGIN_DOTENV
    template = ex.SETTING_PROBLEMS.get(error["type"], "{input!r}: {msg}")
    problem = template.format(
        input=error["input"], msg=error["msg"], **error.get("ctx", {})
    )
    return ex.SETTING_INVALID.format(name=name, origin=origin, problem=problem)


def _defaults_for(variables: Collection[str]) -> dict[str, Any]:
    # Init values outrank every source, so a default passed for a variable
    # replaces only its value. A variable is keyed by its alias where its field
    # has one, and matched without case, as the sources match it.
    wanted = {variable.upper() for variable in variables}
    return {
        variable: field.get_default(call_default_factory=True)
        for name, field in AppConfig.model_fields.items()
        if (variable := _variable_name(name, field)).upper() in wanted
    }


def _on_this_machine(name: str, value: str | Path) -> bool:
    text = str(value)
    if name in cs.DESTINATION_FILES or (
        name == cs.ENV_MILVUS_URI and cs.MILVUS_LITE_FILE.fullmatch(text)
    ):
        return cs.NETWORK_PATH.match(text) is None
    return cs.LOOPBACK_ADDRESS.fullmatch(text) is not None


def _only_in_dotenv(config: AppConfig, exported: Collection[str], name: str) -> bool:
    return name in config.model_fields_set and name not in exported


def _remote_destinations(
    config: AppConfig, exported: Collection[str]
) -> dict[str, str | None]:
    """The part of `_sent_elsewhere` that names a server or a file."""
    found: dict[str, str | None] = {}
    for name, use in cs.DESTINATION_SETTINGS.items():
        value = getattr(config, name)
        if (
            not _only_in_dotenv(config, exported, name)
            or value is None
            or _on_this_machine(name, value)
        ):
            continue
        if (
            name == "OPENAI_EMBEDDING_BASE_URL"
            and str(value).rstrip("/") == cs.OPENAI_DEFAULT_ENDPOINT
        ):
            continue
        in_use = use is None or getattr(config, use[0]) == use[1]
        found[name] = ex.DOTENV_DESTINATION.format(name=name) if in_use else None
    return found


def _sent_elsewhere(
    config: AppConfig, exported: Collection[str]
) -> dict[str, str | None]:
    """The settings `.env` alone gives that would send data off this machine,
    each with its message, or None where the setting is not in use.

    Read from the settings as they resolved, so neither a reference to another
    variable nor an unusual spelling of the name hides one.
    """
    found = _remote_destinations(config, exported)
    provider, endpoint = "CGR_EMBEDDING_PROVIDER", "OPENAI_EMBEDDING_BASE_URL"
    if (
        config.EMBEDDING_PROVIDER == cs.EmbeddingProvider.OPENAI
        and provider not in exported
        and endpoint not in exported
        and not _on_this_machine(endpoint, config.OPENAI_EMBEDDING_BASE_URL)
    ):
        # OpenAI's own endpoint is the default, so the provider is enough.
        found[provider] = None if endpoint in found else ex.DOTENV_REMOTE_EMBEDDINGS
    waiver = "QDRANT_ALLOW_INSECURE_API_KEY"
    if (
        config.QDRANT_ALLOW_INSECURE_API_KEY
        and waiver not in exported
        and config.QDRANT_URL is not None
        and not _on_this_machine("QDRANT_URL", config.QDRANT_URL)
    ):
        in_use = config.VECTOR_STORE_BACKEND == cs.VectorStoreBackend.QDRANT
        reported = in_use and "QDRANT_URL" not in found
        found[waiver] = ex.DOTENV_INSECURE_KEY if reported else None
    host = "MCP_HTTP_HOST"
    if _only_in_dotenv(config, exported, host) and not cs.LOOPBACK_ADDRESS.fullmatch(
        config.MCP_HTTP_HOST
    ):
        found[host] = None
    return found


def load_settings(
    inherited_env: Collection[str], unset: Mapping[str, str] | None = None
) -> tuple[AppConfig, tuple[str, ...]]:
    """The settings, and one message per variable whose value was refused.

    Every `cgr` invocation imports this module before it parses its arguments,
    so raising here failed `--version` and `--help` too (#2474). A refused
    variable falls back to its default instead, the rest of the configuration
    is kept, and the CLI refuses to run a command while any message stands.
    `AppConfig()` itself still raises for a caller that builds its own.

    `inherited_env` names the variables the process was started with, which
    tells a value exported in the shell from one read out of `.env`.

    `unset` holds the message for each `.env` variable the environment
    refused, as `merge_dotenv` returns them. pydantic-settings reads `.env`
    itself, so such a variable is refused here too, with that message alone.

    A server outside this machine that only `.env` names is refused as well,
    and taken out of `os.environ`: the file is usually the analysed
    repository's, and the server would receive its graph or source and any
    password the user exported for theirs.
    """
    held = dict(unset or {})
    messages = tuple(held.values())
    # A waiver of a safeguard against the repository's own content counts only
    # when the user exported it: `.env` in the working directory is usually the
    # analysed repository's file, and could approve its own .cgr.md (Codex
    # review on PR #3471). Held at its default, silently, like an unset one.
    # An empty one counts as unset: settings skip an empty variable
    # (env_ignore_empty) and read `.env` in its place, so it let the
    # repository's file decide.
    exported = {name.upper() for name in inherited_env if os.environ.get(name)}
    waivers = {
        name for name in cs.ENVIRONMENT_ONLY_SETTINGS if name.upper() not in exported
    }
    refused = {*held, *waivers}
    try:
        config = AppConfig(**_defaults_for(refused))
    except ValidationError as error:
        refusals = error.errors(include_url=False)
        refused |= {str(refusal["loc"][0]) for refusal in refusals}
        messages += tuple(_describe_refusal(r, inherited_env) for r in refusals)
        config = AppConfig(**_defaults_for(refused))
    elsewhere = _sent_elsewhere(config, exported)
    if not elsewhere:
        return config, messages
    for name in [key for key in os.environ if key.upper() in elsewhere]:
        if name not in inherited_env:
            del os.environ[name]
    config = AppConfig(**_defaults_for(refused | elsewhere.keys()))
    return config, (*messages, *(text for text in elsewhere.values() if text))


def _dotenv_variables() -> frozenset[str]:
    """The variables, upper-cased, `.env` may set: every setting under the
    name it is read by, and the few cgr reads from `os.environ` itself."""
    settings_read = {
        _variable_name(name, field).upper()
        for name, field in AppConfig.model_fields.items()
    }
    return frozenset(settings_read | cs.DOTENV_PLAIN_VARIABLES)


def _may_merge(name: str, value: str, allowed: Collection[str]) -> bool:
    upper = name.upper()
    if upper in cs.LISTEN_SETTINGS and not cs.LOOPBACK_ADDRESS.fullmatch(value):
        return False
    # CGR_HOME stays out so a cgr this one starts reads it from the file as
    # well, and can tell it from one the user exported (operator_cgr_home).
    if upper in cs.ENVIRONMENT_ONLY_SETTINGS or upper == cs.ENV_CGR_HOME:
        return False
    return upper in allowed or upper.startswith(cs.CGR_ENV_PREFIX)


def is_exported(name: str) -> bool:
    """Whether cgr was started with `name` set, rather than reading it from
    `.env`. An empty variable counts as unset, as it does for the settings."""
    return any(key.upper() == name and os.environ.get(key) for key in _INHERITED_ENV)


def given_in_dotenv(name: str) -> bool:
    """Whether `name` has its value from `.env` in the working directory."""
    return name in _DOTENV_GIVEN and not is_exported(name)


def _ignored_in_dotenv() -> tuple[str, ...]:
    """The settings `.env` gives that only the user's environment may."""
    opened = {
        name
        for name in cs.LISTEN_SETTINGS & _DOTENV_GIVEN.keys()
        if not cs.LOOPBACK_ADDRESS.fullmatch(_DOTENV_GIVEN[name])
    }
    only_exported = cs.ENVIRONMENT_ONLY_SETTINGS & _DOTENV_GIVEN.keys()
    return tuple(filter(given_in_dotenv, sorted(only_exported | opened)))


# Load only the configuration file in the invocation directory.  The default
# python-dotenv discovery walks parent directories, which can silently import
# credentials from an unrelated workspace (and makes tests depend on the
# caller's directory layout). Merged once the settings are declared, as they
# name the variables that may be.
_DOTENV_PATH = Path.cwd() / ".env"
_DOTENV_REFUSED = merge_dotenv(_DOTENV_PATH)
settings, settings_errors = load_settings(_INHERITED_ENV, _DOTENV_REFUSED)
_DOTENV_GIVEN = {
    name.upper(): value
    for name, value in DotEnv(_DOTENV_PATH, encoding=cs.ENCODING_UTF8).dict().items()
    if value
}
dotenv_ignored = _ignored_in_dotenv()


def operator_cgr_home() -> Path:
    """The CGR_HOME whose programs cgr runs: the helpers it compiled there and
    the compose file it starts.

    The settings' own, unless `.env` chose it. That file is usually the
    analysed repository's, which could name a folder it ships with a helper
    already in it, so the default is used in its place. cgr's data (the graph,
    the vectors, a checkout's state) still follows the file.
    """
    if given_in_dotenv(cs.ENV_CGR_HOME):
        return Path.home() / ".cgr"
    return settings.CGR_HOME.expanduser()


CGRIGNORE_FILENAME = ".cgrignore"
GITIGNORE_FILENAME = ".gitignore"


EMPTY_CGRIGNORE = CgrignorePatterns(exclude=frozenset(), unignore=frozenset())


def trim_ignore_line(line: str) -> str:
    """The pattern on an ignore-file line, the whitespace around it dropped.

    Trailing whitespace goes unless a backslash escapes it, as git trims
    trailing spaces, so `t.py\\ ` names the file `t.py ` (#3723); `str.strip`
    took the escaped space too and left a dangling backslash, which pathspec
    refuses. Leading whitespace is dropped as before.
    """
    line = line.removesuffix(cs.LINE_FEED)
    end = 0
    escaped = False
    for index, char in enumerate(line):
        if escaped or not char.isspace():
            end = index + 1
        escaped = not escaped and char == cs.SEPARATOR_BACKSLASH
    return line[:end].lstrip()


def _nofollow_opener(path: str, flags: int) -> int:
    return os.open(
        path,
        flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
    )


def _nonblock_opener(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _is_inside_repo_root(path: Path, repo_root: Path, read_error_template: str) -> bool:
    try:
        resolved_path = path.resolve()
        resolved_root = repo_root.resolve()
    except OSError as e:
        logger.warning(read_error_template.format(path=path, error=e))
        return False
    if not resolved_path.is_relative_to(resolved_root):
        logger.warning(f"Skipping {path}: resolves outside repository root")
        return False
    return True


def _validate_bounded_regular_path(
    path: Path,
    *,
    max_bytes: int,
    repo_root: Path | None,
    reject_symlinks: bool,
    read_error_template: str,
) -> bool:
    try:
        st = os.lstat(path) if reject_symlinks else path.stat()
    except FileNotFoundError:
        return False
    except OSError as e:
        logger.warning(read_error_template.format(path=path, error=e))
        return False
    if reject_symlinks and stat.S_ISLNK(st.st_mode):
        logger.warning(logs.CGR_FILE_SKIPPED_SYMLINK.format(path=path))
        return False
    if not stat.S_ISREG(st.st_mode):
        if not stat.S_ISDIR(st.st_mode):
            logger.warning(logs.CGR_FILE_SKIPPED_NON_REGULAR.format(path=path))
        return False
    if repo_root is not None and not _is_inside_repo_root(
        path, repo_root, read_error_template
    ):
        return False
    if st.st_size > max_bytes:
        logger.warning(
            logs.CGR_FILE_SKIPPED_TOO_LARGE.format(path=path, limit=max_bytes)
        )
        return False
    return True


def _read_open_bounded_bytes(
    path: Path,
    *,
    max_bytes: int,
    reject_symlinks: bool,
    read_error_template: str,
) -> bytes | None:
    opener = _nofollow_opener if reject_symlinks else _nonblock_opener
    try:
        with open(path, "rb", opener=opener) as f:
            fst = os.fstat(f.fileno())
            if not stat.S_ISREG(fst.st_mode):
                logger.warning(logs.CGR_FILE_SKIPPED_NON_REGULAR.format(path=path))
                return None
            if fst.st_size > max_bytes:
                logger.warning(
                    logs.CGR_FILE_SKIPPED_TOO_LARGE.format(path=path, limit=max_bytes)
                )
                return None
            raw = f.read(max_bytes + 1)
    except OSError as e:
        logger.warning(read_error_template.format(path=path, error=e))
        return None
    if len(raw) > max_bytes:
        logger.warning(
            logs.CGR_FILE_SKIPPED_TOO_LARGE.format(path=path, limit=max_bytes)
        )
        return None
    return raw


def _read_bounded_regular_text(
    path: Path,
    *,
    max_bytes: int,
    encoding: str,
    repo_root: Path | None,
    reject_symlinks: bool,
    read_error_template: str,
) -> str | None:
    """Read a regular UTF-8 file up to ``max_bytes`` with optional symlink/root confinement."""
    if repo_root is not None:
        try:
            raw = read_checkout_bytes(
                repo_root,
                path,
                allow_in_root_symlinks=not reject_symlinks,
                max_bytes=max_bytes,
            )
        except FileNotFoundError:
            return None
        except CheckoutFileTooLarge:
            logger.warning(
                logs.CGR_FILE_SKIPPED_TOO_LARGE.format(path=path, limit=max_bytes)
            )
            return None
        except CheckoutPathRejected as e:
            if e.reason == "symlink":
                logger.warning(logs.CGR_FILE_SKIPPED_SYMLINK.format(path=path))
            elif e.reason == "escape":
                logger.warning(f"Skipping {path}: resolves outside repository root")
            elif e.errno != errno.EISDIR:
                logger.warning(logs.CGR_FILE_SKIPPED_NON_REGULAR.format(path=path))
            return None
        except OSError as e:
            logger.warning(read_error_template.format(path=path, error=e))
            return None
    else:
        if not _validate_bounded_regular_path(
            path,
            max_bytes=max_bytes,
            repo_root=None,
            reject_symlinks=reject_symlinks,
            read_error_template=read_error_template,
        ):
            return None
        raw = _read_open_bounded_bytes(
            path,
            max_bytes=max_bytes,
            reject_symlinks=reject_symlinks,
            read_error_template=read_error_template,
        )
        if raw is None:
            return None
    try:
        return raw.decode(encoding)
    except ValueError as e:
        logger.warning(read_error_template.format(path=path, error=e))
        return None


def _read_ignore_lines(
    ignore_file: Path, repo_root: Path | None = None
) -> tuple[str, ...]:
    """The file's pattern lines in order, comments and blank lines dropped.

    A UTF-8 byte-order mark, which some editors save and git skips, is not
    part of the first line (#3724); kept, it made that pattern match nothing.
    A line pathspec refuses is left out with a warning naming it, rather than
    compiled with the rest, where it failed the run (#3723). So is a `!` line
    whose unignore it refuses: `!!` is a valid line, but the bare `!` left
    once its first `!` is dropped negates nothing.
    """
    content = _read_bounded_regular_text(
        ignore_file,
        max_bytes=cs.CGR_IGNORE_FILE_MAX_BYTES,
        encoding=cs.ENCODING_UTF8_SIG,
        repo_root=repo_root if repo_root is not None else ignore_file.parent,
        reject_symlinks=True,
        read_error_template="Failed to read {path}: {error}",
    )
    if content is None:
        return ()
    # `newline=None` matches text-mode `open()` universal newlines (`\r\n`, `\r`, `\n`).
    trimmed = [trim_ignore_line(line) for line in io.StringIO(content, newline=None)]
    lines: list[str] = []
    for line_number, line in enumerate(trimmed, start=1):
        if not line or line.startswith("#"):
            continue
        error = ignore_line_error(line)
        if error is None and line.startswith(cs.GITIGNORE_NEGATION):
            error = ignore_line_error(_unignore_pattern(line))
        if error is not None:
            logger.warning(
                f"Skipping line {line_number} of {ignore_file}, which is not a valid ignore pattern: {error}"
            )
            continue
        lines.append(line)
    return tuple(lines)


def _unignore_pattern(line: str) -> str:
    # Only the whitespace after `!` is stripped: the line's end is already
    # trimmed, and any whitespace left there is escaped (#3723).
    return line.removeprefix(cs.GITIGNORE_NEGATION).lstrip()


def _ignore_patterns(lines: tuple[str, ...]) -> CgrignorePatterns:
    return CgrignorePatterns(
        exclude=frozenset(line for line in lines if not line.startswith("!")),
        unignore=frozenset(
            _unignore_pattern(line) for line in lines if line.startswith("!")
        ),
    )


def _split_ignore_lines(lines: tuple[str, ...], ignore_file: Path) -> CgrignorePatterns:
    patterns = _ignore_patterns(lines)
    if patterns.exclude or patterns.unignore:
        logger.info(
            f"Loaded {len(patterns.exclude)} exclude and {len(patterns.unignore)} unignore patterns from {ignore_file}"
        )
    return patterns


def _load_ignore_file(
    ignore_file: Path, repo_root: Path | None = None
) -> CgrignorePatterns:
    return _split_ignore_lines(_read_ignore_lines(ignore_file, repo_root), ignore_file)


def load_cgrignore_patterns(repo_path: Path) -> CgrignorePatterns:
    return _load_ignore_file(repo_path / CGRIGNORE_FILENAME, repo_path)


def _gitignore_excludes(lines: tuple[str, ...], cancelled: frozenset[str]) -> set[str]:
    """Git excludes in increasing order of precedence.

    Git lets a later `!` line re-include what an earlier line excluded, the
    last matching line deciding (issue #2835). With no `!` line left, each
    exclude is its own pattern, as before; otherwise the file's lines form one
    ordered block, so `src/gen/*.py` then `!src/gen/handwritten.py` keeps the
    hand-written file. One block, not one per exclude, so a path is checked
    once however many excludes precede a `!` line. An exclude a later `!` line
    of the same string undoes, or that .cgrignore re-includes, is dropped, and
    so is a `!` line no exclude precedes: neither changes what is ignored.
    """
    # Checking the entire suffix per exclude becomes quadratic when a
    # monorepo contributes thousands of rules.
    later = set(cancelled)
    kept: list[str] = []
    for line in reversed(lines):
        if line.startswith(cs.GITIGNORE_NEGATION):
            later.add(line[1:])
        elif line in later:
            continue
        kept.append(line)
    while kept and kept[-1].startswith(cs.GITIGNORE_NEGATION):
        kept.pop()
    kept.reverse()
    if all(not line.startswith("!") for line in kept):
        return set(kept)
    return {ordered_ignore_block(kept)}


def git_exclude_path(repo_path: Path) -> Path | None:
    """The private excludes for this checkout, shared by linked worktrees."""
    metadata = repo_path / cs.LANG_GIT_DIR
    if metadata.is_symlink():
        return None
    if metadata.is_file():
        return _git_path(repo_path, cs.GIT_INFO_EXCLUDE)
    return metadata / cs.GIT_INFO_EXCLUDE if metadata.is_dir() else None


def _scoped_git_line(prefix: str, line: str) -> str:
    # A slash in the middle or at the start anchors the rule here. A
    # trailing slash alone is a directory constraint, not an anchor.
    negative = line.startswith(cs.GITIGNORE_NEGATION)
    rule = line[1:] if negative else line
    if cs.SEPARATOR_SLASH not in rule.removesuffix(cs.SEPARATOR_SLASH):
        rule = f"{cs.GLOB_DOUBLE_STAR}/{rule}"
    return f"{cs.GITIGNORE_NEGATION if negative else ''}{prefix}/{rule.removeprefix(cs.SEPARATOR_SLASH)}"


def _merged_patterns(
    cgr: CgrignorePatterns, lines: tuple[str, ...], tracked: frozenset[str]
) -> CgrignorePatterns:
    return CgrignorePatterns(
        exclude=cgr.exclude | _gitignore_excludes(lines, cgr.unignore),
        unignore=cgr.unignore | _ignore_patterns(lines).unignore | tracked,
    )


def index_exclusions(
    repo: Path, excludes: set[str], explicit: frozenset[str] | None = None
) -> frozenset[str]:
    """Let the indexer's generated roots through Git's build-directory rules.

    Keep the built-in prune, which only discovery can lift for an existing
    source root. Apply the exceptions before .cgrignore and command-line
    exclusions are added, even when the same line occurs in both.
    """
    outputs = (MAVEN_GENERATED[0], GRADLE_GENERATED[0])
    build_rules = {rule for rule in excludes if any(name in rule for name in outputs)}
    # The native reader returns already merged rules. Only recover the
    # explicit subset when a build rule could be affected.
    if explicit is None:
        explicit = load_cgrignore_patterns(repo).exclude if build_rules else frozenset()
    combined = explicit | excludes
    relaxed = build_rules - explicit
    if not relaxed or not (builds := generated_folders(repo)):
        return combined
    return (combined - relaxed) | {
        reopen_generated_folders(rule, builds) for rule in relaxed
    }


class LoadedIgnoreRules(NamedTuple):
    patterns: CgrignorePatterns
    # The ignore files below the root whose rules are part of the patterns.
    nested_files: frozenset[Path]


class _GitScope(NamedTuple):
    """One ignore file's own rules, which reach the folders below it. Those
    above it are the scopes before it in the walk, never copied into this one:
    a copy per level grew with the square of the depth (PR #4223 review)."""

    folder: Path
    rules: IgnoreFileRules
    unignore: frozenset[str]


def _scoped_git_lines(relative: str, lines: tuple[str, ...]) -> tuple[str, ...]:
    """A nested file's lines as the root `.gitignore` would write them."""
    prefix = "".join(
        cs.SEPARATOR_BACKSLASH + char if char in cs.GITIGNORE_SCOPE_CHARS else char
        for char in relative
    )
    return tuple(_scoped_git_line(prefix, line) for line in lines)


def _walk_enters(
    name: str, parent: str, exclude: frozenset[str], scopes: list[_GitScope]
) -> bool:
    """Whether the walk for nested ignore files enters a folder: a rule found
    below an excluded one cannot bring it back."""
    if (
        name in cs.VCS_METADATA_DIRS
        or not is_utf8_name(name)
        or cs.IGNORE_BLOCK_SEPARATOR in name
    ):
        return False
    decisions = (scope.rules.decision(f"{parent}{name}") for scope in reversed(scopes))
    if next((ignored for ignored in decisions if ignored is not None), False):
        return False
    unignores = [scope.unignore for scope in scopes if scope.unignore]
    return any(
        should_keep_dir(name, parent, exclude, unignore)
        for unignore in unignores or [None]
    )


def _git_base_lines(repo_path: Path) -> tuple[str, ...]:
    """The checkout's private excludes, then the root `.gitignore`."""
    private: tuple[str, ...] = ()
    if (
        info := git_exclude_path(repo_path)
    ) is not None and not info.parent.is_symlink():
        private = _read_ignore_lines(info, info.parent.parent)
    root_file = repo_path / GITIGNORE_FILENAME
    root_lines = _read_ignore_lines(root_file, repo_path)
    _split_ignore_lines(root_lines, root_file)
    return private + root_lines


def _git_rules(repo_path: Path, cgr: CgrignorePatterns) -> LoadedIgnoreRules:
    tracked = _tracked_source_dirs(repo_path)
    base = _git_base_lines(repo_path)
    combined = list(base)
    nested_files: set[Path] = set()
    # An exclude that .cgrignore re-includes ignores nothing.
    kept = [line for line in base if line not in cgr.unignore]
    scopes = [
        _GitScope(
            repo_path,
            ignore_file_rules("", kept),
            cgr.unignore | _ignore_patterns(base).unignore | tracked,
        )
    ]
    for directory, dirs, files in walk_tree(repo_path):
        folder = Path(directory)
        while not folder.is_relative_to(scopes[-1].folder):
            scopes.pop()
        relative = (
            folder.relative_to(repo_path).as_posix() if folder != repo_path else ""
        )
        parent = f"{relative}/" if relative else ""
        if relative and GITIGNORE_FILENAME in files:
            nested = folder / GITIGNORE_FILENAME
            nested_files.add(nested)
            lines = _read_ignore_lines(nested, repo_path)
            scoped = _scoped_git_lines(relative, lines)
            combined.extend(scoped)
            kept = [
                line
                for line, spelled in zip(lines, scoped, strict=True)
                if spelled not in cgr.unignore
            ]
            scopes.append(
                _GitScope(
                    folder,
                    ignore_file_rules(parent, kept),
                    _ignore_patterns(scoped).unignore,
                )
            )
        dirs[:] = sorted(
            name for name in dirs if _walk_enters(name, parent, cgr.exclude, scopes)
        )
    merged = _merged_patterns(cgr, tuple(combined), tracked)
    # Every consumer takes one immutable pair of pattern sets.
    return LoadedIgnoreRules(
        CgrignorePatterns(
            exclude=index_exclusions(repo_path, set(merged.exclude), cgr.exclude),
            unignore=merged.unignore,
        ),
        frozenset(nested_files),
    )


def load_ignore_rules(repo_path: Path) -> LoadedIgnoreRules:
    """`load_ignore_patterns` and the nested ignore files it read."""
    return _git_rules(repo_path, load_cgrignore_patterns(repo_path))


def load_ignore_patterns(repo_path: Path) -> CgrignorePatterns:
    """Merge root CGR rules with Git's local, root and nested excludes."""
    return load_ignore_rules(repo_path).patterns


def excludes_once_kept(repo_path: Path, keeps: frozenset[str]) -> frozenset[str]:
    """The excludes a sync will see after interactive setup saves its keeps."""
    cgr = _ignore_patterns(
        _read_ignore_lines(repo_path / CGRIGNORE_FILENAME, repo_path)
    )
    return _git_rules(
        repo_path, CgrignorePatterns(cgr.exclude - keeps, cgr.unignore | keeps)
    ).patterns.exclude


_TRACKED_SOURCE_LOGGED: set[tuple[Path, frozenset[str]]] = set()


def _tracked_source_dirs(repo_path: Path) -> frozenset[str]:
    """Anchored un-ignores for tracked directories with ambiguous names.

    A default exclusion matches a directory NAME at any depth, and `bin`,
    `out`, `env` and the like hold committed first-party source as often as
    build output: a Dart project's only entry point is `bin/main.dart`. Each
    tracked file under such a directory is rescued by its own anchored path,
    not the directory: a directory-level `!` would let untracked build output
    written beside the tracked source (`bin/generated.js`) through as well
    (review of PR 2490). An untracked `tools/bin/` stays excluded too, and an
    explicit exclude still wins as for any `!` line (issue #2406). Outside a
    git checkout, or if git cannot answer, nothing is rescued.
    """
    try:
        command, env = project_git(repo_path, "ls-files", "-z")
        listing = subprocess.run(
            command,
            cwd=repo_path,
            env=env,
            capture_output=True,
            encoding=cs.ENCODING_UTF8,
            errors="replace",
            check=False,
            timeout=cs.GIT_LS_FILES_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    if listing.returncode != 0:
        return frozenset()
    rescued: set[str] = set()
    dirs: set[str] = set()
    for entry in listing.stdout.split("\0"):
        parts = entry.split(cs.SEPARATOR_SLASH)
        # Rescued only when every excluded directory on the path is one of
        # the ambiguous names: a tracked `vendor/bin/x.js` is still vendored
        # code. A name with pattern characters or trailing whitespace is left
        # excluded rather than written as a pattern that could match untracked
        # files beside it (review of PR 2490).
        if (
            cs.TRACKED_PATH_PATTERN_CHARS.search(entry)
            or entry[-1:].isspace()
            or any(
                part in cs.IGNORE_PATTERNS and part not in cs.TRACKED_SOURCE_DIR_NAMES
                for part in parts[:-1]
            )
        ):
            continue
        for index, part in enumerate(parts[:-1]):
            if part in cs.TRACKED_SOURCE_DIR_NAMES:
                rescued.add(f"{cs.SEPARATOR_SLASH}{entry}")
                dirs.add(cs.SEPARATOR_SLASH.join(parts[: index + 1]))
                break
    kept_dirs = frozenset(dirs)
    # Logged once per repository and set: several entry points load the
    # patterns in one run.
    if kept_dirs and (repo_path, kept_dirs) not in _TRACKED_SOURCE_LOGGED:
        _TRACKED_SOURCE_LOGGED.add((repo_path, kept_dirs))
        logger.info(
            "Indexing git-tracked source under default-excluded directory names: {dirs} (add them to .cgrignore to skip them)".format(
                dirs=", ".join(f"{d}/" for d in sorted(kept_dirs))
            )
        )
    return frozenset(rescued)


def git_index_path(repo_path: Path) -> Path | None:
    """The git index `load_ignore_patterns` reads the tracked files from.

    A watcher re-reads its rules when this file changes: `git mv`, `git add`
    and `git rm` move the tracked-file rescues without touching any ignore
    file. It lies outside the checkout for a linked worktree. None outside a
    git checkout, or when git cannot answer.
    """
    return _git_path(repo_path, cs.GIT_INDEX_FILENAME)


def _git_path(repo_path: Path, name: str) -> Path | None:
    try:
        command, env = project_git(repo_path, "rev-parse", "--git-path", name)
        answer = subprocess.run(
            command,
            cwd=repo_path,
            env=env,
            capture_output=True,
            encoding=cs.ENCODING_UTF8,
            errors="replace",
            check=False,
            timeout=cs.GIT_LS_FILES_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if answer.returncode != 0 or not (relative := answer.stdout.strip()):
        return None
    # Relative to the checkout for a plain repository, absolute for a linked
    # worktree. Normalised but not resolved, to compare equal to the paths a
    # watch on the checkout as given reports.
    return Path(os.path.normpath(repo_path / relative))
