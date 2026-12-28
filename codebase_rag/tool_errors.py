from __future__ import annotations

# Generic error wrapper
ERROR_WRAPPER = "Error: {message}"


class ToolFailure(str):
    """A tool's failure message. An agent reads it as the text it always
    was; the MCP server also reports it with `isError: true`, so a client
    can tell a failed edit from a successful one without parsing prose
    (issue #2650)."""

    __slots__ = ()


def failure(message: str | Exception | None) -> ToolFailure:
    return ToolFailure(ERROR_WRAPPER.format(message=message))


# File operation errors
FILE_NOT_FOUND = "File not found."
FILE_NOT_FOUND_OR_DIR = "File not found or is a directory: {path}"
BINARY_FILE = "File '{path}' is a binary file. Ask the user to attach it inline if they want it analyzed."
UNICODE_DECODE = (
    "File '{path}' could not be read as text. It may be a binary file. "
    "If it is a document (e.g., PDF), ask the user to attach it inline."
)

# Directory errors
DIRECTORY_INVALID = "Error: '{path}' is not a valid directory."
DIRECTORY_EMPTY = "Error: The directory '{path}' is empty."
DIRECTORY_LIST_FAILED = "Error: Could not list contents of '{path}'."
DIRECTORY_PATH_OUTSIDE_ROOT = (
    "Error: '{path}' is outside the project root ({root}). "
    "Use a relative path from the project root, or the full absolute path within it."
)

# Code retrieval errors
CODE_ENTITY_NOT_FOUND = "Entity not found in graph."
CODE_MISSING_LOCATION = "Graph entry is missing location data."
CODE_STALE_PROJECT_ROOT = (
    "Project '{project}' was indexed at '{root}', which no longer exists; "
    "re-index the project to read its source."
)
CODE_CHANGED_SINCE_SYNC = (
    "source left out: {path} has changed since the graph was last synced, so "
    "the recorded lines may hold other code. Re-ingest the file or update the "
    "repository, or read the file itself."
)
CODE_SOURCE_FILE_MISSING = (
    "Source file not found on disk for '{path}' "
    "(checked the stored absolute path and the current project root)."
)

# File writer errors
FILE_WRITER_SECURITY = (
    "Security risk: Attempted to create file outside of project root: {path}"
)
FILE_WRITER_CREATE = "Error creating file {path}: {error}"
# Git runs the commands its config and hooks name (see is_git_internal).
GIT_INTERNAL_WRITE_REFUSED = (
    "Refusing to write {path}: it is inside .git, where git keeps the config "
    "and hooks it runs commands from. Change it with git itself."
)

# Export errors
EXPORT_FAILED = "Failed to export graph: {error}"

# MCP tool errors
MCP_TOOL_RETURNED_NONE = "Tool returned None"
MCP_INVALID_RESPONSE = "Code snippet tool returned an invalid response"
MCP_PATH_NOT_EXISTS = "Target repository path does not exist: {path}"
MCP_PATH_NOT_DIR = "Target repository path is not a directory: {path}"
MCP_ROOT_TOO_BROAD = (
    "The MCP server was started in {path}, which holds your home directory "
    "or is a disk root, and TARGET_REPO_PATH names no project. Serving it "
    "would let the client read and change every file under it. Set "
    "TARGET_REPO_PATH to the project's directory."
)
MCP_PROJECT_NOT_FOUND = (
    "Project '{project_name}' not found. Available projects: {projects}"
)
