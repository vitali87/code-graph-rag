"""Jupyter notebook (`.ipynb`) reading (issue #2480)."""

from enum import StrEnum

EXT_IPYNB = ".ipynb"

NB_CELL_TYPE_CODE = "code"
# The one nbformat major version the reader lays out, as its JSON text.
NB_FORMAT_VERSION = b"4"

# The kernel languages whose cells are Python. `language_info.name` is what
# the kernel reported when it last ran; `kernelspec.language` is what the
# notebook was created for. A notebook that declares neither is read as
# Python, the language of Jupyter's default kernel.
NB_PYTHON_LANGUAGES: frozenset[str] = frozenset(
    {"python", "python2", "python3", "ipython", "ipython2", "ipython3"}
)

# Cell magics that run their body as Python in this kernel; every other one
# (`%%bash`, `%%html`, `%%sql`, `%%writefile`, ...) hands the body to
# something else, so its cell is not Python and is skipped whole.
NB_PYTHON_BODY_CELL_MAGICS: frozenset[str] = frozenset(
    {"time", "timeit", "capture", "prun", "debug", "python", "python3"}
)


class NotebookSkip(StrEnum):
    """Why a notebook is kept as a plain `File`."""

    MALFORMED = "not a readable nbformat 4 notebook"
    NOT_PYTHON = "its kernel language is not Python"
