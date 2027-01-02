"""`--preview` on an evaluation: a language on the Rust engine while its port
is under way, before the build lists it (`index_engine.PREVIEW`)."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated

import typer

from codebase_rag import index_engine

from . import constants as ec

Preview = Annotated[str, typer.Option(help=ec.PREVIEW_HELP)]


def use_preview(languages: str) -> None:
    if languages:
        index_engine.PREVIEW = index_engine.parse_preview(languages)


@contextmanager
def no_preview() -> Generator[None]:
    """For what is not graded and must not differ between the engines."""
    previewed, index_engine.PREVIEW = index_engine.PREVIEW, frozenset()
    try:
        yield
    finally:
        index_engine.PREVIEW = previewed
