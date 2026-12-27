"""Loading an embedded Qdrant folder without running what it holds.

qdrant-client keeps an embedded collection's points as pickles and loads each
with `pickle.loads`, which calls whatever a pickle names. The folder sits in
the working directory by default, so it can be one the analysed repository
ships. Only the client's own models are therefore built from it.
"""

from __future__ import annotations

import io
import pickle
from collections.abc import Buffer
from contextlib import suppress
from typing import Any

from pydantic import BaseModel

_POINT_MODELS = "qdrant_client.http.models.models"


class _PointUnpickler(pickle.Unpickler):
    def find_class(self, module_name: str, global_name: str) -> Any:
        if module_name == _POINT_MODELS:
            from qdrant_client.http.models import models

            # Looked up by its whole name in the module: a dotted one would
            # walk from a class to whatever its attributes reach.
            found = vars(models).get(global_name)
            if (
                isinstance(found, type)
                and issubclass(found, BaseModel)
                and found.__module__ == _POINT_MODELS
            ):
                return found
        raise pickle.UnpicklingError(
            f"the folder holds {module_name}.{global_name}, which is no Qdrant point"
        )


class _PointPickle:
    """The `pickle` module, save that `loads` builds nothing but points."""

    @staticmethod
    def loads(data: Buffer) -> Any:
        return _PointUnpickler(io.BytesIO(data)).load()

    def __getattr__(self, name: str) -> Any:
        return getattr(pickle, name)


def load_only_points() -> None:
    """Have qdrant-client read an embedded folder through `_PointUnpickler`."""
    # Not installed, there is no client to open a folder with either.
    with suppress(ImportError):
        from qdrant_client.local import persistence

        setattr(persistence, "pickle", _PointPickle())
