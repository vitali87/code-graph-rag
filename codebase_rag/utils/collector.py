"""How often Python's cyclic garbage collector runs while a repository is indexed."""

import gc
from collections.abc import Callable
from functools import wraps

from .. import constants as cs


def collects_less_often[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """`method` with a collection at every `cs.GC_NEW_OBJECTS` new objects.

    The default is 700, a small part of what one file's syntax tree takes. So
    the nodes of a file still being read were taken for long-lived ones, and
    the collector went through every object of the repository again each time
    enough of them had gathered: a second at a time in a large one.

    The setting belongs to the whole process. It is put back when `method`
    ends, and is only ever raised: a caller that turned the collector off or
    made it rarer still keeps that.
    """

    @wraps(method)
    def rarer(*args: P.args, **kwargs: P.kwargs) -> R:
        before = gc.get_threshold()
        if not 0 < before[0] < cs.GC_NEW_OBJECTS:
            return method(*args, **kwargs)
        gc.set_threshold(cs.GC_NEW_OBJECTS, *before[1:])
        try:
            return method(*args, **kwargs)
        finally:
            gc.set_threshold(*before)

    return rarer
