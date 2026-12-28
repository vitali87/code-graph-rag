from __future__ import annotations

from enum import StrEnum

from ... import constants as cs
from ..io_access.constants import PY_HTTP_BODY_KEYWORDS


class FlowKind(StrEnum):
    ARG = "arg"
    RETURN = "return"
    RESOURCE = "resource"
    REQUEST = cs.FLOW_KIND_REQUEST


KEY_VIA = cs.KEY_VIA
KEY_KIND = "kind"
# The function (or module) whose body produced a resource-to-resource flow.
# Both endpoints are shared Resource nodes, so without it the edge has no
# owner a re-parse or a project delete can remove it through (issue #2746).
KEY_SCOPE = "scope"
# External callee summaries used to compose a resource flow, so incremental
# re-parses can preserve flows through unwalked callees.
KEY_THROUGH = "through"

VIA_ARG_FORMAT = "arg:{index}"
VIA_KW_FORMAT = "kw:{name}"
VIA_RETURN = "return"

PY_HTTP_BODY_CHANNELS = frozenset(
    VIA_KW_FORMAT.format(name=name) for name in PY_HTTP_BODY_KEYWORDS
)
FASTAPI_BODY_FACTORIES = frozenset({"fastapi.Body", "fastapi.param_functions.Body"})
