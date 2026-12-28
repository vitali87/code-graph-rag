"""Shared graph and report spellings for message delivery."""

from typing import NamedTuple

from .. import constants as cs

PUBLISH = cs.RelationshipType.PUBLISHES_TO
CONSUME = cs.RelationshipType.CONSUMES_FROM
TOPIC_PREFIX = "resource::TOPIC::"
ASYNC_HOP = "async"
MESSAGE_VIA = "message"
_TAKES, _SENDS = "@", ">"


class MessageVia(NamedTuple):
    """How a delivered message goes on to a resource its handler writes to.

    A broker of tasks delivers a list of arguments. `takes` holds the ways one
    of them can be sent so that it arrives in the parameter that goes on, and
    is empty for a broker that delivers one message. `sends` is the argument
    it is sent on in, when the handler sends another task.
    """

    takes: frozenset[str] = frozenset()
    sends: str = ""

    def __str__(self) -> str:
        takes = _TAKES + ",".join(sorted(self.takes)) if self.takes else ""
        return MESSAGE_VIA + takes + (_SENDS + self.sends if self.sends else "")


def message_via(via: object) -> MessageVia | None:
    """Read back what `MessageVia` writes on an edge, or None for another."""
    if not isinstance(via, str) or not via.startswith(MESSAGE_VIA):
        return None
    route, _, sends = via.removeprefix(MESSAGE_VIA).partition(_SENDS)
    if route and not route.startswith(_TAKES):
        return None
    takes = route.removeprefix(_TAKES)
    return MessageVia(frozenset(filter(None, takes.split(","))), sends)
