"""Normalize syntax without evaluating client or application code."""

from __future__ import annotations

from dataclasses import dataclass, field

from .facts import Name, Span


def normalized(text: str) -> str:
    return text.replace("_", "").lower()


@dataclass(slots=True)
class Value:
    name: Name = Name()
    items: list[Value] = field(default_factory=list)
    fields: dict[str, Value] = field(default_factory=dict)

    def get(self, *keys: str) -> Value | None:
        for key in keys:
            if normalized(key) in self.fields:
                return self.fields[normalized(key)]
        return None

    def names(self) -> list[Name]:
        return [v.name for v in self.items] if self.items else [self.name]


@dataclass(slots=True)
class Call:
    receiver: str
    method: str
    span: Span
    args: list[Value] = field(default_factory=list)
    kwargs: dict[str, Value] = field(default_factory=dict)
    handler: str = ""

    def arg(self, index: int | None, key: str | None = None) -> Value | None:
        if key and (v := self.kwargs.get(normalized(key))):
            return v
        if index is not None and 0 <= index < len(self.args):
            return self.args[index]
        return None

    def member(self, *keys: str) -> Value | None:
        for key in keys:
            if v := self.kwargs.get(normalized(key)):
                return v
        for arg in self.args:
            if v := arg.get(*keys):
                return v
        return None
