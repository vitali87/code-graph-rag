"""Resolve imported constants and task objects against unique source modules."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator

from .facts import File, Name, Site

# The most folders of a path that an import is matched on.
_DEPTH = 32


class Catalog:
    def __init__(self, files: Iterable[File]):
        self.modules: dict[str, list[File]] = defaultdict(list)
        for file in files:
            parts = file.module.split(".")
            for i in range(max(0, len(parts) - _DEPTH), len(parts)):
                self.modules[".".join(parts[i:])].append(file)
        # What a name of a file stands for, once every file has been read.
        self._resolved: dict[tuple[str, str], Name] = {}

    def lookup(self, source: File, name: str) -> tuple[File, str] | None:
        """The file that declares a name used in `source`, and the name there."""
        if name.partition(".")[0] not in source.imports:
            return source, name
        path = source.expand(name)
        parts = path.split(".", _DEPTH + 1)
        for i in range(min(len(parts) - 1, _DEPTH), 0, -1):
            prefix = ".".join(parts[:i])
            symbol = path[len(prefix) + 1 :]
            if prefix == source.module:
                return source, symbol
            matches = self.modules.get(prefix, ())
            if len(matches) == 1:
                return matches[0], symbol
            if matches:
                break
        return None

    def resolve(self, file: File, key: Name) -> Name:
        seen: dict[tuple[str, str], None] = {}
        while key.reference:
            target = self.lookup(file, key.reference)
            if not target:
                key = Name()
                break
            file, name = target
            identity = (file.path, name)
            if identity in seen:
                key = Name()
                break
            seen[identity] = None
            key = self._resolved.get(identity) or file.constants.get(name, Name())
        self._resolved.update(dict.fromkeys(seen, key))
        return key

    def subscriptions(self, file: File, site: Site) -> Iterator[Site]:
        """One site for each topic of a list that is declared elsewhere."""
        if site.topic.reference and (target := self.lookup(file, site.topic.reference)):
            owner, name = target
            if name in owner.sequences:
                for item in owner.sequences[name]:
                    yield site._replace(topic=self.resolve(owner, item))
                return
        yield site

    def topic(self, file: File, site: Site) -> Name | None:
        if site.task:
            return self._task(file, site.task)
        topic = self.resolve(file, site.topic)
        if not site.prefix:
            return topic
        parts = [self.resolve(file, part) for part in site.prefix] + [topic]
        if len(parts) == 2 and parts[0].empty:
            return topic
        if not all(part.literal for part in parts):
            return Name(env=next((part.env for part in parts if part.env), ""))
        return Name("::".join(part.literal for part in parts)).bounded()

    def _task(self, file: File, task: str) -> Name | None:
        target = self.lookup(file, task)
        if not target:
            return None
        owner, name = target
        return self.resolve(owner, owner.tasks[name]) if name in owner.tasks else None
