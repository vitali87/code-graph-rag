"""Resolve imported constants and task objects against unique source modules."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from .facts import File, Name, Site


class Catalog:
    def __init__(self, files: Iterable[File]):
        self.modules: dict[str, list[File]] = defaultdict(list)
        for file in files:
            parts = file.module.split(".")
            for i in range(len(parts)):
                self.modules[".".join(parts[i:])].append(file)

    def lookup(self, source: File, name: str) -> tuple[File, str] | None:
        ref = source.local(name)
        parts = ref.split(".")
        for i in range(len(parts) - 1, 0, -1):
            prefix, symbol = ".".join(parts[:i]), ".".join(parts[i:])
            if prefix == source.module:
                return source, symbol
            matches = self.modules.get(prefix, [])
            if len(matches) == 1:
                return matches[0], symbol
            if matches:
                break
        return None

    def resolve(self, file: File, key: Name) -> Name:
        seen: set[tuple[str, str]] = set()
        while key.reference:
            target = self.lookup(file, key.reference)
            if not target:
                return Name()
            file, name = target
            identity = (file.path, name)
            if identity in seen:
                return Name()
            seen.add(identity)
            key = file.constants.get(name, Name())
        return key

    def subscriptions(self, file: File, site: Site) -> Iterable[Site]:
        if site.topic.reference and (target := self.lookup(file, site.topic.reference)):
            owner, name = target
            if name in owner.sequences:
                for item in owner.sequences[name]:
                    yield site._replace(topic=self.resolve(owner, item))
                return
        yield site

    def topic(self, file: File, site: Site) -> Name | None:
        if not site.task:
            topic = self.resolve(file, site.topic)
            if not site.prefix:
                return topic
            parts = [self.resolve(file, part) for part in site.prefix] + [topic]
            if len(parts) == 2 and parts[0].empty:
                return topic
            if not all(part.literal for part in parts):
                return Name(env=next((part.env for part in parts if part.env), ""))
            return Name("::".join(part.literal for part in parts))
        if not (target := self.lookup(file, site.task)):
            return None
        owner, local = target
        if local not in owner.tasks:
            return None
        return self.resolve(owner, owner.tasks[local])
