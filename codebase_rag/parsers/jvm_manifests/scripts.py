from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ... import constants as cs
from ...constants import jvm_build as j
from ...models import Dependency
from .catalog import catalog_for, coordinate
from .files import BuildFiles
from .model import Catalog, Library
from .names import ScriptNames, at, literal


def _sbt_entries(tokens: list[str], opened: int) -> tuple[list[int], int]:
    """Where each entry of the collection whose "(" is at `opened` starts, and
    where the collection ends."""
    entries = [opened + 1]
    depth = 0
    for i in range(opened, len(tokens)):
        if tokens[i] == cs.CHAR_PAREN_OPEN:
            depth += 1
        elif tokens[i] == cs.CHAR_PAREN_CLOSE:
            depth -= 1
            if not depth:
                return entries, i
        elif depth == 1 and tokens[i] == cs.CHAR_COMMA:
            entries.append(i + 1)
    return entries, len(tokens)


def _sbt_declarations(tokens: list[str]) -> Iterator[int]:
    read = 0
    for i, token in enumerate(tokens):
        # A key inside a collection already read names no setting.
        if (
            i < read
            or token != j.SBT_LIBRARIES
            or at(tokens, i + 1) not in j.SBT_ASSIGNMENTS
        ):
            continue
        start = i + 2
        if at(tokens, start) not in j.SBT_COLLECTIONS:
            yield start
        elif at(tokens, start + 1) == cs.CHAR_PAREN_OPEN:
            entries, read = _sbt_entries(tokens, start + 1)
            yield from entries


def _sbt_dependency(
    tokens: list[str], declared: int, names: ScriptNames
) -> Dependency | None:
    start = declared
    while at(tokens, start) == cs.CHAR_PAREN_OPEN:
        start += 1
    if (
        at(tokens, start + 1) not in j.SBT_CROSS
        or at(tokens, start + 3) != j.SBT_VERSION
    ):
        return None
    group = literal(tokens[start])
    artifact = literal(tokens[start + 2])
    if not group or not artifact:
        return None
    spec, end = names.text(tokens, start + 4)
    # `("g" % "a" % "1") % Test` configures what the parentheses hold.
    for _ in range(start - declared):
        if at(tokens, end) == cs.CHAR_PAREN_CLOSE:
            end += 1
    scope = j.COMPILE
    if at(tokens, end) == j.SBT_VERSION:
        config = at(tokens, end + 1)
        scope = (literal(config) or config).lower() or j.COMPILE
    return Dependency(
        f"{group}:{artifact}",
        "" if j.DOLLAR in spec else spec,
        {cs.DEP_KEY_GROUP: scope},
    )


def _gradle_declaration(tokens: list[str], i: int) -> tuple[str, int] | None:
    """The configuration the token at `i` adds to, and where what it adds is."""
    start = i + 1
    if at(tokens, start) == cs.CHAR_PAREN_OPEN:
        start += 1
    if tokens[i] == j.GRADLE_ADD and at(tokens, start + 1) == cs.CHAR_COMMA:
        config = literal(tokens[start])
        return (config, start + 2) if config else None
    return (tokens[i], start) if j.GRADLE_CONFIG.fullmatch(tokens[i]) else None


def _gradle_declarations(
    tokens: list[str], names: ScriptNames
) -> Iterator[tuple[str, int]]:
    # Whether each open block declares dependencies, the innermost last.
    active = [False]
    for i, token in enumerate(tokens):
        if token == j.BLOCK_START:
            head = at(tokens, names.head(i))
            active.append(
                head == cs.DEP_KEY_DEPENDENCIES
                or (active[-1] and head in j.GRADLE_FLOW)
            )
        elif token == j.BLOCK_END:
            if len(active) > 1:
                active.pop()
        elif active[-1] and (found := _gradle_declaration(tokens, i)):
            yield found


def _is_gradle_map(tokens: list[str], start: int) -> bool:
    return at(tokens, start) in j.GRADLE_MAP_KEYS and at(tokens, start + 1) in (
        cs.CHAR_COLON,
        cs.CHAR_EQUALS,
    )


def _gradle_map(tokens: list[str], start: int, names: ScriptNames) -> Library | None:
    fields: dict[str, str] = {}
    while at(tokens, start + 1) in (cs.CHAR_COLON, cs.CHAR_EQUALS):
        key = tokens[start]
        fields[key], start = names.text(tokens, start + 2)
        if at(tokens, start) != cs.CHAR_COMMA:
            break
        start += 1
    group = fields.get(cs.DEP_KEY_GROUP)
    name = fields.get(cs.KEY_NAME)
    if not group or not name:
        return None
    return coordinate(f"{group}:{name}:{fields.get(cs.DEP_KEY_VERSION, '')}")


def _catalog_libraries(
    tokens: list[str], start: int, catalog: Catalog
) -> list[Library]:
    parts: list[str] = []
    while at(tokens, start + 1) == cs.SEPARATOR_DOT:
        if at(tokens, start + 3) == cs.CHAR_PAREN_OPEN:
            break
        parts.append(at(tokens, start + 2))
        start += 2
    return catalog.get(cs.SEPARATOR_DOT.join(parts), [])


def _gradle_libraries(
    tokens: list[str], start: int, catalog: Catalog, names: ScriptNames
) -> list[Library]:
    if at(tokens, start) in j.GRADLE_WRAPPERS:
        start += 1
        if at(tokens, start) == cs.CHAR_PAREN_OPEN:
            start += 1
    if at(tokens, start) == j.CATALOG_PREFIX:
        return _catalog_libraries(tokens, start, catalog)
    if _is_gradle_map(tokens, start):
        lib = _gradle_map(tokens, start, names)
    else:
        lib = coordinate(names.text(tokens, start)[0])
    return [lib] if lib else []


def script_dependencies(path: Path, files: BuildFiles) -> list[Dependency]:
    if path.name.lower() == cs.DEP_FILE_GRADLE_CATALOG:
        catalog_for(path, files)
        return []
    text = path.read_text(encoding=cs.ENCODING_UTF8_SIG)
    tokens = [
        # An unclosed string is a quote with nothing read from it.
        m[0][0] if m.lastgroup == j.UNCLOSED else m[0]
        for m in j.SCRIPT_TOKEN.finditer(text)
        if not m[0].startswith(j.COMMENTS)
    ]
    is_sbt = path.name.lower() == cs.DEP_FILE_SBT
    names = ScriptNames(tokens, interpolates=not is_sbt)
    if is_sbt:
        return [
            dependency
            for start in _sbt_declarations(tokens)
            if (dependency := _sbt_dependency(tokens, start, names))
        ]
    catalog = catalog_for(path, files) if j.CATALOG_PREFIX in tokens else {}
    return [
        Dependency(name, spec, {cs.DEP_KEY_GROUP: config})
        for config, start in _gradle_declarations(tokens, names)
        for name, spec in _gradle_libraries(tokens, start, catalog, names)
    ]
