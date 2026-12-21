from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ... import constants as cs
from ...constants import jvm_build as j
from ...models import Dependency
from .catalog import Catalog, Library, catalog_for, coordinate
from .files import BuildFiles


def _literal(token: str) -> str:
    return token[1:-1] if token.startswith(j.QUOTES) else ""


def _at(tokens: list[str], i: int) -> str:
    return tokens[i] if 0 <= i < len(tokens) else ""


def _sbt_declarations(tokens: list[str]) -> Iterator[int]:
    stream = enumerate(tokens)
    for i, token in stream:
        if token != j.SBT_LIBRARIES or _at(tokens, i + 1) not in j.SBT_ASSIGNMENTS:
            continue
        start = i + 2
        if _at(tokens, start) not in j.SBT_COLLECTIONS:
            yield start
            continue
        if _at(tokens, start + 1) != cs.CHAR_PAREN_OPEN:
            continue
        depth = 1
        yield start + 2
        for n, current in stream:
            if n < start + 2:
                continue
            if current == cs.CHAR_PAREN_OPEN:
                depth += 1
            elif current == cs.CHAR_PAREN_CLOSE:
                depth -= 1
                if not depth:
                    break
            elif depth == 1 and current == cs.CHAR_COMMA:
                yield n + 1


def _sbt(tokens: list[str], values: dict[str, str]) -> Iterator[Dependency]:
    for start in _sbt_declarations(tokens):
        if (
            _at(tokens, start + 1) not in j.SBT_CROSS
            or _at(tokens, start + 3) != j.SBT_VERSION
        ):
            continue
        group = _literal(tokens[start])
        artifact = _literal(tokens[start + 2])
        if not group or not artifact:
            continue
        version = _at(tokens, start + 4)
        spec = _literal(version) or values.get(version, "")
        scope = j.COMPILE
        if _at(tokens, start + 5) == j.SBT_VERSION:
            config = _at(tokens, start + 6)
            scope = (_literal(config) or config).lower() or j.COMPILE
        yield Dependency(f"{group}:{artifact}", spec, {cs.DEP_KEY_GROUP: scope})


def _gradle_declarations(tokens: list[str]) -> Iterator[tuple[str, int]]:
    active: list[bool] = []
    for i, token in enumerate(tokens):
        if token == j.BLOCK_START:
            active.append(_at(tokens, i - 1) == cs.DEP_KEY_DEPENDENCIES)
        elif token == j.BLOCK_END:
            if active:
                active.pop()
        elif active and active[-1]:
            start = i + 1
            if _at(tokens, start) == cs.CHAR_PAREN_OPEN:
                start += 1
            if token == j.GRADLE_ADD and _at(tokens, start + 1) == cs.CHAR_COMMA:
                if config := _literal(tokens[start]):
                    yield config, start + 2
            elif j.GRADLE_CONFIG.fullmatch(token):
                yield token, start


def _gradle_map(tokens: list[str], start: int) -> Library | None:
    fields: dict[str, str] = {}
    while _at(tokens, start + 1) in (cs.CHAR_COLON, cs.CHAR_EQUALS):
        fields[tokens[start]] = _literal(_at(tokens, start + 2))
        if _at(tokens, start + 3) != cs.CHAR_COMMA:
            break
        start += 4
    group = fields.get(cs.DEP_KEY_GROUP)
    name = fields.get(cs.KEY_NAME)
    if group and name:
        return f"{group}:{name}", fields.get(cs.DEP_KEY_VERSION, "")
    return None


def _gradle_libraries(
    tokens: list[str], start: int, catalog: Catalog, values: dict[str, str]
) -> list[Library]:
    if _at(tokens, start) in j.GRADLE_WRAPPERS:
        start += 1
        if _at(tokens, start) == cs.CHAR_PAREN_OPEN:
            start += 1
    token = _at(tokens, start)
    if token == j.CATALOG_PREFIX:
        parts: list[str] = []
        while _at(tokens, start + 1) == cs.SEPARATOR_DOT:
            if _at(tokens, start + 3) == cs.CHAR_PAREN_OPEN:
                break
            parts.append(_at(tokens, start + 2))
            start += 2
        return catalog.get(cs.SEPARATOR_DOT.join(parts), [])
    if token == cs.DEP_KEY_GROUP:
        lib = _gradle_map(tokens, start)
    else:
        text = _literal(token)
        text = j.GRADLE_VARIABLE.sub(lambda m: values.get(m[1] or m[2], m[0]), text)
        lib = coordinate(text)
    return [lib] if lib else []


def script_dependencies(path: Path, files: BuildFiles) -> list[Dependency]:
    if path.name.lower() == cs.DEP_FILE_GRADLE_CATALOG:
        catalog_for(path, files)
        return []
    text = path.read_text(encoding=cs.ENCODING_UTF8_SIG)
    tokens = [
        m[0] for m in j.SCRIPT_TOKEN.finditer(text) if not m[0].startswith(j.COMMENTS)
    ]
    values = {
        tokens[i - 1]: value
        for i, token in enumerate(tokens)
        if i and token == cs.CHAR_EQUALS and (value := _literal(_at(tokens, i + 1)))
    }
    if path.name.lower() == cs.DEP_FILE_SBT:
        return list(_sbt(tokens, values))
    catalog = catalog_for(path, files) if j.CATALOG_PREFIX in tokens else {}
    return [
        Dependency(name, spec, {cs.DEP_KEY_GROUP: config})
        for config, start in _gradle_declarations(tokens)
        for name, spec in _gradle_libraries(tokens, start, catalog, values)
    ]
