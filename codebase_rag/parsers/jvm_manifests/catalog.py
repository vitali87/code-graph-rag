from __future__ import annotations

import tomllib
from pathlib import Path

from ... import constants as cs
from ...constants import jvm_build as j
from ...types_defs import JsonValue
from .files import BuildFiles
from .model import Catalog, Library


def _table(value: JsonValue) -> dict[str, JsonValue]:
    return value if isinstance(value, dict) else {}


def _version(value: JsonValue, versions: dict[str, JsonValue]) -> str:
    if isinstance(value, str):
        return value
    table = _table(value)
    if isinstance(ref := table.get(j.CATALOG_REF), str):
        return _version(versions.get(ref), {})
    text = table.get(j.CATALOG_REQUIRE) or table.get(j.CATALOG_STRICT)
    return text if isinstance(text, str) else ""


def coordinate(text: str) -> Library | None:
    parts = text.split(cs.CHAR_COLON)
    if len(parts) < 2:
        return None
    group, artifact = parts[:2]
    if not group or not artifact or j.DOLLAR in group or j.DOLLAR in artifact:
        return None
    version = parts[2] if len(parts) > 2 else ""
    return Library(f"{group}:{artifact}", "" if j.DOLLAR in version else version)


def _library(value: JsonValue, versions: dict[str, JsonValue]) -> Library | None:
    if isinstance(value, str):
        return coordinate(value)
    entry = _table(value)
    module = entry.get(j.CATALOG_MODULE)
    if not isinstance(module, str):
        group = entry.get(cs.DEP_KEY_GROUP)
        name = entry.get(cs.KEY_NAME)
        if not isinstance(group, str) or not isinstance(name, str):
            return None
        module = f"{group}:{name}"
    if pair := coordinate(module):
        return Library(pair.name, _version(entry.get(cs.DEP_KEY_VERSION), versions))
    return None


def _alias(name: str) -> str:
    return j.CATALOG_ALIAS_SEPARATOR.sub(cs.SEPARATOR_DOT, name)


def _read(path: Path) -> Catalog:
    data = tomllib.loads(path.read_text(encoding=cs.ENCODING_UTF8_SIG))
    versions = _table(data.get(j.CATALOG_VERSIONS))
    catalog: Catalog = {}
    for key, value in _table(data.get(j.CATALOG_LIBRARIES)).items():
        if lib := _library(value, versions):
            catalog[_alias(key)] = [lib]
    for key, members in _table(data.get(j.CATALOG_BUNDLES)).items():
        if isinstance(members, list):
            catalog[f"{j.CATALOG_BUNDLES}.{_alias(key)}"] = [
                lib
                for member in members
                if isinstance(member, str)
                for lib in catalog.get(_alias(member), [])
            ]
    return catalog


def catalog_for(path: Path, files: BuildFiles) -> Catalog:
    # The catalog itself declares no dependencies. Its own manifest read
    # reports malformed TOML, without losing literals in the build script.
    if path.name.lower() == cs.DEP_FILE_GRADLE_CATALOG:
        return files.parsed.catalogs.read(path.absolute(), _read)
    for parent in path.absolute().parents:
        if not parent.is_relative_to(files.root.absolute()):
            break
        candidate = parent / j.GRADLE_DIRECTORY / cs.DEP_FILE_GRADLE_CATALOG
        if target := files.lookup(candidate):
            try:
                return files.parsed.catalogs.read(target, _read)
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
                return {}
    return {}
