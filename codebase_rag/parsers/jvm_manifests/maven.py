from __future__ import annotations

from collections import ChainMap
from collections.abc import Iterator, Mapping
from pathlib import Path
from xml.etree.ElementTree import Element, TreeBuilder
from xml.parsers import expat

from ... import constants as cs
from ...constants import jvm_build as j
from ...models import Dependency
from ...utils import safe_xml
from .files import BuildFiles
from .model import ManagedKey, Pom, PomDependency, PomSection


def _reject_doctype(
    _name: str, _system_id: str | None, _public_id: str | None, _has_subset: int
) -> None:
    raise safe_xml.XmlEntityError(j.XML_DTD)


def _project(path: Path) -> Element:
    # The native reader rejects entity declarations but only returns
    # attributes. Build the text tree from the same validated bytes, with
    # DTDs disabled, and keep local names for prefixed and default namespaces.
    data = path.read_bytes()
    safe_xml.find_all_in(data, j.MAVEN_PROJECT)
    tree = TreeBuilder()
    parser = expat.ParserCreate(namespace_separator=cs.CHAR_SPACE)
    parser.StartDoctypeDeclHandler = _reject_doctype
    parser.StartElementHandler = lambda tag, attrs: tree.start(
        tag.rsplit(cs.CHAR_SPACE, 1)[-1], {}
    )
    parser.EndElementHandler = lambda tag: tree.end(tag.rsplit(cs.CHAR_SPACE, 1)[-1])
    parser.CharacterDataHandler = tree.data
    try:
        parser.Parse(data, True)
    except (expat.ExpatError, LookupError, ValueError) as error:
        raise safe_xml.XmlSyntaxError(str(error)) from error
    return tree.close()


def _text(node: Element, child: str) -> str:
    return (node.findtext(child) or "").strip()


def _resolve(value: str, properties: Mapping[str, str]) -> str:
    # Replace one reference at a time so a self-reference or a doubling
    # property chain cannot grow an unbounded intermediate string.
    for _ in range(j.MAX_INTERPOLATIONS):
        if len(value) > j.MAX_VERSION_LENGTH:
            return ""
        match = j.PROPERTY.search(value)
        if match is None:
            return "" if j.DOLLAR in value else value
        replacement = properties.get(match[1])
        if not replacement or len(replacement) > j.MAX_VERSION_LENGTH:
            return ""
        value = value[: match.start()] + replacement + value[match.end() :]
    return ""


def _dependency(node: Element) -> PomDependency:
    return PomDependency(
        ManagedKey(
            _text(node, j.MAVEN_GROUP),
            _text(node, j.MAVEN_ARTIFACT),
            _text(node, j.MAVEN_TYPE) or j.MAVEN_JAR,
            _text(node, j.MAVEN_CLASSIFIER),
        ),
        _text(node, cs.DEP_KEY_VERSION),
        _text(node, j.MAVEN_SCOPE),
    )


def _section(node: Element) -> PomSection:
    managed = [_dependency(dep) for dep in node.findall(j.MAVEN_MANAGED)]
    section = PomSection(
        properties={
            child.tag: (child.text or "").strip()
            for properties in node.findall(j.MAVEN_PROPERTIES)
            for child in properties
        },
        dependencies=[_dependency(dep) for dep in node.findall(j.MAVEN_DEPENDENCIES)],
        plugins=[_dependency(dep) for dep in node.findall(j.MAVEN_PLUGINS)],
        imports=[dep for dep in managed if dep.scope == j.MAVEN_IMPORT],
    )
    for dep in managed:
        if any(j.DOLLAR in part for part in dep.key):
            section.templated.append(dep)
        else:
            section.managed[dep.key] = dep
    return section


def _coordinates(node: Element) -> dict[str, str]:
    return {key: _text(node, key) for key in j.MAVEN_COORDINATE_KEYS}


def _pom(path: Path) -> Pom | None:
    project = _project(path)
    if project.tag != j.MAVEN_PROJECT:
        return None
    parent = project.find(j.MAVEN_PARENT)
    return Pom(
        own=_section(project),
        profiles=[_section(profile) for profile in project.findall(j.MAVEN_PROFILES)],
        coordinates=_coordinates(project),
        parent=None if parent is None else _coordinates(parent),
        parent_path=""
        if parent is None
        else parent.findtext(j.MAVEN_RELATIVE, j.MAVEN_PARENT_DEFAULT).strip(),
    )


def _matches_parent(actual: dict[str, str], requested: dict[str, str]) -> bool:
    # A child can name a remote parent while an unrelated aggregator
    # happens to occupy Maven's default ../pom.xml.
    if not requested[j.MAVEN_ARTIFACT] or not actual[j.MAVEN_ARTIFACT]:
        return False
    return all(
        not (wanted := requested[key])
        or not (found := actual[key])
        or j.DOLLAR in wanted + found
        or wanted == found
        for key in j.MAVEN_COORDINATE_KEYS
    )


def _parent_file(path: Path, relative: str, files: BuildFiles) -> Path | None:
    # `<relativePath>` names the parent POM, whatever the file is called, or
    # the directory that holds its pom.xml.
    candidate = path.parent / relative
    return files.lookup(candidate) or files.lookup(candidate / cs.DEP_FILE_MAVEN)


def _parent(path: Path, pom: Pom, files: BuildFiles) -> tuple[Path, Pom] | None:
    if pom.parent is None or not pom.parent_path:
        return None
    target = _parent_file(path, pom.parent_path, files)
    if target is None:
        return None
    try:
        parent = files.parsed.poms.read(target, _pom)
    except (OSError, *safe_xml.XML_CONTENT_ERRORS):
        return None
    if parent is None or not _matches_parent(parent.coordinates, pom.parent):
        return None
    return target, parent


def _lineage(path: Path, pom: Pom, files: BuildFiles) -> list[Pom]:
    lineage = [pom]
    seen = {path.absolute()}
    while len(lineage) <= j.MAVEN_MAX_PARENTS and (
        found := _parent(path, lineage[-1], files)
    ):
        path, parent = found
        if path in seen:
            break
        lineage.append(parent)
        seen.add(path)
    return lineage


def _project_properties(pom: Pom) -> dict[str, str]:
    props: dict[str, str] = {}
    parent = pom.parent or {}
    for key in j.MAVEN_COORDINATE_KEYS:
        inherited = parent.get(key, "")
        props[key] = pom.coordinates[key] or inherited
        for prefix in j.MAVEN_FAMILIES:
            props[f"{prefix}.{key}"] = props[key]
            props[f"{prefix}.{j.MAVEN_PARENT}.{key}"] = inherited
    return props


def _resolved_key(key: ManagedKey, props: Mapping[str, str]) -> ManagedKey | None:
    resolved = ManagedKey(*(_resolve(part, props) for part in key))
    return resolved if resolved.group and resolved.artifact else None


def _managed(
    sections: list[PomSection], props: Mapping[str, str], budget: int
) -> ChainMap[ManagedKey, PomDependency]:
    """What the sections manage, the first one that names a dependency winning.

    Coordinates written out are looked up in the POM that holds them, so a
    child costs nothing per entry of a large parent. Those that name a
    property are resolved for each child, `budget` of them at most.
    """
    maps: list[dict[ManagedKey, PomDependency]] = []
    for section in sections:
        templated = section.templated[:budget]
        budget -= len(templated)
        maps += (
            {
                key: dep
                for dep in templated
                if (key := _resolved_key(dep.key, props)) is not None
            },
            section.managed,
        )
    return ChainMap(*maps)


def _declared(
    section: PomSection,
    props: Mapping[str, str],
    managed: Mapping[ManagedKey, PomDependency],
) -> Iterator[Dependency]:
    def entry(dep: PomDependency, version: str, scope: str) -> Iterator[Dependency]:
        if key := _resolved_key(dep.key, props):
            yield Dependency(
                f"{key.group}:{key.artifact}",
                _resolve(version, props),
                {cs.DEP_KEY_GROUP: _resolve(scope, props) or j.COMPILE},
            )

    for dep in section.dependencies:
        key = _resolved_key(dep.key, props)
        default = managed.get(key) if key else None
        yield from entry(
            dep,
            dep.version or (default.version if default else ""),
            dep.scope or (default.scope if default else ""),
        )
    for dep in section.plugins:
        yield from entry(dep, dep.version, dep.scope or j.MAVEN_PLUGIN)
    for dep in section.imports:
        yield from entry(dep, dep.version, dep.scope)


def maven_dependencies(path: Path, files: BuildFiles) -> list[Dependency]:
    pom = files.parsed.poms.read(path.absolute(), _pom)
    if pom is None:
        return []
    inherited = [parent.own for parent in _lineage(path, pom, files)]
    project = _project_properties(pom)
    budget = j.MAVEN_MAX_TEMPLATED // (1 + len(pom.profiles))
    dependencies: list[Dependency] = []
    for section in (pom.own, *pom.profiles):
        # A profile adds its own properties and managed versions to the
        # project's, for the dependencies it declares.
        sections = inherited if section is pom.own else [section, *inherited]
        props = ChainMap(project, *(item.properties for item in sections))
        dependencies += _declared(section, props, _managed(sections, props, budget))
    return dependencies
