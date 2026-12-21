from __future__ import annotations

from pathlib import Path
from xml.etree.ElementTree import Element, TreeBuilder
from xml.parsers import expat

from ... import constants as cs
from ...constants import jvm_build as j
from ...models import Dependency
from ...utils import safe_xml
from .files import BuildFiles


def _reject_doctype(
    name: str, system_id: str | None, public_id: str | None, has_subset: int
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


def _resolve(value: str, properties: dict[str, str]) -> str:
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


def _matches_parent(project: Element, parent: Element) -> bool:
    # A child can name a remote parent while an unrelated aggregator
    # happens to occupy Maven's default ../pom.xml.
    for key in j.MAVEN_COORDINATE_KEYS:
        requested, actual = _text(parent, key), _text(project, key)
        if key == j.MAVEN_ARTIFACT and (not requested or not actual):
            return False
        if (
            requested
            and actual
            and j.DOLLAR not in requested + actual
            and requested != actual
        ):
            return False
    return True


def _parents(path: Path, project: Element, files: BuildFiles) -> list[Element]:
    lineage = [project]
    seen = {path.absolute()}
    for _ in range(j.MAVEN_MAX_PARENTS):
        parent = project.find(j.MAVEN_PARENT)
        if parent is None:
            break
        relative = parent.findtext(j.MAVEN_RELATIVE, j.MAVEN_PARENT_DEFAULT).strip()
        if not relative:
            break
        candidate = path.parent / relative
        if candidate.name != cs.DEP_FILE_MAVEN:
            candidate /= cs.DEP_FILE_MAVEN
        target = files.lookup(candidate)
        if target is None or target in seen:
            break
        try:
            project = _project(target)
        except (OSError, *safe_xml.XML_CONTENT_ERRORS):
            break
        if project.tag != j.MAVEN_PROJECT or not _matches_parent(project, parent):
            break
        lineage.append(project)
        seen.add(target)
        path = target
    return lineage


def _properties(lineage: list[Element]) -> dict[str, str]:
    props: dict[str, str] = {}
    for project in reversed(lineage):
        for properties in project.findall(j.MAVEN_PROPERTIES):
            props.update(
                (child.tag, (child.text or "").strip()) for child in properties
            )
    project = lineage[0]
    parent = project.find(j.MAVEN_PARENT)
    for key in j.MAVEN_COORDINATE_KEYS:
        inherited = _text(parent, key) if parent is not None else ""
        props[key] = _text(project, key) or inherited
        for prefix in j.MAVEN_FAMILIES:
            props[f"{prefix}.{key}"] = props[key]
            props[f"{prefix}.{j.MAVEN_PARENT}.{key}"] = inherited
    return props


def _coordinate(dep: Element, props: dict[str, str]) -> str:
    group = _resolve(_text(dep, j.MAVEN_GROUP), props)
    artifact = _resolve(_text(dep, j.MAVEN_ARTIFACT), props)
    return f"{group}:{artifact}" if group and artifact else ""


def maven_dependencies(path: Path, files: BuildFiles) -> list[Dependency]:
    project = _project(path)
    if project.tag != j.MAVEN_PROJECT:
        return []
    lineage = _parents(path, project, files)
    props = _properties(lineage)
    managed = {
        _coordinate(dep, props): dep
        for pom in reversed(lineage)
        for dep in pom.findall(j.MAVEN_MANAGED)
    }
    dependencies: list[Dependency] = []
    for section in [project, *project.findall(j.MAVEN_PROFILES)]:
        for location in (j.MAVEN_DEPENDENCIES, j.MAVEN_PLUGINS, j.MAVEN_MANAGED):
            for dep in section.findall(location):
                name = _coordinate(dep, props)
                if not name:
                    continue
                version = _text(dep, cs.DEP_KEY_VERSION)
                scope = _text(dep, j.MAVEN_SCOPE)
                if location == j.MAVEN_MANAGED and scope != j.MAVEN_IMPORT:
                    continue
                if location == j.MAVEN_PLUGINS:
                    scope = scope or j.MAVEN_PLUGIN
                elif (default := managed.get(name)) is not None:
                    version = version or _text(default, cs.DEP_KEY_VERSION)
                    scope = scope or _text(default, j.MAVEN_SCOPE)
                dependencies.append(
                    Dependency(
                        name,
                        _resolve(version, props),
                        {cs.DEP_KEY_GROUP: _resolve(scope, props) or j.COMPILE},
                    )
                )
    return dependencies
