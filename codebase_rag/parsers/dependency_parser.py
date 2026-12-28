import json
import re
import shlex
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar, NamedTuple

from loguru import logger

from .. import constants as cs
from ..models import Dependency
from ..types_defs import JsonValue
from ..utils import safe_xml
from .jvm_manifests import BuildFiles, ParsedBuildFiles, read_jvm_dependencies

_REQUIREMENTS_COMMENT = re.compile(cs.REQUIREMENTS_COMMENT_PATTERN)


def _extract_pep508_package_name(dep_string: str) -> tuple[str, str]:
    stripped = dep_string.strip()
    match = re.match(r"^([a-zA-Z0-9_.-]+(?:\[[^\]]*\])?)", stripped)
    if not match:
        return "", ""
    name_with_extras = match[1]
    name_match = re.match(r"^([a-zA-Z0-9_.-]+)", name_with_extras)
    if not name_match:
        return "", ""
    name = name_match[1]
    spec = stripped[len(name_with_extras) :].strip()
    return name, spec


def _load_toml(file_path: Path) -> dict:
    # Decoded as utf-8-sig, like every text manifest here: a manifest saved
    # with a byte-order mark (Windows Notepad, older Visual Studio) is read
    # as its package manager reads it, where the BOM failed the whole parse
    # (issue #2921).
    return tomllib.loads(file_path.read_bytes().decode(cs.ENCODING_UTF8_SIG))


# A manifest is repository content, so any value in it can have any type. A
# section of the wrong type declares nothing, and an entry of the wrong type
# is skipped or loses its version, so it never costs the entries beside it.
def _table(value: JsonValue) -> dict[str, JsonValue]:
    return value if isinstance(value, dict) else {}


def _lines(value: JsonValue) -> list[str]:
    # A string is not a list of requirements: iterating it would read one
    # package per character.
    if not isinstance(value, list):
        return []
    return [line for line in value if isinstance(line, str)]


def _version(value: JsonValue) -> str:
    return value if isinstance(value, str) else ""


# What a manifest's own content raises: not valid JSON, TOML or XML, not
# UTF-8, or XML entity declarations that safe_xml refuses. Anything else (a
# file gone or unreadable, a fault in the parser) stays an ERROR, which the
# #1070 suite gate watches for.
_CONTENT_ERRORS = (
    json.JSONDecodeError,
    tomllib.TOMLDecodeError,
    UnicodeDecodeError,
    *safe_xml.XML_CONTENT_ERRORS,
)


class ManifestParse(NamedTuple):
    dependencies: list[Dependency]
    # Why the content could not be parsed. None when it parsed, when the file
    # is empty (it declares nothing, so nothing is lost), and on a parser
    # fault, which is logged at ERROR instead.
    unparsable: str | None = None


def _is_blank(file_path: Path) -> bool:
    try:
        return not file_path.read_bytes().strip()
    except OSError:
        return False


class DependencyParser:
    __slots__ = ()

    failure_message: ClassVar[str]

    def parse(self, file_path: Path) -> list[Dependency]:
        return self.read(file_path).dependencies

    def read(self, file_path: Path) -> ManifestParse:
        # Test suites of package managers, bundlers and linters commit
        # manifests that are empty or broken on purpose, and an ERROR apiece
        # made every index of such a repository read as a failed run. Bad
        # content is recoverable and per file: DEBUG here, and the updater
        # names the unparsable ones in one WARNING (issue #2568).
        # `_collect` appends to a list this method owns, so the entries read
        # before a failure part-way through the file are kept, as each
        # parser kept them before the shared reader (Greptile, PR #2613).
        dependencies: list[Dependency] = []
        try:
            self._collect(file_path, dependencies)
        except _CONTENT_ERRORS as e:
            if _is_blank(file_path):
                logger.debug(
                    f"Dependency manifest {file_path} is empty; it declares no dependencies"
                )
                return ManifestParse(dependencies)
            logger.debug(f"Dependency manifest {file_path} could not be parsed: {e}")
            return ManifestParse(dependencies, str(e))
        except Exception as e:
            logger.error(self.failure_message.format(path=file_path, error=e))
        return ManifestParse(dependencies)

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        raise NotImplementedError


class PyProjectTomlParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing pyproject.toml {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        data = _load_toml(file_path)
        poetry = _table(_table(data.get("tool")).get("poetry"))
        _collect_poetry_table(poetry.get(cs.DEP_KEY_DEPENDENCIES), dependencies)
        for group_name, group in _table(poetry.get(cs.DEP_KEY_GROUP)).items():
            _collect_poetry_table(
                _table(group).get(cs.DEP_KEY_DEPENDENCIES), dependencies, group_name
            )

        project = _table(data.get("project"))
        _collect_pep508_lines(project.get(cs.DEP_KEY_DEPENDENCIES), dependencies)
        for groups in (
            project.get("optional-dependencies"),
            data.get("dependency-groups"),
        ):
            for group_name, deps in _table(groups).items():
                _collect_pep508_lines(deps, dependencies, group_name)


def _collect_pep508_lines(
    lines: JsonValue, dependencies: list[Dependency], group: str | None = None
) -> None:
    # An include-group table names another group, already read.
    properties = {cs.DEP_KEY_GROUP: group} if group is not None else {}
    for line in _lines(lines):
        name, spec = _extract_pep508_package_name(line)
        if name:
            dependencies.append(Dependency(name, spec, dict(properties)))


def _collect_poetry_table(
    table: JsonValue, dependencies: list[Dependency], group: str | None = None
) -> None:
    properties = {cs.DEP_KEY_GROUP: group} if group is not None else {}
    for name, spec in _table(table).items():
        if name.lower() != "python":
            version = spec.get(cs.DEP_KEY_VERSION) if isinstance(spec, dict) else spec
            dependencies.append(Dependency(name, _version(version), dict(properties)))


class RequirementsTxtParser(DependencyParser):
    __slots__ = ("_root",)
    failure_message = "Error parsing requirements.txt {path}: {error}"

    def __init__(self, root: Path | None = None) -> None:
        # The repository: an include reads nothing outside it. Without one,
        # the manifest's own directory.
        self._root = root

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        root = (self._root or file_path.parent).resolve()
        self._collect_file(file_path, dependencies, {file_path.resolve()}, root)

    def _collect_file(
        self,
        file_path: Path,
        dependencies: list[Dependency],
        seen: set[Path],
        root: Path,
    ) -> None:
        for line in _requirements_lines(file_path):
            if line.startswith(cs.REQUIREMENTS_OPTION_PREFIX):
                included = _requirements_include(line, file_path, root, seen)
                if included is None or not included.is_file():
                    continue
                try:
                    self._collect_file(included, dependencies, seen, root)
                except (OSError, UnicodeDecodeError) as e:
                    # Only what the included file declares is lost.
                    logger.debug(f"Included requirements {included} not read: {e}")
                continue

            dep_name, version_spec = _extract_pep508_package_name(line)
            if dep_name and (
                not version_spec or version_spec.startswith(cs.REQUIREMENTS_SPEC_STARTS)
            ):
                dependencies.append(Dependency(dep_name, version_spec))


def _requirements_lines(file_path: Path) -> Iterator[str]:
    """The lines of a requirements file that say something, without comments."""
    with open(file_path, encoding=cs.ENCODING_UTF8_SIG) as f:
        for raw in f:
            if line := _REQUIREMENTS_COMMENT.sub("", raw).strip():
                yield line


def _requirements_include(
    line: str, file_path: Path, root: Path, seen: set[Path]
) -> Path | None:
    """The file a `-r other.txt` / `--requirement=other.txt` line names, there
    or not, resolved against the file that names it and added to `seen`. None
    for any other option line, for a file of `seen` (two files that `-r` each
    other would recurse forever) and for one outside `root`, whose content is
    no part of the repository."""
    try:
        words = shlex.split(line)
    except ValueError:
        return None
    flag, _, target = words[0].partition("=")
    if flag == cs.REQUIREMENTS_INCLUDE_LONG_FLAG or words[0] == (
        cs.REQUIREMENTS_INCLUDE_FLAG
    ):
        target = target or next(iter(words[1:]), "")
    elif flag.startswith(cs.REQUIREMENTS_INCLUDE_FLAG):
        target = words[0].removeprefix(cs.REQUIREMENTS_INCLUDE_FLAG)
    if not target:
        return None
    try:
        included = (file_path.parent / target).resolve()
        # A name the file system refuses (too long, a NUL) fails here too.
        included.is_file()
    except (OSError, RuntimeError, ValueError):
        return None
    if included in seen or not included.is_relative_to(root):
        return None
    seen.add(included)
    return included


def requirements_includes(file_path: Path, root: Path) -> set[Path]:
    """Every file `file_path` pulls in through `-r`, directly or through
    another one: the ones that are missing too, since the day one is written
    or comes back the manifest declares what it holds."""
    root = root.resolve()
    start = file_path.resolve()
    seen = {start}
    pending = [file_path]
    while pending:
        current = pending.pop()
        try:
            for line in _requirements_lines(current):
                if line.startswith(cs.REQUIREMENTS_OPTION_PREFIX) and (
                    included := _requirements_include(line, current, root, seen)
                ):
                    pending.append(included)
        except (OSError, UnicodeDecodeError):
            continue
    return seen - {start}


def is_requirements_manifest(file_path: Path) -> bool:
    """Whether `file_path` is a pip requirements file: `requirements.txt` and
    its common variants (`requirements-dev.txt`, `dev-requirements.txt`,
    `requirements/base.txt`), which projects split their pins into."""
    name = file_path.name.lower()
    if not name.endswith(cs.DEP_REQUIREMENTS_SUFFIX):
        return False
    return (
        cs.DEP_REQUIREMENTS_STEM in name
        or file_path.parent.name.lower() == cs.DEP_REQUIREMENTS_STEM
    )


class PackageJsonParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing package.json {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        with open(file_path, encoding=cs.ENCODING_UTF8_SIG) as f:
            data = _table(json.load(f))

        dependencies.extend(
            Dependency(dep_name, _version(dep_spec))
            for key in cs.PACKAGE_JSON_DEP_KEYS
            for dep_name, dep_spec in _table(data.get(key)).items()
        )


class CargoTomlParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing Cargo.toml {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        data = _load_toml(file_path)

        _collect_cargo_tables(data, dependencies)
        # `[target.'cfg(unix)'.dependencies]` and friends: the same three
        # tables again per platform, recorded with the cfg as their group.
        for cfg, tables in _table(data.get("target")).items():
            _collect_cargo_tables(_table(tables), dependencies, cfg)


_CARGO_DEPENDENCY_TABLES = (
    cs.DEP_KEY_DEPENDENCIES,
    "dev-dependencies",
    "build-dependencies",
)


def _collect_cargo_tables(
    tables: dict[str, JsonValue],
    dependencies: list[Dependency],
    group: str | None = None,
) -> None:
    properties = {cs.DEP_KEY_GROUP: group} if group is not None else {}
    for key in _CARGO_DEPENDENCY_TABLES:
        for dep_name, dep_spec in _table(tables.get(key)).items():
            version = (
                dep_spec.get(cs.DEP_KEY_VERSION)
                if isinstance(dep_spec, dict)
                else dep_spec
            )
            dependencies.append(
                Dependency(dep_name, _version(version), dict(properties))
            )


class GoModParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing go.mod {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        with open(file_path, encoding=cs.ENCODING_UTF8_SIG) as f:
            in_require_block = False
            for line in f:
                line = line.strip()

                if line.startswith("require ("):
                    in_require_block = True
                    continue
                if line == ")" and in_require_block:
                    in_require_block = False
                    continue
                dep = (
                    _gomod_block_entry(line)
                    if in_require_block
                    else _gomod_require_line(line)
                )
                if dep is not None:
                    dependencies.append(dep)


def _gomod_require_line(line: str) -> Dependency | None:
    # A single-line `require module version`.
    if not line.startswith("require "):
        return None
    parts = line.split()[1:]
    return Dependency(parts[0], parts[1]) if len(parts) >= 2 else None


def _gomod_block_entry(line: str) -> Dependency | None:
    # A `module version` line inside a `require ( ... )` block; comments and
    # a comment in the version slot bind nothing.
    if not line or line.startswith(cs.GOMOD_COMMENT_PREFIX):
        return None
    parts = line.split()
    if len(parts) < 2 or parts[1].startswith(cs.GOMOD_COMMENT_PREFIX):
        return None
    return Dependency(parts[0], parts[1])


class GemfileParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing Gemfile {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        with open(file_path, encoding=cs.ENCODING_UTF8_SIG) as f:
            for line in f:
                line = line.strip()
                if line.startswith("gem "):
                    if gem_match := re.match(
                        r'gem\s+["\']([^"\']+)["\'](?:\s*,\s*["\']([^"\']+)["\'])?',
                        line,
                    ):
                        dep_name = gem_match[1]
                        version = gem_match[2] or ""
                        dependencies.append(Dependency(dep_name, version))


class ComposerJsonParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing composer.json {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        with open(file_path, encoding=cs.ENCODING_UTF8_SIG) as f:
            data = _table(json.load(f))

        deps = _table(data.get("require"))
        dependencies.extend(
            Dependency(dep_name, _version(dep_spec))
            for dep_name, dep_spec in deps.items()
            if dep_name != "php"
        )
        dev_deps = _table(data.get("require-dev"))
        dependencies.extend(
            Dependency(dep_name, _version(dep_spec))
            for dep_name, dep_spec in dev_deps.items()
        )


class CsprojParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing .csproj {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        for pkg_ref in safe_xml.find_all(file_path, "PackageReference"):
            include = pkg_ref.get("Include")
            version = pkg_ref.get("Version")

            if include:
                dependencies.append(Dependency(include, version or ""))


class PubspecYamlParser(DependencyParser):
    __slots__ = ()
    failure_message = "Error parsing pubspec.yaml {path}: {error}"

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        # pubspec.yaml is flat enough that a line scanner beats adding a YAML
        # dependency: track the current top-level key by zero indentation and
        # collect the `name: spec` lines under dependencies blocks. The block's
        # entry indent is whatever the FIRST entry uses, so packages are lines at
        # exactly that indent; deeper lines are a nested block's keys (`sdk:`,
        # `git:`, `path:`) and are skipped. A nested block's parent key
        # (`flutter:`) has no inline scalar, so it is recorded name-only
        # (spec = "").
        scanner = _PubspecScanner()
        with open(file_path, encoding=cs.ENCODING_UTF8_SIG) as f:
            for raw in f:
                if (dependency := scanner.feed(raw.rstrip())) is not None:
                    dependencies.append(dependency)


class _PubspecScanner:
    """The line-by-line state of `PubspecYamlParser._collect`: which top-level
    block the scan is in, and the indent its entries use."""

    __slots__ = ("entry_indent", "in_deps")

    def __init__(self) -> None:
        self.in_deps = False
        self.entry_indent: int | None = None

    def feed(self, line: str) -> Dependency | None:
        if not line or line.lstrip().startswith("#"):
            return None
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0:
            key = stripped.split(cs.PUBSPEC_KEY_SEP, 1)[0]
            self.in_deps = key in cs.PUBSPEC_DEP_KEYS
            self.entry_indent = None
            return None
        if not self.in_deps or cs.PUBSPEC_KEY_SEP not in stripped:
            return None
        if self.entry_indent is None:
            self.entry_indent = indent
        if indent != self.entry_indent:
            return None
        name, _, spec = stripped.partition(cs.PUBSPEC_KEY_SEP)
        name = name.strip()
        return Dependency(name, spec.strip()) if name else None


class JvmManifestParser(DependencyParser):
    __slots__ = ("files",)
    failure_message = "Error parsing JVM build manifest {path}: {error}"

    def __init__(self, files: BuildFiles) -> None:
        self.files = files

    def _collect(self, file_path: Path, dependencies: list[Dependency]) -> None:
        dependencies.extend(read_jvm_dependencies(file_path, self.files))


def _parser_for(
    file_path: Path, root: Path | None, files: BuildFiles
) -> DependencyParser | None:
    match file_path.name.lower():
        case name if name in cs.JVM_MANIFESTS:
            return JvmManifestParser(files)
        case "pyproject.toml":
            return PyProjectTomlParser()
        case _ if is_requirements_manifest(file_path):
            return RequirementsTxtParser(root)
        case cs.DEP_FILE_PACKAGE_JSON:
            return PackageJsonParser()
        case "cargo.toml":
            return CargoTomlParser()
        case cs.DEP_FILE_GOMOD:
            return GoModParser()
        case "gemfile":
            return GemfileParser()
        case "composer.json":
            return ComposerJsonParser()
        case cs.DEP_FILE_PUBSPEC:
            return PubspecYamlParser()
        case _ if file_path.suffix.lower() == cs.CSPROJ_SUFFIX:
            return CsprojParser()
        case _:
            return None


def read_manifest(
    file_path: Path,
    repo_path: Path | None = None,
    *,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
    parsed: ParsedBuildFiles | None = None,
) -> ManifestParse:
    """What the manifest declares; one that includes others reads only those
    under `repo_path`, the repository. A run that passes one `parsed` to every
    read parses a build file that many modules share once."""
    parser = _parser_for(
        file_path,
        repo_path,
        BuildFiles(
            repo_path or file_path.parent,
            exclude_paths,
            unignore_paths,
            parsed or ParsedBuildFiles(),
        ),
    )
    return parser.read(file_path) if parser else ManifestParse([])


def parse_dependencies(file_path: Path) -> list[Dependency]:
    return read_manifest(file_path).dependencies
