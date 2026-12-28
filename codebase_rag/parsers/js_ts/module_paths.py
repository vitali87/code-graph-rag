from __future__ import annotations

import os
import posixpath
import stat
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from loguru import logger

from ... import constants as cs
from ...types_defs import JsonValue
from ...utils.json_io import loads_json
from ...utils.path_utils import is_regular_file, is_utf8_name, walk_tree


class _KeyMatch(NamedTuple):
    # How an `exports` key matches a subpath: exactly, or as a pattern with
    # this literal prefix length and `star` the text its `*` stands for.
    # `length` is the whole key's, which settles two patterns of one prefix
    # (`./configs/*` and `./configs/*.json`), as in Node.
    exact: bool
    prefix: int
    length: int
    value: JsonValue
    star: str | None


class _LeafFrame(NamedTuple):
    # One level of `_leaf_targets`' walk: the values left to read there,
    # whether it is a conditions object, which stops at the first value
    # offering a target, and the targets found so far.
    values: Iterator[tuple[JsonValue]]
    first_only: bool
    found: list[str]


class _ManifestTargets(NamedTuple):
    # `claimed` is True when the package's `exports` map lists this subpath,
    # including when it lists it as null (an explicit block). The manifest is
    # then the authority on where the subpath lives, so no conventional guess
    # may stand in for it.
    paths: list[str]
    claimed: bool


class _ManifestName(NamedTuple):
    name: str | None
    # The manifest is there but its bytes could not be read: an answer about
    # this moment, not about the package.
    unreadable: bool = False
    # What the manifest holds, when it names a package.
    data: dict[str, JsonValue] | None = None


class JsWorkspace(NamedTuple):
    """Every first-party package.json name and its folder, what each of those
    manifests holds, and the manifests there that could not be read."""

    packages: list[tuple[str, Path]]
    unread: list[Path]
    # By package folder: an import of the package reads its `exports` from
    # the read its name came from, not from a second read, which can fail
    # where that one did not and leave the import on a conventional guess
    # nothing retries (#3985 review).
    manifests: dict[Path, dict[str, JsonValue]]


def _read_workspace_package_name(package_dir: Path, resolved_root: Path) -> str | None:
    """Return the package name for a contained, non-symlink package.json, or None."""
    return _read_workspace_manifest(package_dir, resolved_root).name


def _read_workspace_manifest(package_dir: Path, resolved_root: Path) -> _ManifestName:
    manifest = package_dir / cs.DEP_FILE_PACKAGE_JSON
    # This walk is not the indexer's, so it must leave out symlinks, pipes,
    # and manifests resolving outside repo_path (#3721). Use lstat directly so
    # metadata errors (e.g. EACCES) stay unreadable rather than looking absent.
    try:
        if manifest.is_symlink():
            return _ManifestName(None)
        entry = os.lstat(manifest)
        if stat.S_ISLNK(entry.st_mode) or not stat.S_ISREG(entry.st_mode):
            return _ManifestName(None)
        if not manifest.resolve().is_relative_to(resolved_root):
            return _ManifestName(None)
    except (FileNotFoundError, NotADirectoryError):
        return _ManifestName(None)
    except OSError:
        return _ManifestName(None, unreadable=True)
    try:
        text = manifest.read_text(encoding=cs.ENCODING_UTF8_SIG)
    except UnicodeDecodeError:
        return _ManifestName(None)
    except OSError:
        return _ManifestName(None, unreadable=True)
    try:
        manifest_data = loads_json(text)
    except ValueError:
        return _ManifestName(None)
    if not isinstance(manifest_data, dict):
        return _ManifestName(None)
    name = manifest_data.get("name")
    if not isinstance(name, str) or not name:
        return _ManifestName(None)
    return _ManifestName(name, data=manifest_data)


def discover_js_workspace_packages(repo_path: Path) -> list[tuple[str, Path]]:
    return discover_js_workspace(repo_path).packages


def discover_js_workspace(repo_path: Path) -> JsWorkspace:
    # A monorepo application imports a sibling package by its manifest NAME
    # (`@acme/sdk/admin`), which no relative-path arithmetic can resolve, the
    # same problem a Go module directive solves for Go. Map every first-party
    # package.json name to its directory, longest name first so a nested
    # package shadows an enclosing one whose name is a prefix of it. A
    # manifest there but unreadable this moment is listed apart: the map
    # without it is not the repository's.
    packages: list[tuple[str, Path]] = []
    unread: list[Path] = []
    manifests: dict[Path, dict[str, JsonValue]] = {}
    try:
        resolved_root = repo_path.resolve()
    except OSError:
        return JsWorkspace(packages, unread, manifests)
    for directory, subdirs, filenames in walk_tree(repo_path):
        # Prune rather than filter afterwards: node_modules holds more
        # package.json files than the repo does, and every project pays this
        # walk, including ones with no JavaScript at all. A folder the walk
        # leaves out for its name goes too: the import map cannot store its
        # path (#3722).
        subdirs[:] = [
            d for d in subdirs if d not in cs.IGNORE_PATTERNS and is_utf8_name(d)
        ]
        if cs.DEP_FILE_PACKAGE_JSON not in filenames:
            continue
        package_dir = Path(directory)
        read = _read_workspace_manifest(package_dir, resolved_root)
        if read.unreadable:
            unread.append(package_dir / cs.DEP_FILE_PACKAGE_JSON)
        if (name := read.name) and read.data is not None:
            packages.append((name, package_dir))
            manifests[package_dir] = read.data
            logger.debug(
                "JS workspace package: {package} -> {path}",
                package=name,
                path=str(package_dir),
            )
    # Deterministic order: longest name first, then lexicographic by name and
    # by directory, so two copies of one package (a vendored fork, an example
    # tree) resolve the same way on every run and platform.
    packages.sort(key=lambda p: (-len(p[0]), p[0], p[1].as_posix()))
    return JsWorkspace(packages, unread, manifests)


def resolve_js_workspace_import(
    packages: list[tuple[str, Path]],
    import_path: str,
    repo_path: Path,
    require: bool = False,
    conditions: frozenset[str] = frozenset(),
    manifests: Mapping[Path, dict[str, JsonValue]] | None = None,
) -> str | None:
    # Longest package name wins; the remainder of the specifier is the subpath
    # the package's own manifest maps to a file. Returns the repo-relative
    # module path without extension, or None when no first-party package owns
    # the specifier (every third-party import). `conditions` are the
    # importer's tsconfig `customConditions`, selectable beside the
    # module-system ones (issue #2935). `manifests` holds what the walk that
    # listed `packages` read of each (`JsWorkspace.manifests`); a package
    # missing from it has its manifest read now.
    for name, package_dir in packages:
        subpath = _package_subpath(name, import_path)
        if subpath is None:
            continue
        resolved = _package_module(
            package_dir,
            subpath,
            repo_path,
            require,
            conditions,
            (manifests or {}).get(package_dir),
        )
        if resolved is not None:
            return resolved
    return None


def js_workspace_configs(workspace: JsWorkspace, entry: str) -> list[Path]:
    """The files a tsconfig's `extends` entry can name in a first-party
    package, in the order TypeScript asks for them; none when it names no
    such package.

    TypeScript resolves the entry as a `require` of a JSON file: through the
    package's `exports` alone where it declares one, else the path as written
    in the package, and for the package itself or a folder of it the file its
    manifest's `tsconfig` names, then its `tsconfig.json`."""
    for name, package_dir in workspace.packages:
        subpath = _package_subpath(name, entry)
        if subpath is None:
            continue
        targets = _config_targets(workspace.manifests.get(package_dir, {}), subpath)
        paths = [Path(os.path.normpath(package_dir / target)) for target in targets]
        return [
            path
            for path in paths
            if path != package_dir and path.is_relative_to(package_dir)
        ]
    return []


def _config_targets(manifest: dict[str, JsonValue], subpath: str) -> list[str]:
    if cs.JS_PACKAGE_EXPORTS_KEY in manifest:
        exported = _exports_matches(
            manifest[cs.JS_PACKAGE_EXPORTS_KEY],
            subpath,
            require=True,
            conditions=cs.TSCONFIG_EXTENDS_CONDITIONS,
        )
        return [
            target
            for target in exported.paths
            if target.startswith(cs.PATH_CURRENT_DIR)
            and target.endswith(cs.TSCONFIG_EXTENSION)
        ]
    default = f"{subpath}{cs.SEPARATOR_SLASH}{cs.TSCONFIG_FILENAMES[0]}"
    written: JsonValue = subpath
    if subpath == cs.PATH_CURRENT_DIR:
        written = manifest.get(cs.JS_PACKAGE_TSCONFIG_KEY)
    if not isinstance(written, str):
        return [default]
    return [written, f"{written}{cs.TSCONFIG_EXTENSION}", default]


def names_js_workspace_package(
    packages: list[tuple[str, Path]], import_path: str
) -> bool:
    # Whether the specifier names a first-party package or a subpath of one,
    # whether or not a file answers it: adding the file the manifest or the
    # conventional layout points at makes it resolve.
    return any(_package_subpath(name, import_path) is not None for name, _ in packages)


def _package_subpath(name: str, import_path: str) -> str | None:
    # The subpath of package `name` the specifier names, `.` for the package
    # itself; None when it names another package.
    if import_path == name:
        return cs.PATH_CURRENT_DIR
    if import_path.startswith(f"{name}{cs.SEPARATOR_SLASH}"):
        return (
            f"{cs.PATH_CURRENT_DIR}{cs.SEPARATOR_SLASH}{import_path[len(name) + 1 :]}"
        )
    return None


def _package_module(
    package_dir: Path,
    subpath: str,
    repo_path: Path,
    require: bool = False,
    conditions: frozenset[str] = frozenset(),
    manifest: dict[str, JsonValue] | None = None,
) -> str | None:
    if manifest is None:
        manifest = _read_manifest(package_dir, repo_path)
    targets = _manifest_targets(manifest, subpath, require, conditions)
    for target in targets.paths:
        if (module := _source_module(package_dir, target, repo_path)) is not None:
            return module
    if targets.claimed:
        return None
    # The manifest is silent about this subpath, and it describes the
    # PUBLISHED layout, which a source tree need not have at all. Fall back to
    # the subpath as written and under the conventional source root; the
    # on-disk check keeps a wrong guess from minting a phantom module.
    if subpath == cs.PATH_CURRENT_DIR:
        candidates = [cs.JS_INDEX_STEM, f"{cs.JS_SOURCE_DIR}/{cs.JS_INDEX_STEM}"]
    else:
        bare = subpath[2:]
        candidates = [bare, f"{cs.JS_SOURCE_DIR}/{bare}"]
    for candidate in candidates:
        if (module := _source_module(package_dir, candidate, repo_path)) is not None:
            return module
    return None


def _read_manifest(
    package_dir: Path, repo_path: Path | None = None
) -> dict[str, JsonValue]:
    manifest = package_dir / cs.DEP_FILE_PACKAGE_JSON
    # The watcher keeps the packages it found at start-up and reads one's
    # manifest again on a later import; reject symlinks, pipes, and escapes.
    if manifest.is_symlink() or not is_regular_file(manifest):
        return {}
    if repo_path is not None:
        try:
            if not manifest.resolve().is_relative_to(repo_path.resolve()):
                return {}
        except OSError:
            return {}
    try:
        data = loads_json(manifest.read_text(encoding=cs.ENCODING_UTF8_SIG))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _manifest_targets(
    manifest: dict[str, JsonValue],
    subpath: str,
    require: bool = False,
    conditions: frozenset[str] = frozenset(),
) -> _ManifestTargets:
    # Every file the manifest says this subpath names, most specific first.
    # A conditions object (`{"import": .., "require": .., "types": ..}`) points
    # at one artefact family, so each leaf is tried until a source is found.
    # An `exports` map is EXHAUSTIVE: a package that declares one exposes
    # nothing it does not list, not through the legacy entry fields and not
    # through a conventional path, so its mere presence claims every subpath.
    declares_exports = cs.JS_PACKAGE_EXPORTS_KEY in manifest
    matched = _exports_matches(
        manifest.get(cs.JS_PACKAGE_EXPORTS_KEY), subpath, require, conditions
    )
    targets = _ManifestTargets(matched.paths, matched.claimed or declares_exports)
    if not targets.claimed and subpath == cs.PATH_CURRENT_DIR:
        targets.paths.extend(
            value
            for key in cs.JS_PACKAGE_ENTRY_KEYS
            if isinstance(value := manifest.get(key), str)
        )
    return targets


def _exports_matches(
    exports: JsonValue,
    subpath: str,
    require: bool = False,
    conditions: frozenset[str] = frozenset(),
) -> _ManifestTargets:
    # A string, or an object whose keys are all CONDITIONS (`{"import": ..,
    # "require": ..}`) rather than subpaths, declares the package root: it
    # applies whole to `.` and matches no other subpath.
    if isinstance(exports, str) or _is_root_only(exports):
        root = subpath == cs.PATH_CURRENT_DIR
        return _ManifestTargets(
            _leaf_targets(exports, require, conditions) if root else [], root
        )
    if not isinstance(exports, dict):
        return _ManifestTargets([], False)
    matched = [
        match
        for key, value in exports.items()
        if isinstance(key, str)
        and (match := _key_match(key, value, subpath)) is not None
    ]
    if not matched:
        return _ManifestTargets([], False)
    # The best match wins EXCLUSIVELY, as it does in Node: when it names a
    # file this repo does not hold, the subpath is unresolved rather than
    # handed to a lower-precedence key that maps somewhere else entirely. No
    # two keys rank alike: of one length, with one prefix, and both matching
    # the subpath, they are the same key.
    best = max(matched, key=lambda match: (match.exact, match.prefix, match.length))
    # A null target is how a manifest forbids a subpath, so the match stands
    # (nothing else may resolve it) while contributing no path. A pattern's
    # `*` is put in each target it leads to, which picks the same targets as
    # putting it in the whole value first: only keys choose.
    targets = _leaf_targets(best.value, require, conditions)
    if (star := best.star) is not None:
        targets = [target.replace(cs.JS_EXPORTS_WILDCARD, star) for target in targets]
    return _ManifestTargets(targets, True)


def _is_root_only(exports: JsonValue) -> bool:
    return isinstance(exports, dict) and not any(
        isinstance(key, str) and key.startswith(cs.PATH_CURRENT_DIR) for key in exports
    )


def _key_match(key: str, value: JsonValue, subpath: str) -> _KeyMatch | None:
    # An exact key outranks every pattern, as it does in Node; among patterns
    # the longest literal prefix wins, then the longest key.
    if key == subpath:
        return _KeyMatch(True, len(key), len(key), value, None)
    if cs.JS_EXPORTS_WILDCARD not in key:
        return None
    prefix, _, suffix = key.partition(cs.JS_EXPORTS_WILDCARD)
    if not (
        subpath.startswith(prefix)
        and subpath.endswith(suffix)
        and len(subpath) >= len(prefix) + len(suffix)
    ):
        return None
    star = subpath[len(prefix) : len(subpath) - len(suffix) or None]
    return _KeyMatch(False, len(prefix), len(key), value, star)


def _leaf_targets(
    value: JsonValue,
    require: bool = False,
    conditions: frozenset[str] = frozenset(),
) -> list[str]:
    # The strings `value` names, in order: a list's from each of its items,
    # a conditions object's from the first selectable key offering any.
    #
    # A conditions object maps one subpath to several builds, and Node walks
    # it in the order the MANIFEST lists, taking the first key the request
    # can select. Ranking the keys here instead would pick a module the
    # runtime never loads whenever a manifest orders them unusually.
    # Selectable means a module-system condition or `default`: every other
    # one (`browser`, `development`, `react-native`) is chosen by an
    # environment this analysis does not have. A selected key may nest a
    # further conditions map, and when that inner map offers this request
    # nothing, Node abandons the key and carries on to the next rather than
    # failing the whole entry, so an empty branch is skipped. A tsconfig's
    # `customConditions` join the selectable set, still in manifest order, as
    # tsc applies them.
    #
    # Walked on a stack of its own: `json.loads` reads a manifest nested far
    # past the interpreter's recursion limit, and a walk recursing once a
    # level raised RecursionError, so every file importing the package lost
    # its imports. Each value comes wrapped, as a manifest's `null` is one.
    selectable = (
        cs.JS_REQUIRE_CONDITIONS if require else cs.JS_EXPORT_CONDITIONS
    ) | conditions
    stack = [_LeafFrame(iter(((value,),)), False, [])]
    while True:
        frame = stack[-1]
        step = None if frame.first_only and frame.found else next(frame.values, None)
        if step is None:
            stack.pop()
            if not stack:
                return frame.found
            stack[-1].found.extend(frame.found)
            continue
        (inner,) = step
        if isinstance(inner, str):
            frame.found.append(inner)
        elif isinstance(inner, dict):
            selected = ((target,) for key, target in inner.items() if key in selectable)
            stack.append(_LeafFrame(selected, True, []))
        elif isinstance(inner, list):
            stack.append(_LeafFrame(((item,) for item in inner), False, []))


def _source_module(package_dir: Path, target: str, repo_path: Path) -> str | None:
    # A manifest target names the PUBLISHED file, which for a TypeScript
    # package is a build artefact that is never indexed; the graph holds the
    # source it was built from, so the build root is dropped, and dropped in
    # favour of the source root (`./dist/gen/a.js` -> `gen/a.ts`, `src/gen/a.ts`).
    # Every candidate must exist on disk, so a wrong guess resolves to nothing
    # rather than to a phantom module.
    relative = _within_package(target)
    if relative is None:
        return None
    for candidate in _source_candidates(relative):
        base = package_dir / candidate
        if _has_source_file(base):
            return _repo_relative(base, repo_path)
        index = base / cs.JS_INDEX_STEM
        # `os.path.isdir` never raises: `Path.is_dir` did on Python 3.12 and
        # 3.13 inside a folder cgr may not enter (#3750).
        if os.path.isdir(base) and _has_source_file(index):
            return _repo_relative(index, repo_path)
    return None


def _within_package(target: str) -> str | None:
    # The target as a package-relative path, or None when it names something
    # outside the package (an absolute path, a parent escape).
    relative = target
    prefix = f"{cs.PATH_CURRENT_DIR}{cs.SEPARATOR_SLASH}"
    while relative.startswith(prefix):
        relative = relative[len(prefix) :]
    relative = posixpath.normpath(relative)
    escapes = relative.startswith(f"{cs.PATH_PARENT_DIR}{cs.SEPARATOR_SLASH}")
    if (
        PurePosixPath(relative).is_absolute()
        or relative in (cs.PATH_CURRENT_DIR, cs.PATH_PARENT_DIR)
        or escapes
    ):
        return None
    for ext in cs.JS_TS_MODULE_EXTENSIONS:
        if relative.endswith(ext):
            return relative[: -len(ext)]
    return relative


def _source_candidates(relative: str) -> list[str]:
    candidates = [relative]
    head, _, tail = relative.partition(cs.SEPARATOR_SLASH)
    if head in cs.JS_BUILD_OUTPUT_DIRS and tail:
        candidates.append(tail)
        candidates.append(f"{cs.JS_SOURCE_DIR}{cs.SEPARATOR_SLASH}{tail}")
    # A checked-in build output is never indexed, so resolving to one would
    # mint a module qn the graph does not hold and drop the call exactly as
    # an unresolved specifier does.
    return [
        candidate
        for candidate in candidates
        if not any(
            part in cs.IGNORE_PATTERNS for part in PurePosixPath(candidate).parts
        )
    ]


def _has_source_file(base: Path) -> bool:
    # Case-EXACT: a case-insensitive filesystem answers is_file() for the
    # wrong spelling, and the module qn is built from the spelling asked for,
    # so accepting it would name a module the graph never holds.
    # A name that is not UTF-8 is one the walk leaves out (#3722), and one
    # holding a NUL or a surrogate the filesystem cannot take made listing
    # raise ValueError, which ended the run.
    if not is_utf8_name(str(base)):
        return False
    try:
        siblings = {entry.name for entry in base.parent.iterdir()}
    except (OSError, ValueError):
        return False
    return any(f"{base.name}{ext}" in siblings for ext in cs.JS_TS_MODULE_EXTENSIONS)


def _repo_relative(path: Path, repo_path: Path) -> str | None:
    try:
        return path.relative_to(repo_path).as_posix()
    except ValueError:
        return None
