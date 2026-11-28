"""What a Lean name or an `import` refers to, across the project.

Lean's names are global: `import A` makes every declaration of `A`, and of
everything `A` imports, visible under its full name, and a name written
short is completed by the namespaces open where it is written. cgr's
qualified names are per file, `<module>.<Lean name>`, so the same question
is asked here in two steps: which Lean names can the written one stand for
(`lean_candidates`), and which declaration in the project has one of them
(`LeanNames.resolve`).

An `import A.B.C` names the file `A/B/C.lean` under a source root, and the
source does not say where the roots are. `LeanNames.module_for` takes the
repository, a directory with a lakefile and each `srcDir` a lakefile
declares, the nearest the importing file is under first; and only when no such root
holds the file, any directory the importing file itself is under.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from ... import constants as cs
from ...types_defs import FunctionRegistryTrieProtocol, NodeType
from ...utils.qn_markers import strip_dup_marker
from .recovery import CODE, code_mask
from .utils import LeanScope

_ROOT_PREFIX = cs.LEAN_ROOT_NAMESPACE + cs.SEPARATOR_DOT
_GUILLEMETS = str.maketrans("", "", "«»")
_SRC_DIR = re.compile(cs.LEAN_SRC_DIR_PATTERN.encode(cs.ENCODING_UTF8))


class _Module(NamedTuple):
    qualified_name: str
    # The directories above the dotted path, from the repository: the source
    # root this module would be imported from.
    root: tuple[str, ...]


class _Declared(NamedTuple):
    qualified_name: str
    module_qn: str


class LeanLookup(NamedTuple):
    # Whether the project declares the name at all.
    declared: bool
    # Which declaration it is; None when it is not declared, or is declared
    # in two files with nothing to choose between them.
    qualified_name: str | None
    # Whether the asking file's imports reach the declaration, as Lean needs
    # them to. False for the only declaration of the name in a file nothing
    # imports: the best there is, and a guess.
    imported: bool = False


def _open_forms(scope: LeanScope, namespaces: list[str]) -> list[list[str]]:
    # The full names each namespace opened whole can be, in the order it was
    # opened. Lean finds an opened namespace as it finds a name: `open B`
    # under `namespace A` opens `A.B` where there is one, and `open A B C`
    # opens `A.B.C` through the `A.B` it opened before. A root `B` comes last.
    forms: list[list[str]] = []
    for opened in scope.opened:
        nearer = [f"{namespace}.{opened}" for namespace in namespaces]
        nearer.extend(f"{form}.{opened}" for earlier in forms for form in earlier)
        kept = [form for form in dict.fromkeys(nearer) if form != opened][
            : cs.LEAN_OPEN_FORMS_LIMIT - 1
        ]
        forms.append([*kept, opened])
    return forms


def lean_candidates(written: str, scope: LeanScope) -> list[str]:
    """The full Lean names `written` can stand for where `scope` holds, in
    the order they are tried: under each open namespace, innermost first;
    as written; then under what `open` brought in. `_root_.A.b` is `A.b`
    and nothing else."""
    if written.startswith(_ROOT_PREFIX):
        return [written.removeprefix(_ROOT_PREFIX)]
    found: list[str] = []
    namespaces = [
        cs.SEPARATOR_DOT.join(scope.namespace[:depth])
        for depth in range(len(scope.namespace), 0, -1)
    ]
    forms = _open_forms(scope, namespaces)
    found.extend(f"{namespace}.{written}" for namespace in namespaces)
    head, dot, rest = written.partition(cs.SEPARATOR_DOT)
    alias = scope.opened_names.get(head)
    if alias is not None:
        # `open B (f)` makes `f` what `B.f` named where the open was written:
        # `A.B.f` under `namespace A`, or after `open A`, there; what is open
        # where `f` is used does not change it.
        found.extend(lean_candidates(f"{alias.target}{dot}{rest}", alias.scope))
    found.append(written)
    for opened, opened_forms in zip(scope.opened, forms):
        if head in scope.hidden.get(opened, ()):
            continue
        found.extend(f"{form}.{written}" for form in opened_forms)
    return list(dict.fromkeys(found))


def _toml_src_dirs(text: str) -> list[str]:
    # Every `srcDir` of a `lakefile.toml`: the package's, and each target's
    # (`[[lean_lib]]`). A file TOML cannot read declares none.
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    tables = [table]
    for value in table.values():
        if isinstance(value, list):
            tables.extend(item for item in value if isinstance(item, dict))
    return [
        value
        for each in tables
        if isinstance(value := each.get(cs.LEAN_SRC_DIR_KEY), str)
    ]


def _lean_src_dirs(text: str) -> list[str]:
    # Every `srcDir := "..."` written as code in a `lakefile.lean`, not in a
    # comment or a string.
    raw = text.encode(cs.ENCODING_UTF8)
    mask = code_mask(raw)
    return [
        found.group(1).decode(cs.ENCODING_UTF8)
        for found in _SRC_DIR.finditer(raw)
        if mask[found.start()] == CODE
    ]


class LeanNames:
    """The project's Lean modules and declarations, by the names Lean code
    writes them with. Built from the indexer's own maps on first use; `reset`
    drops what was built when files change."""

    __slots__ = (
        "_repo_path",
        "_module_paths",
        "_registry",
        "_import_mapping",
        "_private_imports",
        "_owners",
        "_modules",
        "_module_count",
        "_declared",
        "_registry_size",
        "_package_roots",
        "_src_dirs",
        "_closures",
    )

    def __init__(
        self,
        repo_path: Path,
        module_paths: Mapping[str, Path],
        registry: FunctionRegistryTrieProtocol | None,
        import_mapping: Mapping[str, Mapping[str, str]],
        private_imports: Mapping[str, AbstractSet[str]],
        owners: Mapping[str, str],
    ) -> None:
        self._repo_path = repo_path
        self._module_paths = module_paths
        self._registry = registry
        self._import_mapping = import_mapping
        self._private_imports = private_imports
        self._owners = owners
        self._modules: dict[str, list[_Module]] | None = None
        self._module_count = -1
        self._declared: dict[str, list[_Declared]] | None = None
        self._registry_size = -1
        self._package_roots: dict[tuple[str, ...], bool] = {}
        self._src_dirs: dict[tuple[str, ...], frozenset[tuple[str, ...]]] = {}
        self._closures: dict[str, frozenset[str]] = {}

    def reset(self) -> None:
        self._modules = None
        self._declared = None
        self._package_roots = {}
        self._src_dirs = {}
        self._closures = {}

    # -- modules ---------------------------------------------------------

    def is_lean_module(self, module_qn: str) -> bool:
        path = self._module_paths.get(module_qn)
        return path is not None and path.suffix == cs.EXT_LEAN

    def _relative_parts(self, path: Path) -> tuple[str, ...] | None:
        try:
            relative = path.relative_to(self._repo_path)
        except ValueError:
            return None
        return relative.with_suffix("").parts

    def _module_index(self) -> dict[str, list[_Module]]:
        if self._modules is not None and self._module_count == len(self._module_paths):
            return self._modules
        index: dict[str, list[_Module]] = {}
        for module_qn, path in sorted(self._module_paths.items()):
            if path.suffix != cs.EXT_LEAN:
                continue
            parts = self._relative_parts(path)
            if not parts:
                continue
            for start in range(len(parts)):
                dotted = cs.SEPARATOR_DOT.join(parts[start:])
                index.setdefault(dotted, []).append(_Module(module_qn, parts[:start]))
        self._modules = index
        self._module_count = len(self._module_paths)
        self._closures = {}
        return index

    def _is_package_root(self, root: tuple[str, ...]) -> bool:
        # A directory Lake builds from: one with a lakefile, or a `srcDir`
        # one declares. Lake's default source directory is the package's
        # own, so a directory beside the lakefile is not one of itself.
        known = self._package_roots.get(root)
        if known is None:
            known = self._has_lakefile(root) or any(
                root in self._source_dirs(root[:depth]) for depth in range(len(root))
            )
            self._package_roots[root] = known
        return known

    def _has_lakefile(self, root: tuple[str, ...]) -> bool:
        directory = self._repo_path.joinpath(*root)
        return any((directory / name).is_file() for name in cs.LEAN_LAKEFILES)

    def _source_dirs(self, root: tuple[str, ...]) -> frozenset[tuple[str, ...]]:
        # The `srcDir`s the lakefiles in `root` declare, from the repository.
        known = self._src_dirs.get(root)
        if known is not None:
            return known
        found: set[tuple[str, ...]] = set()
        directory = self._repo_path.joinpath(*root)
        for name in cs.LEAN_LAKEFILES:
            try:
                text = (directory / name).read_text(encoding=cs.ENCODING_UTF8)
            except (OSError, UnicodeDecodeError):
                continue
            written = (
                _toml_src_dirs(text)
                if name == cs.PKG_LAKEFILE_TOML
                else _lean_src_dirs(text)
            )
            for value in written:
                path = PurePosixPath(value)
                if cs.PATH_PARENT_DIR in path.parts or path.is_absolute():
                    continue
                found.add((*root, *(part for part in path.parts if part != ".")))
        known = frozenset(found)
        self._src_dirs[root] = known
        return known

    def module_for(self, dotted: str, importer_qn: str) -> str | None:
        """The project module `import <dotted>` names from `importer_qn`, or
        None when the project holds no such file, or holds two and nothing
        says which."""
        found = self._module_index().get(dotted.translate(_GUILLEMETS))
        if not found:
            return None
        importer = self._module_paths.get(importer_qn)
        importer_parts = self._relative_parts(importer) if importer else None
        directory = importer_parts[:-1] if importer_parts else ()
        # A source root the importer is under is its own package's, and the
        # deepest is the nearest. A directory with no lakefile is not one:
        # `import Util` from `Lib/User.lean` is the repository's `Util.lean`,
        # not `Lib/Util.lean`.
        own = [
            module for module in found if directory[: len(module.root)] == module.root
        ]
        rooted = [
            module
            for module in own
            if not module.root or self._is_package_root(module.root)
        ]
        if rooted:
            return max(rooted, key=lambda module: len(module.root)).qualified_name
        packages = [module for module in found if self._is_package_root(module.root)]
        if len(packages) == 1:
            return packages[0].qualified_name
        # No source root holds the path: the nearest directory the importer
        # is under is the best there is.
        if own and not packages:
            return max(own, key=lambda module: len(module.root)).qualified_name
        return None

    def is_ambiguous_import(self, dotted: str) -> bool:
        """Whether more than one package of the project holds the path, so
        that an import of it that `module_for` could not place is one of the
        project's and not a library's."""
        found = self._module_index().get(dotted.translate(_GUILLEMETS), ())
        return sum(self._is_package_root(module.root) for module in found) > 1

    def imported_modules(self, module_qn: str) -> frozenset[str]:
        """Every project module `module_qn` imports, directly or through an
        import that passes it on, itself included: what its names can come
        from. A file's own imports are all its own; past them, an import a
        module keeps to itself (`import` in a `module` file) is not followed."""
        cached = self._closures.get(module_qn)
        if cached is not None:
            return cached
        self._module_index()
        seen = {module_qn}
        pending = [module_qn]
        while pending:
            current = pending.pop()
            kept = (
                frozenset()
                if current == module_qn
                else self._private_imports.get(current, frozenset())
            )
            for dotted in self._import_mapping.get(current, {}).values():
                if dotted in kept:
                    continue
                target = self.module_for(dotted, current)
                if target is not None and target not in seen:
                    seen.add(target)
                    pending.append(target)
        closure = frozenset(seen)
        self._closures[module_qn] = closure
        return closure

    # -- declarations ----------------------------------------------------

    def _owning_module(self, qualified_name: str) -> str | None:
        # The module that registered the declaration; the longest prefix of
        # its qualified name that is a Lean module only for one not recorded.
        # `Geo.lean`'s `Geo.Point` is `P.Geo.Geo.Point`, which is also a name
        # under `Geo/Geo.lean`'s module `P.Geo.Geo`.
        owner = self._owners.get(strip_dup_marker(qualified_name))
        if (
            owner is not None
            and qualified_name.startswith(owner + cs.SEPARATOR_DOT)
            and self.is_lean_module(owner)
        ):
            return owner
        position = len(qualified_name)
        while (position := qualified_name.rfind(cs.SEPARATOR_DOT, 0, position)) > 0:
            prefix = qualified_name[:position]
            if self.is_lean_module(prefix):
                return prefix
        return None

    def _declaration_index(self) -> dict[str, list[_Declared]]:
        registry = self._registry
        if registry is None:
            return {}
        if self._declared is not None and self._registry_size == len(registry.keys()):
            return self._declared
        index: dict[str, list[_Declared]] = {}
        for qualified_name in sorted(registry.keys()):
            module_qn = self._owning_module(qualified_name)
            if module_qn is None:
                continue
            name = strip_dup_marker(qualified_name[len(module_qn) + 1 :])
            index.setdefault(name, []).append(_Declared(qualified_name, module_qn))
        self._declared = index
        self._registry_size = len(registry.keys())
        return index

    def declaring_module(self, qualified_name: str) -> str | None:
        """The Lean module a registered declaration is written in."""
        return self._owning_module(qualified_name)

    def _pick(self, declared: list[_Declared], module_qn: str) -> LeanLookup:
        # One name declared in several files: the file asking, then what it
        # imports, then the only one there is. Two that nothing tells apart
        # are not guessed between.
        own = [entry for entry in declared if entry.module_qn == module_qn]
        if own:
            return LeanLookup(True, min(entry.qualified_name for entry in own), True)
        imported = self.imported_modules(module_qn)
        reachable = [entry for entry in declared if entry.module_qn in imported]
        pool = reachable or declared
        modules = {entry.module_qn for entry in pool}
        if len(modules) != 1:
            return LeanLookup(True, None)
        return LeanLookup(
            True, min(entry.qualified_name for entry in pool), bool(reachable)
        )

    def lookup(
        self,
        name: str,
        module_qn: str,
        kinds: frozenset[NodeType] | None = None,
    ) -> LeanLookup:
        """Whether the project declares the full Lean name `name` (as one of
        `kinds`, when given), and which declaration that is seen from
        `module_qn`: none when two files declare it and nothing tells them
        apart."""
        registry = self._registry
        if registry is None:
            return LeanLookup(False, None)
        declared = [
            entry
            for entry in self._declaration_index().get(name, ())
            if (kinds is None or registry.get(entry.qualified_name) in kinds)
            # A `private` declaration is its own file's alone.
            and (
                entry.module_qn == module_qn
                or not registry.is_module_private(entry.qualified_name)
            )
        ]
        if not declared:
            return LeanLookup(False, None)
        return self._pick(declared, module_qn)

    def find(
        self,
        candidates: Iterable[str],
        module_qn: str,
        kinds: frozenset[NodeType] | None = None,
        excluding: str | None = None,
    ) -> LeanLookup:
        """The declaration the first of `candidates` names that `module_qn`
        can see, of `kinds` only when given; failing one, the first it cannot
        see, which is a guess: an unimported `N.f` nearer in scope must not
        hide the imported `f` Lean would find. A candidate that names
        `excluding` is passed over: a type is not its own base. Declared but
        settled by none, it is `LeanLookup(True, None)`."""
        fallback: LeanLookup | None = None
        declared = False
        for name in candidates:
            found = self.lookup(name, module_qn, kinds)
            if not found.declared:
                continue
            declared = True
            if found.qualified_name is None or found.qualified_name == excluding:
                continue
            if found.imported:
                return found
            if fallback is None:
                fallback = found
        return fallback if fallback is not None else LeanLookup(declared, None)

    def resolve(
        self,
        candidates: Iterable[str],
        module_qn: str,
        kinds: frozenset[NodeType] | None = None,
        excluding: str | None = None,
    ) -> str | None:
        """The qualified name `find` settles on, or None."""
        return self.find(candidates, module_qn, kinds, excluding).qualified_name
