"""Shared TypeScript/JavaScript config (`tsconfig.json`/`jsconfig.json`) helpers.

Lives under `codebase_rag.utils` (outside `codebase_rag.parsers`) so CLI
startup and structural checks can read `tsconfig` rules without importing the
parser stack.
"""

import os
import posixpath
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from .. import constants as cs
from ..types_defs import JsonValue, TsconfigRules
from .json_io import loads_json, strip_jsonc
from .path_utils import is_regular_file, is_symlink_entry, is_utf8_name, walk_tree


class TsPathRule(NamedTuple):
    """One `compilerOptions.paths` entry with its resolving base directories."""

    prefix: str
    suffix: str
    wildcard: bool
    targets: tuple[tuple[Path, str], ...]


def _decode_jsonc_object(text: str) -> dict[str, JsonValue] | None:
    """Decode JSON/JSONC text; returns None for valid non-object JSON, raises ValueError if invalid."""
    for source in (text, strip_jsonc(text)):
        try:
            parsed = loads_json(source)
        except ValueError:
            continue
        return parsed if isinstance(parsed, dict) else None
    raise ValueError("Invalid JSONC")


def parse_jsonc_object(text: str) -> dict[str, JsonValue] | None:
    """Parse JSON/JSONC text into a dict, or None if malformed or non-object."""
    try:
        return _decode_jsonc_object(text)
    except ValueError:
        return None


def load_jsonc(path: Path) -> dict[str, JsonValue] | None:
    """Read a tsconfig/jsconfig file as JSONC; warn once per file version on failure."""
    try:
        stat = path.stat()
    except OSError:
        return None
    try:
        text = path.read_text(encoding=cs.ENCODING_UTF8_SIG)
    except (OSError, UnicodeDecodeError):
        _warn_unparseable_tsconfig(path, stat.st_mtime_ns)
        return None
    try:
        return _decode_jsonc_object(text)
    except ValueError:
        _warn_unparseable_tsconfig(path, stat.st_mtime_ns)
        return None


@lru_cache(maxsize=256)
def _warn_unparseable_tsconfig(path: Path, _mtime_ns: int) -> None:
    logger.warning(
        "Could not read {path} as JSONC; its `paths` and `baseUrl` are ignored, so its alias imports resolve as packages",
        path=path,
    )


def is_tsconfig_folder(name: str) -> bool:
    """Apply the same pruning to the initial walk and incremental edits."""
    return (
        name not in cs.TS_ALIAS_SKIP_DIRS
        and not name.startswith(cs.PATH_CURRENT_DIR)
        and is_utf8_name(name)
    )


def find_tsconfig_files(repo_path: Path) -> list[Path]:
    """Collect project configs in a single root-first walk, at any depth."""
    # Prune before descent and probe only filenames we actually saw.
    found: list[Path] = []
    for directory, subdirs, filenames in walk_tree(repo_path):
        subdirs[:] = sorted(name for name in subdirs if is_tsconfig_folder(name))
        for name in cs.JS_RESOLUTION_CONFIGS:
            if name not in filenames:
                continue
            candidate = Path(directory, name)
            if not is_symlink_entry(candidate) and is_regular_file(candidate):
                found.append(candidate)
    return found


def tsconfig_base_prefix(options: Mapping[str, JsonValue]) -> str:
    """`baseUrl` as a path prefix relative to the tsconfig's own directory."""
    base = options.get(cs.TS_BASE_URL_KEY) or cs.PATH_CURRENT_DIR
    base = str(base).strip(cs.SEPARATOR_SLASH)
    return "" if base in ("", cs.PATH_CURRENT_DIR) else base + cs.SEPARATOR_SLASH


def tsconfig_dir_prefix(cfg: Path, repo_path: Path) -> str:
    parent = cfg.parent
    if parent == repo_path:
        return ""
    return parent.relative_to(repo_path).as_posix() + cs.SEPARATOR_SLASH


def tsconfig_extends_entries(extends_val: JsonValue) -> list[str]:
    """String `extends` specifiers in override order (last entry first)."""
    raw = extends_val if isinstance(extends_val, list) else [extends_val]
    return [entry for entry in reversed(raw) if isinstance(entry, str) and entry]


class ConfigBase(NamedTuple):
    """A candidate for `extends` and the directory it may not leave."""

    path: Path
    root: Path
    exact: bool = False


type PackageBases = Callable[[str], Iterable[ConfigBase]]
type ConfigParents = Callable[[Mapping[str, JsonValue], Path], list[Path]]


def _config_file(
    base: ConfigBase, repo_path: Path, extended_keys: set[str] | None
) -> Path | None:
    path = Path(os.path.normpath(base.path))
    if path == base.root or not path.is_relative_to(base.root):
        return None
    # Track even missing targets so a later addition can change an import.
    candidates = [path]
    if not base.exact and path.suffix != cs.TSCONFIG_EXTENSION:
        candidates.append(path.with_name(path.name + cs.TSCONFIG_EXTENSION))
    for candidate in candidates:
        if extended_keys is not None:
            extended_keys.add(candidate.relative_to(repo_path).as_posix())
        if not is_regular_file(candidate):
            continue
        try:
            # Do not follow a link in any component, even back into the repo.
            if candidate.resolve(
                strict=True
            ) == repo_path.resolve() / candidate.relative_to(repo_path):
                return candidate
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def tsconfig_extends(
    data: Mapping[str, JsonValue],
    cfg: Path,
    repo_path: Path,
    package_bases: PackageBases | None = None,
    extended_keys: set[str] | None = None,
) -> list[Path]:
    """Resolve each base within its package or repo, last entry first."""
    found: list[Path] = []
    for entry in tsconfig_extends_entries(data.get(cs.TS_EXTENDS_KEY)):
        targets: Iterable[ConfigBase]
        if entry.startswith(cs.PATH_CURRENT_DIR):
            targets = (ConfigBase(cfg.parent / entry, repo_path),)
        elif package_bases is not None:
            targets = package_bases(entry)
        else:
            continue
        for target in targets:
            if path := _config_file(target, repo_path, extended_keys):
                found.append(path)
                break
    return found


def resolve_tsconfig_extends_rel(
    extends_val: JsonValue,
    cfg_rel: str,
    repo_root: Path,
    file_exists: Callable[[str], bool],
) -> list[str]:
    """In-repo relative paths `cfg_rel` extends, checked via `file_exists`."""
    repo_resolved = repo_root.resolve()
    cfg_dir = (repo_root / cfg_rel).parent
    out: list[str] = []
    for entry in tsconfig_extends_entries(extends_val):
        if not entry.startswith(cs.PATH_CURRENT_DIR):
            continue
        cand = cfg_dir / entry
        if cand.suffix != cs.TSCONFIG_EXTENSION:
            cand = Path(f"{cand}{cs.TSCONFIG_EXTENSION}")
        try:
            rel = cand.resolve().relative_to(repo_resolved).as_posix()
        except ValueError:
            continue
        if file_exists(rel):
            out.append(rel)
    return out


def _alias_from_entry(
    pattern: JsonValue, targets: JsonValue, target_root: str
) -> tuple[str, str, bool] | None:
    if not isinstance(targets, list) or not targets:
        return None
    target = targets[0]
    if not isinstance(pattern, str) or not isinstance(target, str):
        return None
    if pattern.endswith(cs.GLOB_ALL) and cs.GLOB_ALL in target:
        return (
            pattern[: -len(cs.GLOB_ALL)],
            target_root + target[: target.index(cs.GLOB_ALL)],
            True,
        )
    if cs.GLOB_ALL not in pattern:
        return (pattern, target_root + target, False)
    return None


def _options_by_precedence(
    config: Path, repo_path: Path, parents: ConfigParents
) -> Iterator[tuple[str, Mapping[str, JsonValue]]]:
    """Visit the child first, then each parent in TypeScript override order."""
    seen: set[Path] = set()
    pending = [config]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if not (data := load_jsonc(current)):
            continue
        if isinstance(options := data.get(cs.TS_COMPILER_OPTIONS_KEY), dict):
            yield tsconfig_dir_prefix(current, repo_path), options
        pending.extend(reversed(parents(data, current)))


def _tsconfig_rules(
    cfg: Path, repo_path: Path, governs: bool, parents: ConfigParents
) -> TsconfigRules:
    base_url: str | None = None
    conditions: frozenset[str] | None = None
    paths: dict[str, JsonValue] | None = None
    paths_dir = ""
    for directory, options in _options_by_precedence(cfg, repo_path, parents):
        # Even an empty paths object replaces the entire inherited table.
        if paths is None and isinstance(mapping := options.get(cs.TS_PATHS_KEY), dict):
            paths, paths_dir = mapping, directory
        if base_url is None and isinstance(options.get(cs.TS_BASE_URL_KEY), str):
            base_url = directory + tsconfig_base_prefix(options)
        if conditions is None and isinstance(
            declared := options.get("customConditions"), list
        ):
            conditions = frozenset(c for c in declared if isinstance(c, str))
    base = paths_dir if base_url is None else base_url
    return TsconfigRules(
        path=cfg.relative_to(repo_path).as_posix(),
        directory=tsconfig_dir_prefix(cfg, repo_path),
        aliases=tuple(
            alias
            for pattern, targets in (paths or {}).items()
            if (alias := _alias_from_entry(pattern, targets, base)) is not None
        ),
        governs=governs,
        base_url=base_url,
        custom_conditions=conditions or frozenset(),
    )


class TsconfigIndex:
    """One snapshot shared by import resolution, incremental sync and rename."""

    __slots__ = ("configs", "extended_keys", "_governing")

    def __init__(
        self,
        repo_path: Path,
        files: Iterable[Path],
        package_bases: PackageBases | None = None,
        vite_aliases: Callable[[Path, str], tuple[tuple[str, str, bool], ...]]
        | None = None,
    ) -> None:
        configs: list[TsconfigRules] = []
        extended_keys: set[str] = set()
        self._governing: dict[str, TsconfigRules] = {}

        def parents(data: Mapping[str, JsonValue], config: Path) -> list[Path]:
            return tsconfig_extends(
                data, config, repo_path, package_bases, extended_keys
            )

        for cfg in files:
            directory = tsconfig_dir_prefix(cfg, repo_path)
            if cfg.name in cs.VITE_CONFIG_FILENAMES:
                if not vite_aliases or not (aliases := vite_aliases(cfg, directory)):
                    continue
                if owner := self._governing.get(directory):
                    # TS paths win ties, including when a jsconfig coexists.
                    self._governing[directory] = owner._replace(
                        aliases=owner.aliases + aliases
                    )
                    continue
                inherited = self.nearest(cfg.parent.relative_to(repo_path).parts)
                rule = TsconfigRules(
                    path=cfg.relative_to(repo_path).as_posix(),
                    directory=directory,
                    aliases=inherited.aliases + aliases if inherited else aliases,
                    governs=True,
                    base_url=inherited.base_url if inherited else None,
                    custom_conditions=inherited.custom_conditions
                    if inherited
                    else frozenset(),
                )
            else:
                rule = _tsconfig_rules(
                    cfg, repo_path, directory not in self._governing, parents
                )
            configs.append(rule)
            if rule.governs:
                self._governing[directory] = rule
        self.configs = tuple(
            self._governing[rule.directory] if rule.governs else rule
            for rule in configs
        )
        self.extended_keys = frozenset(extended_keys)

    def nearest(self, parts: Sequence[str]) -> TsconfigRules | None:
        # Use real path components. A dotted folder such as web.demo must
        # not pick the mapping from its sibling web.
        if not self._governing:
            return None
        directory = cs.SEPARATOR_SLASH.join(parts)
        while directory:
            if rule := self._governing.get(directory + cs.SEPARATOR_SLASH):
                return rule
            directory = directory.rpartition(cs.SEPARATOR_SLASH)[0]
        return self._governing.get("")


def ts_alias_candidates(
    import_path: str, aliases: Sequence[tuple[str, str, bool]]
) -> list[tuple[int, str]]:
    """`(prefix_length, raw_target)` for every tsconfig alias matching `import_path`."""
    candidates: list[tuple[int, str]] = []
    for prefix, target_prefix, is_wildcard in aliases:
        if is_wildcard and import_path.startswith(prefix):
            candidates.append((len(prefix), target_prefix + import_path[len(prefix) :]))
        elif not is_wildcard and import_path == prefix:
            candidates.append((len(prefix), target_prefix))
    return candidates


def ts_alias_target(raw_path: str) -> str | None:
    """Normalized extensionless alias target, or None if empty or escaping repo root."""
    path = raw_path
    for ext in cs.JS_TS_MODULE_EXTENSIONS:
        if path.endswith(ext):
            path = path[: -len(ext)]
            break
    normalized = posixpath.normpath(path)
    if normalized in (cs.PATH_CURRENT_DIR, "") or normalized.startswith(
        cs.PATH_PARENT_DIR
    ):
        return None
    return normalized


def is_in_repo_first_party(candidate: Path, repo_resolved: Path) -> bool:
    try:
        rel = candidate.resolve().relative_to(repo_resolved)
    except ValueError:
        return False
    return "node_modules" not in rel.parts


def match_ts_wildcard_rule(
    rule: TsPathRule, spec: str
) -> tuple[tuple[int, int], str] | None:
    if (
        not spec.startswith(rule.prefix)
        or not spec.endswith(rule.suffix)
        or len(spec) < len(rule.prefix) + len(rule.suffix)
    ):
        return None
    end = len(spec) - len(rule.suffix) if rule.suffix else len(spec)
    return (len(rule.prefix), len(rule.suffix)), spec[len(rule.prefix) : end]


def best_ts_path_match(
    rules: tuple[TsPathRule, ...], spec: str
) -> tuple[TsPathRule, str] | None:
    """Best matching `TsPathRule` and wildcard capture for `spec`."""
    best: tuple[TsPathRule, str] | None = None
    best_score = (-1, -1)
    for rule in rules:
        if not rule.wildcard:
            if spec == rule.prefix:
                return rule, ""
            continue
        matched = match_ts_wildcard_rule(rule, spec)
        if matched is not None and matched[0] > best_score:
            best_score, best = matched[0], (rule, matched[1])
    return best


def _rule_from_entry(
    pattern: JsonValue, targets_raw: JsonValue, base_dir: Path
) -> TsPathRule | None:
    if not isinstance(pattern, str) or not isinstance(targets_raw, list):
        return None
    targets = tuple(
        (base_dir, posixpath.normpath(t) if t else ".")
        for t in targets_raw
        if isinstance(t, str) and t
    )
    if not targets:
        return None
    if "*" in pattern:
        prefix, _, suffix = pattern.partition("*")
        return TsPathRule(prefix, suffix, True, targets)
    return TsPathRule(pattern, "", False, targets)


def parse_ts_path_rules(paths_raw: JsonValue, base_dir: Path) -> list[TsPathRule]:
    """Parse `compilerOptions.paths` preserving all fallback targets and suffix wildcards."""
    if not isinstance(paths_raw, dict):
        return []
    return [
        rule
        for pattern, targets_raw in paths_raw.items()
        if (rule := _rule_from_entry(pattern, targets_raw, base_dir)) is not None
    ]


def _inherit_ts_config_rules(
    repo_root: Path,
    cfg_rel: str,
    extends_val: JsonValue,
    read_text: Callable[[str], str | None],
    file_exists: Callable[[str], bool],
    next_seen: frozenset[str],
) -> tuple[list[TsPathRule] | None, Path | None]:
    inherited_rules: list[TsPathRule] | None = None
    inherited_base: Path | None = None
    for parent_rel in resolve_tsconfig_extends_rel(
        extends_val, cfg_rel, repo_root, file_exists
    ):
        p_rules, p_base = _extract_ts_rules_from_config(
            repo_root, parent_rel, read_text, file_exists, next_seen
        )
        if inherited_rules is None and p_rules is not None:
            inherited_rules = p_rules
        if inherited_base is None and p_base is not None:
            inherited_base = p_base
    return inherited_rules, inherited_base


def _extract_ts_rules_from_config(
    repo_root: Path,
    cfg_rel: str,
    read_text: Callable[[str], str | None],
    file_exists: Callable[[str], bool],
    seen: frozenset[str],
) -> tuple[list[TsPathRule] | None, Path | None]:
    if cfg_rel in seen:
        return None, None
    text = read_text(cfg_rel)
    data = parse_jsonc_object(text) if text is not None else None
    if data is None:
        return None, None
    options = data.get(cs.TS_COMPILER_OPTIONS_KEY)
    opts = options if isinstance(options, dict) else {}
    cfg_dir = (repo_root / cfg_rel).parent
    own_base_raw = opts.get(cs.TS_BASE_URL_KEY)
    own_base = (cfg_dir / own_base_raw) if isinstance(own_base_raw, str) else None
    inherited_rules, inherited_base = _inherit_ts_config_rules(
        repo_root,
        cfg_rel,
        data.get(cs.TS_EXTENDS_KEY),
        read_text,
        file_exists,
        seen | {cfg_rel},
    )
    effective_base = own_base or inherited_base
    paths_raw = opts.get(cs.TS_PATHS_KEY)
    if isinstance(paths_raw, dict):
        paths_base = effective_base if effective_base is not None else cfg_dir
        return parse_ts_path_rules(paths_raw, paths_base), effective_base
    return inherited_rules, effective_base


def _dir_ts_path_rules(
    repo_root: Path,
    found_cfgs: list[str],
    read_text: Callable[[str], str | None],
    file_exists: Callable[[str], bool],
) -> tuple[TsPathRule, ...]:
    rules: list[TsPathRule] = []
    for cfg_rel in found_cfgs:
        cfg_rules, _ = _extract_ts_rules_from_config(
            repo_root, cfg_rel, read_text, file_exists, frozenset()
        )
        rules.extend(cfg_rules or [])
    return tuple(rules)


def load_governing_ts_path_rules(
    repo_root: Path,
    dir_parts: tuple[str, ...],
    read_text: Callable[[str], str | None],
    file_exists: Callable[[str], bool],
) -> tuple[TsPathRule, ...]:
    """Walk up from `dir_parts` to the nearest tsconfig/jsconfig dir and load its `paths`."""
    cur = dir_parts
    while True:
        prefix = "/".join(cur)
        found_cfgs = [
            cfg_rel
            for name in cs.TSCONFIG_FILENAMES
            if file_exists(cfg_rel := f"{prefix}/{name}" if prefix else name)
        ]
        if found_cfgs:
            return _dir_ts_path_rules(repo_root, found_cfgs, read_text, file_exists)
        if not cur:
            return ()
        cur = cur[:-1]
