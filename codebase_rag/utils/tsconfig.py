"""Shared TypeScript/JavaScript config (`tsconfig.json`/`jsconfig.json`) helpers.

Lives under `codebase_rag.utils` (outside `codebase_rag.parsers`) so CLI
startup and structural checks can read `tsconfig` rules without importing the
parser stack.
"""

import os
import posixpath
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from .. import constants as cs
from ..types_defs import JsonValue, TsconfigRules
from .json_io import loads_json, strip_jsonc
from .path_utils import is_regular_file, is_utf8_name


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


def _child_dirs(path: Path) -> list[Path]:
    # Prune dependency/build/VCS, hidden, and non-UTF-8 folders at traversal time (#3722).
    try:
        return sorted(
            child
            for child in path.iterdir()
            if child.is_dir()
            and child.name not in cs.TS_ALIAS_SKIP_DIRS
            and not child.name.startswith(cs.PATH_CURRENT_DIR)
            and is_utf8_name(child.name)
        )
    except OSError:
        return []


def find_tsconfig_files(repo_path: Path) -> list[Path]:
    """Find tsconfig/jsconfig files at the repo root and up to two levels down, root first."""
    level_one = _child_dirs(repo_path)
    search_dirs = [repo_path, *level_one]
    for child in level_one:
        search_dirs.extend(_child_dirs(child))
    return [
        candidate
        for directory in search_dirs
        for name in cs.TSCONFIG_FILENAMES
        # `is_regular_file` never raises PermissionError on unreadable dirs (#3748).
        if is_regular_file(candidate := directory / name)
    ]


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


def dotted_dir(directory: str) -> str:
    return directory.replace(cs.SEPARATOR_SLASH, cs.SEPARATOR_DOT)


def tsconfig_extends_entries(extends_val: JsonValue) -> list[str]:
    """Relative `extends` specifiers in override order (last entry first)."""
    raw = extends_val if isinstance(extends_val, list) else [extends_val]
    return [
        entry
        for entry in reversed(raw)
        if isinstance(entry, str) and entry.startswith(cs.PATH_CURRENT_DIR)
    ]


def tsconfig_extends(
    data: Mapping[str, JsonValue], cfg: Path, repo_path: Path
) -> list[Path]:
    """In-repo configs `cfg` extends, most-overriding first (skips package bases)."""
    found: list[Path] = []
    for entry in tsconfig_extends_entries(data.get("extends")):
        target = Path(os.path.normpath(cfg.parent / entry))
        if not is_regular_file(target):
            target = target.with_name(f"{target.name}{cs.TSCONFIG_EXTENSION}")
        if is_regular_file(target) and target.is_relative_to(repo_path):
            found.append(target)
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


def parse_tsconfig_aliases(
    data: Mapping[str, JsonValue], dir_prefix: str
) -> list[tuple[str, str, bool]]:
    """Parse one tsconfig's `compilerOptions.paths` into `(match_prefix, target_prefix, is_wildcard)`."""
    options = data.get(cs.TS_COMPILER_OPTIONS_KEY)
    if not isinstance(options, dict):
        return []
    paths = options.get(cs.TS_PATHS_KEY)
    if not isinstance(paths, dict):
        return []
    target_root = dir_prefix + tsconfig_base_prefix(options)
    return [
        alias
        for pattern, targets in paths.items()
        if (alias := _alias_from_entry(pattern, targets, target_root)) is not None
    ]


def _walk_extends[T](
    cfg: Path,
    repo_path: Path,
    extract: Callable[[Path, Mapping[str, JsonValue]], T | None],
    seen: frozenset[Path],
) -> T | None:
    data = load_jsonc(cfg) if cfg not in seen else None
    if not data:
        return None
    if (value := extract(cfg, data)) is not None:
        return value
    next_seen = seen | {cfg}
    for parent in tsconfig_extends(data, cfg, repo_path):
        if (
            inherited := _walk_extends(parent, repo_path, extract, next_seen)
        ) is not None:
            return inherited
    return None


def _own_custom_conditions(
    _cfg: Path, data: Mapping[str, JsonValue]
) -> frozenset[str] | None:
    options = data.get(cs.TS_COMPILER_OPTIONS_KEY)
    if isinstance(options, dict) and isinstance(
        declared := options.get("customConditions"), list
    ):
        return frozenset(c for c in declared if isinstance(c, str))
    return None


def tsconfig_base_url(
    cfg: Path, repo_path: Path, seen: frozenset[Path] = frozenset()
) -> str | None:
    """Repo-relative prefix for `cfg`'s effective `baseUrl`, following `extends`."""

    def _own_base(path: Path, data: Mapping[str, JsonValue]) -> str | None:
        options = data.get(cs.TS_COMPILER_OPTIONS_KEY)
        if isinstance(options, dict) and options.get(cs.TS_BASE_URL_KEY):
            return tsconfig_dir_prefix(path, repo_path) + tsconfig_base_prefix(options)
        return None

    return _walk_extends(cfg, repo_path, _own_base, seen)


def ts_base_urls(
    rules: Iterable[TsconfigRules],
) -> tuple[tuple[str, str | None], ...]:
    """`(dotted_dir, effective_base_url)` for governing configs, deepest first."""
    governing = [
        (dotted_dir(rule.directory), rule.base_url)
        for rule in rules
        if rule.governs_base_url
    ]
    return tuple(sorted(governing, key=lambda item: -len(item[0])))


def tsconfig_custom_conditions(
    cfg: Path, repo_path: Path, seen: frozenset[Path] = frozenset()
) -> frozenset[str] | None:
    """`cfg`'s effective `customConditions` (replaced, not merged), following `extends`."""
    return _walk_extends(cfg, repo_path, _own_custom_conditions, seen)


def ts_custom_conditions(
    rules: Iterable[TsconfigRules],
) -> tuple[tuple[str, frozenset[str]], ...]:
    """`(dir_prefix, customConditions)` for governing configs, deepest first (#2935)."""
    governing = [
        (rule.directory, rule.custom_conditions)
        for rule in rules
        if rule.governs_conditions
    ]
    return tuple(sorted(governing, key=lambda item: -len(item[0])))


def load_tsconfig_rules(repo_path: Path) -> tuple[TsconfigRules, ...]:
    """Load every discovered tsconfig/jsconfig with its aliases and governing options."""
    base_url_dirs: set[str] = set()
    condition_dirs: set[str] = set()
    rules: list[TsconfigRules] = []
    for cfg in find_tsconfig_files(repo_path):
        directory = tsconfig_dir_prefix(cfg, repo_path)
        dotted = dotted_dir(directory)
        rules.append(
            _tsconfig_rules(
                cfg,
                repo_path,
                governs_base_url=dotted not in base_url_dirs,
                governs_conditions=directory not in condition_dirs,
            )
        )
        base_url_dirs.add(dotted)
        condition_dirs.add(directory)
    return tuple(rules)


def _tsconfig_rules(
    cfg: Path, repo_path: Path, governs_base_url: bool, governs_conditions: bool
) -> TsconfigRules:
    # Non-governing files leave `extends` unread; only their own aliases count.
    directory = tsconfig_dir_prefix(cfg, repo_path)
    data = load_jsonc(cfg)
    base_url = tsconfig_base_url(cfg, repo_path) if governs_base_url else None
    conditions = (
        tsconfig_custom_conditions(cfg, repo_path) if governs_conditions else None
    )
    return TsconfigRules(
        path=cfg.relative_to(repo_path).as_posix(),
        directory=directory,
        aliases=tuple(parse_tsconfig_aliases(data, directory)) if data else (),
        governs_base_url=governs_base_url,
        base_url=base_url,
        governs_conditions=governs_conditions,
        custom_conditions=conditions or frozenset(),
    )


def load_ts_path_aliases(repo_path: Path) -> list[tuple[str, str, bool]]:
    """Aggregate `paths` aliases across all discovered tsconfig/jsconfig files."""
    aliases: list[tuple[str, str, bool]] = []
    for cfg in find_tsconfig_files(repo_path):
        if data := load_jsonc(cfg):
            aliases.extend(
                parse_tsconfig_aliases(data, tsconfig_dir_prefix(cfg, repo_path))
            )
    return aliases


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
        data.get("extends"),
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
