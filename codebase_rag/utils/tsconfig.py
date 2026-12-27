"""Shared TypeScript/JavaScript config (`tsconfig.json`/`jsconfig.json`) helpers.

Lives under `codebase_rag.utils` (outside `codebase_rag.parsers`) so CLI
startup and structural checks can read `tsconfig` rules without importing the
parser stack.
"""

import posixpath
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from .. import constants as cs
from ..types_defs import JsonValue
from .json_io import loads_json, strip_jsonc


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


def tsconfig_extends_entries(extends_val: JsonValue) -> list[str]:
    """Relative `extends` specifiers in override order (last entry first)."""
    raw = extends_val if isinstance(extends_val, list) else [extends_val]
    return [
        entry
        for entry in reversed(raw)
        if isinstance(entry, str) and entry.startswith(cs.PATH_CURRENT_DIR)
    ]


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
