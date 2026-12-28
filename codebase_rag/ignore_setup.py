"""Interactive `--interactive-setup` prompts for keeping default-excluded directories."""

import os
import stat
import tempfile
from collections import deque
from pathlib import Path

from loguru import logger
from rich.prompt import Confirm, Prompt
from rich.table import Table

from . import constants as cs
from . import logs as ls
from .cli_runtime import app_context, style
from .config import (
    CGRIGNORE_FILENAME,
    excludes_once_kept,
    load_ignore_patterns,
    trim_ignore_line,
)
from .editing.transaction import repo_write_lock
from .utils.path_utils import (
    exclusions_matching,
    is_symlink_entry,
    ordered_block_lines,
)


def detect_excludable_directories(repo_path: Path) -> set[str]:
    detected: set[str] = set()
    queue: deque[tuple[Path, int]] = deque([(repo_path, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth > cs.INTERACTIVE_BFS_MAX_DEPTH:
            continue
        try:
            entries = list(current.iterdir())
        except PermissionError:
            continue
        for path in entries:
            # Only directories the walk can reach are offered: it follows no
            # link (issue #2451).
            if not path.is_dir() or is_symlink_entry(path):
                continue
            if path.name in cs.IGNORE_PATTERNS:
                detected.add(path.relative_to(repo_path).as_posix())
            else:
                queue.append((path, depth + 1))
    return detected


def _get_grouping_key(path: str) -> str:
    parts = Path(path).parts
    if not parts:
        return "."
    for part in parts:
        if part in cs.IGNORE_PATTERNS:
            return part
    return parts[0]


def _group_paths_by_pattern(paths: set[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for path in paths:
        key = _get_grouping_key(path)
        if key not in groups:
            groups[key] = []
        groups[key].append(path)
    for group_paths in groups.values():
        group_paths.sort()
    return groups


def _format_nested_count(count: int) -> str:
    template = "{count} dir" if count == 1 else "{count} dirs"
    return template.format(count=count)


def _display_grouped_table(groups: dict[str, list[str]]) -> list[str]:
    sorted_roots = sorted(groups.keys())
    table = Table(
        title=style(
            "Detected Directories (will be excluded unless kept)", cs.Color.CYAN
        )
    )
    table.add_column(cs.INTERACTIVE_COL_NUM, style=cs.Color.YELLOW, width=4)
    table.add_column("Pattern")
    table.add_column("Nested", style="dim")

    for i, root in enumerate(sorted_roots, 1):
        nested_count = len(groups[root])
        table.add_row(str(i), root, _format_nested_count(nested_count))

    app_context.console.print(table)
    app_context.console.print(
        style(
            "These directories would normally be excluded. Options: 'all' (keep all), 'none' (keep none), numbers like '1,3' (keep groups), or '1e' to expand group 1",
            cs.Color.YELLOW,
            cs.StyleModifier.NONE,
        )
    )
    return sorted_roots


def _display_nested_table(pattern: str, paths: list[str]) -> None:
    title = f"Nested paths in '{pattern}'"
    table = Table(title=style(title, cs.Color.CYAN))
    table.add_column(cs.INTERACTIVE_COL_NUM, style=cs.Color.YELLOW, width=4)
    table.add_column("Path")

    for i, path in enumerate(paths, 1):
        table.add_row(str(i), path)

    app_context.console.print(table)
    prompt_tpl = (
        "Select paths to keep from '{pattern}'. "
        "Options: 'all', 'none', or numbers like '1,3'"
    )
    app_context.console.print(
        style(
            prompt_tpl.format(pattern=pattern),
            cs.Color.YELLOW,
            cs.StyleModifier.NONE,
        )
    )


def _prompt_nested_selection(pattern: str, paths: list[str]) -> set[str]:
    _display_nested_table(pattern, paths)

    response = Prompt.ask(
        style(cs.INTERACTIVE_PROMPT_KEEP, cs.Color.CYAN),
        default=cs.INTERACTIVE_KEEP_NONE,
    )

    if response.lower() == cs.INTERACTIVE_KEEP_ALL:
        return set(paths)
    if response.lower() == cs.INTERACTIVE_KEEP_NONE:
        return set()

    selected: set[str] = set()
    for part in response.split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < len(paths):
                selected.add(paths[idx])
            else:
                logger.warning(ls.EXCLUDE_INVALID_INDEX.format(index=part))
        else:
            logger.warning(ls.EXCLUDE_INVALID_INPUT.format(input=part))

    return selected


def _parse_keep_selection(response: str) -> tuple[list[int], list[int]]:
    """Split a keep-prompt answer into zero-based expand and plain indices."""
    expand_requests: list[int] = []
    regular_selections: list[int] = []

    for raw_part in response.split(","):
        part = raw_part.strip().lower()
        if not part:
            continue

        if part.endswith(cs.INTERACTIVE_EXPAND_SUFFIX) and part[:-1].isdigit():
            expand_requests.append(int(part[:-1]) - 1)
        elif part.isdigit():
            regular_selections.append(int(part) - 1)
        else:
            logger.warning(ls.EXCLUDE_INVALID_INPUT.format(input=part))

    return expand_requests, regular_selections


def _selected_roots(indices: list[int], sorted_roots: list[str]) -> list[str]:
    roots: list[str] = []
    for idx in indices:
        if 0 <= idx < len(sorted_roots):
            roots.append(sorted_roots[idx])
        else:
            logger.warning(ls.EXCLUDE_INVALID_INDEX.format(index=idx + 1))
    return roots


def prompt_for_unignored_directories(
    repo_path: Path,
    cli_excludes: list[str] | None = None,
) -> frozenset[str]:
    detected = detect_excludable_directories(repo_path)
    cgrignore = load_ignore_patterns(repo_path)
    cli_patterns = frozenset(cli_excludes) if cli_excludes else frozenset()
    # An ordered .gitignore block is offered by its exclude lines, as before.
    exclude_lines = frozenset(
        line
        for pattern in cgrignore.exclude
        for line in ordered_block_lines(pattern)
        if not line.startswith("!")
    )
    pre_excluded = cli_patterns | exclude_lines

    if not detected and not pre_excluded:
        return cgrignore.unignore

    all_candidates = detected | pre_excluded
    groups = _group_paths_by_pattern(all_candidates)
    sorted_roots = _display_grouped_table(groups)

    response = Prompt.ask(
        style(cs.INTERACTIVE_PROMPT_KEEP, cs.Color.CYAN),
        default=cs.INTERACTIVE_KEEP_NONE,
    )

    if response.lower() == cs.INTERACTIVE_KEEP_ALL:
        kept = frozenset(all_candidates)
    elif response.lower() == cs.INTERACTIVE_KEEP_NONE:
        kept = frozenset()
    else:
        expand_requests, regular_selections = _parse_keep_selection(response)
        selected: set[str] = set()
        for root in _selected_roots(expand_requests, sorted_roots):
            selected.update(_prompt_nested_selection(root, groups[root]))
        for root in _selected_roots(regular_selections, sorted_roots):
            selected.update(groups[root])
        kept = frozenset(selected)

    # A path both excluded and unignored in `.cgrignore` is still excluded
    # (its excludes win), so it counts as new.
    _offer_to_save_keeps(
        repo_path, kept - (cgrignore.unignore - exclude_lines), exclude_lines
    )
    return kept | cgrignore.unignore


def _offer_to_save_keeps(
    repo_path: Path, new_keeps: frozenset[str], exclude_lines: frozenset[str]
) -> None:
    """Offer to save new keeps to `.cgrignore` so later syncs keep them too.

    Otherwise a choice made here holds for this run only: the next ordinary
    sync reads the exclusions from `.cgrignore` alone and removes the kept
    directories from the graph again (#2448). A kept path that `.cgrignore`
    itself excludes needs that line removed, not a `!` line beside it:
    `.cgrignore` excludes beat its `!` lines (review of PR 2510).
    """
    blocked = _keeps_still_excluded(repo_path, new_keeps)
    if blocked:
        listing = cs.SEPARATOR_COMMA_SPACE.join(
            f"{path} (excluded by {cs.SEPARATOR_COMMA_SPACE.join(patterns)})"
            for path, patterns in blocked.items()
        )
        app_context.console.print(
            style(
                f"Not kept: {listing}. Each is still excluded by the line shown in .cgrignore or .gitignore, and an exclusion wins over any keep. To keep one, narrow or remove that line.",
                cs.Color.YELLOW,
            )
        )
        new_keeps = new_keeps - frozenset(blocked)
    if not new_keeps:
        return
    lines = [f"{'!'}{path}" for path in sorted(new_keeps)]
    listing = cs.SEPARATOR_COMMA_SPACE.join(lines)
    lifted = sorted(new_keeps & exclude_lines)
    lifted_listing = cs.SEPARATOR_COMMA_SPACE.join(lifted)
    prompt = f"Save {listing} to .cgrignore so every later sync keeps them too?"
    if lifted:
        prompt = f"Save {listing} to .cgrignore and remove its {lifted_listing} exclusion, so every later sync keeps them too?"
    ignore_file = repo_path / CGRIGNORE_FILENAME
    if not Confirm.ask(style(prompt, cs.Color.CYAN), default=True):
        declined = f"Kept for this run only: the next sync without --interactive-setup excludes them again. To keep them, add {listing} to {CGRIGNORE_FILENAME}."
        if lifted:
            declined = f"{lifted_listing} is still excluded: {CGRIGNORE_FILENAME} excludes it, and its exclusions win over any keep. To keep it, remove that line from {CGRIGNORE_FILENAME}."
        app_context.console.print(style(declined, cs.Color.YELLOW))
        return
    try:
        with repo_write_lock(repo_path):
            _merge_keeps_into_ignore_file(ignore_file, lines, frozenset(lifted))
    except OSError as e:
        app_context.console.print(
            style(
                f"Could not write {CGRIGNORE_FILENAME} ({e}); the choice is kept for this run only.",
                cs.Color.YELLOW,
            )
        )
        return
    saved = f"Saved {listing} to {CGRIGNORE_FILENAME}; every later sync keeps them."
    if lifted:
        saved = f"Saved {listing} to {CGRIGNORE_FILENAME} and removed its {lifted_listing} exclusion; every later sync keeps them."
    app_context.console.print(style(saved, cs.Color.GREEN))


def _keeps_still_excluded(
    repo_path: Path, new_keeps: frozenset[str]
) -> dict[str, list[str]]:
    """The keeps an exclusion other than their own line still matches.

    Saving lifts only an exclusion written exactly as the kept path. Another
    one that matches it (`bin/` for a kept `app/bin`, or `generated/` for a
    kept `generated/node_modules`, since a `!` line cannot keep a path inside
    an excluded directory) still wins after the save, on this run and every
    later sync, so the keep must not be reported saved (Greptile review of
    PR 2510). Removing that line instead would also bring in every other
    path it excludes, which nobody chose. The ignore files are read as a
    later sync reads them, so a `.gitignore` with `!` lines is judged line
    by line too. A blocked keep's own line stays, and may in turn block
    another, hence the loop.
    """
    blocked: dict[str, list[str]] = {}
    while True:
        remaining = excludes_once_kept(repo_path, new_keeps - frozenset(blocked))
        found = {
            keep: patterns
            for keep in sorted(new_keeps)
            if (patterns := _exclusions_of_kept_dir(keep, remaining))
        }
        if found.keys() == blocked.keys():
            return found
        blocked = found


def _exclusions_of_kept_dir(keep: str, excludes: frozenset[str]) -> list[str]:
    directory = f"{keep.strip().strip(cs.SEPARATOR_SLASH)}{cs.SEPARATOR_SLASH}"
    return sorted(exclusions_matching(directory, excludes))


def _merge_keeps_into_ignore_file(
    ignore_file: Path, keep_lines: list[str], lifted: frozenset[str]
) -> None:
    """Add `keep_lines` to `ignore_file` and drop its `lifted` exclusions.

    Called under the tree's write lock, and reads the file there rather than
    reusing what the prompt saw: two setups saving at once each read the old
    file before either replaced it, so the later save dropped the other's
    keep (Greptile review of PR 2510).

    Each line is read as a sync reads it, past a byte-order mark and with an
    escaped trailing space kept, so a lifted exclusion is found (#3723, #3724).
    """
    existing = (
        ignore_file.read_text(encoding=cs.ENCODING_UTF8_SIG)
        if ignore_file.is_file()
        else ""
    )
    original = existing.splitlines()
    lines = [line for line in original if trim_ignore_line(line) not in lifted]
    present = {trim_ignore_line(line) for line in lines}
    added = [line for line in keep_lines if line not in present]
    if added:
        lines += ["# Kept by `cgr --interactive-setup`", *added]
    if lines != original:
        _replace_ignore_file(ignore_file, "".join(f"{line}\n" for line in lines))


def _replace_ignore_file(ignore_file: Path, content: str) -> None:
    """Replace `ignore_file` with `content`, or leave it as it was.

    Written beside it and then moved over it: writing in place truncates
    first, so a write that failed part-way (a full disk) would lose the
    rules already there (review of PR 2510).
    """
    # Created exclusively under a fresh name: a fixed name could already be
    # a link the repository ships, and writing through it would overwrite
    # whatever it points at (review of PR 2510, CWE-377).
    fd, temp_name = tempfile.mkstemp(
        prefix=f"{ignore_file.name}.", suffix=cs.TMP_EXTENSION, dir=ignore_file.parent
    )
    temp_file = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding=cs.ENCODING_UTF8) as handle:
            handle.write(content)
        # mkstemp makes the file 0600; keep the mode a checkout file has.
        mode = (
            stat.S_IMODE(ignore_file.stat().st_mode)
            if ignore_file.is_file()
            else cs.CGRIGNORE_FILE_MODE
        )
        temp_file.chmod(mode)
        os.replace(temp_file, ignore_file)
    except OSError:
        temp_file.unlink(missing_ok=True)
        raise
