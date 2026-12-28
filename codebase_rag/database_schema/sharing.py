"""Explicitly shared databases affect graph identity even if no file changed."""

from ..workspaces.storage import WorkspaceError, list_workspaces, load_workspace


def sharing_groups() -> list[tuple[str, ...]]:
    groups: set[tuple[str, ...]] = set()
    for name in list_workspaces():
        try:
            config = load_workspace(name)
        except (WorkspaceError, OSError):
            continue
        names = set(config.project_names())
        for shared in config.shared_databases:
            group = names.intersection(shared.projects)
            if len(group) > 1:
                groups.add(tuple(sorted(group)))
    return sorted(groups)
