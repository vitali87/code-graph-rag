from __future__ import annotations

from typing import TYPE_CHECKING

from ..utils import module_qn_for_entity

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from collections.abc import Set as AbstractSet
    from pathlib import Path

    from ..import_processor import ImportProcessor


def include_closure(imports: ImportProcessor, module_qn: str) -> set[str]:
    import_mapping = imports.import_mapping
    # A header a later include displaced from its local name (`a/util.h`
    # then `b/util.h`) is still included, so its statics are reachable.
    displaced = imports.displaced_include_targets()
    seen = {module_qn}
    pending = [module_qn]
    while pending:
        current = pending.pop()
        for written in (
            *(import_mapping.get(current) or {}).values(),
            *displaced.get(current, ()),
        ):
            target = imports.cpp_visible_module(current, written)
            # `export module foo;` binds the name `foo` but includes nothing.
            if target not in seen and not imports.declares_cpp_module(current, target):
                seen.add(target)
                pending.append(target)
    return seen


def visible_candidates(
    candidates: list[str],
    module_qn: str,
    included: Callable[[str], AbstractSet[str]],
    modules: Mapping[str, Path],
) -> list[str]:
    """Prefer this file's definitions, then the headers it includes.

    Keep a unique project candidate when no include was indexed. Multiple
    copies outside this translation unit cannot disambiguate each other.
    `included` answers `include_closure` for a file, asked only when needed.
    """
    if len(candidates) < 2:
        return candidates
    owners = {qn: module_qn_for_entity(qn, modules) for qn in candidates}
    if local := [qn for qn, owner in owners.items() if owner == module_qn]:
        return local
    visible = included(module_qn)
    return [qn for qn, owner in owners.items() if owner in visible]
