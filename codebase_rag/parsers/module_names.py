"""One module naming rule for the definition pass, includes and compiler facts."""

from collections.abc import Mapping
from pathlib import Path

from .. import constants as cs
from ..language_spec import (
    has_other_language_sibling,
    own_extension_module_qn,
    parser_extension,
)
from ..utils.path_utils import (
    base_module_qn,
    declaration_extension,
    has_implementation_sibling,
    walk_eligible_files,
)
from .notebook import is_notebook_path


def disambiguate_module_qn(
    module_qn: str,
    file_path: Path,
    repo_path: Path,
    claimed: Mapping[str, Path],
    exclude_paths: frozenset[str] | None,
    unignore_paths: frozenset[str] | None,
) -> str:
    # A notebook always carries its extension (`proj.analysis.ipynb`). No
    # import can load it, so the bare name belongs to `analysis.py` or the
    # package `analysis/` whether or not one exists yet, and adding one
    # beside it never renames the notebook's definitions (issue #2480).
    # Likewise a script identified by shebang keeps its written suffix.
    if is_notebook_path(file_path) or (
        file_path.suffix and parser_extension(file_path) != file_path.suffix
    ):
        module_qn = own_extension_module_qn(module_qn, file_path.name)
    # A TypeScript declaration file and its implementation strip to the
    # SAME module qn once `.d.ts` is treated as one extension (#1720), and
    # the rule below would award it to whichever is walked first. That is
    # the stub: `"foo.d.ts" < "foo.ts"` in the ascending within-directory
    # walk. The type-only file would own the name every importer resolves
    # to while the callable definitions sat under `proj.foo.ts`, which
    # nothing asks for -- the regression that closed PR #1721.
    #
    # So a declaration yields whenever an implementation EXISTS ON DISK,
    # which is a fact about the repository rather than about parse order.
    # A declaration with no implementation still takes the bare name: for
    # `@types/*` packages and for a compiled library shipped beside its
    # types, that file IS the module, and an unconditional yield would put
    # it back under a name nothing resolves to.
    # Note this REWRITES the candidate rather than returning it: the
    # yielded name is itself a qn like any other and can collide with a
    # real module (`foo/d/ts.py` derives `proj.foo.d.ts`), so it still has
    # to go through the check below rather than skip it.
    #
    # A stem shared ACROSS language families (`util.py` beside `util.js`)
    # has no bare name: every file on it takes its extension (issue
    # #2586). Awarding it by walk order handed it to whichever file sorts
    # first, so adding `util.js` beside an indexed `util.py` re-pointed
    # `proj.util.helper`, and everything stored against it, at the JS
    # function. Names stay a function of the tree (#1569), so one of the
    # two must lose the name it had alone; retiring it for both is the one
    # rule under which an addition never hands a name to another file.
    # Importers still write the bare name and land on their own family's
    # file (ImportProcessor.point_imports_at_own_language_siblings).
    if has_other_language_sibling(
        file_path,
        repo_path,
        exclude_paths=exclude_paths,
        unignore_paths=unignore_paths,
    ):
        module_qn = own_extension_module_qn(module_qn, file_path.name)
    elif (declaration := declaration_extension(file_path.name)) and (
        has_implementation_sibling(
            file_path,
            repo_path,
            exclude_paths=exclude_paths,
            unignore_paths=unignore_paths,
        )
    ):
        suffix = declaration.lstrip(cs.SEPARATOR_DOT)
        module_qn = f"{module_qn}{cs.SEPARATOR_DOT}{suffix}"

    # Two files that share a basename but differ by extension (foo.py /
    # foo.cpp) strip to the same module qn. Append the extension to the
    # later one so their module nodes and all derived class/method qns stay
    # distinct instead of colliding under the qualified_name constraint.
    # A name told apart so may be taken as well (`a.py.py` holds `proj.a.py`
    # when `a/__init__.py` comes to it beside `a.py`), so the extension goes on
    # until the name is free.
    own = file_path.suffix.lstrip(cs.SEPARATOR_DOT) or cs.SCRIPT_MODULE_SEGMENT
    while claimed.get(module_qn, file_path) != file_path:
        module_qn = f"{module_qn}{cs.SEPARATOR_DOT}{own}"
    return module_qn


def build_module_qn_map(
    repo_path: Path,
    project_name: str,
    exclude_paths: frozenset[str] | None = None,
    unignore_paths: frozenset[str] | None = None,
) -> dict[str, str]:
    """Assign names in the indexer's walk order, including files it has yet to parse."""
    claimed: dict[str, Path] = {}
    result: dict[str, str] = {}
    for _, _, rel in walk_eligible_files(repo_path, exclude_paths, unignore_paths):
        path = repo_path / rel
        name = disambiguate_module_qn(
            base_module_qn(Path(rel), project_name),
            path,
            repo_path,
            claimed,
            exclude_paths,
            unignore_paths,
        )
        claimed.setdefault(name, path)
        result[rel] = name
    return result
