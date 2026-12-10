"""Which files a Go definition's name depends on, for a sync.

A definition registers under its natural qualified name unless another
already holds it, and then under its `@line` variant. A definition in
another file can hold a name under a Go module's: `Core.cs`'s
`namespace Util { class Helper }` is `proj.Core.Util.Helper`, the name
`func Helper` of `Core/Util.go` derives too. A fresh index registers in
walk order, receiver methods after every function and type, so the class
keeps the name and the function takes `Helper@3`.

A sync holds the names the files it does not re-parse keep
(`GraphUpdater._read_unparsed_names`), so a re-parsed definition meets
them as a fresh index does. A held name cannot move, though, and a Go file
and a holder name each other both ways: the function took the name back
once `Core.cs` went, and a holder walked after the Go file
(`Core/__init__.py`) gives its name up once the function appears. So a sync
re-parses the two together, in walk order, as a fresh index registers them:

- a Go file it re-parses brings in every file the graph says holds a
  definition under its module's name, whatever their language;
- a file in another language that it edits, adds or deletes brings in the
  Go files whose modules sit under its own: before its re-parse nothing says
  which names it holds now, and its definitions can only hold names there.

A file's definitions sit under its own module, so a holder is a file whose
module is an ancestor of the Go module: one named after a folder on the Go
file's path (`Core.cs` beside `Core/`), or a package file standing for one
(`Core/__init__.py`). A Go file holds names under another Go module only
through its receiver methods (`Core/Util.go`'s `T.M` under
`Core/Util/T.go`), which register after every function and type and so
never take one's name: it joins by the first rule only, as a holder.
"""

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import constants as cs
from .language_spec import get_language_for_extension
from .types_defs import ResultRow
from .utils.path_utils import base_module_qn


def _is_go(key: str) -> bool:
    return key.endswith(cs.EXT_GO)


def _other_language_source(key: str) -> bool:
    return not _is_go(key) and (
        get_language_for_extension(PurePosixPath(key).suffix) is not None
    )


def _folder(key: str) -> str:
    return key.rpartition(cs.SEPARATOR_SLASH)[0]


@dataclass
class GoNameHolders:
    """The walked files of one sync, and the module qn each path derives.

    `asked` keeps the Go files whose holders were already looked up, so the
    re-parse closure, which runs until nothing joins, reads each once.
    `entangled` collects both sides of every pair the two rules found.
    """

    project_name: str
    keys: Collection[str]
    asked: set[str] = field(default_factory=set)
    entangled: set[str] = field(default_factory=set)
    _by_folder: dict[str, list[str]] | None = field(
        default=None, init=False, repr=False
    )
    _module_qns: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _go_by_module: dict[str, set[str]] = field(
        default_factory=dict, init=False, repr=False
    )

    def module_qn(self, key: str) -> str:
        # Before disambiguation: a suffixed module qn only extends it, so
        # what sits under the suffixed name sits under this one too.
        if (module_qn := self._module_qns.get(key)) is None:
            module_qn = base_module_qn(Path(key), self.project_name)
            self._module_qns[key] = module_qn
        return module_qn

    def _files_in(self, folder: str) -> list[str]:
        # By folder, not by module qn: deriving every walked file's module
        # qn would cost each sync a pass over the repository, and a module
        # above a Go file's can only come from a folder on its path.
        if self._by_folder is None:
            self._by_folder = {}
            for key in self.keys:
                self._by_folder.setdefault(_folder(key), []).append(key)
        return self._by_folder.get(folder, [])

    def candidates(
        self, go_keys: Iterable[str], skip: Collection[str]
    ) -> dict[str, set[str]]:
        """Each file outside `skip` whose module sits above the module of a
        Go file at `go_keys` not asked about before, with those module qns."""
        wanted: dict[str, set[str]] = {}
        for key in sorted(go_keys):
            if not _is_go(key) or key in self.asked:
                continue
            self.asked.add(key)
            module_qn = self.module_qn(key)
            self._go_by_module.setdefault(module_qn, set()).add(key)
            for holder in self._files_above(key, module_qn, skip):
                wanted.setdefault(holder, set()).add(module_qn)
        return wanted

    def _files_above(
        self, key: str, module_qn: str, skip: Collection[str]
    ) -> Iterator[str]:
        """The files outside `skip`, in the folders on the path of the Go
        file at `key`, whose module sits above its module `module_qn`."""
        folder = _folder(key)
        while True:
            for holder in self._files_in(folder):
                if (
                    holder != key
                    and holder not in skip
                    and module_qn.startswith(
                        f"{self.module_qn(holder)}{cs.SEPARATOR_DOT}"
                    )
                ):
                    yield holder
            if not folder:
                return
            folder = _folder(folder)

    def holders(
        self, rows: Iterable[ResultRow], wanted: Mapping[str, Collection[str]]
    ) -> set[str]:
        """The `wanted` files a definition row of theirs puts a name under a
        module they were asked about for. A `@line` variant counts: its name
        moves when the Go module's definitions do."""
        found: set[str] = set()
        for row in rows:
            path = row.get(cs.KEY_PATH)
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            if not isinstance(path, str) or not isinstance(qn, str):
                continue
            for module_qn in wanted.get(path, ()):
                if qn.startswith(f"{module_qn}{cs.SEPARATOR_DOT}"):
                    found.add(path)
                    self.entangled.add(path)
                    self.entangled.update(self._go_by_module.get(module_qn, ()))
        return found

    def go_files_under(self, touched: Iterable[str]) -> set[str]:
        """The walked Go files whose module sits under the module of a
        touched file in another language."""
        found: set[str] = set()
        triggers = [key for key in touched if _other_language_source(key)]
        if not triggers:
            return found
        go_modules = [(key, self.module_qn(key)) for key in self.keys if _is_go(key)]
        for key in triggers:
            prefix = f"{self.module_qn(key)}{cs.SEPARATOR_DOT}"
            under = {go for go, module_qn in go_modules if module_qn.startswith(prefix)}
            if under:
                found |= under
                self.entangled |= {key, *under}
        return found
