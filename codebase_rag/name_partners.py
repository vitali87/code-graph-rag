"""Which unchanged files a sync re-parses because their names move with the
files it edits, adds or deletes.

A definition registers under its natural qualified name unless another
already holds it, and then under its `@line` variant, so two files whose
definitions share a natural name are named against each other. `Core.cs`'s
`namespace Util { class Helper }` is `proj.Core.Util.Helper`, the name
`func Helper` of `Core/Util.go` derives too; `(T).M` of `Core/methods.go`
is `proj.Core.Util.T.M`, under the file declaring `T`, as is `func M` of
`Core/Util/T.go`. A fresh index registers in walk order, receiver methods
after every function and type, and whichever comes first keeps the plain
name.

A sync holds the names the files it leaves alone keep
(`GraphUpdater._unparsed_names`), so a definition it re-parses meets them
as a fresh index does. A held name cannot move, though, so a file whose
name the run's edits can move re-parses with them, in walk order:

- one with a stored definition sharing its natural name with a stored
  definition of a file the run edits, deletes or renames the module of:
  the name it lost or took may come back, in any language;
- one with a stored definition under the module of a Go file the run edits
  or adds, every segment below the module a name that file declares now
  (`go_declared_names`): a new definition there may take it;
- a Go file whose module sits under the module of a file in another
  language the run edits, adds or deletes: nothing says before that file's
  re-parse which names it holds now, and its own sit under its module.

A name a file in another language adds outside a Go module's is not looked
for: nothing reads that language's declarations before the definition pass.
"""

from bisect import bisect_left
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from tree_sitter import Node

from . import constants as cs
from .language_spec import decode_node_text, get_language_for_extension
from .types_defs import ResultRow
from .utils.path_utils import base_module_qn
from .utils.qn_markers import natural_qn


def _is_go(key: str) -> bool:
    return key.endswith(cs.EXT_GO)


def _other_language_source(key: str) -> bool:
    return not _is_go(key) and (
        get_language_for_extension(PurePosixPath(key).suffix) is not None
    )


def go_declared_names(root: Node) -> frozenset[str]:
    """Every name a Go file declares, at any depth: a function, a receiver
    method, a type or an interface method. A qualified name a definition of
    the file registers spells only these below the file's module."""
    names: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if (
            node.type in cs.TS_GO_NAMED_DECLARATIONS
            and (name := node.child_by_field_name(cs.FIELD_NAME))
            and (text := decode_node_text(name.text or b""))
        ):
            names.add(text)
        stack.extend(node.named_children)
    return frozenset(names)


def _under(ordered: Sequence[str], prefix: str) -> Iterator[str]:
    # The entries of the sorted `ordered` that start with `prefix`.
    index = bisect_left(ordered, prefix)
    while index < len(ordered) and ordered[index].startswith(prefix):
        yield ordered[index]
        index += 1


@dataclass
class NamePartners:
    """One sync's walked files and the definitions the graph stores for them
    (qualified name and path), read before any of them is deleted.

    `entangled` collects both sides of every pair `partners` found.
    """

    project_name: str
    keys: Collection[str]
    rows: Sequence[ResultRow]
    entangled: set[str] = field(default_factory=set)
    _module_qns: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def module_qn(self, key: str) -> str:
        # Before disambiguation: a suffixed module qn only extends it, so
        # what sits under the suffixed name sits under this one too.
        if (module_qn := self._module_qns.get(key)) is None:
            module_qn = base_module_qn(Path(key), self.project_name)
            self._module_qns[key] = module_qn
        return module_qn

    def partners(
        self, touched: Collection[str], declared: Mapping[str, frozenset[str]]
    ) -> set[str]:
        """The walked files outside `touched` whose names the touched files
        can move; `declared` holds the names each touched Go file still on
        disk declares now."""
        touched = set(touched)
        walked = set(self.keys) - touched
        by_natural: dict[str, set[str]] = {}
        touched_by_natural: dict[str, set[str]] = {}
        for row in self.rows:
            qn = row.get(cs.KEY_QUALIFIED_NAME)
            path = row.get(cs.KEY_PATH)
            if not isinstance(qn, str) or not isinstance(path, str):
                continue
            if path in touched:
                touched_by_natural.setdefault(natural_qn(qn), set()).add(path)
            elif path in walked:
                by_natural.setdefault(natural_qn(qn), set()).add(path)
        found: set[str] = set()
        for natural, sources in touched_by_natural.items():
            self._pair(sources, by_natural.get(natural, set()), found)
        if declared:
            naturals = sorted(by_natural)
            for key, names in declared.items():
                prefix = f"{self.module_qn(key)}{cs.SEPARATOR_DOT}"
                for natural in _under(naturals, prefix):
                    if set(natural[len(prefix) :].split(cs.SEPARATOR_DOT)) <= names:
                        self._pair({key}, by_natural[natural], found)
        if triggers := [key for key in touched if _other_language_source(key)]:
            go_by_module: dict[str, set[str]] = {}
            for key in walked:
                if _is_go(key):
                    go_by_module.setdefault(self.module_qn(key), set()).add(key)
            module_qns = sorted(go_by_module)
            for key in triggers:
                prefix = f"{self.module_qn(key)}{cs.SEPARATOR_DOT}"
                for module_qn in _under(module_qns, prefix):
                    self._pair({key}, go_by_module[module_qn], found)
        return found

    def _pair(self, sources: set[str], partners: set[str], found: set[str]) -> None:
        if partners:
            found |= partners
            self.entangled |= sources | partners
