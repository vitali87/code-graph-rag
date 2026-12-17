from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag.capture import resolve_capture
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_nodes,
    get_relationships,
    run_updater,
)

_LIST_H = """struct node { int v; struct node *next; };
int list_len(const struct node *head);
"""


_LIST_C = """#include "list.h"
#include <sys/stat.h>
int list_len(const struct node *head) {
  int n = 0;
  while (head) { n++; head = head->next; }
  return n;
}
long file_size(struct stat *st) { return (long)st->st_size; }
"""


_WRITER_CPP = """#include <sys/uio.h>
#include <sys/stat.h>
#include <cstddef>
namespace ns {
class Writer {
 public:
  explicit Writer(const struct iovec* iov) : cur_(iov) {}
 private:
  const struct iovec* cur_;
  struct stat* st_;
};
size_t Total(const struct iovec* v, int n);
}  // namespace ns
"""


_LOBJECT_H = """typedef struct Table {
  int flags;
  struct Table *metatable;
} Table;
typedef struct Udata {
  int len;
  struct Table *metatable;
} Udata;
"""


_LSTATE_H = """#include "lobject.h"
typedef struct global_State {
  struct Table *mt[9];
} global_State;
union GCUnion {
  int gc;
  struct Table h;
};
"""


def _write(project: Path, files: dict[str, str]) -> None:
    project.mkdir()
    for name, source in files.items():
        (project / name).write_text(source, encoding="utf-8")


def _short(qn: str) -> str:
    # Drop the `<project>__<hash>.` prefix so assertions read as the file wrote.
    return qn.split(".", 1)[1]


def _nodes(mock_ingestor: MagicMock, label: str) -> dict[str, dict]:
    return {
        _short(c.args[1]["qualified_name"]): c.args[1]
        for c in get_nodes(mock_ingestor, label)
    }


def _of_type_edges(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return {
        (_short(c.args[0][2]), _short(c.args[2][2]))
        for c in get_relationships(mock_ingestor, "OF_TYPE")
    }


def _run_with_types(project: Path, mock_ingestor: MagicMock) -> None:
    # Field and Parameter nodes (and their OF_TYPE edges) are opt-in.
    create_and_run_updater(
        project,
        mock_ingestor,
        capture=resolve_capture(["+fields", "+parameters"]),
    )


def test_issue_c_example_has_only_the_defined_struct(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "celab"
    _write(project, {"list.h": _LIST_H, "list.c": _LIST_C})

    run_updater(project, mock_ingestor)

    # Neither the self-referential `struct node *next` (node.node) nor the
    # libc `struct stat *st` parameter (list.stat) is a class of this project.
    assert set(_nodes(mock_ingestor, "Class")) == {"list.h.node"}


def test_issue_cpp_example_has_only_the_defined_class(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "io"
    _write(project, {"io.cpp": _WRITER_CPP})

    run_updater(project, mock_ingestor)

    assert set(_nodes(mock_ingestor, "Class")) == {"io.ns.Writer"}


def test_enum_uses_add_no_enum_node(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    project = temp_repo / "enums"
    _write(
        project,
        {
            "e.c": (
                "enum color { RED, GREEN };\n"
                "struct box { enum color c; };\n"
                "int paint(enum color c) { return c; }\n"
            )
        },
    )

    run_updater(project, mock_ingestor)

    # Before the fix: `e.box.color` for the field and `e.color@3` for the
    # parameter, next to the real `e.color`.
    assert set(_nodes(mock_ingestor, "Enum")) == {"e.color"}


def test_forward_declaration_then_definition_is_one_node(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "fwd"
    _write(
        project,
        {
            "f.h": "struct node;\nint count(struct node *n);\n",
            "f.c": (
                '#include "f.h"\n'
                "struct node { int v; };\n"
                "int count(struct node *n) { return n ? 1 : 0; }\n"
            ),
        },
    )

    run_updater(project, mock_ingestor)

    nodes = _nodes(mock_ingestor, "Class")
    assert list(nodes) == ["f.node"]
    assert nodes["f.node"]["path"] == "f.c"
    assert nodes["f.node"]["start_line"] == 2


def _links_project(temp_repo: Path, mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    project = temp_repo / "links"
    _write(
        project,
        {
            "lobject.h": _LOBJECT_H,
            "lstate.h": _LSTATE_H,
            "list.c": (
                "struct node { int v; struct node *next; };\n"
                "int push(struct node *head, int v) { return head->v + v; }\n"
            ),
        },
    )
    _run_with_types(project, mock_ingestor)
    return _of_type_edges(mock_ingestor)


def test_field_types_land_on_the_real_struct_not_a_phantom(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    edges = _links_project(temp_repo, mock_ingestor)

    # Before the fix both fields typed as the phantom `global_State.Table`
    # minted from `struct Table *mt[9];`, not lobject.h's definition.
    assert {
        ("lstate.global_State.mt", "lobject.Table"),
        ("lstate.GCUnion.h", "lobject.Table"),
    } <= edges
    written = {
        _short(c.args[1]["qualified_name"])
        for label in ("Class", "Union", "Enum")
        for c in get_nodes(mock_ingestor, label)
    }
    assert {target for _, target in edges} <= written
