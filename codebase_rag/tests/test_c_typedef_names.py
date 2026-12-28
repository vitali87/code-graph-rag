from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_nodes, get_relationships, run_updater

_SHAPES = """\
typedef struct { int x; int y; } point;
typedef enum { MODE_FAST, MODE_SAFE } mode;
typedef union { int i; float f; } number;
struct named { int z; };

point point_make(int x, int y) {
    point p = {x, y};
    return p;
}
"""


def _names(ingestor: MagicMock, label: str) -> set[str]:
    return {
        call.args[1]["qualified_name"].split(".", 1)[1]
        for call in get_nodes(ingestor, label)
    }


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_anonymous_typedef_names_and_return_type(
    temp_repo: Path, mock_ingestor: MagicMock, extension: str
) -> None:
    (temp_repo / f"shapes.{extension}").write_text(_SHAPES, encoding="utf-8")
    run_updater(temp_repo, mock_ingestor)

    assert _names(mock_ingestor, "Class") == {"shapes.point", "shapes.named"}
    assert _names(mock_ingestor, "Enum") == {"shapes.mode"}
    assert _names(mock_ingestor, "Union") == {"shapes.number"}
    assert [
        (call.args[0][2].split(".", 1)[1], call.args[2][2].split(".", 1)[1])
        for call in get_relationships(mock_ingestor, "RETURNS")
    ] == [("shapes.point_make", "shapes.point")]


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_only_the_first_direct_typedef_names_an_untagged_type(
    temp_repo: Path, mock_ingestor: MagicMock, extension: str
) -> None:
    (temp_repo / f"types.{extension}").write_text(
        """\
typedef struct Tag { int x; } Alias;
typedef struct { int y; } *Ptr, Value, Other;
typedef struct { int z; } *Handle;
typedef struct { int w; } Rows[2];
typedef struct Opaque Opaque;
struct { int v; } instance;
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    assert _names(mock_ingestor, "Class") == {
        "types.Tag",
        "types.Value",
        "types.Opaque",
    }


def test_cpp_typedef_preserves_namespace_and_member_scope(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "shapes.cpp").write_text(
        """\
namespace geo {
typedef struct {
    int x;
    int read() const { return x; }
} point;
}
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    assert _names(mock_ingestor, "Class") == {"shapes.geo.point"}
    assert _names(mock_ingestor, "Method") == {"shapes.geo.point.read"}


def test_cpp_local_typedef_is_scoped_to_its_function(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "local.cpp").write_text(
        """\
void read() { typedef struct { int x; } item; }
void write() { typedef struct { int y; } item; }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    assert _names(mock_ingestor, "Class") == {"local.read.item", "local.write.item"}


def test_c_local_types_do_not_take_the_names_of_the_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "local.c").write_text(
        """\
void read(void) { typedef struct { int x; } item; item i; }
void write(void) { struct item { int y; } i; enum mode { FAST } m; }
struct item { int z; };
struct item make(void) { struct item i; return i; }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    assert _names(mock_ingestor, "Class") == {
        "local.read.item",
        "local.write.item",
        "local.item",
    }
    assert _names(mock_ingestor, "Enum") == {"local.write.mode"}
    assert [
        (call.args[0][2].split(".", 1)[1], call.args[2][2].split(".", 1)[1])
        for call in get_relationships(mock_ingestor, "RETURNS")
    ] == [("local.make", "local.item")]


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_a_type_inside_a_local_union_is_defined_by_the_function(
    temp_repo: Path, mock_ingestor: MagicMock, extension: str
) -> None:
    (temp_repo / f"local.{extension}").write_text(
        "void read(void) { union u { struct in { int x; } s; } w; }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)

    assert ("local.read", "local.read.u.in") in {
        (call.args[0][2].split(".", 1)[1], call.args[2][2].split(".", 1)[1])
        for call in get_relationships(mock_ingestor, "DEFINES")
    }


def test_a_namespace_block_for_cpp_readers_does_not_name_c_types(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "bitmap.c").write_text(
        """#ifdef __cplusplus
extern "C" {
namespace roaring {
namespace api {
#endif
typedef struct iterator_s { int position; } iterator_t;
int count(void) { struct step { int size; }; return 1; }
#ifdef __cplusplus
}
}
}
#endif
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    assert _names(mock_ingestor, "Class") == {
        "bitmap.iterator_s",
        "bitmap.count.step",
    }
