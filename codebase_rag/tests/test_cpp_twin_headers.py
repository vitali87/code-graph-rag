from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import run_updater


def _twins(root: Path, transitive: bool) -> None:
    for app in ("alpha", "beta"):
        runner = root / app / "runner"
        runner.mkdir(parents=True)
        (runner / "window.h").write_text(
            """#pragma once
struct Window {
    struct Size { Size(int, int) {} };
    void Show();
};
""",
            encoding="utf-8",
        )
        (runner / "app.h").write_text(
            '#pragma once\n#include "window.h"\nstruct App : Window {};\n',
            encoding="utf-8",
        )
        (runner / "window.cpp").write_text(
            '#include "window.h"\nvoid local() {}\nvoid Window::Show() { local(); }\n',
            encoding="utf-8",
        )
        header, receiver = ("app.h", "App") if transitive else ("window.h", "Window")
        (runner / "main.cpp").write_text(
            f'#include "{header}"\n'
            f"int main() {{ {receiver} window; Window::Size dims(1, 2); window.Show(); }}\n",
            encoding="utf-8",
        )


def _calls(ingestor: MagicMock, caller: str) -> set[str]:
    return {
        str(edge.args[2][2]).split(".", 1)[1]
        for edge in ingestor.ensure_relationship_batch.call_args_list
        if edge.args[1] == cs.RelationshipType.CALLS
        and str(edge.args[0][2]).endswith(caller)
    }


@pytest.mark.parametrize("transitive", [False, True])
def test_twin_headers_keep_local_calls_and_definitions(
    temp_repo: Path, mock_ingestor: MagicMock, transitive: bool
) -> None:
    _twins(temp_repo, transitive)
    run_updater(temp_repo, mock_ingestor)
    for app in ("alpha", "beta"):
        prefix = f"{app}.runner"
        assert _calls(mock_ingestor, f".{prefix}.main.main") == {
            f"{prefix}.window.h.Window.Size.Size",
            f"{prefix}.window.h.Window.Show",
        }
        assert _calls(mock_ingestor, f".{prefix}.window.h.Window.Show") == {
            f"{prefix}.window.local",
        }


def test_omitted_header_never_picks_an_exact_twin(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _twins(temp_repo, False)
    (temp_repo / "other.cpp").write_text(
        "void run() { Window::Size dims(1, 2); Window w; w.Show(); }\n",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    for edge in mock_ingestor.ensure_relationship_batch.call_args_list:
        if str(edge.args[0][2]).endswith(".other.run") and edge.args[1] in {
            cs.RelationshipType.CALLS,
            cs.RelationshipType.INSTANTIATES,
        }:
            assert (
                edge.kwargs["properties"][cs.KEY_RESOLUTION]
                == cs.EdgeResolution.HEURISTIC
            )


def test_only_unincluded_class_is_a_guess(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "clock.h").write_text(
        "struct Clock { Clock() {} void start() {} };", encoding="utf-8"
    )
    (temp_repo / "main.cpp").write_text(
        "void run() { Clock timer; timer.start(); }", encoding="utf-8"
    )
    run_updater(temp_repo, mock_ingestor)
    calls = {
        str(edge.args[2][2]).split(".")[-1]: edge.kwargs["properties"][
            cs.KEY_RESOLUTION
        ]
        for edge in mock_ingestor.ensure_relationship_batch.call_args_list
        if str(edge.args[0][2]).endswith(".main.run")
        and edge.args[1] == cs.RelationshipType.CALLS
    }
    assert calls == {
        "Clock": cs.EdgeResolution.HEURISTIC,
        "start": cs.EdgeResolution.HEURISTIC,
    }


def test_public_and_nested_types_in_the_same_includes(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "items.h").write_text(
        """namespace lib {
struct Cursor { void move() {} };
struct Container { struct Cursor { void move() {} }; };
typedef Container Table;
}
""",
        encoding="utf-8",
    )
    (temp_repo / "main.cpp").write_text(
        """#include "items.h"
namespace lib {
void ordinary(Cursor &cursor) { cursor.move(); }
void scoped(Table::Cursor &cursor) { cursor.move(); }
}
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    assert _calls(mock_ingestor, ".main.lib.ordinary") == {"items.lib.Cursor.move"}
    assert _calls(mock_ingestor, ".main.lib.scoped") == {
        "items.lib.Container.Cursor.move"
    }


def test_header_member_alias_qualifies_nested_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "container.h").write_text(
        """
struct Cursor { void move() {} };
struct Container { struct Cursor { Cursor() {} void move() {} }; };
struct Storage { typedef Container Table; void open(); };
""",
        encoding="utf-8",
    )
    (temp_repo / "access.cpp").write_text(
        """#include "container.h"
void Storage::open() { Table::Cursor cursor; cursor.move(); }
void use(Storage::Table::Cursor &cursor) { cursor.move(); }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    assert _calls(mock_ingestor, ".container.Storage.open") == {
        "container.Container.Cursor.Cursor",
        "container.Container.Cursor.move",
    }
    assert _calls(mock_ingestor, ".access.use") == {"container.Container.Cursor.move"}


def test_an_alias_named_with_its_namespace(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    (temp_repo / "main.cpp").write_text(
        """
namespace lib { struct Worker { void run() {} }; using Alias = Worker; }
namespace app { struct Worker { void run() {} }; struct Other { void run() {} };
using Alias = Other; }
void in_lib(lib::Alias &value) { value.run(); }
void in_app(app::Alias &value) { value.run(); }
""",
        encoding="utf-8",
    )
    run_updater(temp_repo, mock_ingestor)
    assert _calls(mock_ingestor, ".main.in_lib") == {"main.lib.Worker.run"}
    assert _calls(mock_ingestor, ".main.in_app") == {"main.app.Other.run"}
