"""An inserted scope separator cannot turn a return type into a method owner (#3022)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    get_node_names,
    get_nodes,
    get_relationships,
)


@pytest.fixture(autouse=True)
def _tree_sitter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "CPP_FRONTEND", cs.CppFrontend.TREESITTER)


def _calls(store: MagicMock) -> set[tuple[str, str]]:
    return {
        (c.args[0][2], c.args[2][2])
        for c in get_relationships(store, cs.RelationshipType.CALLS)
    }


def test_header_definitions_receive_the_calls_from_c_and_each_other(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "hashlib.h").write_text("""#define HASH_API static inline
typedef enum { OK, BAD } hash_errorcode;
HASH_API hash_errorcode reset(void) { return OK; }
HASH_API hash_errorcode update(void) { return reset(); }
""")
    (root / "main.c").write_text(
        '#include "hashlib.h"\nint main(void) { return update(); }\n'
    )
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.CPP
    )
    assert not get_node_names(mock_ingestor, "Method")
    assert {"p.hashlib.reset", "p.hashlib.update"} <= get_node_names(
        mock_ingestor, "Function"
    )
    assert {
        ("p.main.main", "p.hashlib.update"),
        ("p.hashlib.update", "p.hashlib.reset"),
    } <= _calls(mock_ingestor)


def test_the_body_supersedes_the_prototype_and_retains_its_caller(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "engine.cpp").write_text("""#define API
typedef int engine_status_t;
engine_status_t start(int n);
class Engine { public: int run(); };
API engine_status_t start(int n) { return n; }
int Engine::run() { return start(4); }
""")
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.CPP
    )
    definitions = [
        (item.args[1]["qualified_name"], item.args[1]["start_line"])
        for item in get_nodes(mock_ingestor, "Function")
    ]
    assert definitions == [("p.engine.start", 5)]
    assert get_node_names(mock_ingestor, "Method") == {"p.engine.Engine.run"}
    assert ("p.engine.Engine.run", "p.engine.start") in _calls(mock_ingestor)


def test_exported_factory_returns_its_class_instead_of_belonging_to_it(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "exports.cpp").write_text("""#define Q_DECL_EXPORT
class QStringList { public: int size() { return 1; } };
class Other { public: int size() { return 2; } };
Q_DECL_EXPORT QStringList listFiles() { return {}; }
int use() { return listFiles().size(); }
""")
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.CPP
    )
    assert "p.exports.listFiles" in get_node_names(mock_ingestor, "Function")
    assert "p.exports.QStringList.listFiles" not in get_node_names(
        mock_ingestor, "Method"
    )
    assert _calls(mock_ingestor) == {
        ("p.exports.use", "p.exports.listFiles"),
        ("p.exports.use", "p.exports.QStringList.size"),
    }


def test_only_the_inserted_separator_ends_the_return_type(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "api.cpp").write_text("""#define API
namespace lib {
  class LongResultType { public: int score(); };
}
int lib::LongResultType::score() { return 42; }
API lib::LongResultType fetch() { return {}; }
int read() { return fetch().score(); }
""")
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.CPP
    )
    assert get_node_names(mock_ingestor, "Method") == {"p.api.lib.LongResultType.score"}
    assert get_node_names(mock_ingestor, "Function") == {"p.api.fetch", "p.api.read"}
    assert _calls(mock_ingestor) == {
        ("p.api.read", "p.api.fetch"),
        ("p.api.read", "p.api.lib.LongResultType.score"),
    }


def test_exported_out_of_line_method_keeps_written_owner_and_return_type(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "api.cpp").write_text("""#define API
namespace lib {
  class LongResultType { public: int score() { return 42; } };
}
class PlainResultType { public: int weight() { return 7; } };
class LongClassName {
public:
  PlainResultType fetch();
  lib::LongResultType fetchQualified();
};
API PlainResultType LongClassName::fetch() { return {}; }
API lib::LongResultType LongClassName::fetchQualified() { return {}; }
int read() {
  LongClassName owner;
  return owner.fetch().weight() + owner.fetchQualified().score();
}
""")
    create_and_run_updater(
        root, mock_ingestor, skip_if_missing=cs.SupportedLanguage.CPP
    )
    assert {
        "p.api.LongClassName.fetch",
        "p.api.LongClassName.fetchQualified",
    } <= get_node_names(mock_ingestor, "Method")
    assert get_node_names(mock_ingestor, "Function") == {"p.api.read"}
    assert {
        ("p.api.read", "p.api.LongClassName.fetch"),
        ("p.api.read", "p.api.PlainResultType.weight"),
        ("p.api.read", "p.api.LongClassName.fetchQualified"),
        ("p.api.read", "p.api.lib.LongResultType.score"),
    } <= _calls(mock_ingestor)
