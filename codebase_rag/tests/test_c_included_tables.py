"""An included table belongs to the translation unit that builds it (#3112)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import load_ignore_patterns
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import (
    create_and_run_updater,
    force_mtime_after_cache,
    get_relationships,
    run_updater,
)
from codebase_rag.tools import regex_worker
from evals.cgr_graph import _StatefulIngestor

TABLE = {
    "server.h": """typedef void command(void);
struct cmd { const char *name; command *proc; };
void get(void);
void set(void);
void ping(void);
void echo(void);
""",
    "handlers.c": """#include "server.h"
void get(void) {}
void set(void) {}
void ping(void) {}
void echo(void) {}
""",
    "commands.def": 'CMD("get", get)\nCMD("set", set)\n',
    "commands.c": """#include "server.h"
#define CMD(name, fn) {name, fn},
const struct cmd entries[] = {
#include "commands.def"
};
const struct cmd other[] = {
    CMD("ping", ping)
    CMD("echo", echo)
};
""",
    "main.c": """#include "server.h"
void dispatch(const struct cmd *c) { c->proc(); }
""",
}


def _write(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (root / name).write_text(content, encoding="utf-8")


def _sites(store: MagicMock, source: str, kind: str) -> set[tuple[str, int]]:
    return {
        (edge.args[2][2].split(".", 1)[1], edge.kwargs["properties"][cs.KEY_LINE])
        for edge in get_relationships(store, kind)
        if edge.args[0][2].endswith(f".{source}")
    }


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_included_and_inline_commands_reach_the_same_dispatcher(
    temp_repo: Path, mock_ingestor: MagicMock, newline: str
) -> None:
    for name, content in TABLE.items():
        (temp_repo / name).write_text(content, encoding="utf-8", newline=newline)
    run_updater(temp_repo, mock_ingestor)
    assert _sites(mock_ingestor, "commands", cs.RelationshipType.REFERENCES) == {
        ("handlers.get", 4),
        ("handlers.set", 4),
        ("handlers.ping", 7),
        ("handlers.echo", 8),
    }
    assert _sites(mock_ingestor, "main.dispatch", cs.RelationshipType.CALLS) == {
        (f"handlers.{name}", 2) for name in ("get", "set", "ping", "echo")
    }


@pytest.mark.parametrize("ext", ["c", "cpp"])
def test_guarded_rows_can_be_included_twice_without_creating_modules(
    temp_repo: Path, mock_ingestor: MagicMock, ext: str
) -> None:
    _write(
        temp_repo,
        {
            f"table.{ext}": """typedef void (*hook)(void);
struct Hooks { const char *name; hook run; };
static void handle(void) {}
#define ROW(name, ignored, fn) {name, fn},
const struct Hooks raw[] = {
#include "data.inc"
};
#undef ROW
#define ROW(a,b,c) c,
hook other[] = {
#include "data.inc"
};
static void use(const struct Hooks *hooks) { hooks->run(); }
""",
            "data.inc": '#ifdef ROW\nROW("example", 2, handle)\n#endif\n',
            "unused.inc": "void unwanted(void) {}",
        },
    )
    run_updater(temp_repo, mock_ingestor)
    assert _sites(mock_ingestor, "table", cs.RelationshipType.REFERENCES) == {
        ("table.handle", 6),
        ("table.handle", 11),
    }
    assert _sites(mock_ingestor, "table.use", cs.RelationshipType.CALLS) == {
        ("table.handle", 13)
    }
    assert (
        sum(
            c.args[0] == cs.NodeLabel.MODULE
            for c in mock_ingestor.ensure_node_batch.call_args_list
        )
        == 1
    )


def test_textually_included_backends_share_the_call_site(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        {
            "event.c": """#ifdef USE_A
#include "a.c"
#else
#include "b.c"
#endif
int create(void) { return backend(); }
""",
            "a.c": "static int backend(void) { return 1; }",
            "b.c": "static int backend(void) { return 2; }",
            "unused.c": "static int backend(void) { return 3; }",
        },
    )
    run_updater(temp_repo, mock_ingestor)
    assert _sites(mock_ingestor, "event.create", cs.RelationshipType.CALLS) == {
        ("a.backend", 6),
        ("b.backend", 6),
    }


@pytest.mark.parametrize("scoped", [False, True])
def test_edit_remove_and_restore_a_table_without_editing_the_includer(
    tmp_path: Path, scoped: bool
) -> None:
    root = tmp_path / "app"
    root.mkdir()
    _write(root, TABLE)
    parsers, queries = load_parsers()
    store = _StatefulIngestor()
    fragment = root / "commands.def"

    def sync(force: bool = False) -> set[str]:
        updater = GraphUpdater(
            ingestor=store, repo_path=root, parsers=parsers, queries=queries
        )
        if force:
            updater.run(force=True)
        elif scoped:
            updater.reingest([fragment])
        else:
            if fragment.exists():
                force_mtime_after_cache(root, fragment)
            updater.run()
        targets = {
            str(dst)
            for _, src, kind, _, dst in store.edges
            if src == "app.commands" and kind == cs.RelationshipType.REFERENCES
        }
        assert targets == {
            str(dst)
            for _, src, kind, _, dst in store.edges
            if src == "app.main.dispatch" and kind == cs.RelationshipType.CALLS
        }
        return targets

    inline = {"app.handlers.ping", "app.handlers.echo"}
    both = inline | {"app.handlers.get", "app.handlers.set"}
    assert sync(force=True) == both
    fragment.write_text('CMD("set", set)\n', encoding="utf-8")
    assert sync() == inline | {"app.handlers.set"}
    fragment.unlink()
    assert sync() == inline
    fragment.write_text(TABLE["commands.def"], encoding="utf-8")
    assert sync() == both == sync(force=True)


def test_fragment_boundaries_and_unusual_extensions(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _write(
        root,
        {
            "commands.c": """void real(void) {} void last(void);
void ignored(void) {}
void outside(void) {}
void binary(void) {}
#define ENTRY(x) x,
void (*handlers[])(void) = {
#include "entries.tbl"
#include "ignored.x"
#include "../private.def"
#include "binary.blob"
#include "last.rows"
};
void run(void) { handlers[0](); }
void last(void) {}
""",
            ".cgrignore": "ignored.x\n",
            "entries.tbl": "ENTRY(real)\n",
            "last.rows": "ENTRY(last)\n",
            "ignored.x": "ENTRY(ignored)\n",
            "binary.blob": "ENTRY(binary)\n\0",
        },
    )
    (tmp_path / "private.def").write_text("ENTRY(outside)\n", encoding="utf-8")
    rules = load_ignore_patterns(root)
    create_and_run_updater(
        root, mock_ingestor, exclude_paths=rules.exclude, unignore_paths=rules.unignore
    )
    assert _sites(mock_ingestor, "commands", cs.RelationshipType.REFERENCES) == {
        ("commands.real", 7),
        ("commands.last", 11),
    }
    assert _sites(mock_ingestor, "commands.run", cs.RelationshipType.CALLS) == {
        ("commands.real", 13),
        ("commands.last", 13),
    }


def test_symlinked_table_is_skipped(tmp_path: Path, mock_ingestor: MagicMock) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _write(root, TABLE)
    path = root / "commands.def"
    target = tmp_path / path.name
    path.rename(target)
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("creating symbolic links requires permission on this platform")
    run_updater(root, mock_ingestor)
    assert _sites(mock_ingestor, "commands", cs.RelationshipType.REFERENCES) == {
        ("handlers.ping", 7),
        ("handlers.echo", 8),
    }


def test_macro_can_rename_the_record_and_reorder_the_fields(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        {
            "events.c": """struct events { int tag; void (*run)(void); void (*end)(void); };
void start(void) {}
void stop(void) {}
#define TYPE events
#define ENTRY(tag, end, ignored, run) tag, run, end
#include "events.def"
void dispatch(struct events *p) { p->run(); }
""",
            "events.def": """struct TYPE entries[] = {
    {ENTRY(1, stop, 0, start)},
};
""",
        },
    )
    run_updater(temp_repo, mock_ingestor)
    assert _sites(mock_ingestor, "events.dispatch", cs.RelationshipType.CALLS) == {
        ("events.start", 7)
    }


@pytest.mark.parametrize(
    ("define", "used"),
    [
        ("#define ROW(skipped, run) {run},", {"real"}),
        ("#define ROW(skipped, run) {.run = run},", {"real"}),
        ("#define ROW(first, run) {first}, {run},", {"idle", "real"}),
        ("#define ROW(...) {__VA_ARGS__},", {"idle", "real"}),
        ("#define ROW(first, run)", set()),
    ],
    ids=["dropped", "designated", "both", "variadic", "empty"],
)
def test_a_row_references_the_arguments_its_macro_keeps(
    temp_repo: Path, mock_ingestor: MagicMock, define: str, used: set[str]
) -> None:
    _write(
        temp_repo,
        {
            "table.c": f"""struct Row {{ int (*run)(void); }};
static int idle(void) {{ return 0; }}
static int real(void) {{ return 1; }}
{define}
static struct Row rows[] = {{
#include "rows.inc"
}};
""",
            "rows.inc": "ROW(idle, real)\n",
        },
    )
    run_updater(temp_repo, mock_ingestor)
    assert _sites(mock_ingestor, "table", cs.RelationshipType.REFERENCES) == {
        (f"table.{name}", 6) for name in used
    }


def test_a_table_inside_a_function_is_that_functions(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        {
            "table.c": """static int handler(void) { return 1; }
static int unused(void) {
    int (*rows[])(void) = {
#include "rows.inc"
    };
    return rows[0]();
}
""",
            "rows.inc": "handler,\n",
        },
    )
    run_updater(temp_repo, mock_ingestor)
    kind = cs.RelationshipType.REFERENCES
    assert not _sites(mock_ingestor, "table", kind)
    assert _sites(mock_ingestor, "table.unused", kind) == {("table.handler", 4)}


def test_a_namespaced_backend_is_no_alternative(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    _write(
        temp_repo,
        {
            "main.cpp": """#include "a.cpp"
#include "b.cpp"
int run() { return backend(); }
""",
            "a.cpp": "static int backend() { return 1; }",
            "b.cpp": "namespace other { static int backend() { return 2; } }",
        },
    )
    run_updater(temp_repo, mock_ingestor)
    assert _sites(mock_ingestor, "main.run", cs.RelationshipType.CALLS) == {
        ("a.backend", 3)
    }


def test_a_table_is_read_when_the_repository_path_is_a_link(
    tmp_path: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The way in on Windows, where a short name (`RUNNER~1`) or a mapped drive
    # resolves to another path as a link does here.
    monkeypatch.setattr(
        regex_worker, "_open_confined_posix", regex_worker._open_confined_fallback
    )
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform")
    _write(real, TABLE)
    run_updater(link, mock_ingestor)
    assert _sites(mock_ingestor, "commands", cs.RelationshipType.REFERENCES) == {
        ("handlers.get", 4),
        ("handlers.set", 4),
        ("handlers.ping", 7),
        ("handlers.echo", 8),
    }
