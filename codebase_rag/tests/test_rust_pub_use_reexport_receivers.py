"""Rust types reached through a `use` re-export keep their method edges.

A crate usually exports its types from `lib.rs` or a `mod.rs` rather than
from the defining file (`pub use get::Get;`), and consumers import them from
there (`use crate::cmd::Get;`). Since the 2018 edition that bare `get::Get`
path starts at the `get` module declared beside it, but it was recorded as a
path into an external crate named `get`. Every method called on a value of
the re-exported type then had no edge, and `Type::new()` or a field receiver
fell back to a same-named type elsewhere (issue #2542).

Every fixture keeps a same-named decoy type in `aaa.rs`, which sorts first,
so a name-only fallback would land on it: only a resolved re-export gives
the edges asserted here. Every fixture but the malformed named cycle passes
`cargo check`.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_CARGO = '[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n'


_GET_RS = """\
pub struct Get {
    key: String,
}

impl Get {
    pub fn new(key: &str) -> Get {
        Get {
            key: key.to_string(),
        }
    }

    pub fn into_frame(self) -> String {
        self.key
    }
}
"""


_CONSUMER_RS = """\
{use_line}

pub fn chained(k: &str) -> String {{
    {ty}::new(k).into_frame()
}}

pub fn local(k: &str) -> String {{
    let g = {ty}::new(k);
    g.into_frame()
}}

pub fn param(g: {ty}) -> String {{
    g.into_frame()
}}

pub struct Handler {{
    g: {ty},
}}

impl Handler {{
    pub fn run(self) -> String {{
        self.g.into_frame()
    }}
}}
"""


_NEW_CALLERS = ("chained", "local")


_METHOD_CALLERS = ("chained", "local", "param", "Handler.run")


def _consumer(use_line: str, ty: str = "Get") -> str:
    return _CONSUMER_RS.format(use_line=use_line, ty=ty)


def _index(
    temp_repo: Path, mock_ingestor: MagicMock, name: str, files: dict[str, str]
) -> str:
    project = temp_repo / name
    for rel_path, source in {"Cargo.toml": _CARGO.format(name=name), **files}.items():
        target = project / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    return f"{name}.src"


def _calls(mock_ingestor: MagicMock) -> dict[tuple[str, str], str]:
    edges: dict[tuple[str, str], str] = {}
    for call in get_relationships(mock_ingestor, cs.RelationshipType.CALLS.value):
        props = call.kwargs.get("properties") or (
            call.args[3] if len(call.args) > 3 else {}
        )
        edges[(str(call.args[0][2]), str(call.args[2][2]))] = str(
            (props or {}).get(cs.KEY_RESOLUTION)
        )
    return edges


def _assert_bound(
    calls: dict[tuple[str, str], str], caller_module: str, type_qn: str
) -> None:
    for caller in _NEW_CALLERS:
        edge = (f"{caller_module}.{caller}", f"{type_qn}.new")
        assert calls.get(edge) == cs.EdgeResolution.EXACT, (edge, calls)
    for caller in _METHOD_CALLERS:
        edge = (f"{caller_module}.{caller}", f"{type_qn}.into_frame")
        assert calls.get(edge) == cs.EdgeResolution.EXACT, (edge, calls)
    elsewhere = [
        (src, dst)
        for src, dst in calls
        if src.startswith(f"{caller_module}.") and not dst.startswith(f"{type_qn}.")
    ]
    assert not elsewhere, elsewhere


def test_mod_rs_bare_reexport_binds_methods_on_the_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The issue's shape: cmd/mod.rs re-exports `get::Get` with a bare
    # 2018-edition path and the consumer imports `crate::cmd::Get`.
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_modrs",
        {
            "src/lib.rs": "pub mod aaa;\npub mod client;\npub mod cmd;\n",
            "src/cmd/mod.rs": "pub mod get;\npub use get::Get;\n",
            "src/cmd/get.rs": _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/client.rs": _consumer("use crate::cmd::Get;"),
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.client", f"{base}.cmd.get.Get")


def test_lib_rs_bare_reexport_binds_methods_on_the_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_lib",
        {
            "src/lib.rs": (
                "pub mod aaa;\npub mod client;\npub mod inner;\npub use inner::Get;\n"
            ),
            "src/inner.rs": _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/client.rs": _consumer("use crate::Get;"),
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.client", f"{base}.inner.Get")


def test_own_crate_name_import_from_binary_follows_reexport(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A binary target imports the library by its crate name
    # (`use rs_reexp_shop::Get;` in src/main.rs).
    main = _consumer("use rs_reexp_shop::Get;") + "\nfn main() {}\n"
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_shop",
        {
            "src/lib.rs": "pub mod aaa;\npub mod inner;\npub use inner::Get;\n",
            "src/inner.rs": _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/main.rs": main,
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.main", f"{base}.inner.Get")


def test_two_hop_reexport_chain(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    # lib.rs re-exports what cmd/mod.rs re-exports from cmd/get.rs.
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_chain",
        {
            "src/lib.rs": (
                "pub mod aaa;\npub mod client;\npub mod cmd;\npub use cmd::Get;\n"
            ),
            "src/cmd/mod.rs": "pub mod get;\npub use get::Get;\n",
            "src/cmd/get.rs": _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/client.rs": _consumer("use crate::Get;"),
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.client", f"{base}.cmd.get.Get")


def test_aliased_reexport(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    # `pub use inner::Get as Fetch;`: the consumer never spells `Get`, so
    # `Fetch::new()` and every `Fetch`-typed receiver must reach inner::Get.
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_alias",
        {
            "src/lib.rs": (
                "pub mod aaa;\npub mod client;\npub mod inner;\n"
                "pub use inner::Get as Fetch;\n"
            ),
            "src/inner.rs": _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/client.rs": _consumer("use crate::Fetch;", ty="Fetch"),
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.client", f"{base}.inner.Get")


def test_glob_reexport(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    # `pub use inner::*;` binds no name in the import map: the lookup has to
    # expand the glob to find `Get`.
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_glob",
        {
            "src/lib.rs": (
                "pub mod aaa;\npub mod client;\npub mod inner;\npub use inner::*;\n"
            ),
            "src/inner.rs": _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/client.rs": _consumer("use crate::Get;"),
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.client", f"{base}.inner.Get")


def test_glob_reexport_cycle_terminates_and_binds(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # a.rs and b.rs glob-import each other, which Rust allows; the chase
    # must stop on the cycle and still find the type b.rs defines.
    base = _index(
        temp_repo,
        mock_ingestor,
        "rs_reexp_cycle",
        {
            "src/lib.rs": "pub mod a;\npub mod aaa;\npub mod b;\npub mod client;\n",
            "src/a.rs": "pub use crate::b::*;\n",
            "src/b.rs": "pub use crate::a::*;\n\n" + _GET_RS,
            "src/aaa.rs": _GET_RS,
            "src/client.rs": _consumer("use crate::a::Get;"),
        },
    )
    _assert_bound(_calls(mock_ingestor), f"{base}.client", f"{base}.b.Get")
