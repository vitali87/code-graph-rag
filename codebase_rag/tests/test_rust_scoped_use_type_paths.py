"""A Rust `use` that names `Type` decides what `Type::f()` calls.

`Type::new()` and the methods called on its result bound `Type` to a
first-party type found by simple name, even when the calling scope imported
`Type` from somewhere else: a manifest-declared external crate
(`use regex_syntax::Parser;`), or a dev-dependency imported inside
`mod tests { use my_beta::Builder; }` while the enclosing crate defines its
own `Builder`. The edge was labelled exact and could land in a crate the
caller does not depend on at all (issue #2622: ripgrep's
`use regex_syntax::Parser; Parser::new().parse(p)` became a call to rg's own
command-line `Parser`).
"""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.test_rust_crate_path_trait_linking import (
    _write,
    create_and_run_updater,
)

_BUILDER_RS = (
    "pub struct Builder {\n    n: u32,\n}\n\n"
    "impl Builder {\n"
    "    pub fn new() -> Builder {\n        Builder { n: 1 }\n    }\n"
    "    pub fn build(&self) -> u32 {\n        self.n\n    }\n"
    "}\n\n"
)


_ALPHA_LIB_RS = _BUILDER_RS + (
    "pub struct Parser;\n\n"
    "impl Parser {\n"
    "    pub fn new() -> Parser {\n        Parser\n    }\n"
    "    pub fn parse(&self, _s: &str) -> Result<(), ()> {\n        Ok(())\n    }\n"
    "}\n"
)


_BETA_LIB_RS = (
    "pub struct Builder {\n    n: u32,\n}\n\n"
    "impl Builder {\n"
    "    pub fn new() -> Builder {\n        Builder { n: 2 }\n    }\n"
    "    pub fn build(&self) -> u32 {\n        self.n * 2\n    }\n"
    "}\n\n"
    "pub struct Other;\n"
)


_WORKSPACE = {
    "Cargo.toml": (
        '[workspace]\nmembers = ["crates/alpha", "crates/beta", "crates/app"]\n'
    ),
    "crates/alpha/Cargo.toml": (
        '[package]\nname = "my-alpha"\nversion = "0.1.0"\n\n'
        '[dev-dependencies]\nmy-beta = { path = "../beta" }\n'
    ),
    "crates/beta/Cargo.toml": '[package]\nname = "my-beta"\nversion = "0.1.0"\n',
    "crates/beta/src/lib.rs": _BETA_LIB_RS,
    "crates/app/Cargo.toml": (
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        '[dependencies]\nmy-beta = { path = "../beta" }\nregex-syntax = "0.8"\n'
    ),
}


def _index(
    temp_repo: Path, mock_ingestor: MagicMock, name: str, files: dict[str, str]
) -> dict[tuple[str, str], set[str]]:
    project = temp_repo / name
    _write(project, files)
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    edges: dict[tuple[str, str], set[str]] = {}
    for c in mock_ingestor.ensure_relationship_batch.call_args_list:
        if str(c.args[1]) != cs.RelationshipType.CALLS:
            continue
        props = c.kwargs.get("properties") or {}
        edges.setdefault((str(c.args[0][2]), str(c.args[2][2])), set()).add(
            str(props.get(cs.KEY_RESOLUTION))
        )
    return edges


def _callees(edges: dict[tuple[str, str], set[str]], caller: str) -> set[str]:
    return {callee for src, callee in edges if src == caller}


def test_file_use_of_external_crate_type_binds_no_first_party_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The issue's first row: `regex_syntax` is a registry dependency of
    # `app`, so neither `Parser::new()` nor `.parse` on its result is a call
    # into `alpha`, a crate `app` does not even depend on.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_use_ext_file",
        {
            **_WORKSPACE,
            "crates/alpha/src/lib.rs": _ALPHA_LIB_RS,
            "crates/app/src/lib.rs": "pub mod top;\n",
            "crates/app/src/top.rs": (
                "use regex_syntax::Parser;\n\n"
                "pub fn top_level() -> bool {\n"
                '    Parser::new().parse("a+").is_ok()\n'
                "}\n"
            ),
        },
    )
    leaked = {
        callee
        for callee in _callees(edges, "rs_use_ext_file.crates.app.src.top.top_level")
        if callee.startswith("rs_use_ext_file.crates.alpha.")
    }
    assert not leaked, edges


def test_inline_mod_use_binds_the_dev_dependency_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The issue's second row: `mod tests` imports beta's `Builder`, which
    # shadows alpha's own for every path in the module (`cargo test` sees
    # `b.build() == 4`, beta's value).
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_use_mod",
        {
            **_WORKSPACE,
            "crates/alpha/src/lib.rs": _ALPHA_LIB_RS
            + (
                "\n#[cfg(test)]\nmod tests {\n"
                "    use my_beta::Builder;\n\n"
                "    #[test]\n    fn uses_beta() {\n"
                "        let b = Builder::new();\n"
                "        assert_eq!(b.build(), 4);\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    caller = "rs_use_mod.crates.alpha.src.lib.tests.uses_beta"
    beta = "rs_use_mod.crates.beta.src.lib.Builder"
    alpha = "rs_use_mod.crates.alpha.src.lib.Builder"
    assert edges.get((caller, f"{beta}.new")) == {"exact"}, edges
    assert edges.get((caller, f"{beta}.build")) == {"exact"}, edges
    assert (caller, f"{alpha}.new") not in edges, edges
    assert (caller, f"{alpha}.build") not in edges, edges


def test_fn_scoped_use_of_first_party_type_shadows_the_module_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A function-body `use` shadows the module's own item of that name for
    # the rest of the body, the receiver it types included.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_use_fn_local",
        {
            "Cargo.toml": '[package]\nname = "rs_use_fn_local"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod other;\n\n"
            + _BUILDER_RS
            + (
                "pub fn shadowed() -> u32 {\n"
                "    use crate::other::Builder;\n"
                "    let b = Builder::new();\n"
                "    b.build() + Builder::new().build()\n"
                "}\n"
            ),
            "src/other.rs": _BETA_LIB_RS,
        },
    )
    caller = "rs_use_fn_local.src.lib.shadowed"
    other = "rs_use_fn_local.src.other.Builder"
    own = "rs_use_fn_local.src.lib.Builder"
    assert edges.get((caller, f"{other}.new")) == {"exact"}, edges
    assert edges.get((caller, f"{other}.build")) == {"exact"}, edges
    assert (caller, f"{own}.new") not in edges, edges
    assert (caller, f"{own}.build") not in edges, edges


def _two_builders_lib(body: str) -> dict[str, str]:
    return {
        "Cargo.toml": '[package]\nname = "two_builders"\nversion = "0.1.0"\n',
        "src/lib.rs": "pub mod a;\npub mod b;\n\n" + body,
        "src/a.rs": _BUILDER_RS,
        "src/b.rs": _BETA_LIB_RS,
    }


def test_qualified_declared_type_is_not_rebound_by_a_scoped_use(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `x` and `y` are declared as `crate::a::Builder`, a path that names one
    # type wherever it is written; the body's `use crate::b::Builder;` binds
    # only the bare name `Builder` (PR #2791 review).
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_use_qualified",
        _two_builders_lib(
            "pub fn qualified(x: crate::a::Builder) -> u32 {\n"
            "    use crate::b::Builder;\n"
            "    let y: crate::a::Builder = crate::a::Builder::new();\n"
            "    let _z = Builder::new();\n"
            "    x.build() + y.build()\n"
            "}\n"
        ),
    )
    caller = "rs_use_qualified.src.lib.qualified"
    assert edges.get((caller, "rs_use_qualified.src.a.Builder.build")) == {"exact"}, (
        edges
    )
    assert (caller, "rs_use_qualified.src.b.Builder.build") not in edges, edges


def _builder_in(module: str, n: int) -> str:
    # A `Builder` with `new`/`build` inside `mod <module>`, or at file level.
    body = (
        "pub struct Builder {\n    n: u32,\n}\n\n"
        "impl Builder {\n"
        f"    pub fn new() -> Builder {{\n        Builder {{ n: {n} }}\n    }}\n"
        "    pub fn build(&self) -> u32 {\n        self.n\n    }\n"
        "}\n"
    )
    if not module:
        return body
    inner = "".join(f"    {line}" if line else line for line in body.splitlines(True))
    return f"pub mod {module} {{\n{inner}}}\n"


def _inline_mods_lib(project: str, body: str) -> dict[str, str]:
    # A file-level `Builder` and a `sibling` mod holding another, written
    # before the mod under test so a search by name meets them first.
    return {
        "Cargo.toml": f'[package]\nname = "{project}"\nversion = "0.1.0"\n',
        "src/lib.rs": _builder_in("", 1) + "\n" + _builder_in("sibling", 3) + body,
    }


def test_self_path_in_inline_mod_binds_the_mod_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `self::` inside `mod inner` is `inner`, never the file: the receiver
    # declared `self::Builder` bound the file's `Builder` (PR #2791 review).
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_inline_self",
        _inline_mods_lib(
            "rs_inline_self",
            "\npub mod inner {\n"
            "    pub struct Builder;\n\n"
            "    impl Builder {\n"
            "        pub fn new() -> Builder {\n            Builder\n        }\n"
            "        pub fn build(&self) -> u32 {\n            2\n        }\n"
            "    }\n\n"
            "    pub fn param(x: self::Builder) -> u32 {\n        x.build()\n    }\n\n"
            "    pub fn local() -> u32 {\n"
            "        let y: self::Builder = self::Builder::new();\n"
            "        y.build()\n"
            "    }\n"
            "}\n",
        ),
    )
    lib = "rs_inline_self.src.lib"
    for caller in (f"{lib}.inner.param", f"{lib}.inner.local"):
        assert edges.get((caller, f"{lib}.inner.Builder.build")) == {"exact"}, edges
        assert (caller, f"{lib}.Builder.build") not in edges, edges
        assert (caller, f"{lib}.sibling.Builder.build") not in edges, edges


def test_super_path_in_nested_inline_mod_binds_the_parent_mod_type(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `super::` inside `mod inner { mod deeper { .. } }` is `inner`. Read
    # through the file module, the path counted from the file and bound its
    # `Builder`; read as the bare leaf, `deeper`'s own `Builder` answered
    # (PR #2791 review). Two `super::`s reach the file.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_inline_super",
        _inline_mods_lib(
            "rs_inline_super",
            "\npub mod inner {\n"
            "    pub struct Builder;\n\n"
            "    impl Builder {\n"
            "        pub fn build(&self) -> u32 {\n            2\n        }\n"
            "    }\n\n"
            "    pub mod deeper {\n"
            "        pub struct Builder;\n\n"
            "        impl Builder {\n"
            "            pub fn build(&self) -> u32 {\n                4\n            }\n"
            "        }\n\n"
            "        pub fn up_one(x: super::Builder) -> u32 {\n"
            "            x.build()\n"
            "        }\n\n"
            "        pub fn up_two(x: super::super::Builder) -> u32 {\n"
            "            x.build()\n"
            "        }\n"
            "    }\n"
            "}\n",
        ),
    )
    lib = "rs_inline_super.src.lib"
    up_one = f"{lib}.inner.deeper.up_one"
    up_two = f"{lib}.inner.deeper.up_two"
    assert edges.get((up_one, f"{lib}.inner.Builder.build")) == {"exact"}, edges
    assert _callees(edges, up_one) == {f"{lib}.inner.Builder.build"}, edges
    assert edges.get((up_two, f"{lib}.Builder.build")) == {"exact"}, edges
    assert _callees(edges, up_two) == {f"{lib}.Builder.build"}, edges


def _crate(project: str, files: dict[str, str], deps: str = "") -> dict[str, str]:
    manifest = f'[package]\nname = "{project}"\nversion = "0.1.0"\n'
    if deps:
        manifest += f"\n[dependencies]\n{deps}"
    return {"Cargo.toml": manifest, **files}


def _tests_mod(uses: str, body: str) -> str:
    return (
        f"\n#[cfg(test)]\nmod tests {{\n{uses}\n"
        f"    #[test]\n    fn t() {{\n{body}    }}\n}}\n"
    )


def test_scoped_use_reaches_an_impl_block_in_another_module(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `impl Builder` sits in `builder_impl`, away from the struct, so its
    # `new` registers under `builder_impl.Builder`, not the struct's qn. The
    # test module's `use` names the struct, and the impl block's own path
    # names it too (PR #2791 review).
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_use_impl_away",
        _crate(
            "rs_use_impl_away",
            {
                "src/lib.rs": "pub mod builder_impl;\npub mod model;\n"
                + _tests_mod(
                    "    use crate::model::Builder;\n",
                    "        let _b = Builder::new();\n        Builder::reset();\n",
                ),
                "src/model.rs": "pub struct Builder {\n    pub n: u32,\n}\n",
                "src/builder_impl.rs": (
                    "use crate::model::Builder;\n\n"
                    "impl Builder {\n"
                    "    pub fn new() -> Builder {\n        Builder { n: 1 }\n    }\n"
                    "}\n\n"
                    "impl crate::model::Builder {\n    pub fn reset() {}\n}\n"
                ),
            },
        ),
    )
    caller = "rs_use_impl_away.src.lib.tests.t"
    impl = "rs_use_impl_away.src.builder_impl.Builder"
    assert edges.get((caller, f"{impl}.new")) == {"exact"}, edges
    # The explicit impl path names the model's type directly (#3170).
    reset = "rs_use_impl_away.src.model.Builder.reset"
    assert edges.get((caller, reset)) == {"exact"}, edges
    assert _callees(edges, caller) == {f"{impl}.new", reset}, edges


def test_block_scoped_use_reaches_only_its_type_impl_away(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A `use` in a const initializer block binds `Builder` for that block,
    # whose `Builder::zero()` the scope decides the same way: the model's
    # block in `builder_impl` answers, the crate's own `Builder`'s block in
    # `ext` never does, for `one`'s model type or `two`'s.
    edges = _index(
        temp_repo,
        mock_ingestor,
        "rs_block_impl_away",
        _crate(
            "rs_block_impl_away",
            {
                "src/lib.rs": (
                    "pub mod builder_impl;\npub mod ext;\npub mod model;\n\n"
                    "pub struct Builder;\n\n"
                    "pub fn one() -> u32 {\n"
                    "    const Y: u32 = {\n"
                    "        use crate::model::Builder;\n"
                    "        Builder::zero()\n"
                    "    };\n"
                    "    Y\n"
                    "}\n\n"
                    "pub fn two() -> u32 {\n"
                    "    const Z: u32 = {\n"
                    "        use crate::model::Builder;\n"
                    "        Builder::one()\n"
                    "    };\n"
                    "    Z\n"
                    "}\n"
                ),
                "src/model.rs": "pub struct Builder;\n",
                "src/builder_impl.rs": (
                    "use crate::model::Builder;\n\n"
                    "impl Builder {\n"
                    "    pub const fn zero() -> u32 {\n        0\n    }\n"
                    "}\n"
                ),
                "src/ext.rs": (
                    "use crate::Builder;\n\n"
                    "impl Builder {\n"
                    "    pub const fn zero() -> u32 {\n        1\n    }\n"
                    "    pub const fn one() -> u32 {\n        1\n    }\n"
                    "}\n"
                ),
            },
        ),
    )
    lib = "rs_block_impl_away.src.lib"
    target = "rs_block_impl_away.src.builder_impl.Builder.zero"
    assert edges.get((f"{lib}.one", target)) == {"exact"}, edges
    assert _callees(edges, f"{lib}.one") == {target}, edges
    assert not _callees(edges, f"{lib}.two"), edges
