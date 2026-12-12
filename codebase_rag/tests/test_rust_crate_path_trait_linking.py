# Rust `use crate::...` paths were stored raw in the import mapping, so a
# trait imported through them resolved to a phantom external qn
# (crate.flags.Flag) instead of the real project node. The IMPLEMENTS edge
# dangled onto an ExternalModule and the override pass emitted no OVERRIDES
# edges, so dead-code could not expand liveness from a live trait method to
# its implementations (ripgrep: 938 of 1811 candidates; issue #1007).


from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.constants import RelationshipType
from codebase_rag.tests.conftest import create_and_run_updater, get_relationships

_MAIN_RS = """\
mod flags;

fn main() {
    for flag in crate::flags::defs::FLAGS {
        println!("{}", flag.name_long());
    }
}
"""


_FLAGS_RS = """\
pub(crate) mod defs;

pub trait Flag {
    fn name_long(&self) -> &'static str;
}
"""


_DEFS_RS = """\
use crate::flags::Flag;

pub(crate) struct AfterContext;

impl Flag for AfterContext {
    fn name_long(&self) -> &'static str {
        "after-context"
    }
}

pub(crate) const FLAGS: &[&dyn Flag] = &[&AfterContext];
"""


_SUPER_DEFS_RS = """\
use super::Flag;

pub(crate) struct BeforeContext;

impl Flag for BeforeContext {
    fn name_long(&self) -> &'static str {
        "before-context"
    }
}
"""


def _pairs(mock_ingestor: MagicMock, rel: str) -> set[tuple[str, str]]:
    return {
        (call[0][0][2], call[0][2][2]) for call in get_relationships(mock_ingestor, rel)
    }


def _write(project: Path, files: dict[str, str]) -> None:
    for rel_path, source in files.items():
        target = project / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(encoding="utf-8", data=source)


def test_crate_path_trait_links_in_src_layout(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    project = temp_repo / "rs_crate_src"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_crate_src"\nversion = "0.1.0"\n',
            "src/main.rs": _MAIN_RS,
            "src/flags.rs": _FLAGS_RS,
            "src/flags/defs.rs": _DEFS_RS,
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_crate_src.src"

    assert (
        f"{base}.flags.defs.AfterContext",
        f"{base}.flags.Flag",
    ) in implements, implements
    assert (
        f"{base}.flags.defs.AfterContext.name_long",
        f"{base}.flags.Flag.name_long",
    ) in overrides, overrides


def test_crate_path_trait_links_without_src_dir(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # ripgrep's core crate layout: the entry point is crates/core/main.rs and
    # there is no src directory, so crate:: must resolve against the entry
    # point's directory, not a literal src segment.
    project = temp_repo / "rs_crate_flat"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_crate_flat"\nversion = "0.1.0"\n',
            "crates/core/main.rs": _MAIN_RS,
            "crates/core/flags.rs": _FLAGS_RS,
            "crates/core/flags/defs.rs": _DEFS_RS,
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_crate_flat.crates.core"

    assert (
        f"{base}.flags.defs.AfterContext",
        f"{base}.flags.Flag",
    ) in implements, implements
    assert (
        f"{base}.flags.defs.AfterContext.name_long",
        f"{base}.flags.Flag.name_long",
    ) in overrides, overrides


def _calls(mock_ingestor: MagicMock) -> set[tuple[str, str]]:
    return _pairs(mock_ingestor, RelationshipType.CALLS.value)


def test_inline_mod_super_wildcard_does_not_hijack_same_module_calls(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `use super::*;` inside an inline `mod tests` block means "import from
    # THIS file's module", not from the file's parent: super pops the inline
    # module, not the file. Rewriting it against the file qn pointed a live
    # wildcard at the parent module and rebound every bare call in the file
    # to the parent's same-named function.
    project = temp_repo / "rs_inline_super"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_inline_super"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod foo;\n",
            "src/foo.rs": "pub mod bar;\n\npub fn helper() -> u32 {\n    1\n}\n",
            "src/foo/bar.rs": (
                "pub fn helper() -> u32 {\n"
                "    2\n"
                "}\n\n"
                "pub fn run() -> u32 {\n"
                "    helper()\n"
                "}\n\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use super::*;\n\n"
                "    #[test]\n"
                "    fn t() {\n"
                "        assert_eq!(run(), 2);\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_inline_super.src"
    assert (f"{base}.foo.bar.run", f"{base}.foo.bar.helper") in calls, calls
    assert (f"{base}.foo.bar.run", f"{base}.foo.helper") not in calls, calls


def test_crate_path_trait_in_root_file_links(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The crate root MODULE is the entry file (src/main.rs -> proj.src.main),
    # not the src directory: `use crate::Flag` for a trait declared in the
    # entry file must resolve to proj.src.main.Flag, the most common home for
    # a crate's public traits.
    project = temp_repo / "rs_root_trait"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_root_trait"\nversion = "0.1.0"\n',
            "src/main.rs": (
                "mod other;\n\n"
                "pub trait Flag {\n"
                "    fn name_long(&self) -> &'static str;\n"
                "}\n\n"
                "fn main() {\n"
                "    let flags: &[&dyn Flag] = &[&other::Mine];\n"
                "    for flag in flags {\n"
                '        println!("{}", flag.name_long());\n'
                "    }\n"
                "}\n"
            ),
            "src/other.rs": (
                "use crate::Flag;\n\n"
                "pub struct Mine;\n\n"
                "impl Flag for Mine {\n"
                "    fn name_long(&self) -> &'static str {\n"
                '        "mine"\n'
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_root_trait.src"

    assert (f"{base}.other.Mine", f"{base}.main.Flag") in implements, implements
    assert (
        f"{base}.other.Mine.name_long",
        f"{base}.main.Flag.name_long",
    ) in overrides, overrides


def test_crate_import_of_root_file_type_types_receiver(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `use crate::Config` for a struct declared in src/main.rs must type the
    # receiver as proj.src.main.Config; a wrong rewrite (proj.src.Config)
    # leaves the type unresolved and the ambiguous name fallback binds an
    # unrelated type's method.
    project = temp_repo / "rs_root_type"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_root_type"\nversion = "0.1.0"\n',
            "src/main.rs": (
                "mod alpha;\n"
                "mod user;\n\n"
                "pub struct Config;\n\n"
                "impl Config {\n"
                "    pub fn apply(&self) -> u32 {\n"
                "        1\n"
                "    }\n"
                "}\n\n"
                "fn main() {\n"
                '    println!("{}", user::f(Config));\n'
                "}\n"
            ),
            "src/alpha.rs": (
                "pub struct Alpha;\n\n"
                "impl Alpha {\n"
                "    pub fn apply(&self) -> u32 {\n"
                "        2\n"
                "    }\n"
                "}\n"
            ),
            "src/user.rs": (
                "use crate::Config;\n\npub fn f(c: Config) -> u32 {\n    c.apply()\n}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_root_type.src"
    assert (f"{base}.user.f", f"{base}.main.Config.apply") in calls, calls
    assert (f"{base}.user.f", f"{base}.alpha.Alpha.apply") not in calls, calls


def test_super_import_reaching_crate_root_file(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # From a depth-1 module, `super::` names the crate root module, which is
    # the ENTRY FILE (src/lib.rs -> proj.src.lib), not the src directory.
    project = temp_repo / "rs_super_root"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_super_root"\nversion = "0.1.0"\n',
            "src/lib.rs": (
                "pub mod impls;\n\npub trait Tr {\n    fn run(&self) -> u32;\n}\n"
            ),
            "src/impls.rs": (
                "use super::Tr;\n\n"
                "pub struct Mine;\n\n"
                "impl Tr for Mine {\n"
                "    fn run(&self) -> u32 {\n"
                "        3\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_super_root.src"

    assert (f"{base}.impls.Mine", f"{base}.lib.Tr") in implements, implements
    assert (f"{base}.impls.Mine.run", f"{base}.lib.Tr.run") in overrides, overrides


def test_super_sibling_module_path_links_and_imports(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `use super::error::Err;` from src/foo.rs reaches the crate ROOT, whose
    # child modules are FILES beside the entry point (src/error.rs ->
    # p.src.error), never children of the entry module qn (p.src.lib.error).
    # The wrong reading loses the trait link and anchors IMPORTS at the
    # crate root instead of the error module.
    project = temp_repo / "rs_super_sibling"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_super_sibling"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod foo;\npub mod error;\n",
            "src/error.rs": ("pub trait Err {\n    fn code(&self) -> u32;\n}\n"),
            "src/foo.rs": (
                "use super::error::Err;\n\n"
                "pub struct F;\n\n"
                "impl Err for F {\n"
                "    fn code(&self) -> u32 {\n"
                "        1\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    imports = _pairs(mock_ingestor, RelationshipType.IMPORTS.value)
    base = "rs_super_sibling.src"

    assert (f"{base}.foo.F", f"{base}.error.Err") in implements, implements
    assert (f"{base}.foo.F.code", f"{base}.error.Err.code") in overrides, overrides
    assert (f"{base}.foo", f"{base}.error") in imports, imports
    assert (f"{base}.foo", f"{base}.lib") not in imports, imports


def test_self_reexport_in_entry_file_keeps_imports_edge(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `pub use self::inner::Tr;` in src/lib.rs: self:: names the crate root
    # module, whose child `inner` is the FILE src/inner.rs.
    project = temp_repo / "rs_self_reexport"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_self_reexport"\nversion = "0.1.0"\n',
            "src/lib.rs": ("pub mod inner;\n\npub use self::inner::Tr;\n"),
            "src/inner.rs": ("pub trait Tr {\n    fn run(&self) -> u32;\n}\n"),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    imports = _pairs(mock_ingestor, RelationshipType.IMPORTS.value)
    base = "rs_self_reexport.src"
    assert (f"{base}.lib", f"{base}.inner") in imports, imports


def test_bin_crate_root_item_prefers_declaring_entry(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # src/lib.rs + src/main.rs in one package: `use crate::Err` written in a
    # module that main.rs declares belongs to the BIN crate, so the item
    # resolves in src/main.rs, not src/lib.rs.
    project = temp_repo / "rs_bin_lib"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_bin_lib"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod shared;\n",
            "src/shared.rs": "pub fn s() -> u32 {\n    0\n}\n",
            "src/main.rs": (
                "mod cli;\n\n"
                "pub trait Err {\n"
                "    fn code(&self) -> u32;\n"
                "}\n\n"
                "fn main() {}\n"
            ),
            "src/cli.rs": (
                "use crate::Err;\n\n"
                "pub struct F;\n\n"
                "impl Err for F {\n"
                "    fn code(&self) -> u32 {\n"
                "        1\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_bin_lib.src"

    assert (f"{base}.cli.F", f"{base}.main.Err") in implements, implements
    assert (f"{base}.cli.F.code", f"{base}.main.Err.code") in overrides, overrides


def test_src_bin_file_crate_resolves_its_own_root(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # src/bin/tool.rs is its OWN crate root: `use crate::Cmd` in its module
    # tree (src/bin/tool/helper.rs) names the trait in tool.rs, not the lib
    # crate's same-named trait in src/lib.rs.
    project = temp_repo / "rs_bin_target"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_bin_target"\nversion = "0.1.0"\n',
            "src/lib.rs": (
                "pub mod util;\n\npub trait Cmd {\n    fn run(&self) -> u32;\n}\n"
            ),
            "src/util.rs": "pub fn u() -> u32 {\n    0\n}\n",
            "src/bin/tool.rs": (
                "mod helper;\n\n"
                "pub trait Cmd {\n"
                "    fn run(&self) -> u32;\n"
                "}\n\n"
                "fn main() {}\n"
            ),
            "src/bin/tool/helper.rs": (
                "use crate::Cmd;\n\n"
                "pub struct H;\n\n"
                "impl Cmd for H {\n"
                "    fn run(&self) -> u32 {\n"
                "        1\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_bin_target.src"

    assert (
        f"{base}.bin.tool.helper.H",
        f"{base}.bin.tool.Cmd",
    ) in implements, implements
    assert (
        f"{base}.bin.tool.helper.H",
        f"{base}.lib.Cmd",
    ) not in implements, implements
    assert (
        f"{base}.bin.tool.helper.H.run",
        f"{base}.bin.tool.Cmd.run",
    ) in overrides, overrides


def test_file_level_glob_import_does_not_shadow_local_items(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Rust glob imports NEVER shadow items defined in the importing module;
    # a live wildcard target must not outrank same-module resolution.
    project = temp_repo / "rs_glob_local"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_glob_local"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod util;\npub mod work;\npub mod foo;\n",
            "src/util.rs": "pub fn render() -> u32 {\n    1\n}\n",
            "src/work.rs": (
                "use crate::util::*;\n\n"
                "pub fn render() -> u32 {\n"
                "    2\n"
                "}\n\n"
                "pub fn go() -> u32 {\n"
                "    render()\n"
                "}\n"
            ),
            "src/foo.rs": "pub mod bar;\n\npub fn helper() -> u32 {\n    1\n}\n",
            "src/foo/bar.rs": (
                "use super::*;\n\n"
                "pub fn helper() -> u32 {\n"
                "    2\n"
                "}\n\n"
                "pub fn run() -> u32 {\n"
                "    helper()\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_glob_local.src"
    assert (f"{base}.work.go", f"{base}.work.render") in calls, calls
    assert (f"{base}.work.go", f"{base}.util.render") not in calls, calls
    assert (f"{base}.foo.bar.run", f"{base}.foo.bar.helper") in calls, calls
    assert (f"{base}.foo.bar.run", f"{base}.foo.helper") not in calls, calls


def test_call_inside_inline_mod_uses_its_own_imports(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A call INSIDE `mod tests` must resolve through the inline module's own
    # imports (its `use crate::foo::helper` shadows the file's helper for
    # code in the mod), while file-level calls stay on the file's items.
    project = temp_repo / "rs_inline_scope_calls"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_inline_scope_calls"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod foo;\n",
            "src/foo.rs": "pub mod bar;\n\npub fn helper() -> u32 {\n    1\n}\n",
            "src/foo/bar.rs": (
                "pub fn helper() -> u32 {\n"
                "    2\n"
                "}\n\n"
                "pub fn run() -> u32 {\n"
                "    helper()\n"
                "}\n\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use crate::foo::helper;\n\n"
                "    #[test]\n"
                "    fn t() {\n"
                "        assert_eq!(helper(), 1);\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_inline_scope_calls.src"
    assert (f"{base}.foo.bar.tests.t", f"{base}.foo.helper") in calls, calls
    assert (f"{base}.foo.bar.tests.t", f"{base}.foo.bar.helper") not in calls, calls
    assert (f"{base}.foo.bar.run", f"{base}.foo.bar.helper") in calls, calls


def test_super_path_trait_links(temp_repo: Path, mock_ingestor: MagicMock) -> None:
    # `use super::Flag;` names the parent module; it must resolve to the
    # importer's parent qn, not externalise as super.Flag.
    project = temp_repo / "rs_super"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_super"\nversion = "0.1.0"\n',
            "src/main.rs": _MAIN_RS,
            "src/flags.rs": _FLAGS_RS,
            "src/flags/defs.rs": _SUPER_DEFS_RS,
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_super.src"

    assert (
        f"{base}.flags.defs.BeforeContext",
        f"{base}.flags.Flag",
    ) in implements, implements
    assert (
        f"{base}.flags.defs.BeforeContext.name_long",
        f"{base}.flags.Flag.name_long",
    ) in overrides, overrides


def test_macro_rules_body_mod_declaration_counts_for_entry(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A `mod cli;` emitted from a macro body still declares src/cli.rs; the
    # brace-depth filter must not blind the entry scan to it.
    project = temp_repo / "rs_macro_decl"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_macro_decl"\nversion = "0.1.0"\n',
            "src/lib.rs": (
                "pub mod shared;\n\npub trait Err {\n    fn code(&self) -> u32;\n}\n"
            ),
            "src/shared.rs": "pub fn s() -> u32 {\n    0\n}\n",
            "src/main.rs": (
                "macro_rules! declare { () => { mod cli; }; }\n"
                "declare!();\n\n"
                "pub trait Err {\n"
                "    fn code(&self) -> u32;\n"
                "}\n\n"
                "fn main() {\n    let _ = cli::F;\n}\n"
            ),
            "src/cli.rs": (
                "use crate::Err;\n\n"
                "pub struct F;\n\n"
                "impl Err for F {\n"
                "    fn code(&self) -> u32 {\n"
                "        1\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    implements = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    base = "rs_macro_decl.src"
    assert (f"{base}.cli.F", f"{base}.main.Err") in implements, implements
    assert (f"{base}.cli.F", f"{base}.lib.Err") not in implements, implements


def test_inline_mod_use_of_entry_reexport_resolves_call(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # lib.rs owns `make` only through `pub use self::inner::make;`, so the
    # inline test mod's `use crate::make` maps to src.lib.make, a qn absent
    # from the registry. The re-exporting module's own import map holds the
    # defining qn one hop away; dropping the edge instead severs the
    # function's only reference and it reads as dead.
    project = temp_repo / "rs_reexport_scope"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_reexport_scope"\nversion = "0.1.0"\n',
            "src/lib.rs": (
                "pub mod inner;\npub mod work;\npub use self::inner::make;\n"
            ),
            "src/inner.rs": "pub fn make() -> u32 {\n    1\n}\n",
            "src/work.rs": (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use crate::make;\n\n"
                "    #[test]\n"
                "    fn t() {\n"
                "        assert_eq!(make(), 1);\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_reexport_scope.src"
    assert (f"{base}.work.tests.t", f"{base}.inner.make") in calls, calls


def test_function_body_use_shadows_same_module_item(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A `use` inside a function body legally shadows a same-named module
    # item within that function (unlike a module-scoped named use, which
    # would be E0255): go() returns 2, not 1, under cargo.
    project = temp_repo / "rs_fn_body_use"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_fn_body_use"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod inner;\npub mod work;\n",
            "src/inner.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/work.rs": (
                "pub fn helper() -> u32 {\n"
                "    1\n"
                "}\n\n"
                "pub fn go() -> u32 {\n"
                "    use crate::inner::helper;\n"
                "    helper()\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_fn_body_use.src"
    assert (f"{base}.work.go", f"{base}.inner.helper") in calls, calls
    assert (f"{base}.work.go", f"{base}.work.helper") not in calls, calls


def test_method_body_use_keys_under_method_qn(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A use inside a METHOD body must store under the method's qn
    # (module.S.run, impl blocks are qn scopes) rather than under the free
    # function sharing its name: keyed at module.run it both rebinds the
    # method's call to the wrong helper and leaks into the free run().
    project = temp_repo / "rs_method_body_use"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_method_body_use"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod alpha;\npub mod foo;\n",
            "src/alpha.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/foo.rs": (
                "pub struct S;\n\n"
                "impl S {\n"
                "    pub fn run(&self) -> u32 {\n"
                "        use crate::alpha::helper;\n"
                "        helper()\n"
                "    }\n"
                "}\n\n"
                "pub fn helper() -> u32 {\n"
                "    1\n"
                "}\n\n"
                "pub fn run() -> u32 {\n"
                "    helper()\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_method_body_use.src"
    assert (f"{base}.foo.S.run", f"{base}.alpha.helper") in calls, calls
    assert (f"{base}.foo.S.run", f"{base}.foo.helper") not in calls, calls
    assert (f"{base}.foo.run", f"{base}.foo.helper") in calls, calls
    assert (f"{base}.foo.run", f"{base}.alpha.helper") not in calls, calls


def test_nested_fn_body_use_applies_to_nested_fn(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A nested fn registers FLAT (module.inner, functions are not scopes),
    # so a use inside its body must key at module.inner for the caller's
    # scope walk to find it.
    project = temp_repo / "rs_nested_fn_use"
    _write(
        project,
        {
            "Cargo.toml": ('[package]\nname = "rs_nested_fn_use"\nversion = "0.1.0"\n'),
            "src/lib.rs": "pub mod alpha;\npub mod foo;\n",
            "src/alpha.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/foo.rs": (
                "pub fn helper() -> u32 {\n"
                "    1\n"
                "}\n\n"
                "pub fn outer() -> u32 {\n"
                "    fn inner() -> u32 {\n"
                "        use crate::alpha::helper;\n"
                "        helper()\n"
                "    }\n"
                "    inner()\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_nested_fn_use.src"
    assert (f"{base}.foo.inner", f"{base}.alpha.helper") in calls, calls
    assert (f"{base}.foo.inner", f"{base}.foo.helper") not in calls, calls


def test_duplicate_method_qn_owns_its_body_use_and_its_calls(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Two traits implemented for the SAME type both name their method `run`,
    # so the second registers as the dedup variant S.run@13. Its body `use`
    # must key on THAT variant, not on the first impl's natural qn: Alpha::run
    # has no use and its bare call binds the same-module foo::other.
    project = temp_repo / "rs_dup_method_use"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_dup_method_use"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod alpha;\npub mod foo;\n",
            "src/alpha.rs": "pub fn other() -> u32 { 2 }\n",
            "src/foo.rs": (
                "pub trait Alpha { fn run(&self) -> u32; }\n"
                "pub trait Beta { fn run(&self) -> u32; }\n\n"
                "pub struct S;\n\n"
                "impl Alpha for S {\n"
                "    fn run(&self) -> u32 {\n"
                "        other()\n"
                "    }\n"
                "}\n\n"
                "impl Beta for S {\n"
                "    fn run(&self) -> u32 {\n"
                "        use crate::alpha::other;\n"
                "        other() + beta_only()\n"
                "    }\n"
                "}\n\n"
                "pub fn other() -> u32 { 1 }\n"
                "pub fn beta_only() -> u32 { 3 }\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_dup_method_use.src"
    assert (f"{base}.foo.S.run", f"{base}.foo.other") in calls, calls
    assert (f"{base}.foo.S.run", f"{base}.alpha.other") not in calls, calls
    # And the caller side keys on the variant too (issue #1014): both methods'
    # calls used to be attributed to the natural qn, leaving the variant with
    # no outgoing edge at all. `beta_only` is called with no `use` in sight, so
    # it pins caller attribution itself rather than the scope-import lookup
    # that `other` alone would resolve through.
    assert (f"{base}.foo.S.run@13", f"{base}.alpha.other") in calls, calls
    assert (f"{base}.foo.S.run@13", f"{base}.foo.beta_only") in calls, calls
    assert (f"{base}.foo.S.run", f"{base}.foo.beta_only") not in calls, calls
    # Attribution moves calls, it does not copy them: a variant that collected
    # BOTH methods' calls would satisfy every assertion above.
    assert (f"{base}.foo.S.run@13", f"{base}.foo.other") not in calls, calls
    scope_uses = updater.factory.import_processor.rust_fn_scope_imports.get(
        f"{base}.foo.S.run@13"
    )
    assert scope_uses == {"other": f"{base}.alpha.other"}, scope_uses


def test_reparse_of_declaring_file_keeps_submodule_import_map(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A watch-mode re-parse of foo.rs drops the scope keys foo.rs minted.
    # The function-scope key `foo.run` must not be tracked as an
    # import_mapping key, or the cleanup wipes src/foo/run.rs's whole
    # module import map until run.rs itself is re-parsed.
    project = temp_repo / "rs_reparse_clash"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_reparse_clash"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod alpha;\npub mod beta;\npub mod foo;\n",
            "src/alpha.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/beta.rs": "pub fn helper() -> u32 {\n    3\n}\n",
            "src/foo.rs": (
                "pub mod run;\n\n"
                "pub fn run() -> u32 {\n"
                "    use crate::alpha::helper;\n"
                "    helper()\n"
                "}\n"
            ),
            "src/foo/run.rs": (
                "use crate::beta::helper;\n\npub fn go() -> u32 {\n    helper()\n}\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    processor = updater.factory.import_processor
    base = "rs_reparse_clash.src"
    module_map = processor.import_mapping.get(f"{base}.foo.run")
    assert module_map == {"helper": f"{base}.beta.helper"}, module_map
    # Simulate the start of a re-parse of foo.rs alone.
    processor._parse_rust_imports({}, f"{base}.foo")
    module_map = processor.import_mapping.get(f"{base}.foo.run")
    assert module_map == {"helper": f"{base}.beta.helper"}, module_map


def test_inline_mod_trait_impl_binds_to_imported_trait(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The impl-ingestion pass resolves the trait DURING the file's parse;
    # an inline mod's use must be visible to it then, not only at flush.
    project = temp_repo / "rs_inline_trait"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_inline_trait"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod tra;\npub mod trb;\npub mod foo;\n",
            "src/tra.rs": "pub trait Greet {\n    fn hi(&self) -> u32;\n}\n",
            "src/trb.rs": "pub trait Greet {\n    fn hi(&self) -> u32;\n}\n",
            "src/foo.rs": (
                "pub mod inner {\n"
                "    use crate::trb::Greet;\n\n"
                "    pub struct W;\n\n"
                "    impl Greet for W {\n"
                "        fn hi(&self) -> u32 {\n"
                "            1\n"
                "        }\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    impls = _pairs(mock_ingestor, RelationshipType.IMPLEMENTS.value)
    base = "rs_inline_trait.src"
    assert (f"{base}.foo.inner.W", f"{base}.trb.Greet") in impls, impls
    assert (f"{base}.foo.inner.W", f"{base}.tra.Greet") not in impls, impls


def test_inline_mod_impl_on_imported_type_keeps_overrides(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # The Self type is imported too, so the impl's child qn never
    # registers and the deferred pass cannot repair a phantom
    # interface_implementers key: the parse-time trait resolution alone
    # decides whether the OVERRIDES edge exists.
    project = temp_repo / "rs_inline_imported_self"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_inline_imported_self"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod trb;\npub mod foo;\n",
            "src/trb.rs": (
                "pub trait Greet {\n    fn hi(&self) -> u32;\n}\n\npub struct W;\n"
            ),
            "src/foo.rs": (
                "pub mod inner {\n"
                "    use crate::trb::{Greet, W};\n\n"
                "    impl Greet for W {\n"
                "        fn hi(&self) -> u32 {\n"
                "            1\n"
                "        }\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    overrides = _pairs(mock_ingestor, RelationshipType.OVERRIDES.value)
    base = "rs_inline_imported_self.src"
    assert (f"{base}.foo.inner.W.hi", f"{base}.trb.Greet.hi") in overrides, overrides


def test_watch_reparse_recommits_inline_mod_map(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The realtime watcher re-parses a file through process_file and then
    # recomputes CALLS repo-wide; it never passes through run(), so the
    # end-of-parse retraction must be re-arbitrated on ITS path too or the
    # inline mod's callers inherit the enclosing file's imports.
    from watchdog.events import FileModifiedEvent

    from codebase_rag import watch

    project = temp_repo / "rs_watch_inline_mod"
    foo_rs = (
        "use crate::alpha::helper;\n\n"
        "pub mod env {\n"
        "    use crate::beta::helper;\n\n"
        "    pub fn go2() -> u32 {\n"
        "        helper()\n"
        "    }\n"
        "}\n\n"
        "pub fn f() -> u32 {\n"
        "    helper()\n"
        "}\n"
    )
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_watch_inline_mod"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod alpha;\npub mod beta;\npub mod foo;\n",
            "src/alpha.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/beta.rs": "pub fn helper() -> u32 {\n    3\n}\n",
            "src/foo.rs": foo_rs,
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    handler = watch.CodeChangeEventHandler(updater, debounce_seconds=0)

    mock_ingestor.reset_mock()
    handler.dispatch(FileModifiedEvent(str(project / "src" / "foo.rs")))

    calls = _calls(mock_ingestor)
    base = "rs_watch_inline_mod.src"
    assert (f"{base}.foo.env.go2", f"{base}.beta.helper") in calls, calls
    assert (f"{base}.foo.env.go2", f"{base}.alpha.helper") not in calls, calls

    # A later event on an UNRELATED file must leave the recommitted inline
    # map standing. The watch path resolves only the touched file and its
    # dependents (issue #1524), so the sibling's pass is driven explicitly
    # to prove it still binds through the map.
    mock_ingestor.reset_mock()
    handler.dispatch(FileModifiedEvent(str(project / "src" / "alpha.rs")))
    mock_ingestor.reset_mock()
    updater._process_function_calls(only={project / "src" / "foo.rs"})

    calls = _calls(mock_ingestor)
    assert (f"{base}.foo.env.go2", f"{base}.beta.helper") in calls, calls
    assert (f"{base}.foo.env.go2", f"{base}.alpha.helper") not in calls, calls


def test_watch_delete_of_mod_rs_drops_its_import_state(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A mod.rs file's module qn collapses to its directory; the watch
    # delete must drop the writer under THAT qn or the deleted file keeps
    # voting its inline-mod uses into every later arbitration.
    from watchdog.events import FileDeletedEvent

    from codebase_rag import watch

    project = temp_repo / "rs_modrs_delete"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_modrs_delete"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod beta;\npub mod a;\n",
            "src/beta.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/a/mod.rs": (
                "pub mod c {\n"
                "    use crate::beta::helper;\n\n"
                "    pub fn go() -> u32 {\n"
                "        helper()\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_modrs_delete.src"
    assert (f"{base}.a.c.go", f"{base}.beta.helper") in calls, calls
    key = f"{base}.a.c"
    assert updater.factory.import_processor.import_mapping.get(key), "not committed"

    handler = watch.CodeChangeEventHandler(updater, debounce_seconds=0)

    mod_rs = project / "src" / "a" / "mod.rs"
    mod_rs.unlink()
    mock_ingestor.reset_mock()
    handler.dispatch(FileDeletedEvent(str(mod_rs)))

    mapping = updater.factory.import_processor.import_mapping.get(key)
    assert mapping is None, mapping


def test_nested_fn_own_use_beats_enclosing_block_use(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A fn declared INSIDE an initializer block is an inner scope: its own
    # body use is more local than the block's, so its call binds beta
    # (rustc evaluates J to 5). The block's own call still binds gamma.
    project = temp_repo / "rs_block_nested_fn"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_block_nested_fn"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod beta;\npub mod gamma;\npub mod a;\n",
            "src/beta.rs": "pub const fn helper() -> u32 {\n    2\n}\n",
            "src/gamma.rs": "pub const fn helper() -> u32 {\n    3\n}\n",
            "src/a.rs": (
                "pub static J: u32 = {\n"
                "    use crate::gamma::helper;\n"
                "    const fn f() -> u32 {\n"
                "        use crate::beta::helper;\n"
                "        helper()\n"
                "    }\n"
                "    f() + helper()\n"
                "};\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_block_nested_fn.src"
    assert (f"{base}.a.f", f"{base}.beta.helper") in calls, calls
    assert (f"{base}.a", f"{base}.gamma.helper") in calls, calls


def test_chained_call_in_block_types_receiver_through_block_use(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A chained call inside the block must type its receiver through the
    # block's use as well: `make().run()` under `use crate::gamma::make`
    # runs G's method (rustc: V is 2), while the file-level use keeps
    # `top`'s identical expression on B's (top() is 3).
    project = temp_repo / "rs_block_chain"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_block_chain"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod beta;\npub mod gamma;\npub mod a;\n",
            "src/beta.rs": (
                "pub struct B;\n\n"
                "impl B {\n"
                "    pub const fn run(&self) -> u32 {\n"
                "        3\n"
                "    }\n"
                "}\n\n"
                "pub const fn make() -> B {\n"
                "    B\n"
                "}\n"
            ),
            "src/gamma.rs": (
                "pub struct G;\n\n"
                "impl G {\n"
                "    pub const fn run(&self) -> u32 {\n"
                "        2\n"
                "    }\n"
                "}\n\n"
                "pub const fn make() -> G {\n"
                "    G\n"
                "}\n"
            ),
            "src/a.rs": (
                "use crate::beta::make;\n\n"
                "pub static V: u32 = {\n"
                "    use crate::gamma::make;\n"
                "    make().run()\n"
                "};\n\n"
                "pub const fn top() -> u32 {\n"
                "    make().run()\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_block_chain.src"
    assert (f"{base}.a", f"{base}.gamma.G.run") in calls, calls
    assert (f"{base}.a.top", f"{base}.beta.B.run") in calls, calls


def test_explicit_cargo_bin_target_is_its_own_crate_root(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Cargo permits `[[bin]] path = "src/cli.rs"`: such an entry roots its
    # own crate even though it sits in no auto-target location, so its
    # `crate::` paths resolve to the entry file's qn, not the phantom
    # project root.
    project = temp_repo / "rs_explicit_bin"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_explicit_bin"\nversion = "0.1.0"\n\n'
                '[[bin]]\nname = "cli"\npath = "src/cli.rs"\n'
            ),
            "src/cli.rs": (
                "pub const fn helper() -> u32 {\n"
                "    2\n"
                "}\n\n"
                "use crate::helper as h;\n\n"
                "pub fn top() -> u32 {\n"
                "    h()\n"
                "}\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_explicit_bin.src"
    mapping = updater.factory.import_processor.import_mapping.get(f"{base}.cli")
    assert mapping == {"h": f"{base}.cli.helper"}, mapping
    calls = _calls(mock_ingestor)
    assert (f"{base}.cli.top", f"{base}.cli.helper") in calls, calls


def test_package_build_key_roots_its_script(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # `[package] build = "src/gen.rs"` is an explicit target override too:
    # the build script is its own crate, never a module of the lib.
    project = temp_repo / "rs_build_key"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_build_key"\nversion = "0.1.0"\n'
                'build = "src/gen.rs"\n'
            ),
            "src/lib.rs": "pub fn lib_item() {}\n",
            "src/gen.rs": (
                "pub const fn helper() -> u32 {\n"
                "    2\n"
                "}\n\n"
                "use crate::helper as h;\n\n"
                "pub fn top() -> u32 {\n"
                "    h()\n"
                "}\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_build_key.src"
    mapping = updater.factory.import_processor.import_mapping.get(f"{base}.gen")
    assert mapping == {"h": f"{base}.gen.helper"}, mapping


def test_explicit_only_package_roots_its_submodules(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # A package whose ONLY entry is an explicit target still has a crate
    # root: the target's declared submodules resolve their crate:: paths
    # through it (cargo-verified), never through the phantom project
    # root.
    project = temp_repo / "rs_only_expl"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_only_expl"\nversion = "0.1.0"\n\n'
                '[[bin]]\nname = "cli"\npath = "src/cli.rs"\n'
            ),
            "src/cli.rs": (
                "mod q;\n\npub struct Config;\n\nfn main() {\n    q::ay(Config);\n}\n"
            ),
            "src/q.rs": "use crate::Config;\n\npub fn ay(_c: Config) {}\n",
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_only_expl.src"
    mapping = updater.factory.import_processor.import_mapping.get(f"{base}.q")
    assert mapping == {"Config": f"{base}.cli.Config"}, mapping


def test_watch_create_of_second_implementer_drops_sole_impl_edge(
    temp_repo: Path, mock_ingestor: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sole-implementer companion edge is deliberately absent once a
    # second implementer exists; the interface-implementer memo must
    # reset with the recompute or the watch keeps emitting the edge a
    # fresh full run would not.
    from watchdog.events import FileCreatedEvent

    from codebase_rag import watch

    project = temp_repo / "rs_iface"
    _write(
        project,
        {
            "Cargo.toml": '[package]\nname = "rs_iface"\nversion = "0.1.0"\n',
            "src/lib.rs": (
                "pub mod a;\npub mod caller;\n\n"
                "pub trait Tr {\n"
                "    fn m(&self) -> u32;\n"
                "}\n"
            ),
            "src/a.rs": (
                "use crate::Tr;\n\n"
                "pub struct A;\n\n"
                "impl Tr for A {\n"
                "    fn m(&self) -> u32 {\n"
                "        1\n"
                "    }\n"
                "}\n"
            ),
            "src/caller.rs": (
                "use crate::Tr;\n\npub fn go(t: &dyn Tr) -> u32 {\n    t.m()\n}\n"
            ),
        },
    )
    updater = create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    base = "rs_iface.src"
    calls = _calls(mock_ingestor)
    assert (f"{base}.caller.go", f"{base}.a.A.m") in calls, calls

    handler = watch.CodeChangeEventHandler(updater, debounce_seconds=0)

    b_rs = project / "src" / "b.rs"
    b_rs.write_text(
        "use crate::Tr;\n\n"
        "pub struct B;\n\n"
        "impl Tr for B {\n"
        "    fn m(&self) -> u32 {\n"
        "        2\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    mock_ingestor.reset_mock()
    handler.dispatch(FileCreatedEvent(str(b_rs)))

    calls = _calls(mock_ingestor)
    assert (f"{base}.caller.go", f"{base}.a.A.m") not in calls, calls


def test_two_bodied_cfg_twin_mods_keep_separate_uses(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # Two mutually-exclusive cfg twins declare a bodied `mod run` in one
    # file; both share the qn foo.run and are indexed unconditionally, but
    # each twin imports a different helper. A twin's function must bind
    # through its OWN mod-body use, not the merged foo.run map (#1017).
    project = temp_repo / "rs_cfg_twin_bodied"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_cfg_twin_bodied"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod alpha;\npub mod beta;\npub mod foo;\n",
            "src/alpha.rs": "pub fn helper() -> u32 {\n    2\n}\n",
            "src/beta.rs": "pub fn helper() -> u32 {\n    3\n}\n",
            "src/foo.rs": (
                '#[cfg(feature = "ext")]\n'
                "pub mod run {\n"
                "    use crate::alpha::helper;\n\n"
                "    pub fn ga() -> u32 {\n"
                "        helper()\n"
                "    }\n"
                "}\n\n"
                '#[cfg(not(feature = "ext"))]\n'
                "pub mod run {\n"
                "    use crate::beta::helper;\n\n"
                "    pub fn gb() -> u32 {\n"
                "        helper()\n"
                "    }\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")

    calls = _calls(mock_ingestor)
    base = "rs_cfg_twin_bodied.src"
    assert (f"{base}.foo.run.ga", f"{base}.alpha.helper") in calls, calls
    assert (f"{base}.foo.run.gb", f"{base}.beta.helper") in calls, calls
    assert (f"{base}.foo.run.ga", f"{base}.beta.helper") not in calls, calls
    assert (f"{base}.foo.run.gb", f"{base}.alpha.helper") not in calls, calls


def _module_qns(mock_ingestor: MagicMock) -> set[str]:
    return {
        props["qualified_name"]
        for label, props in (
            c[0] for c in mock_ingestor.ensure_node_batch.call_args_list
        )
        if label == "Module"
    }


def test_inline_mod_in_a_trait_body_has_consistent_module_and_defines_qns(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    # An inline mod in a trait const initializer keeps the trait scope in its
    # qn (foo.T.inner). Its Module node, the DEFINES from its enclosing module,
    # and the DEFINES to its own functions must all agree, or the graph audit
    # reports an orphan module and a dangling edge (issue #1018).
    project = temp_repo / "rs_inline_mod_trait"
    _write(
        project,
        {
            "Cargo.toml": (
                '[package]\nname = "rs_inline_mod_trait"\nversion = "0.1.0"\n'
            ),
            "src/lib.rs": "pub mod foo;\n",
            "src/foo.rs": (
                "pub trait T {\n"
                "    const C: u32 = {\n"
                "        mod inner {\n"
                "            pub const fn g() -> u32 {\n                1\n            }\n"
                "        }\n"
                "        inner::g()\n"
                "    };\n"
                "}\n"
            ),
        },
    )
    create_and_run_updater(project, mock_ingestor, skip_if_missing="rust")
    base = "rs_inline_mod_trait.src"
    modules = _module_qns(mock_ingestor)
    assert f"{base}.foo.T.inner" in modules, modules
    assert f"{base}.foo.inner" not in modules, modules
    defines = _pairs(mock_ingestor, RelationshipType.DEFINES.value)
    assert (f"{base}.foo", f"{base}.foo.T.inner") in defines, defines
    assert (f"{base}.foo.T.inner", f"{base}.foo.T.inner.g") in defines, defines
