"""Rust names that Tokio's workspace spells: re-exports in item macros, crates a
root `[patch]` keeps local, and types read where they are declared."""

from pathlib import Path

import pytest

from codebase_rag.tests.test_inherited_bare_calls import _callees, _calls

_WORKSPACE = '[workspace]\nmembers = ["tk", "tk-test"]\n'
_PACKAGE = '[package]\nname = "tk"\nversion = "0.1.0"\n'

_SEMAPHORES = {
    "tk/src/sync/batch.rs": """pub struct Semaphore {}
impl Semaphore { pub fn new(n: usize) -> Self { Semaphore {} } }
""",
    "tk/src/sync/semaphore.rs": """pub struct Semaphore {}
impl Semaphore {
    pub fn new(n: usize) -> Self { Semaphore {} }
    pub fn acquire(&self) {}
}
""",
}


@pytest.mark.parametrize(
    "reexport",
    [
        "cfg_sync! {\n    mod batch;\n    mod semaphore;\n"
        "    pub use semaphore::{Semaphore};\n}\n",
        "cfg_sync! {\n  cfg_unix! {\n    mod batch;\n    mod semaphore;\n"
        "    pub use self::semaphore::Semaphore;\n  }\n}\n",
        "// The first item is not on the first line.\n\n"
        "mod batch;\nmod semaphore;\ncfg_sync! { pub use semaphore::Semaphore; }\n",
    ],
    ids=["whole-module", "nested", "after-items"],
)
def test_a_reexport_inside_an_item_macro_is_followed(
    tmp_path: Path, reexport: str
) -> None:
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": _WORKSPACE,
            "tk/Cargo.toml": _PACKAGE,
            "tk/src/lib.rs": "cfg_sync! {\n    pub mod sync;\n}\n",
            "tk/src/sync/mod.rs": reexport,
            "tk/tests/sem.rs": """use tk::sync::Semaphore;
fn run() {
    let sem = Semaphore::new(1);
    sem.acquire();
}
""",
            **_SEMAPHORES,
        },
        "rust",
    )
    assert _callees(calls, "tk.tests.sem.run") == {
        "tk.src.sync.semaphore.Semaphore.new": "exact",
        "tk.src.sync.semaphore.Semaphore.acquire": "exact",
    }


def test_an_import_in_a_macro_of_an_inline_module_stays_there(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": '[package]\nname = "one"\nversion = "0.1.0"\n',
            "src/lib.rs": """mod a;
mod b;
use a::run;
mod inner {
    cfg_x! {
        use crate::b::run;
    }
    pub fn inside() { run(); }
}
fn outside() { run(); }
""",
            "src/a.rs": "pub fn run() {}\n",
            "src/b.rs": "pub fn run() {}\n",
        },
        "rust",
    )
    assert _callees(calls, "src.lib.inner.inside") == {"src.b.run": "exact"}
    assert _callees(calls, "src.lib.outside") == {"src.a.run": "exact"}


def test_a_patched_dependency_is_the_crate_of_the_repository(tmp_path: Path) -> None:
    builder = (
        "pub struct Builder {}\nimpl Builder { pub fn new() -> Self { todo!() } }\n"
    )
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": _WORKSPACE
            + '[patch.crates-io]\ntk-test = { path = "tk-test" }\n',
            "tk/Cargo.toml": f'{_PACKAGE}[dev-dependencies]\ntk-test = "0.4.0"\n',
            "tk/src/lib.rs": "pub mod task;\npub mod rt;\n",
            "tk/src/task.rs": builder,
            "tk/src/rt.rs": builder,
            "tk-test/Cargo.toml": '[package]\nname = "tk-test"\nversion = "0.4.5"\n',
            "tk-test/src/lib.rs": "pub mod io;\n",
            "tk-test/src/io.rs": builder,
            "tk/tests/mock.rs": """use tk_test::io::Builder;
fn imported() { Builder::new(); }
fn written() { tk_test::io::Builder::new(); }
""",
        },
        "rust",
    )
    for caller in ("imported", "written"):
        assert _callees(calls, f"tk.tests.mock.{caller}") == {
            "tk-test.src.io.Builder.new": "exact"
        }


def test_a_returned_type_is_read_in_the_module_that_declares_it(
    tmp_path: Path,
) -> None:
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": '[package]\nname = "tk"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod process;\npub mod maker;\n",
            "src/process/mod.rs": """use std::io;
mod unix;
pub struct Command {}
pub struct Child {}
impl Command {
    pub fn new(p: &str) -> Command { Command {} }
    pub fn arg(&mut self) -> &mut Command { self }
    pub fn spawn(&mut self) -> io::Result<Child> { todo!() }
}
impl Child { pub fn id(&self) {} }
""",
            "src/process/unix.rs": "pub struct Child {}\nimpl Child { pub fn id(&self) {} }\n",
            "src/maker.rs": """pub struct Factory {}
pub struct Payload {}
impl Payload { pub fn value(&self) {} }
impl Factory { pub fn new() -> Payload { Payload {} } }
""",
            "tests/a.rs": """use std::cell::RefCell;
use tk::maker::Factory;
use tk::process::Command;
struct Payload {}
impl Payload { fn value(&self) {} }
fn local() {
    let mut cmd = Command::new("ls");
    let child = cmd.spawn().unwrap();
    child.id();
}
fn chain() { Command::new("ls").arg().spawn().unwrap().id(); }
fn direct() { let made = Factory::new(); made.value(); }
fn guarded() { let cell = RefCell::new(Factory::new()); cell.borrow().value(); }
""",
        },
        "rust",
    )
    for caller in ("local", "chain"):
        found = _callees(calls, f"tests.a.{caller}")
        assert found.get("src.process.Child.id") == "exact"
        assert "src.process.unix.Child.id" not in found
    for caller in ("direct", "guarded"):
        found = _callees(calls, f"tests.a.{caller}")
        assert found.get("src.maker.Payload.value") == "exact"
        assert "tests.a.Payload.value" not in found


def test_a_function_keeps_the_path_of_the_type_it_returns(tmp_path: Path) -> None:
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": '[package]\nname = "tk"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod rt;\npub mod other;\n",
            "src/rt.rs": """pub struct Runtime {}
impl Runtime {
    pub fn new() -> std::io::Result<Runtime> { todo!() }
    pub fn block_on(&self) {}
}
""",
            "src/other.rs": "pub struct Runtime {}\nimpl Runtime { pub fn block_on(&self) {} }\n",
            "tests/a.rs": """fn rt() -> tk::rt::Runtime { todo!() }
fn helper() { let rt = rt(); rt.block_on(); }
fn unwrapped() { let rt = tk::rt::Runtime::new().unwrap(); rt.block_on(); }
""",
        },
        "rust",
    )
    assert _callees(calls, "tests.a.helper")["src.rt.Runtime.block_on"] == "exact"
    assert _callees(calls, "tests.a.unwrapped")["src.rt.Runtime.block_on"] == "exact"


def test_an_ambiguous_type_is_not_given_another_types_method(tmp_path: Path) -> None:
    lock = "pub struct Lock {}\nimpl Lock { pub fn new() -> Self { Lock {} } }\n"
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": '[package]\nname = "tk"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod std_lock;\npub mod mock_lock;\npub mod user;\n",
            "src/std_lock.rs": lock,
            "src/mock_lock.rs": lock,
            "src/user.rs": """use crate::facade::Lock;
pub struct Near {}
impl Near { pub fn new() -> Self { Near {} } }
pub fn run() { Lock::new(); }
""",
        },
        "rust",
    )
    found = _callees(calls, "src.user.run")
    assert found
    assert set(found) <= {"src.std_lock.Lock.new", "src.mock_lock.Lock.new"}
    assert set(found.values()) == {"heuristic"}


def test_a_module_reached_through_a_glob_is_followed(tmp_path: Path) -> None:
    lock = """pub struct Lock {}
impl Lock {
    pub fn new() -> Self { Lock {} }
    pub fn lock(&self) {}
}
"""
    calls = _calls(
        tmp_path,
        {
            "Cargo.toml": '[package]\nname = "tk"\nversion = "0.1.0"\n',
            "src/lib.rs": "mod loom;\npub mod sync;\nmod user;\n",
            "src/loom/mod.rs": """#[cfg(not(loom))]
mod std;
#[cfg(not(loom))]
pub(crate) use self::std::*;
#[cfg(loom)]
mod mocked;
#[cfg(loom)]
pub(crate) use self::mocked::*;
""",
            "src/loom/std/mod.rs": "mod lock;\n"
            "pub(crate) mod sync { pub(crate) use crate::loom::std::lock::Lock; }\n",
            "src/loom/std/lock.rs": lock,
            "src/loom/mocked.rs": f"pub(crate) mod sync {{\n{lock}}}\n",
            "src/sync/mod.rs": "mod lock;\npub use lock::Lock;\n",
            "src/sync/lock.rs": lock,
            "src/user.rs": """use crate::loom::sync::Lock;
fn run() { let held = Lock::new(); held.lock(); }
""",
        },
        "rust",
    )
    assert _callees(calls, "src.user.run") == {
        "src.loom.std.lock.Lock.new": "exact",
        "src.loom.std.lock.Lock.lock": "exact",
    }
