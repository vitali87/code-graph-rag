"""Direct guard and result chains should dispatch like named locals (#3089)."""

from pathlib import Path
from unittest.mock import MagicMock

from codebase_rag import constants as cs
from codebase_rag.tests.test_rename_op import _index, _write


def _calls(root: Path, mock: MagicMock, source: str) -> set[tuple[str, str, str]]:
    _write(
        root,
        "Cargo.toml",
        '[package]\nname="guards"\nversion="0.1.0"\nedition="2021"\n',
    )
    _write(root, "src/lib.rs", source)
    graph = _index(root, mock)
    prefix = f"{graph.project}.src.lib."
    return {
        (
            src.removeprefix(prefix),
            dst.removeprefix(prefix),
            str(props[cs.KEY_RESOLUTION]),
        )
        for src, rel, dst, props in graph.edges
        if rel == cs.RelationshipType.CALLS
        and dst.endswith((".count", ".inc", ".value", ".is_poisoned"))
    }


def test_guard_fields_parameters_and_constructors(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, RwLock};
pub struct Counter;
impl Counter {
    pub fn new() -> Self { Self }
    pub fn count(&self) -> u32 { 1 }
    pub fn inc(&mut self) {}
}
pub struct Writer<W>(W);
impl<W> Writer<W> { pub fn count(&self) -> u32 { 2 } }
pub struct Printer<W> { out: RefCell<Writer<W>>, state: std::sync::Mutex<Counter> }
impl<W> Printer<W> {
    fn writer(&self) -> &RefCell<Writer<W>> { &self.out }
    pub fn directly(&self) -> u32 { self.out.borrow().count() }
    pub fn returned(&self) -> u32 { self.writer().borrow().count() }
    pub fn locked(&self) -> u32 { self.state.lock().unwrap().count() }
}
pub struct Sink<'a,W> { printer: &'a Printer<W> }
impl<W> Sink<'_,W> {
    pub fn nested(&self) -> u32 { self.printer.out.borrow().count() }
}
pub fn local() {
    let c = Rc::new(RefCell::new(Counter::new()));
    c.borrow_mut().inc();
}
pub fn shared(m: Arc<Mutex<Counter>>) { m.lock().unwrap().inc(); }
pub fn named(m: Arc<Mutex<Counter>>) -> u32 { let g = m.lock().unwrap(); g.count() }
pub fn reader(m: &RwLock<Counter>) -> u32 { m.read().expect("a.b").count() }
pub fn writer(m: &RwLock<Counter>) { m.write().unwrap().inc(); }
pub fn tried_read(m: &RwLock<Counter>) -> u32 { m.try_read().unwrap().count() }
pub fn tried_borrow(m: &RefCell<Counter>) -> u32 { m.try_borrow().unwrap().count() }
pub fn tried(m: &Mutex<Counter>) -> u32 { m.try_lock().unwrap().count() }
""",
    )
    assert calls == {
        (caller, f"{owner}.{method}", cs.EdgeResolution.EXACT)
        for caller, owner, method in (
            ("Printer.directly", "Writer", "count"),
            ("Printer.returned", "Writer", "count"),
            ("Printer.locked", "Counter", "count"),
            ("Sink.nested", "Writer", "count"),
            ("local", "Counter", "inc"),
            ("shared", "Counter", "inc"),
            ("named", "Counter", "count"),
            ("reader", "Counter", "count"),
            ("writer", "Counter", "inc"),
            ("tried", "Counter", "count"),
            ("tried_read", "Counter", "count"),
            ("tried_borrow", "Counter", "count"),
        )
    }


def test_direct_extraction_after_a_first_party_method(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """pub struct Guard;
impl Guard { pub fn value(&self) -> u32 { 1 } }
pub struct Other;
impl Other { pub fn value(&self) -> u32 { 2 } }
pub struct Table;
impl Table {
    pub fn opt(&self) -> Option<Guard> { Some(Guard) }
    pub fn res(&self) -> Result<Guard, String> { Ok(Guard) }
    pub fn both(&self) -> Result<Option<Guard>, String> { Ok(Some(Guard)) }
}
pub fn single(t: &Table) -> u32 { t.opt().unwrap().value() }
pub fn expect(t: &Table) -> u32 { t.res().expect("not.empty").value() }
pub fn double(t: &Table) -> u32 { t.both().unwrap().unwrap().value() }
pub fn named(t: &Table) -> u32 { let g = t.both().unwrap().unwrap(); g.value() }
pub fn question(t: &Table) -> Result<u32,String> { Ok(t.both()?.unwrap().value()) }
""",
    )
    assert calls == {
        (caller, "Guard.value", cs.EdgeResolution.EXACT)
        for caller in ("single", "expect", "double", "named", "question")
    }


def test_guard_requires_its_own_accessor(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """use std::sync::Mutex;
pub struct Payload;
impl Payload {
    pub fn is_poisoned(&self) -> bool { false }
    pub fn value(&self) -> u32 { 1 }
}
pub struct Holder;
impl Holder {
    pub fn borrow(&self) -> Payload { Payload }
    pub fn value(&self) -> u32 { 2 }
}
pub fn ordinary(h: &Holder) -> u32 { h.borrow().value() }
pub fn direct(m: &Mutex<Payload>) -> bool { m.is_poisoned() }
pub fn borrowed(m: &Mutex<Payload>) -> bool {
    use std::borrow::Borrow;
    m.borrow().is_poisoned()
}
""",
    )
    assert {edge for edge in calls if edge[2] == cs.EdgeResolution.EXACT} == {
        ("ordinary", "Payload.value", cs.EdgeResolution.EXACT)
    }


def test_guard_calls_prefer_methods_and_body_imports(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """pub struct Wrong;
impl Wrong { pub fn value(&self) {} }
pub struct Right;
impl Right { pub fn value(&self) {} }
pub struct Holder { borrow: Wrong }
impl Holder { pub fn borrow(&self) -> Right { Right } }
pub fn method(h: Holder) { h.borrow().value(); }
pub fn field(h: Holder) { h.borrow.value(); }
pub mod inner {
    pub struct Holder;
    impl Holder { pub fn borrow(&self) -> super::Wrong { super::Wrong } }
}
pub fn local() { use crate::inner::Holder; let h: Holder = Holder; h.borrow().value(); }
""",
    )
    assert ("method", "Right.value", "exact") in calls
    assert ("field", "Wrong.value", "exact") in calls
    assert ("local", "Wrong.value", "exact") in calls


def test_guard_uses_declared_constructor_return(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    calls = _calls(
        temp_repo,
        mock_ingestor,
        """use std::cell::RefCell;
pub struct Payload;
impl Payload { pub fn value(&self) {} }
pub struct Factory;
impl Factory {
    pub fn new() -> Payload { Payload }
    pub fn value(&self) {}
}
pub fn wrapped() { let v = RefCell::new(Factory::new()); v.borrow().value(); }
""",
    )
    assert calls == {("wrapped", "Payload.value", "exact")}
