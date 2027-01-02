// SPDX-License-Identifier: MIT
//! Fuzz target: the types of a Python function's variables
//! (`engine::py::types`), what its names mean (`engine::py::visible`), what
//! its calls lead to and can reach, and the edges they and the whole file
//! write (`engine::py::calls`) on any bytes, in two modules that import each other
//! and in a test file, beside a small library and a `conftest.py`.
//!
//! What a function's variables hold is read from the annotations around it
//! and from what the functions it calls return, in whichever file those are,
//! and a question whose answer leans on itself is settled in rounds. A panic
//! is a bug, and so is an endless round. Every function of every file, and
//! each file as a whole, has an answer, which holds no empty name or type and
//! is the same on one thread and on four, whoever asks first. So has every
//! name of a file, asked about where it stands and from any function: one that
//! may be several definitions names each once, all of them the project's. And
//! so has every call, by any name, member or call the function writes and by
//! where it stands, where each module's calls are answered in their own order.
//! The input is up to 2,048 bytes of source for each file, raw or a run of the
//! fragments that name, hand on and narrow the library's classes.
#![no_main]

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::fs;
use std::ops::Range;
use std::path::PathBuf;

use cgr_graph_rs::engine::go::calls::Row;
use cgr_graph_rs::engine::ignore::IgnoreRules;
use cgr_graph_rs::engine::js_ts::facts::Groups;
use cgr_graph_rs::engine::js_ts::resolve::files::Files;
use cgr_graph_rs::engine::merge::{NamingInputs, NamingRules};
use cgr_graph_rs::engine::py::calls::{
    self, Call, Callee, Calls, FileAnswers, ForeignBases, Placed, Receiver, Told,
};
use cgr_graph_rs::engine::py::linked::{Linked, Run};
use cgr_graph_rs::engine::py::literal::Names;
use cgr_graph_rs::engine::py::resolve::{Layout, Project};
use cgr_graph_rs::engine::py::stdlib::Library;
use cgr_graph_rs::engine::py::types::view::View;
use cgr_graph_rs::engine::py::types::{Caller, Types};
use cgr_graph_rs::engine::py::visible::{Answer, Asked, Imports};
use cgr_graph_rs::engine::py::{python_parser, Interpreter, Test, WalkRules};
use cgr_graph_rs::engine::string_calls::StringCalls;
use cgr_graph_rs::engine::Engine;
use cgr_graph_rs_fuzz::{require, rules, Input};
use libfuzzer_sys::fuzz_target;

/// How many names of a file are asked about, and how many calls of a function.
const NAMES: usize = 64;
const CALLS: usize = 16;
const MAX_SOURCE_BYTES: usize = 2048;
const MAX_FRAGMENTS: usize = 128;
const PYTHON: &str = "python";
/// What a type checker may say a call runs.
const TOLD: &str = "proj.lib.Box.new";
/// What a member of a builtin of JavaScript's is named under.
const BUILTIN: &str = "builtin.";
const FUZZED: [&str; 3] = ["a.py", "b.py", "test_a.py"];
const LIBRARY: &str = "class\tenum.Enum\tobject\tname value\n";
const SHAPES: &str = r#"
from contextlib import contextmanager
from enum import Enum
from typing import Generic, Iterator, NewType, Optional, Self, TypeVar, Union
T = TypeVar("T", bound="Box")
class Lid:
    def box(self) -> "Box": ...
    def __enter__(self):
        return Box()
class Box:
    top: Lid
    low = Lid()
    def __init__(self, lid: Optional[Lid] = None):
        self.lid = lid or Lid()
        self.made = None
        self.every: dict[str, "Box"] = {}
    @property
    def cover(self) -> Lid: ...
    @classmethod
    def new(cls) -> Self: ...
    @staticmethod
    def spare():
        return Lid()
    def me(self):
        return self
    def fill(self):
        self.made = Box()
        return self.made
    def __iter__(self) -> Iterator[Lid]: ...
    def __getitem__(self, key) -> Lid: ...
    def __or__(self, other) -> "Box": ...
class Kind(Enum):
    ONE = 1
Either = Union[Box, Lid]
Named = NewType("Named", Box)
def said() -> Box: ...
def made(k=None):
    return Box()
def one(k):
    if k:
        return two(k)
    return Lid()
def two(k):
    held = one(k)
    return held
def same(value: T) -> T: ...
def pair() -> tuple[Box, Lid]: ...
def every() -> list[Box]: ...
def by_name() -> dict[str, Lid]: ...
@contextmanager
def opened() -> Iterator[Box]:
    yield Box()
"#;
const CONFTEST: &str = r#"
import pytest
from lib import Box, Lid
@pytest.fixture
def box():
    return Box()
@pytest.fixture(name="lid")
def made(box):
    yield box
"#;
const FRAGMENTS: &[&str] = &[
    "from lib import *\n",
    "from lib import Box, Lid, made, said\n",
    "import lib\n",
    "import lib as x\n",
    "from a import *\n",
    "from b import *\n",
    "from b import f as g\n",
    "import pytest\n",
    "def f(x, y=None):\n",
    "def g(x: Box) -> Lid:\n",
    "def f(x: 'Box | None', *y: Lid, **z: T):\n",
    "def test_f(box, lid, x):\n",
    "def x(box):\n",
    "async def f(x: lib.Box):\n",
    "@pytest.fixture\n",
    "@property\n",
    "@classmethod\n",
    "@staticmethod\n",
    "class C(Box):\n",
    "class C(C, lib.Lid):\n",
    "class C:\n",
    "def __init__(self, x: Box):\n",
    "def m(self, x):\n",
    "def m(cls):\n",
    "self.x = ",
    "self.y = self.x\n",
    "x = ",
    "y = ",
    "x = y = ",
    "x, y = ",
    "(x, [*y]) = ",
    "x: Box = ",
    "x: 'list[Box]'",
    "x: Either",
    "x |= ",
    "(x := ",
    "Box()",
    "Lid()",
    "C()",
    "C.m()",
    "lib.Box()",
    "Box.new()",
    "Named(x)",
    "Kind.ONE",
    "said()",
    "made()",
    "one(1)",
    "same(x)",
    "pair()",
    "every()",
    "by_name()",
    "f(x)",
    "g(y)",
    "x",
    "y",
    "self",
    "self.x",
    "super()",
    ".lid",
    ".top",
    ".made",
    ".cover",
    ".me()",
    ".fill()",
    ".box()",
    ".x",
    ".m()",
    ".every['k']",
    ".items()",
    ".values()",
    "['k']",
    "[0]",
    "[1:]",
    " | ",
    " or ",
    " if x else ",
    "await ",
    "lambda x: ",
    "[x for x in ",
    "{x: y for x, y in ",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ",",
    ":",
    ".",
    "return ",
    "yield ",
    "yield from ",
    "if x:\n",
    "if isinstance(x, Box):\n",
    "if not isinstance(x, (Box, Lid)):\n",
    "assert isinstance(y, Lid)\n",
    "elif y is None:\n",
    "else:\n",
    "while (x := y):\n",
    "for x in ",
    "for x, y in enumerate(",
    "for x in every():\n",
    "for x, y in by_name().items():\n",
    "with opened() as x:\n",
    "with Lid() as x, y as z:\n",
    "try:\n",
    "except E as x:\n",
    "finally:\n",
    "match x:\n",
    "case Box() as y:\n",
    "case Box(lid=x) | Lid() as y:\n",
    "case [x, *y]:\n",
    "case {'k': x}:\n",
    "global x\n",
    "nonlocal x\n",
    "del x\n",
    "pass\n",
    "\n",
    "\n    ",
    "\n        ",
    "\n            ",
    "    ",
    " ",
    "\u{e9}",
    "'",
    "\"\"\"",
    "# note\n",
];

/// The files, written under a folder of this process.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        let root =
            std::env::temp_dir().join(format!("cgr-fuzz-python-types-{}", std::process::id()));
        fs::create_dir_all(&root).expect("a scratch folder");
        Scratch(root)
    }
}

/// An interpreter that reads every encoding as UTF-8 and knows no name.
struct Stub;

impl Names for Stub {
    fn character(&self, _name: &str) -> Option<char> {
        None
    }
}

impl Interpreter for Stub {
    fn decoded(&self, _path: &str, source: &[u8]) -> Option<Vec<u8>> {
        Some(String::from_utf8_lossy(source).into_owned().into_bytes())
    }

    fn holds(&self, test: Test, text: &str) -> bool {
        match test {
            Test::Alphanumeric | Test::Identifier => text.chars().all(char::is_alphanumeric),
            Test::Decimal => text.chars().all(char::is_numeric),
        }
    }
}

fn source(input: &mut Input<'_>) -> Vec<u8> {
    if input.below(8) == 7 {
        return input.bytes(MAX_SOURCE_BYTES).to_vec();
    }
    let mut out = Vec::new();
    for _ in 0..input.below(MAX_FRAGMENTS) {
        if input.is_empty() || out.len() >= MAX_SOURCE_BYTES {
            break;
        }
        out.extend_from_slice(input.pick(FRAGMENTS).as_bytes());
    }
    out
}

/// The run's files read and folded by `engine`.
fn linked(scratch: &Scratch, paths: &[&str], engine: &Engine) -> Linked {
    let root = &scratch.0;
    let walk = WalkRules {
        trees: &rules(),
        interface: None,
        library: Library::read(LIBRARY),
        no_local_methods: false,
        groups: Groups::default(),
    };
    let project = Project {
        name: "proj",
        layout: &Layout::default(),
        files: &Files::new(root),
    };
    let naming = NamingRules::new(
        vec![(".py".to_owned(), PYTHON.to_owned())],
        &[],
        Vec::new(),
        ".d.",
        vec!["__init__.py".to_owned()],
        ".ipynb".to_owned(),
    );
    let inputs = NamingInputs {
        root,
        project_name: "proj",
        rules: &IgnoreRules::new([""; 0], [""; 0]),
        naming: &naming,
        dot_suffix: false,
    };
    let walked: Vec<(usize, String, String)> = paths
        .iter()
        .enumerate()
        .map(|(place, path)| (place, (*path).to_owned(), PYTHON.to_owned()))
        .collect();
    let index = engine
        .python_index(&walked, &inputs, Vec::new(), &project, &walk, &Stub)
        .expect("no pattern is refused");
    let run = Run {
        root: root.clone(),
        project_name: "proj".to_owned(),
        layout: Layout::default(),
        sources: Default::default(),
        library: LIBRARY.to_owned(),
    };
    Linked::new(run, index, |_| false).0
}

/// Every function of the file at `path`, each inside a class as its method,
/// and the file itself.
fn callers(scratch: &Scratch, path: &str) -> Vec<Caller> {
    let source = fs::read(scratch.0.join(path)).expect("the file written");
    let mut parser = python_parser().expect("the grammar");
    let tree = parser.parse(&source, None).expect("no limit is set");
    let module = path.trim_end_matches(".py");
    let mut found = Vec::new();
    let mut pending = vec![(tree.root_node(), None::<String>)];
    while let Some((node, class)) = pending.pop() {
        let (start, end) = (node.start_byte(), node.end_byte());
        if node.parent().is_none() || node.kind() == "function_definition" {
            found.push((start, end, node.kind().to_owned(), class.clone()));
        }
        let name = node
            .child_by_field_name("name")
            .filter(|_| node.kind() == "class_definition");
        let inside = name.map_or(class, |name| {
            let name = String::from_utf8_lossy(&source[name.byte_range()]);
            Some(format!("proj.{module}.{name}"))
        });
        let mut cursor = node.walk();
        pending.extend(
            node.children(&mut cursor)
                .map(|child| (child, inside.clone())),
        );
    }
    found
}

/// Up to `NAMES` names of the file at `path` where each stands, as one of its
/// functions' or as the module's own.
fn names(scratch: &Scratch, path: &str, input: &mut Input<'_>) -> Vec<Asked> {
    let source = fs::read(scratch.0.join(path)).expect("the file written");
    let mut parser = python_parser().expect("the grammar");
    let tree = parser.parse(&source, None).expect("no limit is set");
    let module_qn = format!("proj.{}", path.trim_end_matches(".py"));
    let mut callers = vec![None, Some(module_qn.clone())];
    let mut found = Vec::new();
    let mut pending = vec![(tree.root_node(), module_qn.clone())];
    while let Some((node, around)) = pending.pop() {
        let text = |bytes: Range<usize>| String::from_utf8_lossy(&source[bytes]).into_owned();
        if node.kind() == "identifier" {
            found.push((text(node.byte_range()), node.start_byte()));
        }
        let inside = match node.child_by_field_name("name") {
            Some(name) if node.kind().ends_with("_definition") => {
                let inside = format!("{around}.{}", text(name.byte_range()));
                callers.push(Some(inside.clone()));
                inside
            }
            _ => around,
        };
        let mut cursor = node.walk();
        pending.extend(
            node.children(&mut cursor)
                .map(|child| (child, inside.clone())),
        );
    }
    let asked = found.into_iter().take(NAMES).map(|(name, point)| Asked {
        module_qn: module_qn.clone(),
        name,
        caller: callers[input.below(callers.len())].clone(),
        point: (!input.bool()).then_some(point),
        is_local: input.bool(),
    });
    asked.collect()
}

/// Up to `CALLS` calls of each of `callers` of the file at `path`, by what is
/// written in it, which may not be where a call stands at all.
fn calls(
    scratch: &Scratch,
    path: &str,
    (callers, types): (&[Caller], &[Option<Types>]),
    input: &mut Input<'_>,
) -> Vec<Calls> {
    const NAMED: [&str; 3] = ["identifier", "attribute", "call"];
    let source = fs::read(scratch.0.join(path)).expect("the file written");
    let mut parser = python_parser().expect("the grammar");
    let tree = parser.parse(&source, None).expect("no limit is set");
    let module_qn = format!("proj.{}", path.trim_end_matches(".py"));
    let of_caller = |(caller, types): (&Caller, &Option<Types>)| {
        let (start, end, kind, class) = caller.clone();
        let node = tree.root_node().descendant_for_byte_range(start, end)?;
        let name = node.child_by_field_name("name");
        let text = |bytes: Range<usize>| String::from_utf8_lossy(&source[bytes]).into_owned();
        let owner = class.clone().unwrap_or_else(|| module_qn.clone());
        let qualified = name.map(|name| format!("{owner}.{}", text(name.byte_range())));
        let mut found = Vec::new();
        let mut pending = vec![node];
        while let Some(node) = pending.pop().filter(|_| found.len() < CALLS) {
            if NAMED.contains(&node.kind()) {
                found.push(Call {
                    name: text(node.byte_range()),
                    point: (!input.bool()).then_some(node.start_byte()),
                    constructs: input.below(8) == 7,
                    receiver: *input.pick(&[Receiver::Nobody, Receiver::Own, Receiver::Other]),
                    bound_only: input.below(8) == 7,
                });
            }
            let mut cursor = node.walk();
            pending.extend(node.children(&mut cursor));
        }
        Some(Calls {
            caller: Some(qualified.unwrap_or_else(|| module_qn.clone())),
            class,
            node: Some((start, end, kind)),
            types: types.clone().unwrap_or_default(),
            calls: found,
        })
    };
    callers.iter().zip(types).filter_map(of_caller).collect()
}

/// Up to `CALLS` calls of each of `callers` of the file at `path` by where they
/// stand, or by a place where none does.
fn placed_calls(
    scratch: &Scratch,
    path: &str,
    callers: &[Calls],
    input: &mut Input<'_>,
) -> Vec<Calls<Placed>> {
    let source = fs::read(scratch.0.join(path)).expect("the file written");
    let mut parser = python_parser().expect("the grammar");
    let tree = parser.parse(&source, None).expect("no limit is set");
    let of_caller = |caller: &Calls| {
        let (start, end, _) = caller.node.as_ref()?;
        let node = tree.root_node().descendant_for_byte_range(*start, *end)?;
        let mut found = Vec::new();
        let mut pending = vec![node];
        while let Some(node) = pending.pop().filter(|_| found.len() < CALLS) {
            if node.kind() == "call" {
                found.push(Placed {
                    start: node.start_byte(),
                    end: node.end_byte() + usize::from(input.below(16) == 15),
                    told: match input.below(8) {
                        6 => Some(Told::Outside),
                        7 => Some(Told::Definition(TOLD.to_owned())),
                        _ => None,
                    },
                });
            }
            let mut cursor = node.walk();
            pending.extend(node.children(&mut cursor));
        }
        Some(Calls {
            caller: caller.caller.clone(),
            class: caller.class.clone(),
            node: caller.node.clone(),
            types: caller.types.clone(),
            calls: found,
        })
    };
    callers.iter().filter_map(of_caller).collect()
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let scratch = Scratch::new();
    let fixed = [("lib.py", SHAPES), ("conftest.py", CONFTEST)];
    for (path, text) in fixed {
        fs::write(scratch.0.join(path), text).expect("a fixed file");
    }
    for path in FUZZED {
        fs::write(scratch.0.join(path), source(&mut input)).expect("a fuzzed file");
    }
    let paths: Vec<&str> = fixed.iter().map(|(path, _)| *path).chain(FUZZED).collect();
    let mut asked: Vec<(String, Vec<Caller>)> = paths
        .iter()
        .map(|path| {
            let module_qn = format!("proj.{}", path.trim_end_matches(".py"));
            (module_qn, callers(&scratch, path))
        })
        .collect();

    let serial = Engine::new(1).expect("a pool");
    let linked = linked(&scratch, &paths, &serial);
    let library = Library::read(LIBRARY);
    let answer = |engine: &Engine, asked: &[(String, Vec<Caller>)]| -> Vec<Vec<Option<Types>>> {
        engine.python_local_types(&View::new(&linked, &library, &Stub), asked)
    };
    let one = answer(&serial, &asked);
    let typed = one.clone();
    let callers = asked.clone();
    let pooled = Engine::always_pooled(4).expect("a pool");
    require!(
        one == answer(&pooled, &asked),
        "one thread and four disagree"
    );
    asked.reverse();
    asked.iter_mut().for_each(|(_, callers)| callers.reverse());
    let mut other = answer(&serial, &asked);
    other.reverse();
    other.iter_mut().for_each(|found| found.reverse());
    require!(one == other, "the answers depend on who asks first");
    require!(
        one.iter().flatten().all(|found| {
            let known = |(name, held): (&String, &String)| !name.is_empty() && !held.is_empty();
            found.as_ref().is_some_and(|types| types.iter().all(known))
        }),
        "a caller without an answer, or a name or a type that is empty"
    );

    let mut asked: Vec<Asked> = Vec::new();
    for path in &paths {
        asked.extend(names(&scratch, path, &mut input));
    }
    let answer = |engine: &Engine, asked: &[Asked]| -> Vec<Answer> {
        let view = View::new(&linked, &library, &Stub);
        engine.python_imports(&Imports::new(&view), asked)
    };
    let one = answer(&serial, &asked);
    require!(
        one == answer(&pooled, &asked),
        "one thread and four disagree on what a name means"
    );
    asked.reverse();
    let mut other = answer(&serial, &asked);
    other.reverse();
    require!(one == other, "what a name means depends on who asks first");
    let registry = &linked.index.registry;
    require!(
        one.iter().all(|answer| {
            let possible = answer.possible.as_deref();
            possible.is_none_or(|held| {
                let in_order = held.windows(2).all(|pair| pair[0] < pair[1]);
                !held.is_empty() && in_order && held.iter().all(|name| registry.contains(name))
            })
        }),
        "a name that may be nothing, one definition twice or none of the project's"
    );

    let mut asked: Vec<(String, Vec<Calls>)> = Vec::new();
    for ((path, (module_qn, callers)), types) in paths.iter().zip(&callers).zip(&typed) {
        let made = calls(&scratch, path, (callers, types), &mut input);
        asked.push((module_qn.clone(), made));
    }
    type Answers = Vec<Vec<Option<Vec<calls::Answer>>>>;
    let answer = |engine: &Engine, asked: &[(String, Vec<Calls>)]| -> Answers {
        let view = View::new(&linked, &library, &Stub);
        engine.python_callees(&view, &ForeignBases::new(), asked)
    };
    let one = answer(&serial, &asked);
    require!(
        one == answer(&pooled, &asked),
        "one thread and four disagree on what a call leads to"
    );
    asked.reverse();
    let mut other = answer(&serial, &asked);
    other.reverse();
    require!(
        one == other,
        "what a call leads to depends on which module asks first"
    );
    require!(
        one.iter().flatten().all(|found| {
            let is_known = |(hit, _): &calls::Answer| {
                let name = hit.as_ref().map(|(_, name)| name);
                name.is_none_or(|name| registry.contains(name) || name.starts_with(BUILTIN))
            };
            found
                .as_ref()
                .is_some_and(|calls| calls.iter().all(is_known))
        }),
        "a caller without an answer, or a call that leads to none of the project's"
    );

    asked.reverse();
    let asked: Vec<(String, Vec<Calls<Placed>>)> = paths
        .iter()
        .zip(&asked)
        .map(|(path, (module_qn, callers))| {
            let made = placed_calls(&scratch, path, callers, &mut input);
            (module_qn.clone(), made)
        })
        .collect();
    type Reaches = Vec<Vec<Option<Vec<calls::Reach>>>>;
    let answer = |engine: &Engine, asked: &[(String, Vec<Calls<Placed>>)]| -> Reaches {
        let view = View::new(&linked, &library, &Stub);
        engine.python_reached(&view, &ForeignBases::new(), asked)
    };
    let one = answer(&serial, &asked);
    require!(
        one == answer(&pooled, &asked),
        "one thread and four disagree on what a call can reach"
    );
    let asked: Vec<_> = asked.into_iter().rev().collect();
    let mut other = answer(&serial, &asked);
    other.reverse();
    require!(
        one == other,
        "what a call can reach depends on which module asks first"
    );
    require!(
        one.iter()
            .flatten()
            .flatten()
            .flatten()
            .flatten()
            .all(|(name, reached)| {
                let is_known = |callee: &Callee| {
                    let name = &callee.qualified_name;
                    registry.contains(name) || name.starts_with(BUILTIN)
                };
                !name.is_empty() && reached.callees.iter().all(is_known)
            }),
        "a call that reaches none of the project's"
    );
    type Writes = Vec<Vec<Option<Vec<calls::Edge>>>>;
    let answer = |engine: &Engine, asked: &[(String, Vec<Calls<Placed>>)]| -> Writes {
        let view = View::new(&linked, &library, &Stub);
        engine.python_edges(&view, &ForeignBases::new(), asked)
    };
    let one = answer(&serial, &asked);
    require!(
        one == answer(&pooled, &asked),
        "one thread and four disagree on the edges a call writes"
    );
    let asked: Vec<_> = asked.into_iter().rev().collect();
    let mut other = answer(&serial, &asked);
    other.reverse();
    require!(
        one == other,
        "the edges a call writes depend on which module asks first"
    );
    let fits = |edge: &calls::Edge| {
        let is_class = edge.label == "Class";
        let is_of_type = match edge.rel_type {
            "CALLS" => !is_class,
            "INSTANTIATES" => is_class,
            _ => edge.rel_type == "REFERENCES",
        };
        registry.contains(&edge.target) && is_of_type
    };
    require!(
        one.iter().flatten().flatten().flatten().all(fits),
        "an edge to none of the project's, or one of another kind than its target's"
    );
    let asked: Vec<(String, FileAnswers)> = asked
        .into_iter()
        .map(|(module_qn, _)| (module_qn, FileAnswers::new()))
        .collect();
    type FileEdges = (Vec<Option<calls::FileCalls>>, Vec<Row>, calls::Flows);
    let around = calls::Around {
        foreign_bases: ForeignBases::new(),
        strings: StringCalls::default(),
    };
    let answer = |engine: &Engine, asked: &[(String, FileAnswers)], before: &calls::Flows| {
        let view = View::new(&linked, &library, &Stub);
        let mut files = Vec::new();
        let written = |_: &str, callers| {
            files.push(callers);
            Ok::<(), Infallible>(())
        };
        let found = engine.python_file_edges(&view, &around, asked, before, true, written);
        let (followed, flows) = found.unwrap_or_else(|never| match never {});
        (files, followed, flows)
    };
    let nothing = calls::Flows::default();
    let (one, followed, flows): FileEdges = answer(&serial, &asked, &nothing);
    let (other, others_followed, _) = answer(&pooled, &asked, &nothing);
    require!(
        one == other && followed == others_followed,
        "one thread and four disagree on what a file writes"
    );
    let (none, kept_followed, _) = answer(&serial, &[], &flows);
    require!(
        none.is_empty() && followed == kept_followed,
        "what the files hand on, kept, leads elsewhere than when it was read"
    );
    let asked: Vec<_> = asked.into_iter().rev().collect();
    let (mut other, others_followed, _) = answer(&serial, &asked, &nothing);
    other.reverse();
    let ends = |rows: &[Row]| -> BTreeSet<(String, String)> {
        let ends = rows
            .iter()
            .map(|row| (row.start.1.clone(), row.end.1.clone()));
        ends.collect()
    };
    require!(
        one == other && ends(&followed) == ends(&others_followed),
        "what a file writes depends on which module asks first"
    );
    require!(
        one.iter().all(|calls| {
            let callers = calls.as_ref().map(|calls| calls.callers.as_slice());
            let callers = callers.unwrap_or_default();
            // The module's own calls come last.
            callers.last().is_some_and(|last| last.label == "Module")
                && callers.iter().all(|caller| {
                    !caller.qualified_name.is_empty() && caller.edges.iter().all(fits)
                })
        }),
        "a file without its module, or an edge that does not fit its target"
    );
    require!(
        ends(&followed)
            .iter()
            .all(|(_, callee)| registry.contains(callee)),
        "a function handed on that is none of the project's"
    );
});
