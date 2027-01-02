// SPDX-License-Identifier: MIT
//! Fuzz target: the Python engine's read and extraction (`engine::py`) on
//! any bytes as a `.py` file and as a package's `__init__.py`.
//!
//! A Python file is read whole from the disk, so any bytes reach the
//! declaration of its encoding, the grammar and every walk over the tree:
//! the definitions and the names they register, the overload stubs, the
//! names a class body binds, `__all__` with every statement that may change
//! its list, the imports with the tests of `TYPE_CHECKING` around them, what
//! the names hold on each way through the module, the string literals, the
//! highlights query and the fingerprints. A panic is a bug, and so is a
//! summary that differs between one thread and four, a file with no Module
//! first or two definitions under one name: the files are read on the
//! calling thread, as a batch too small to share is, and on a pool of four
//! that takes every batch. Then all are folded into one index, in which they
//! ask for each other's names: each file the walk names must keep its
//! definitions, and the first its own names. Last, each name a module imports
//! is followed through the others to where it leads, which one that is defined
//! never leaves by the imports alone, each base of a class is another class
//! of the project or outside it, something contains each definition: its
//! module, its class or another function, and one of its file's definitions
//! declares each parameter, field, enum member and constant. The input is up
//! to 4,096 bytes of source, raw or a run of the fragments Python's
//! definitions are made of.
#![no_main]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use cgr_graph_rs::engine::ignore::IgnoreRules;
use cgr_graph_rs::engine::js_ts::facts::{Edge, Groups};
use cgr_graph_rs::engine::js_ts::resolve::files::Files;
use cgr_graph_rs::engine::js_ts::rows::RowInputs;
use cgr_graph_rs::engine::merge::{Label, NamingInputs, NamingRules};
use cgr_graph_rs::engine::py::bases::Deferred;
use cgr_graph_rs::engine::py::fold::PythonIndex;
use cgr_graph_rs::engine::py::literal::Names;
use cgr_graph_rs::engine::py::reexports::Rules as Follow;
use cgr_graph_rs::engine::py::resolve::{Layout, Project};
use cgr_graph_rs::engine::py::rows::relationships;
use cgr_graph_rs::engine::py::stdlib::Library;
use cgr_graph_rs::engine::py::{Claim, Interpreter, PythonFile, Test, WalkRules};
use cgr_graph_rs::engine::Engine;
use cgr_graph_rs::trees::{NodeTypes, Rules};
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_SOURCE_BYTES: usize = 4096;
const MAX_FRAGMENTS: usize = 256;
/// The longest value a constant keeps.
const CONSTANT_CHARACTERS: usize = 8;
/// The package and the module `a` share a name, and what the one holds is
/// named as the modules below the other are.
const FILES: [&str; 5] = [
    "a.py",
    "__init__.py",
    "a/__init__.py",
    "a/f.py",
    "a/C/__init__.py",
];
const PYTHON: &str = "python";
const FRAGMENTS: &[&str] = &[
    "def ",
    "async def ",
    "class ",
    "lambda x: ",
    "if ",
    "if TYPE_CHECKING:",
    "else:",
    "try:",
    "except E as e:",
    "finally:",
    "with a as b:",
    "for i in x:",
    "match x:",
    "case _:",
    "return ",
    "pass",
    "global f",
    "nonlocal f",
    "del f",
    "f",
    "_g",
    "C",
    "__all__",
    "__init__",
    "\u{e9}",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ":",
    ",",
    ".",
    "*",
    "**",
    "/",
    "=",
    ":=",
    " += ",
    " -> int",
    ": int",
    "[T]",
    "\n",
    "\n    ",
    "\n        ",
    "\n\t",
    " ",
    "\\",
    "\r\n",
    "\x0c",
    "@overload\n",
    "@typing.overload\n",
    "@property\n",
    "@",
    "from typing import overload\n",
    "from typing import *\n",
    "import typing\n",
    "class C(f.C, _g[int], metaclass=f): pass\n",
    "class C(typing.C):\n    def g(self): pass\n",
    "class C:\n    def __get__(self): pass\n",
    "    @C\n    def f(self): pass\n",
    "import a.b as c\n",
    "from . import f\n",
    "from ..a import (b, c as d)\n",
    "from typing import TYPE_CHECKING as TC\n",
    "TYPE_CHECKING = False\n",
    "if not TC:",
    "elif typing.TYPE_CHECKING:",
    "__all__ = ['f', '_g']\n",
    "__all__.append(",
    "__all__ += ['g']\n",
    ".extend(['h'])\n",
    "a = __all__ = [",
    "len(__all__)",
    "def f(x=__all__.append('d')): pass\n",
    "from a import *\n",
    "from contextlib import suppress\n",
    "f = C = _g.a\n",
    "f, *C = _g, f\n",
    "(f := _g)",
    "while f:",
    "for f in C:",
    "break\n",
    "continue\n",
    "raise\n",
    "except:",
    "with suppress(E), a as f:",
    "case [f, *C]:",
    "case 1 as f:",
    "global __all__\n",
    "del __all__\n",
    "'",
    "\"",
    "'''",
    "\"\"\"",
    "'text'\n",
    "r'",
    "b'",
    "f'{x}'",
    "\\x41",
    "\\N{BULLET}",
    "\\u00e9",
    "# note\n",
    "# coding: latin-1\n",
    "# coding: shift_jis\n",
    "f = _g",
    "f = property(_g)",
    "f: int",
    "def f(self, a, /, b: int = 1, *c, **d) -> str: pass\n",
    "def f[T, *U](self, a: T, b: 'a.T | U') -> list[T]: pass\n",
    "class C[T]:",
    "'T'",
    "import enum\n",
    "from enum import Enum, nonmember as _g\n",
    "class C(enum.Flag):",
    "class C(Enum): f = a, b = 1, 2\n",
    "_ignore_ = 'f, g'\n",
    "__slots__ = ('f', 'g')\n",
    "self.f = ",
    "self.g, f = ",
    "    def g(self): self.f: int = 1\n",
    "lambda: 1",
    "A1 = ",
    "f: typing.Final[int] = ",
];

/// The fuzzed files, written under a folder of this process.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        let root =
            std::env::temp_dir().join(format!("cgr-fuzz-python-extract-{}", std::process::id()));
        fs::create_dir_all(root.join("a/C")).expect("a scratch folder");
        Scratch(root)
    }
}

/// An interpreter that reads every encoding as UTF-8 and knows one name.
struct Stub;

impl Names for Stub {
    fn character(&self, name: &str) -> Option<char> {
        (name == "BULLET").then_some('\u{2022}')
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
    if input.bool() {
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

fn set(items: &[&str]) -> NodeTypes {
    items.iter().map(|item| item.as_bytes().to_vec()).collect()
}

fn list(items: &[&str]) -> Vec<Vec<u8>> {
    items.iter().map(|item| item.as_bytes().to_vec()).collect()
}

/// The tree walks' rules as `native_trees.rules()` hands them over.
fn rules() -> Rules {
    Rules {
        anchor_version: "ah1:".into(),
        comment: b"comment".to_vec(),
        punct: set(&["(", ")", "{", "}", "[", "]", ",", ";", ":", ".", "->", "=>"]),
        id_token: b"\x01ID".to_vec(),
        lit_token: b"\x02LIT".to_vec(),
        id_substring: b"identifier".to_vec(),
        id_extras: set(&[
            "name",
            "word",
            "variable_name",
            "simple_identifier",
            "label",
        ]),
        lit_substrings: list(&["literal", "string", "number"]),
        lit_extras: set(&["true", "false", "null", "escape_sequence"]),
        block_substrings: list(&["block", "body"]),
        block_extras: set(&["statement_list"]),
        min_branch_nodes: 5,
        wrapped_def_substring: b"function".to_vec(),
        expression_body_types: set(&[]),
        self_body_types: set(&[]),
        hash_open: b"(".to_vec(),
        hash_close: b")".to_vec(),
        body_field: b"body".to_vec(),
        dart_signature_types: set(&[]),
        dart_signature_wrappers: set(&[]),
        dart_function_body: b"function_body".to_vec(),
    }
}

/// Each file read and summarised by `engine`, and the fold of them all.
fn run(
    root: &Path,
    claims: &[Claim],
    rules: &Rules,
    engine: &Engine,
) -> (Vec<Option<PythonFile>>, PythonIndex) {
    let walk = WalkRules {
        trees: rules,
        interface: None,
        library: Library::read(LIBRARY),
        no_local_methods: false,
        groups: Groups {
            parameters: true,
            fields: true,
            variants: true,
            constants: Some(CONSTANT_CHARACTERS),
        },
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
    let ignored = IgnoreRules::new([""; 0], [""; 0]);
    let inputs = NamingInputs {
        root,
        project_name: "proj",
        rules: &ignored,
        naming: &naming,
        dot_suffix: false,
    };
    let walked: Vec<(usize, String, String)> = claims
        .iter()
        .enumerate()
        .map(|(place, claim)| (place, claim.path.clone(), PYTHON.to_owned()))
        .collect();
    let index = engine
        .python_index(&walked, &inputs, Vec::new(), &project, &walk, &Stub)
        .expect("no pattern is refused");
    (engine.python_read(&project, claims, &walk, &Stub), index)
}

/// Whether every name the fold's modules import, and that name under the
/// module, leads somewhere, a definition to itself by the imports.
fn leads_somewhere(fold: &PythonIndex) -> bool {
    let tables = &fold.tables;
    let registry = &fold.index.registry;
    fold.files.iter().all(|file| {
        file.bindings.mapping.iter().all(|(key, target)| {
            let under = format!("{}.{}", file.module_qn, key.trim_start_matches('*'));
            let names = [under, target.clone()];
            names.iter().all(|name| {
                let lead = tables.follow(name, registry, Follow::Imports);
                let stays = !registry.contains(name) || lead == *name;
                let ran = tables.follow(name, registry, Follow::Runtime);
                stays && lead.is_empty() == name.is_empty() && ran.is_empty() == name.is_empty()
            })
        })
    })
}

/// A class of the standard library the fragments extend, and its base.
const LIBRARY: &str = "class\ttyping.C\ttyping.D\tf __init__\nclass\ttyping.D\t\tg x\n";

/// Whether each class's bases are counted from 0, and each one the project
/// has is another class of it.
fn bases_are_classes(fold: &PythonIndex) -> bool {
    let is_class = |name: &str| fold.index.registry.label(name) == Some(Label::Class);
    let mut counted: HashMap<&str, usize> = HashMap::new();
    fold.bases.iter().all(|base| {
        let Deferred { child, index, .. } = &base.deferred;
        let place = counted.entry(child).or_default();
        let in_order = *index == *place;
        *place += 1;
        let parent = base.parent.as_ref().filter(|parent| !parent.external);
        let named = parent.is_none_or(|parent| parent.name != *child && is_class(&parent.name));
        in_order && is_class(child) && named
    })
}

/// Whether each row of the fold's files has what contains it, in order: the
/// project for a Module, and for a definition its file's Module or another
/// definition, under the label that one is registered with. What declares its
/// members follows, in their order.
fn all_contained(fold: &PythonIndex) -> bool {
    let registry = &fold.index.registry;
    let inputs = RowInputs {
        root: Path::new("/nowhere"),
        project_name: "proj",
        elements: &[],
        held: &fold.foreign,
        case: None,
    };
    let found = relationships(registry, &fold.files, &inputs);
    fold.files.iter().zip(&found).all(|(file, links)| {
        let members = file.members.iter().map(|member| &member.row);
        let rows: Vec<_> = file.rows.iter().chain(members).collect();
        let in_order = links.len() == rows.len()
            && links.iter().zip(rows).all(|(link, row)| {
                link.end.label == row.label && link.end.value == *row.qualified_name
            });
        in_order
            && links.iter().skip(1).all(|link| {
                let start = link.start.value.to_str().expect("a name");
                // A definition can have the name of another file's module.
                let is_module = link.start.label == "Module" && start == file.module_qn;
                let held = registry.label(start).map(Label::name);
                (is_module || held == Some(link.start.label.as_str())) && link.start != link.end
            })
    })
}

/// Whether a definition of the file declares each of its members, each once,
/// an owner's parameters and enum members counted from 0 in order, and each
/// queued type is one a member or a definition has.
fn all_declared(file: &PythonFile) -> bool {
    let rows = file.rows.iter();
    let owners: HashSet<(&str, &str)> = rows
        .map(|row| (row.label, row.qualified_name.as_str()))
        .collect();
    let mut seen = HashSet::new();
    let mut counted: HashMap<(&str, &str), usize> = HashMap::new();
    let members = file.members.iter().all(|member| {
        let owner = (member.owner_label, member.owner_qn.as_str());
        let in_order = match member.edge {
            Edge::Parameter(index) | Edge::Variant(index) => {
                let place = counted.entry((member.row.label, owner.1)).or_default();
                *place += 1;
                index + 1 == *place
            }
            Edge::Field | Edge::Constant => true,
        };
        in_order
            && owners.contains(&owner)
            && member.row.qualified_name.starts_with(owner.1)
            && seen.insert((member.row.label, &member.row.qualified_name, owner.1))
    });
    let named = |label: &str, name: &str| {
        let mut members = file.members.iter();
        members.any(|member| member.row.label == label && member.row.qualified_name == name)
    };
    let pending = &file.pending;
    members
        && pending.type_facts.iter().all(|held| {
            let spans = held.facts.param_spans.as_ref().map(Vec::len);
            let types = held.facts.param_types.as_ref().map(Vec::len);
            owners.contains(&(held.label.name(), held.qualified_name.as_str())) && spans == types
        })
        && pending
            .parameter_types
            .iter()
            .all(|held| named("Parameter", &held.qualified_name))
        && pending
            .field_types
            .iter()
            .all(|held| named("Field", &held.qualified_name))
}

/// Whether a file's rows open with its Module and name each definition once.
fn well_named(file: &PythonFile) -> bool {
    let mut names = HashSet::new();
    file.rows.first().is_some_and(|row| row.label == "Module")
        && file
            .rows
            .iter()
            .all(|row| names.insert(&row.qualified_name))
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let scratch = Scratch::new();
    let source = source(&mut input);
    let claims: Vec<Claim> = FILES
        .iter()
        .map(|path| {
            fs::write(scratch.0.join(path), &source).expect("the fuzzed file");
            Claim {
                path: (*path).to_owned(),
                module_qn: "proj.a".to_owned(),
                notebook: false,
            }
        })
        .collect();
    let rules = rules();
    let serial = Engine::new(1).expect("a pool");
    let pooled = Engine::always_pooled(4).expect("a pool");
    let (one, index) = run(&scratch.0, &claims, &rules, &serial);
    let (four, pooled_index) = run(&scratch.0, &claims, &rules, &pooled);
    require!(one == four, "one thread and four disagree");
    require!(
        index.files == pooled_index.files
            && index.index.registry.registered() == pooled_index.index.registry.registered(),
        "one thread and four fold the files otherwise"
    );
    require!(
        index.files.first() == one.first().and_then(Option::as_ref),
        "the first file of the walk lost its names"
    );
    require!(
        index.files.len() == claims.len()
            && index
                .files
                .iter()
                .zip(one.iter().flatten())
                .all(|(folded, read)| folded.rows.len() == read.rows.len()),
        "the fold lost a file or a definition"
    );
    require!(
        one.iter().flatten().count() == claims.len(),
        "a readable file was not read"
    );
    require!(
        one.iter().flatten().all(well_named),
        "a file without its Module, or two definitions under one name"
    );
    require!(
        one.iter().flatten().chain(&index.files).all(all_declared),
        "a member no definition of its file declares, or one declared twice"
    );
    require!(
        index.bases == pooled_index.bases && bases_are_classes(&index),
        "a base is no class of the project, or another one on four threads"
    );
    require!(
        all_contained(&index),
        "a definition is contained by nothing the project has"
    );
    require!(
        leads_somewhere(&index),
        "an imported name leads nowhere, or away from its definition"
    );
});
