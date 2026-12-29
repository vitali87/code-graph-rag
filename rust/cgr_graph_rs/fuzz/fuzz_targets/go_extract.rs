// SPDX-License-Identifier: MIT
//! Fuzz target: the Go engine's extraction, fold, interface link and call
//! pass (`engine::go::extract`, `index`, `link`, `calls`, with the callers
//! the I/O group's walks read) on any bytes as a Go file.
//!
//! A Go file is read whole from the disk, so any bytes reach the parser and
//! every walk over its tree. A panic is a bug, and so is a summary or a row
//! that differs between one thread and four: each file is read, folded and
//! walked the same on any pool. The input is up to 4,096 bytes of source,
//! raw or a run of the fragments Go's declarations, calls and literals are
//! made of, written as one file beside a second that calls into it.
#![no_main]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;

use cgr_graph_rs::engine::go::calls::view::SiteFacts;
use cgr_graph_rs::engine::go::calls::{CallInputs, Calls};
use cgr_graph_rs::engine::go::imports::ModulePath;
use cgr_graph_rs::engine::go::link::{link, Facts, Link, Others};
use cgr_graph_rs::engine::go::GO_LANGUAGE;
use cgr_graph_rs::engine::ignore::IgnoreRules;
use cgr_graph_rs::engine::merge::{NamingInputs, NamingRules, ProjectIndex};
use cgr_graph_rs::engine::string_calls::{Callable, StringCalls};
use cgr_graph_rs::engine::Engine;
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_SOURCE_BYTES: usize = 4096;
const MAX_FRAGMENTS: usize = 256;
const PROJECT: &str = "proj";
const MODULE_PATH: &str = "example.com/m";
const FUZZED: &str = "p/a.go";
const CALLER: &str = "p/b.go";
const CALLER_SOURCE: &str =
    "package p\n\nfunc Use(t T, s Shape) {\n\tt.M()\n\ts.Area()\n\tNew().M()\n\tf(g)\n}\n";
const FRAGMENTS: &[&str] = &[
    "package p\n",
    "import \"fmt\"\n",
    "import . \"example.com/m/q\"\n",
    "import (\n\tu \"example.com/m/u\"\n)\n",
    "func ",
    "func (t *T) ",
    "func (t T) ",
    "func New() *T { return &T{} }\n",
    "f(\"g\")\n",
    "f(`{call \\u{67}}`)\n",
    "type T struct{ n int; next *T }\n",
    "type Shape interface{ Area() float64 }\n",
    "type Box[T any] struct{ v T }\n",
    "M() ",
    "Area() float64 ",
    "f(fn func()) { fn() }\n",
    "g() {}\n",
    "{",
    "}",
    "(",
    ")",
    "[",
    "]",
    ".",
    ",",
    ";",
    ":=",
    "=",
    "&",
    "*",
    "\n",
    "\t",
    " ",
    "x",
    "t",
    "s",
    "return ",
    "for _, v := range ",
    "if ",
    "switch v := x.(type) {\ncase T:\n}\n",
    "go func() { ",
    "defer ",
    "x.(T).M()",
    "T{}",
    "&T{n: 1}",
    "map[string]func(){\"a\": g}",
    "fmt.Println(",
    "u.Helper()",
    "Helper()",
    "//go:build linux\n",
    "// Doc comment\n",
    "/*",
    "*/",
    "\"",
    "`",
    "\u{ff}",
];

/// The fuzzed file and its caller, written under a folder of this process.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        let root = std::env::temp_dir().join(format!("cgr-fuzz-go-extract-{}", std::process::id()));
        fs::create_dir_all(root.join("p")).expect("a scratch folder");
        fs::write(root.join("go.mod"), format!("module {MODULE_PATH}\n")).expect("go.mod");
        fs::write(root.join(CALLER), CALLER_SOURCE).expect("the caller");
        Scratch(root)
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

/// The index, the link and the call pass on `threads`.
fn run(root: &PathBuf, threads: usize) -> (ProjectIndex, Link, Calls) {
    let naming = NamingRules::new(
        vec![(".go".to_owned(), GO_LANGUAGE.to_owned())],
        &[],
        Vec::new(),
        ".d.",
        Vec::new(),
        ".ipynb".to_owned(),
    );
    let rules = IgnoreRules::new([""; 0], [""; 0]);
    let inputs = NamingInputs {
        root,
        project_name: PROJECT,
        rules: &rules,
        naming: &naming,
        dot_suffix: false,
    };
    let module_paths = [ModulePath {
        module_path: MODULE_PATH.to_owned(),
        dotted: String::new(),
        anchor: root.clone(),
    }];
    let claims = vec![
        (0, FUZZED.to_owned(), GO_LANGUAGE.to_owned()),
        (1, CALLER.to_owned(), GO_LANGUAGE.to_owned()),
    ];
    let engine = Engine::new(threads).expect("a pool");
    let index = engine
        .go_index(claims, &inputs, &module_paths, Vec::new())
        .expect("no pattern to refuse");
    let imports: HashMap<String, HashMap<String, String>> = index
        .imports
        .iter()
        .map(|(module_qn, pairs)| (module_qn.clone(), pairs.iter().cloned().collect()))
        .collect();
    let linked = link(
        &index,
        root,
        PROJECT,
        &imports,
        &Others::default(),
        &Facts::default(),
    );
    let facts = SiteFacts::default();
    let checked = BTreeSet::new();
    // The fuzzed file's `f` is a dispatcher too, and its string may name `g`.
    let strings = StringCalls::new(
        vec![("f".to_owned(), 0)],
        [(
            "g".to_owned(),
            vec![Callable {
                qualified_name: "fuzz.caller.g".to_owned(),
                is_method: false,
            }],
        )],
    );
    let call_inputs = CallInputs {
        index: &index,
        link: &linked,
        root,
        project: PROJECT,
        imports: &imports,
        others: &Others::default(),
        facts: &facts,
        checked_files: &checked,
        strings: &strings,
        // The callers the I/O group's walks read are listed too.
        io: true,
    };
    let calls = engine.go_calls(&call_inputs, &[FUZZED.to_owned(), CALLER.to_owned()]);
    (index, linked, calls)
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let scratch = Scratch::new();
    fs::write(scratch.0.join(FUZZED), source(&mut input)).expect("the fuzzed file");
    let one = run(&scratch.0, 1);
    let four = run(&scratch.0, 4);
    require!(one == four, "one thread and four disagree");
});
