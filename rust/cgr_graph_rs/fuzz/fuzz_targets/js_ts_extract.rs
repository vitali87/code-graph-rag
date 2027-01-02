// SPDX-License-Identifier: MIT
//! Fuzz target: the JS/TS engine's read and extraction (`engine::js_ts`) on
//! any bytes as a `.js`, `.ts` or `.tsx` file, or as a component's.
//!
//! A JS/TS file is read whole from the disk, so any bytes reach each of the
//! three grammars and every walk over the tree: the captures, the names and
//! their registrations, the documentation, the export rule, the highlights
//! query, the fingerprints, and the type facts, parameters, fields and enum
//! variants with every capture group on. A panic is a bug, and so is a summary that
//! differs between one thread and four: the three files are read on the
//! calling thread, as a batch too small to share is, and on a pool of four
//! that takes every batch, as a repository's many files are. A component's
//! markup is blanked first (`engine::js_ts::component`), and its view must
//! be as long as the file, with the same line ends. The input is up to
//! 4,096 bytes of source, raw or a run of the fragments JS/TS declarations
//! and components are made of, written once under each of the family's
//! languages and each component's extension.
#![no_main]

use std::fs;
use std::path::PathBuf;

use cgr_graph_rs::engine::js_ts::component::component_source;
use cgr_graph_rs::engine::js_ts::facts::Groups;
use cgr_graph_rs::engine::js_ts::resolve::COMPONENT_EXTENSIONS;
use cgr_graph_rs::engine::js_ts::{Claim, JsTsFile, WalkRules};
use cgr_graph_rs::engine::Engine;
use cgr_graph_rs::trees::{NodeTypes, Rules};
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_SOURCE_BYTES: usize = 4096;
const MAX_FRAGMENTS: usize = 256;
/// The fuzzed source's file under each language of the family, and as each
/// kind of component.
const FILES: [(&str, &str); 6] = [
    ("a.js", "javascript"),
    ("a.ts", "typescript"),
    ("a.tsx", "tsx"),
    ("a.vue", "tsx"),
    ("a.svelte", "tsx"),
    ("a.astro", "tsx"),
];
const FRAGMENTS: &[&str] = &[
    "function ",
    "function* ",
    "async ",
    "export ",
    "export default ",
    "declare ",
    "abstract ",
    "class ",
    "interface ",
    "enum ",
    "type ",
    "namespace ",
    "module ",
    "const ",
    "let ",
    "static ",
    "get ",
    "set ",
    "private ",
    "@dec ",
    "f",
    "g",
    "C",
    "#p",
    "[Symbol.iterator]",
    "\"q\"",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    "<T>",
    ": number",
    "?",
    "...",
    "=",
    "=>",
    ",",
    ";",
    ".",
    "\n",
    " ",
    "this",
    "return ",
    "module.exports = ",
    "exports.",
    "require(\"x\")",
    "export { f };",
    "{ m() {} }",
    "/** doc */\n",
    "/*",
    "*/",
    "// note\n",
    "#!/usr/bin/env node\n",
    "<div onClick={() => f()} />",
    "`",
    "<script>",
    "<script lang=\"ts\">",
    "</script>",
    "<style>",
    "</style>",
    "<template>",
    "</template>",
    "<Card :a=\"f()\" v-for=\"x of g\" ",
    "<!--",
    "-->",
    "{{",
    "}}",
    "{#each f() as x (",
    "{#await f() then ",
    "---\n",
    "'",
    "\"",
    "/[/]/",
    "\r\n",
    "\u{ff}",
];

/// The fuzzed files, written under a folder of this process.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        let root =
            std::env::temp_dir().join(format!("cgr-fuzz-js-ts-extract-{}", std::process::id()));
        fs::create_dir_all(&root).expect("a scratch folder");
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

/// Each file read and summarised by `engine`.
fn run(root: &PathBuf, claims: &[Claim], rules: &Rules, engine: &Engine) -> Vec<Option<JsTsFile>> {
    let walk = WalkRules {
        trees: rules,
        interface: None,
        groups: Groups {
            parameters: true,
            fields: true,
            variants: true,
            constants: Some(200),
            no_local_methods: false,
        },
    };
    engine.js_ts_read(root, claims, &walk)
}

/// Whether a component's view of `source` keeps its every line end in place.
fn keeps_sites(source: &[u8], suffix: &str) -> bool {
    let view = component_source(source, suffix);
    let ends = |byte: &u8| matches!(byte, b'\r' | b'\n');
    view.len() == source.len()
        && view
            .iter()
            .zip(source)
            .all(|(shown, written)| ends(shown) == ends(written))
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let scratch = Scratch::new();
    let source = source(&mut input);
    for suffix in COMPONENT_EXTENSIONS {
        require!(
            keeps_sites(&source, suffix),
            "a component's view moved a site"
        );
    }
    let claims: Vec<Claim> = FILES
        .iter()
        .map(|(path, language)| {
            fs::write(scratch.0.join(path), &source).expect("the fuzzed file");
            Claim {
                path: (*path).to_owned(),
                language: (*language).to_owned(),
                module_qn: "proj.a".to_owned(),
            }
        })
        .collect();
    let rules = rules();
    let serial = Engine::new(1).expect("a pool");
    let pooled = Engine::always_pooled(4).expect("a pool");
    let one = run(&scratch.0, &claims, &rules, &serial);
    let four = run(&scratch.0, &claims, &rules, &pooled);
    require!(one == four, "one thread and four disagree");
    require!(
        one.iter().all(Option::is_some),
        "a readable file was not read"
    );
});
