// SPDX-License-Identifier: MIT
//! Fuzz target: `engine::go::gotypes::payload`, the reader of the Go type
//! checker's answer, on any bytes as the helper's output.
//!
//! The helper's standard output and error reach the reader as they are, so
//! any bytes reach it. An answer is facts or a refusal, never a part of
//! them: a panic is a bug, and so is an answer read two ways, a refusal
//! without exactly Python's one message (the error of an answer it cannot
//! read, or the warning of output that is not UTF-8, and that only for such
//! output), facts with one, and facts that leave
//! an entry out (each pair of a list of pairs is one pair of the facts, each
//! checked file one file, and a list of call sites, external sites or
//! compared types is no longer than the facts it gives, and empty only with
//! them); and so are facts that, written back as the helper writes them, do
//! not read back as themselves. The input is up to 4,096 bytes of output,
//! raw or a run of the fragments the reader reads specially, and up to 64
//! of diagnostics.
#![no_main]

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use cgr_graph_rs::engine::go::gotypes::events::{Events, NO_FACTS, PARSE_FAILED, RUN_NOT_UTF8};
use cgr_graph_rs::engine::go::gotypes::payload::{answer_line, read_output, Facts, InRepoModules};
use cgr_graph_rs::engine::state::json::{document, Node};
use cgr_graph_rs::json_text::push_string;
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_OUTPUT_BYTES: usize = 4096;
const MAX_STDERR_BYTES: usize = 64;
const MAX_FRAGMENTS: usize = 256;
const LIB_MODULE: &str = "example.com/lib";
const LIB_DIR: &str = "/nonexistent/cgr-fuzz/lib";
const FRAGMENTS: &[&str] = &[
    "{",
    "}",
    "[",
    "]",
    ", ",
    ": ",
    "\"calls\"",
    "\"externals\"",
    "\"implements\"",
    "\"checked\"",
    "\"compared\"",
    "{\"file\": \"a.go\", \"line\": 3, \"col\": 2, \"name\": \"F\", \"tfile\": \"b.go\", \"tline\": 1, \"tcol\": 5}",
    "{\"file\": \"a.go\", \"line\": 4, \"col\": 0, \"name\": \"Println\"}",
    "{\"file\": \"t.go\", \"line\": 7, \"col\": 5, \"ifile\": \"i.go\", \"iline\": 2, \"icol\": 5}",
    "{\"file\": \"t.go\", \"line\": 7, \"col\": 5}",
    "\"a.go\"",
    "\"module\": \"example.com/lib\"",
    "\"dir\": \"/nonexistent/cgr-fuzz/lib\"",
    "\"dir\": null",
    "\"file\"",
    "\"line\"",
    "\"name\"",
    "0",
    "-0",
    "7",
    "1.9",
    "1e2",
    "1e400",
    "99999999999999999999",
    "true",
    "null",
    "NaN",
    "Infinity",
    "\"12\"",
    "\" 1_000 \"",
    "\"x\"",
    "\"\\u00e9\"",
    "\"\\ud800\"",
    "\"a\\u0000b\"",
    "\n",
    "\r\n",
    "\r",
    "\u{85}",
    "\u{2028}",
    " ",
    "\t",
    "\u{3000}",
    "go: downloading x\n",
];

fn output(input: &mut Input) -> Vec<u8> {
    if input.bool() {
        return input.bytes(MAX_OUTPUT_BYTES).to_vec();
    }
    let mut out = Vec::new();
    for _ in 0..input.below(MAX_FRAGMENTS) {
        if input.is_empty() || out.len() >= MAX_OUTPUT_BYTES {
            break;
        }
        out.extend_from_slice(input.pick(FRAGMENTS).as_bytes());
    }
    out
}

/// The answer line's value, as the reader decodes it, if it is an object.
fn sections(stdout: &[u8]) -> Option<Vec<(Option<String>, Node)>> {
    let text = std::str::from_utf8(stdout).ok()?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    match document(answer_line(&text)?).ok()? {
        Node::Object(members) => Some(members),
        _ => None,
    }
}

fn section<'a>(members: &'a [(Option<String>, Node)], name: &str) -> Option<&'a [Node]> {
    match members
        .iter()
        .rev()
        .find(|(key, _)| key.as_deref() == Some(name))?
    {
        (_, Node::Array(items)) => Some(items),
        _ => None,
    }
}

fn field(out: &mut String, name: &str, text: &str) {
    push_string(out, name);
    out.push_str(": ");
    push_string(out, text);
}

fn number(out: &mut String, name: &str, value: i64) {
    push_string(out, name);
    out.push_str(&format!(": {value}"));
}

/// The facts as the helper writes them.
fn written(facts: &Facts) -> String {
    let mut out = String::from("{\"calls\": [");
    for (index, (site, callee)) in facts.call_sites.iter().enumerate() {
        out.push_str(if index > 0 { ", {" } else { "{" });
        field(&mut out, "file", &site.file);
        out.push_str(", ");
        number(&mut out, "line", site.line);
        out.push_str(", ");
        number(&mut out, "col", site.col);
        out.push_str(", ");
        field(&mut out, "name", &site.name);
        out.push_str(", ");
        field(&mut out, "tfile", &callee.file);
        out.push_str(", ");
        number(&mut out, "tline", callee.line);
        out.push_str(", ");
        number(&mut out, "tcol", callee.col);
        out.push('}');
    }
    out.push_str("], \"externals\": [");
    for (index, site) in facts.external_sites.iter().enumerate() {
        out.push_str(if index > 0 { ", {" } else { "{" });
        field(&mut out, "file", &site.file);
        out.push_str(", ");
        number(&mut out, "line", site.line);
        out.push_str(", ");
        number(&mut out, "col", site.col);
        out.push_str(", ");
        field(&mut out, "name", &site.name);
        out.push('}');
    }
    out.push_str("], \"implements\": [");
    for (index, pair) in facts.implements.iter().enumerate() {
        out.push_str(if index > 0 { ", {" } else { "{" });
        field(&mut out, "file", &pair.implementer.file);
        out.push_str(", ");
        number(&mut out, "line", pair.implementer.line);
        out.push_str(", ");
        number(&mut out, "col", pair.implementer.col);
        out.push_str(", ");
        field(&mut out, "ifile", &pair.interface.file);
        out.push_str(", ");
        number(&mut out, "iline", pair.interface.line);
        out.push_str(", ");
        number(&mut out, "icol", pair.interface.col);
        out.push('}');
    }
    out.push_str("], \"checked\": [");
    for (index, file) in facts.checked_files.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        push_string(&mut out, file);
    }
    out.push_str("], \"compared\": [");
    for (index, at) in facts.compared_types.iter().enumerate() {
        out.push_str(if index > 0 { ", {" } else { "{" });
        field(&mut out, "file", &at.file);
        out.push_str(", ");
        number(&mut out, "line", at.line);
        out.push_str(", ");
        number(&mut out, "col", at.col);
        out.push('}');
    }
    out.push_str("]}\n");
    out
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let stderr = input.bytes(MAX_STDERR_BYTES).to_vec();
    let stdout = output(&mut input);
    let in_repo: InRepoModules = HashMap::from([(
        LIB_MODULE.to_owned(),
        HashSet::from([PathBuf::from(LIB_DIR)]),
    )]);

    let mut events = Events::default();
    let facts = read_output(&stdout, &stderr, &in_repo, &mut events);
    let mut again = Events::default();
    require!(
        read_output(&stdout, &stderr, &in_repo, &mut again) == facts && again.0 == events.0,
        "read two ways"
    );
    let utf8 = std::str::from_utf8(&stdout).is_ok() && std::str::from_utf8(&stderr).is_ok();
    let Some(facts) = facts else {
        let refusal = if utf8 { PARSE_FAILED } else { RUN_NOT_UTF8 };
        require!(
            events.keys() == [refusal],
            "a refusal logged {:?}",
            events.keys()
        );
        return;
    };
    require!(utf8, "facts from output that is not UTF-8");
    require!(
        events.keys().is_empty() || events.keys() == [NO_FACTS],
        "facts logged {:?}",
        events.keys()
    );
    let members = sections(&stdout);
    require!(members.is_some(), "facts from no object");
    let members = members.unwrap_or_default();
    if let Some(pairs) = section(&members, "implements") {
        require!(facts.implements.len() == pairs.len(), "a pair left out");
    }
    if let Some(files) = section(&members, "checked") {
        let distinct: HashSet<String> = files
            .iter()
            .filter_map(|file| match file {
                Node::Str(Some(file)) => Some(file.clone()),
                _ => None,
            })
            .collect();
        require!(
            facts.checked_files.len() == distinct.len(),
            "a checked file left out"
        );
    }
    for (name, kept) in [
        ("calls", facts.call_sites.len()),
        ("compared", facts.compared_types.len()),
    ] {
        if let Some(items) = section(&members, name) {
            require!(
                kept <= items.len() && (kept > 0) == !items.is_empty(),
                "{name} left out"
            );
        }
    }
    if let Some(items) = section(&members, "externals") {
        require!(
            facts.external_sites.len() <= items.len(),
            "externals invented"
        );
    }
    let mut back = Events::default();
    let reread = read_output(
        written(&facts).as_bytes(),
        b"",
        &InRepoModules::new(),
        &mut back,
    );
    require!(
        reread.as_ref() == Some(&facts),
        "the facts read back as others"
    );
});
