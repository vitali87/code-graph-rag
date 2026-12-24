// SPDX-License-Identifier: MIT
//! Fuzz target: the JSONC reader JS/TS module resolution reads a tsconfig
//! with (`engine::js_ts::resolve::jsonc`) on any bytes.
//!
//! The bytes are decoded as `Path.read_text(encoding="utf-8-sig")` decodes
//! them, then stripped of comments and trailing commas and read as an
//! object. A panic is a bug, and so is a stripper that changes JSON: text
//! Python's `json.loads` reads holds no comment and no trailing comma, so it
//! is stripped to itself, and read as JSON or as JSONC it is one document.
//! The input is up to 4,096 bytes, raw or a run of the fragments a JSONC
//! tsconfig is made of.
#![no_main]

use cgr_graph_rs::engine::js_ts::resolve::jsonc;
use cgr_graph_rs::engine::state::json::{document_kept, Node};
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_BYTES: usize = 4096;
const MAX_FRAGMENTS: usize = 256;
const FRAGMENTS: &[&str] = &[
    "{",
    "}",
    "[",
    "]",
    ",",
    ":",
    "\"",
    "\\",
    "\\\"",
    "\\u",
    "d800",
    "\"a\"",
    "\"@/*\"",
    "\"./*\"",
    "\"**/*.ts\"",
    "1",
    "-0",
    "1e5",
    "true",
    "null",
    "NaN",
    " ",
    "\t",
    "\n",
    "\r",
    "\r\n",
    "\u{a0}",
    "\u{1f}",
    "\u{2028}",
    "//",
    "/*",
    "*/",
    "/",
    "*",
    "\u{feff}",
    "\u{ff}",
];

fn bytes(input: &mut Input<'_>) -> Vec<u8> {
    if input.bool() {
        return input.bytes(MAX_BYTES).to_vec();
    }
    let mut out = Vec::new();
    for _ in 0..input.below(MAX_FRAGMENTS) {
        if input.is_empty() || out.len() >= MAX_BYTES {
            break;
        }
        out.extend_from_slice(input.pick(FRAGMENTS).as_bytes());
    }
    out
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let raw = bytes(&mut input);
    let Some(text) = jsonc::read_text(&raw) else {
        return;
    };
    let stripped = jsonc::strip(&text);
    let object = jsonc::object(&text);
    if let Ok(document) = document_kept(&text) {
        require!(stripped == text, "the stripper changed JSON: {text:?}");
        let expected = matches!(document, Node::Object(_)).then_some(document);
        // `Node::Float(NaN)` is not equal to itself, so the two documents
        // are compared as spelled.
        require!(
            format!("{object:?}") == format!("{expected:?}"),
            "JSON read as JSONC is another document"
        );
    }
    if let Some(found) = &object {
        require!(
            matches!(found, Node::Object(_)),
            "a tsconfig read as no object"
        );
    }
});
