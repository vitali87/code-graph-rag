// SPDX-License-Identifier: MIT
//! Fuzz target: the Python module a notebook's code cells make
//! (`engine::py::notebook::read`) on any bytes, on a run of JSON's pieces, and
//! on a notebook written as Jupyter writes one.
//!
//! A panic is a bug. What is read is UTF-8 whose every line ends with a
//! newline. Of a notebook as Jupyter writes one, each line of code stands on
//! the line of the file its string is on, as written or blanked to `pass`.
//! The input is up to 4,096 bytes, or 64 of the pieces.
#![no_main]

use cgr_graph_rs::engine::py::notebook::read;
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_BYTES: usize = 4096;
const MAX_PIECES: usize = 64;
const MAX_CELLS: usize = 6;
const MAX_LINES: usize = 12;

/// What a notebook's JSON is made of.
const PIECES: &[&[u8]] = &[
    b"{\"cells\": [",
    b"{\"cell_type\": \"code\", \"source\": ",
    b"{\"cell_type\": \"markdown\", \"source\": ",
    b"\"source\": ",
    b"\"metadata\": {\"language_info\": {\"name\": ",
    b"\"metadata\": {\"kernelspec\": {\"language\": ",
    b"\"python\"",
    b"\"R\"",
    b"], \"metadata\": {}, \"nbformat\": 4}",
    b"\"nbformat\": 4",
    b"{",
    b"}",
    b"[",
    b"]",
    b",",
    b":",
    b"\"",
    b"\\",
    b"\\\\",
    b"\\n",
    b"\\r\\n",
    b"\\u00e9",
    b"\\ud83d\\ude00",
    b"\\ud800",
    b"\\u12",
    b"\"%time f()\\n\"",
    b"\"%%bash\\n\"",
    b"\"a = !ls\\n\"",
    b"\"s = '''\\n\"",
    b"\n",
    b" ",
    b"null",
    b"-1.5e+3",
    b"\xef\xbb\xbf",
    b"\xff",
];

/// Lines of cells, none with a line end or anything JSON escapes but a quote
/// and a backslash.
const LINES: &[&str] = &[
    "a = 1",
    "",
    "   ",
    "def f():",
    "    return a",
    "%time f()",
    "  %matplotlib inline",
    "%%time",
    "%%bash",
    "!ls",
    "a = !ls",
    "\u{e9}t\u{e9} = %sx ls",
    "?f",
    "s = \"\"\"",
    "'''",
    "it's",
    "'one \\",
    "b = [",
    ")]}",
    "# it's (",
    "a + \\",
    "\u{1f600}",
    "\u{3000}!ls",
];

fn bytes(input: &mut Input<'_>) -> Vec<u8> {
    if input.bool() {
        return input.bytes(MAX_BYTES).to_vec();
    }
    let mut out = Vec::new();
    for _ in 0..input.below(MAX_PIECES) {
        let piece: &&[u8] = input.pick(PIECES);
        out.extend_from_slice(piece);
    }
    out
}

/// A notebook with a string on a line of its own for each line of its cells,
/// and the line of code on each of its lines.
fn written(input: &mut Input<'_>) -> (String, Vec<&'static str>) {
    let mut text = String::from("{\"cells\": [\n");
    let mut code = vec![""];
    for cell in 0..input.below(MAX_CELLS) {
        if cell > 0 {
            text.push_str(",\n");
        }
        text.push_str("{\"cell_type\": \"code\", \"source\": [\n");
        code.push("");
        for line in 0..=input.below(MAX_LINES) {
            if line > 0 {
                text.push_str(",\n");
            }
            let held = input.pick(LINES);
            let escaped = held.replace('\\', "\\\\").replace('"', "\\\"");
            text.push_str(&format!("\"{escaped}\\n\""));
            code.push(held);
        }
        text.push_str("\n]}");
        code.push("");
    }
    text.push_str("\n], \"nbformat\": 4}");
    (text, code)
}

fn check(data: &[u8]) -> Option<String> {
    let source = read(data, &char::is_alphanumeric).ok()?;
    let source = String::from_utf8(source).expect("a notebook's source is UTF-8");
    require!(
        source.is_empty() || source.ends_with('\n'),
        "the last line has no end"
    );
    require!(!source.contains('\r'), "a carriage return is left");
    Some(source)
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    if input.bool() {
        check(&bytes(&mut input));
        return;
    }
    let (text, code) = written(&mut input);
    let source = check(text.as_bytes()).expect("a notebook as Jupyter writes one");
    for (at, line) in source.lines().enumerate() {
        let held = code.get(at).copied().unwrap_or_default();
        let blanked = line.trim_start() == "pass" && held.starts_with(&line[..line.len() - 4]);
        require!(
            line.is_empty() || line == held || blanked,
            "a line of code stands on another line"
        );
    }
});
