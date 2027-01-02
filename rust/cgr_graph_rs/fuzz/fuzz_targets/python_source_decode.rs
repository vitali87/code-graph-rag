// SPDX-License-Identifier: MIT
//! Fuzz target: what the engine reads of a Python source that declares its
//! encoding (`engine::read::python_source`, PEP 263) on any bytes.
//!
//! A panic is a bug. A decoded source declared an encoding and has no UTF-8
//! mark; it is UTF-8 with one character for each byte, an ASCII byte its
//! own, so every line keeps its place and the text declares what the bytes
//! did. The declaration is the one Python finds after it has made every line
//! end a newline. The input is up to 4,096 bytes, raw or a run of the
//! fragments a declaration is made of.
#![no_main]

use cgr_graph_rs::engine::read::{coding_cookie, python_source, PythonSource};
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_BYTES: usize = 4096;
const MAX_FRAGMENTS: usize = 64;
const MARK: &[u8] = b"\xef\xbb\xbf";
const FRAGMENTS: &[&[u8]] = &[
    b"#",
    b"# ",
    b"coding",
    b"coding:",
    b"coding=",
    b"# coding: ",
    b"# -*- coding: ",
    b" -*-",
    b":",
    b"=",
    b" ",
    b"\t",
    b"\x0c",
    b"\n",
    b"\r",
    b"\r\n",
    b"-",
    b"_",
    b".",
    b"-unix",
    b"utf-8",
    b"utf8",
    b"latin-1",
    b"iso-8859-1",
    b"iso-latin-1",
    b"cp1252",
    b"windows-1251",
    b"koi8-r",
    b"ascii",
    b"shift_jis",
    b"utf-16",
    b"unicode_escape",
    MARK,
    b"\x81",
    b"\xe9",
    b"\xff",
    b"\0",
    b"x = 1",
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
        let fragment: &&[u8] = input.pick(FRAGMENTS);
        out.extend_from_slice(fragment);
    }
    out
}

/// `source` with every line end a newline, as Python's reader makes it.
fn with_newlines(source: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(source.len());
    let mut rest = source.iter().copied().peekable();
    while let Some(byte) = rest.next() {
        if byte == b'\r' {
            rest.next_if_eq(&b'\n');
            out.push(b'\n');
        } else {
            out.push(byte);
        }
    }
    out
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let source = bytes(&mut input);
    let cookie = coding_cookie(&source);
    let normalized = with_newlines(&source);
    require!(
        coding_cookie(&normalized) == cookie,
        "another declaration once the line ends are newlines"
    );
    let PythonSource::Decoded(decoded) = python_source(&source) else {
        return;
    };
    require!(cookie.is_some(), "decoded without a declaration");
    require!(!source.starts_with(MARK), "decoded in spite of a mark");
    let text = std::str::from_utf8(&decoded).expect("a decoded source is UTF-8");
    require!(
        text.chars().count() == source.len(),
        "a byte is not one character"
    );
    require!(
        text.chars()
            .zip(&source)
            .all(|(read, byte)| !byte.is_ascii() || read == char::from(*byte)),
        "an ASCII byte is read as another character"
    );
    require!(
        coding_cookie(&decoded) == cookie,
        "the text declares another encoding"
    );
});
