//! The reader of a Python source's declaration, and its codecs' tables.
//! `codebase_rag/tests/test_python_source_decoding.py` holds both to
//! Python's own.

use super::{coding_cookie, python_source, PythonSource, UTF8_CODECS};
use crate::formats::charsets::{ASK_PYTHON, NAMES};
use crate::formats::codecs::single_byte_codec;

fn text(source: &[u8]) -> Option<String> {
    match python_source(source) {
        PythonSource::Decoded(text) => Some(String::from_utf8(text).unwrap()),
        PythonSource::AsItIs | PythonSource::AskPython => None,
    }
}

#[test]
fn a_declaration_is_on_line_one_or_under_a_comment() {
    let latin = Some("latin-1");
    assert_eq!(coding_cookie(b"# -*- coding: latin-1 -*-\n"), latin);
    assert_eq!(coding_cookie(b"#!/bin/py\r# coding=latin-1"), latin);
    assert_eq!(
        coding_cookie(b" \t\x0c\r\n\x0c # coding:\tlatin-1\n"),
        latin
    );
    // The first `coding` names nothing, the second does.
    assert_eq!(coding_cookie(b"# coding: ! coding:latin-1\n"), latin);
    assert_eq!(coding_cookie(b"# coding: \n"), None);
    assert_eq!(coding_cookie(b"# coding :latin-1\n"), None);
    assert_eq!(coding_cookie(b"x = 1  # coding: latin-1\n"), None);
    assert_eq!(coding_cookie(b"x = 1\n# coding: latin-1\n"), None);
    assert_eq!(coding_cookie(b"\n\n# coding: latin-1\n"), None);
    assert_eq!(coding_cookie(b""), None);
}

#[test]
fn a_file_in_a_single_byte_codec_is_decoded() {
    assert_eq!(
        text(b"# coding: latin-1\ndef caf\xe9(): pass\n").as_deref(),
        Some("# coding: latin-1\ndef caf\u{e9}(): pass\n")
    );
    assert_eq!(
        text(b"# coding: Windows_1251\n\xef = 1\n").as_deref(),
        Some("# coding: Windows_1251\n\u{43f} = 1\n")
    );
    assert_eq!(
        text(b"# coding: ISO-8859-1-unix\n\xa4\n").as_deref(),
        Some("# coding: ISO-8859-1-unix\n\u{a4}\n")
    );
}

#[test]
fn a_utf_8_file_is_read_as_it_is() {
    for source in [
        &b"x = 1\n"[..],
        b"x = '\xff'\n",
        b"# coding: utf-8\nx = '\xff'\n",
        b"# coding: UTF_8-unix\n",
        b"# coding: u8\n",
        b"\xef\xbb\xbfx = 1\n",
        b"\xef\xbb\xbf# coding: utf8\n",
    ] {
        assert_eq!(python_source(source), PythonSource::AsItIs, "{source:?}");
    }
}

#[test]
fn python_reads_what_the_tables_do_not() {
    for source in [
        // A mark beside another encoding, which is warned about.
        &b"\xef\xbb\xbf# coding: latin-1\n"[..],
        // No such codec, one that is no text encoding, one that reads ASCII
        // otherwise.
        b"# coding: no-such-codec\n",
        b"# coding: base64\n",
        b"# coding: utf-16\n",
        // Characters of several bytes, and escapes.
        b"# coding: shift_jis\n",
        b"# coding: iso2022_jp\n",
        b"# coding: unicode_escape\n",
        // Bytes the codec has no character for.
        b"# coding: ascii\nx = '\xe9'\n",
        b"# coding: cp1252\nx = '\x81'\n",
    ] {
        assert_eq!(python_source(source), PythonSource::AskPython, "{source:?}");
    }
}

#[test]
fn the_names_are_found_by_a_binary_search() {
    assert!(NAMES.windows(2).all(|pair| pair[0].0 < pair[1].0));
    assert!(ASK_PYTHON.is_sorted());
    assert!(UTF8_CODECS.is_sorted());
    for name in UTF8_CODECS {
        assert!(single_byte_codec(name).is_none(), "{name}");
    }
}
