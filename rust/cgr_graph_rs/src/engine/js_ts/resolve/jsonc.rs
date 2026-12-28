//! `strip_jsonc` (`codebase_rag/utils/json_io.py`): the JSON text a
//! tsconfig's JSONC holds, its comments and trailing commas dropped outside
//! strings, read a code point at a time as Python reads a str.
//!
//! A line comment ends before its line feed, which it keeps; a block
//! comment becomes one space, so it still parts the tokens around it; one
//! never closed runs to the end. A comma is dropped when only whitespace
//! (Python's `str.isspace()`) and comments stand between it and the `}` or
//! `]` after it. A string runs to its closing quote, an escaped quote not
//! closing it, or to the end.

use super::value::parse;
use crate::engine::ignore::python_str::is_space;
use crate::engine::state::json::Node;

const QUOTE: char = '"';
const BACKSLASH: char = '\\';
const LINE_FEED: char = '\n';
const COMMA: char = ',';
const CLOSERS: [char; 2] = ['}', ']'];
const LINE_COMMENT: [char; 2] = ['/', '/'];
const BLOCK_COMMENT: [char; 2] = ['/', '*'];
const BLOCK_END: [char; 2] = ['*', '/'];
/// What a block comment leaves in its place.
const BLOCK_FILLER: char = ' ';

/// `_load_jsonc` on a file's text: the object it holds, read as JSON, else
/// with its comments and trailing commas stripped; None for text that is
/// neither, or JSON that is no object.
pub fn object(text: &str) -> Option<Node> {
    let document = parse(text).or_else(|| parse(&strip(text)))?;
    matches!(document, Node::Object(_)).then_some(document)
}

/// `strip_jsonc(text)`.
pub fn strip(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    // Where the comma that may yet be dropped sits in `out`.
    let mut comma: Option<usize> = None;
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == QUOTE {
            let end = string_end(&chars, i);
            out.extend(&chars[i..end.min(n)]);
            comma = None;
            i = end;
            continue;
        }
        if let Some((past, filler)) = comment_at(&chars, i) {
            out.extend(filler);
            i = past;
            continue;
        }
        if CLOSERS.contains(&c) {
            if let Some(at) = comma {
                out.remove(at);
            }
        }
        if c == COMMA {
            comma = Some(out.len());
        } else if !is_space(c) {
            comma = None;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// `_string_end`: just past the string opening at `chars[i]`, past the end
/// when it is never closed.
fn string_end(chars: &[char], i: usize) -> usize {
    let mut j = i + 1;
    while j < chars.len() && chars[j] != QUOTE {
        j += if chars[j] == BACKSLASH { 2 } else { 1 };
    }
    j + 1
}

/// `_comment_at`: where the comment starting at `chars[i]` ends and what
/// it leaves in its place, or None for no comment.
fn comment_at(chars: &[char], i: usize) -> Option<(usize, Option<char>)> {
    let rest = &chars[i..];
    if rest.starts_with(&LINE_COMMENT) {
        let end = rest
            .iter()
            .position(|&c| c == LINE_FEED)
            .map_or(chars.len(), |at| i + at);
        return Some((end, None));
    }
    if rest.starts_with(&BLOCK_COMMENT) {
        let end = chars[i + 2..]
            .windows(2)
            .position(|pair| pair == BLOCK_END)
            .map_or(chars.len(), |at| i + 2 + at + 2);
        return Some((end, Some(BLOCK_FILLER)));
    }
    None
}

/// The text `Path.read_text(encoding="utf-8-sig")` gives for `bytes`: one
/// leading byte-order mark dropped, UTF-8 decoded strictly, and each `\r\n`
/// and lone `\r` read as `\n` (universal newlines); None where Python's
/// decoding raises.
pub fn read_text(bytes: &[u8]) -> Option<String> {
    const BOM: &[u8] = b"\xEF\xBB\xBF";
    let bytes = bytes.strip_prefix(BOM).unwrap_or(bytes);
    let text = std::str::from_utf8(bytes).ok()?;
    if !text.contains('\r') {
        return Some(text.to_owned());
    }
    Some(text.replace("\r\n", "\n").replace('\r', "\n"))
}
