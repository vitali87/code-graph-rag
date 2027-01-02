//! How the engine reads a source, whatever its language: from the disk, and
//! from its bytes to the UTF-8 the grammars read
//! (`codebase_rag/utils/source_encoding.py`).
//!
//! A Python file may declare its encoding (PEP 263, #2445). `python_source`
//! decodes one in a codec that reads a byte by itself, from the tables
//! generated from Python's own (`formats::charsets`). Any other codec, a
//! file its codec cannot decode, and every declaration Python's reader warns
//! about it leaves to that reader, so the two never differ: Python's Shift
//! JIS, EUC-JP, GBK, GB18030, Big5 and EUC-KR each read some bytes otherwise
//! than the WHATWG's, which is what a Rust crate for them would decode by.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::formats::codecs::{python_codec_name, single_byte_codec};

#[cfg(test)]
mod tests;

/// The bytes a run itself read of the files it re-parses, by their path from
/// the root: the engine reads these in the disk's place, so what it finds in
/// a file is what the run hashed, however soon the file is edited again.
pub type Sources = HashMap<String, HeldBytes>;

/// Bytes another owner holds, Python's own among them.
pub type HeldBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// `path` as pathlib spells it: its `.` parts, doubled separators and a
/// trailing separator dropped, so `x.go/` names the file `x.go`, as
/// `Path("x.go/")` does.
pub(crate) fn normalized(path: &Path) -> PathBuf {
    path.components().collect()
}

/// `root / rel_path` as pathlib joins them (`normalized`).
pub(crate) fn joined(root: &Path, rel_path: &str) -> PathBuf {
    root.join(normalized(Path::new(rel_path)))
}

/// `path` opened for reading, never blocking: a pipe with no writer opens at
/// once on Unix, and so is told apart from a file instead of waiting.
fn open_without_blocking(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    options.open(path)
}

/// The first `limit` bytes of the regular file at `path` (a link followed),
/// as Python's `open(path, "rb").read(limit)` gives them; None where that
/// raises OSError, and for a folder, which Python cannot open either. A
/// pipe, socket or device reads as None too, where Python's read would wait
/// for a writer or read the device: the walk never yields one as a file,
/// so no index depends on the difference.
pub(crate) fn read_head(path: &Path, limit: usize) -> Option<Vec<u8>> {
    let file = open_as_file(path)?;
    // `read_to_end` reads again where a read was interrupted, as Python's
    // buffered read does.
    let mut head = Vec::new();
    file.take(limit as u64).read_to_end(&mut head).ok()?;
    Some(head)
}

/// `path` opened as `read_head` opens it, None where it would read None
/// before reading a byte.
pub(crate) fn open_as_file(path: &Path) -> Option<File> {
    let file = open_without_blocking(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

/// The byte-order marks of the wide encodings, longest first (the UTF-32
/// LE mark begins with the UTF-16 LE one), each with its byte order and
/// code unit size (`_WIDE_BOMS`).
const WIDE_MARKS: [(&[u8], bool, usize); 4] = [
    (b"\xff\xfe\x00\x00", true, 4),
    (b"\x00\x00\xfe\xff", false, 4),
    (b"\xff\xfe", true, 2),
    (b"\xfe\xff", false, 2),
];

/// A UTF-16 or UTF-32 source marked by its BOM, as the UTF-8 the grammar
/// reads (`grammar_bytes`, #3153); None for any other source, or one that
/// does not decode, which is parsed as it is.
pub(crate) fn wide_source(source: &[u8]) -> Option<Vec<u8>> {
    let &(mark, little, size) = WIDE_MARKS
        .iter()
        .find(|(mark, ..)| source.starts_with(mark))?;
    let units = &source[mark.len()..];
    if !units.len().is_multiple_of(size) {
        return None;
    }
    let unit = |bytes: &[u8]| -> u32 {
        let fold = |value: u32, byte: &u8| (value << 8) | u32::from(*byte);
        if little {
            bytes.iter().rev().fold(0, fold)
        } else {
            bytes.iter().fold(0, fold)
        }
    };
    let text: String = if size == 2 {
        let code_units = units.chunks(2).map(|pair| unit(pair) as u16);
        char::decode_utf16(code_units)
            .collect::<Result<_, _>>()
            .ok()?
    } else {
        units
            .chunks(4)
            .map(|quad| char::from_u32(unit(quad)))
            .collect::<Option<_>>()?
    };
    Some(text.into_bytes())
}

/// The whole regular file at `path`, as `read_head` reads a head.
pub(crate) fn read_whole(path: &Path) -> Option<Vec<u8>> {
    read_head(path, usize::MAX)
}

/// The mark a UTF-8 file may begin with.
const UTF8_MARK: &[u8] = b"\xef\xbb\xbf";

/// Python's normalised names for UTF-8 (`cs.UTF8_CODEC_NAMES` and their
/// aliases), sorted.
const UTF8_CODECS: [&str; 8] = [
    "cp65001",
    "u8",
    "utf",
    "utf8",
    "utf8_ucs2",
    "utf8_ucs4",
    "utf_8",
    "utf_8_sig",
];

/// As many bytes of a declared name as CPython compares to the spellings it
/// knows (`get_normal_name` in its tokenizer).
const COMPARED_COOKIE_BYTES: usize = 12;

/// How a Python source is handed to the grammar (`python_source`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PythonSource {
    /// As it is: it declares no encoding, or UTF-8.
    AsItIs,
    /// Decoded from the encoding it declares, as UTF-8.
    Decoded(Vec<u8>),
    /// By Python's reader, which has the codec, or a warning to give.
    AskPython,
}

/// What the grammar reads of a Python `source` (`encoded_source`, PEP 263).
pub fn python_source(source: &[u8]) -> PythonSource {
    if let Some(text) = source.strip_prefix(UTF8_MARK) {
        // The mark wins over a declaration that says otherwise, which
        // Python's reader warns about.
        return match coding_cookie(text) {
            Some(cookie) if !is_utf8(&codec_named(cookie)) => PythonSource::AskPython,
            _ => PythonSource::AsItIs,
        };
    }
    let Some(cookie) = coding_cookie(source) else {
        return PythonSource::AsItIs;
    };
    let codec = codec_named(cookie);
    if is_utf8(&codec) {
        return PythonSource::AsItIs;
    }
    match single_byte_codec(&codec).and_then(|table| decoded(source, table)) {
        Some(text) => PythonSource::Decoded(text.into_bytes()),
        None => PythonSource::AskPython,
    }
}

fn is_utf8(codec: &str) -> bool {
    UTF8_CODECS.binary_search(&codec).is_ok()
}

/// `source` in the codec of `table` (`single_byte_codec`); None where it
/// holds a byte the codec has no character for.
fn decoded(source: &[u8], table: &[u16; 128]) -> Option<String> {
    let mut text = String::with_capacity(source.len() + source.len() / 8);
    for &byte in source {
        if byte.is_ascii() {
            text.push(char::from(byte));
            continue;
        }
        match table[usize::from(byte & 0x7f)] {
            0 => return None,
            unit => text.push(char::from_u32(u32::from(unit))?),
        }
    }
    Some(text)
}

/// The normalised name of the codec a declaration's `cookie` names, with
/// the spellings an editor writes that CPython reads as UTF-8 or Latin-1
/// (`_normalize_python_cookie`): `utf-8-unix`, `latin-1-dos`.
fn codec_named(cookie: &str) -> String {
    const LATIN1: [&str; 3] = ["latin-1", "iso-8859-1", "iso-latin-1"];
    // A cookie is ASCII, so any byte of it is a character of its own.
    let compared = cookie[..cookie.len().min(COMPARED_COOKIE_BYTES)]
        .to_ascii_lowercase()
        .replace('_', "-");
    let spells = |name: &str| {
        compared
            .strip_prefix(name)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
    };
    if spells("utf-8") {
        "utf_8".to_owned()
    } else if LATIN1.into_iter().any(spells) {
        "latin_1".to_owned()
    } else {
        python_codec_name(cookie)
    }
}

/// The encoding a PEP 263 declaration names, as the file spells it: on its
/// first line, or on its second under a first that holds no code
/// (`_coding_cookie`).
pub fn coding_cookie(source: &[u8]) -> Option<&str> {
    let (first, rest) = line(source);
    if let Some(cookie) = declared_on(first) {
        return Some(cookie);
    }
    let code = first.iter().find(|byte| !is_blank(**byte));
    if code.is_some_and(|byte| *byte != b'#') {
        return None;
    }
    declared_on(line(rest).0)
}

/// The first line of `source` and what follows its end, which is any of the
/// three Python knows.
fn line(source: &[u8]) -> (&[u8], &[u8]) {
    let Some(end) = source.iter().position(|byte| matches!(byte, b'\n' | b'\r')) else {
        return (source, &[]);
    };
    let next = if source[end..].starts_with(b"\r\n") {
        end + 2
    } else {
        end + 1
    };
    (&source[..end], &source[next..])
}

fn is_blank(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\x0c')
}

/// The name in a line that is a comment and declares an encoding
/// (`cs.PY_CODING_COOKIE_PATTERN`): the first `coding`, `:` or `=`, blanks
/// and at least one character of a name.
fn declared_on(line: &[u8]) -> Option<&str> {
    const WORD: &[u8] = b"coding";
    let start = line.iter().position(|byte| !is_blank(*byte))?;
    let comment = line[start..].strip_prefix(b"#")?;
    comment
        .windows(WORD.len())
        .enumerate()
        .filter(|(_, window)| *window == WORD)
        .find_map(|(at, _)| {
            let after = &comment[at + WORD.len()..];
            let after = after
                .strip_prefix(b":")
                .or_else(|| after.strip_prefix(b"="))?;
            let blanks = after
                .iter()
                .take_while(|byte| matches!(byte, b' ' | b'\t'))
                .count();
            let name = &after[blanks..];
            let end = name
                .iter()
                .position(|byte| !is_name_byte(*byte))
                .unwrap_or(name.len());
            (end > 0)
                .then(|| std::str::from_utf8(&name[..end]).ok())
                .flatten()
        })
}

fn is_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
}
