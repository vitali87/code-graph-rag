//! The Python module a Jupyter notebook's code cells make when run top to
//! bottom (`codebase_rag/parsers/notebook.py`), which the engine then reads
//! as any file.
//!
//! Each code line stands on the line of the `.ipynb` its JSON string is
//! written on and every other line is blank, so a definition's line is the
//! notebook's. A cell stored as one string puts all its lines on one: each
//! then moves down past the one before. IPython's own syntax is blanked out
//! where a statement starts, and only there: within a string, brackets or
//! after a backslash the same text is Python.
//!
//! Only the cells' sources and the kernel's language are decoded. The rest,
//! a cell's images among it, is skipped token by token.

use std::borrow::Cow;

use crate::engine::ignore::{holds_stand_in, python_str::is_space};
use crate::engine::state::json::{document_kept, Node};

const BOM: &[u8] = b"\xef\xbb\xbf";
/// The one nbformat version the reader lays out, as its JSON text
/// (`cs.NB_FORMAT_VERSION`).
const VERSION: &[u8] = b"4";
/// The cells that hold code (`cs.NB_CELL_TYPE_CODE`).
const CODE: &str = "code";
/// The kernel languages whose cells are Python (`cs.NB_PYTHON_LANGUAGES`).
const PYTHON_KERNELS: [&str; 6] = [
    "python", "python2", "python3", "ipython", "ipython2", "ipython3",
];
/// The cell magics that run their body as Python in the notebook's own kernel
/// (`cs.NB_PYTHON_BODY_CELL_MAGICS`).
const PYTHON_BODY_MAGICS: [&str; 7] = [
    "time", "timeit", "capture", "prun", "debug", "python", "python3",
];
/// What a line of IPython's own syntax is read as.
const BLANKED: &str = "pass";
/// What Python's `encode` writes for a lone surrogate (`errors="replace"`).
const REPLACED: char = '?';

const QUOTE: u8 = b'"';

/// Why a notebook has no Python source (`cs.NotebookSkip`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Skipped {
    /// It does not read as an nbformat 4 notebook.
    Malformed,
    /// Its kernel's language is this one.
    NotPython(String),
}

/// A line of a cell, or a string of its source, and the line of the notebook
/// it starts on.
struct Fragment {
    line: usize,
    text: String,
}

/// A forward-only reader over the JSON's bytes. Every step moves on or gives
/// None, which makes the notebook malformed.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
    line: usize,
    counted: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Cursor {
            data,
            at: if data.starts_with(BOM) { BOM.len() } else { 0 },
            line: 1,
            counted: 0,
        }
    }

    /// The next byte that is no JSON whitespace, which it moves to.
    fn peek(&mut self) -> Option<u8> {
        let rest = &self.data[self.at..];
        let blank = |byte: &&u8| matches!(byte, b' ' | b'\t' | b'\r' | b'\n');
        self.at += rest.iter().take_while(blank).count();
        self.data.get(self.at).copied()
    }

    fn expect(&mut self, byte: u8) -> Option<()> {
        (self.peek()? == byte).then(|| self.at += 1)
    }

    /// The line from 1 the reader is at. Asked in the file's order only, so
    /// counting on from the last answer keeps the read linear.
    fn line(&mut self) -> usize {
        let passed = &self.data[self.counted..self.at];
        self.line += passed.iter().filter(|byte| **byte == b'\n').count();
        self.counted = self.at;
        self.line
    }

    /// The string here, decoded as `json.loads` decodes it: a lone surrogate
    /// is its stand-in (`ignore::string_from_code_points`).
    fn string(&mut self) -> Option<String> {
        if self.peek()? != QUOTE {
            return None;
        }
        let start = self.at;
        self.skip_string()?;
        let text = String::from_utf8_lossy(&self.data[start..self.at]);
        match document_kept(&text) {
            Ok(Node::Str(text)) => text,
            _ => None,
        }
    }

    /// Past the string that opens here: on to the first quote with an even
    /// number of backslashes before it.
    fn skip_string(&mut self) -> Option<()> {
        let mut end = self.at + 1;
        loop {
            end += self.data[end..].iter().position(|byte| *byte == QUOTE)?;
            let before = self.data[..end].iter().rev();
            let escapes = before.take_while(|byte| **byte == b'\\').count();
            end += 1;
            if escapes % 2 == 0 {
                self.at = end;
                return Some(());
            }
        }
    }

    /// The JSON text of the number, `true`, `false` or `null` here.
    fn scalar(&mut self) -> Option<&'a [u8]> {
        self.peek();
        let rest = &self.data[self.at..];
        let words: [&[u8]; 3] = [b"true", b"false", b"null"];
        let length = number(rest).or_else(|| {
            let word = words.iter().find(|word| rest.starts_with(word));
            word.map(|word| word.len())
        })?;
        self.at += length;
        Some(&rest[..length])
    }

    fn skip(&mut self) -> Option<()> {
        match self.peek() {
            Some(QUOTE) => self.string().map(|_| ()),
            Some(b'{' | b'[') => self.skip_container(),
            _ => self.scalar().map(|_| ()),
        }
    }

    /// Past the object or array that opens here. Which bracket closes which
    /// is not asked, as Python does not.
    fn skip_container(&mut self) -> Option<()> {
        let mut depth = 0usize;
        loop {
            let structural = |byte: &u8| matches!(byte, b'"' | b'[' | b']' | b'{' | b'}');
            self.at += self.data[self.at..].iter().position(structural)?;
            match self.data[self.at] {
                QUOTE => {
                    self.skip_string()?;
                    continue;
                }
                b'{' | b'[' => depth += 1,
                _ => depth -= 1,
            }
            self.at += 1;
            if depth == 0 {
                return Some(());
            }
        }
    }

    /// The object here: `read` takes each key, and reads or skips its value.
    fn object(&mut self, mut read: impl FnMut(&mut Self, &str) -> Option<()>) -> Option<()> {
        self.expect(b'{')?;
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Some(());
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            read(self, &key)?;
            if self.peek() != Some(b',') {
                return self.expect(b'}');
            }
            self.at += 1;
        }
    }

    /// The array here: `read` reads or skips each element.
    fn array(&mut self, mut read: impl FnMut(&mut Self) -> Option<()>) -> Option<()> {
        self.expect(b'[')?;
        if self.peek() == Some(b']') {
            self.at += 1;
            return Some(());
        }
        loop {
            read(self)?;
            if self.peek() != Some(b',') {
                return self.expect(b']');
            }
            self.at += 1;
        }
    }

    /// The object's member `wanted` where it is a string, the last one of
    /// that name; None for anything that is no object.
    fn string_member(&mut self, wanted: &str) -> Option<Option<String>> {
        let mut found = None;
        if self.peek() != Some(b'{') {
            self.skip()?;
            return Some(found);
        }
        self.object(|cursor, key| {
            if key == wanted && cursor.peek() == Some(QUOTE) {
                found = Some(cursor.string()?);
                return Some(());
            }
            cursor.skip()
        })?;
        Some(found)
    }
}

/// How long the JSON number `text` starts with is, if it starts with one.
fn number(text: &[u8]) -> Option<usize> {
    let digits = |at: usize| {
        let rest = text.get(at..).unwrap_or_default();
        rest.iter().take_while(|byte| byte.is_ascii_digit()).count()
    };
    let signed = usize::from(text.first() == Some(&b'-'));
    let mut end = match text.get(signed)? {
        b'0' => signed + 1,
        b'1'..=b'9' => signed + digits(signed),
        _ => return None,
    };
    if text.get(end) == Some(&b'.') && digits(end + 1) > 0 {
        end += 1 + digits(end + 1);
    }
    if matches!(text.get(end), Some(b'e' | b'E')) {
        let sign = usize::from(matches!(text.get(end + 1), Some(b'+' | b'-')));
        if digits(end + 1 + sign) > 0 {
            end += 1 + sign + digits(end + 1 + sign);
        }
    }
    Some(end)
}

/// What of the document is read: each code cell's source, None where it has
/// no `cells`, and the kernel's language.
type Document = (Option<Vec<Vec<Fragment>>>, Option<String>);

fn document(cursor: &mut Cursor<'_>) -> Option<Document> {
    let mut cells = None;
    let mut language = None;
    let mut version = None;
    cursor.object(|cursor, key| {
        match key {
            "cells" => {
                let mut code = Vec::new();
                cursor.array(|cursor| {
                    code.extend(cell(cursor)?);
                    Some(())
                })?;
                cells = Some(code);
            }
            "metadata" => language = kernel_language(cursor)?,
            "nbformat" => version = Some(cursor.scalar()?),
            _ => cursor.skip()?,
        }
        Some(())
    })?;
    // One document and nothing after it: more text means the file is not the
    // notebook its first object describes.
    (version == Some(VERSION) && cursor.peek().is_none()).then_some((cells, language))
}

/// The language the kernel reported, else the one the notebook was made for.
fn kernel_language(cursor: &mut Cursor<'_>) -> Option<Option<String>> {
    let mut reported = None;
    let mut declared = None;
    if cursor.peek() != Some(b'{') {
        cursor.skip()?;
        return Some(None);
    }
    cursor.object(|cursor, key| {
        match key {
            "language_info" => reported = cursor.string_member("name")?,
            "kernelspec" => declared = cursor.string_member("language")?,
            _ => cursor.skip()?,
        }
        Some(())
    })?;
    Some(
        reported
            .filter(|language: &String| !language.is_empty())
            .or(declared),
    )
}

/// The source of the cell here; an inner None for one that holds no code.
fn cell(cursor: &mut Cursor<'_>) -> Option<Option<Vec<Fragment>>> {
    if cursor.peek() != Some(b'{') {
        cursor.skip()?;
        return Some(None);
    }
    let mut kind: Option<String> = None;
    let mut fragments = Vec::new();
    cursor.object(|cursor, key| {
        if key == "cell_type" && cursor.peek() == Some(QUOTE) {
            kind = Some(cursor.string()?);
        } else if key == "source" && kind.as_deref().is_none_or(|kind| kind == CODE) {
            // The type stands before the source but where another tool wrote
            // the notebook, so a text cell's is seldom decoded.
            fragments = source(cursor)?;
        } else {
            cursor.skip()?;
        }
        Some(())
    })?;
    Some((kind.as_deref() == Some(CODE)).then_some(fragments))
}

/// A cell's source: one string, or an array of them.
fn source(cursor: &mut Cursor<'_>) -> Option<Vec<Fragment>> {
    let fragment = |cursor: &mut Cursor<'_>| {
        cursor.peek();
        let line = cursor.line();
        let text = cursor.string()?;
        Some(Fragment { line, text })
    };
    if cursor.peek() == Some(QUOTE) {
        return Some(vec![fragment(cursor)?]);
    }
    let mut fragments = Vec::new();
    cursor.array(|cursor| {
        fragments.push(fragment(cursor)?);
        Some(())
    })?;
    Some(fragments)
}

/// The cell's lines as written, each on the line its text starts on.
fn lines_of(fragments: &[Fragment]) -> Vec<Fragment> {
    let mut text = String::new();
    let mut starts = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        starts.push(text.len());
        text.push_str(&fragment.text);
    }
    let mut lines = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let rest = &text[at..];
        let end = rest.find(['\r', '\n']).unwrap_or(rest.len());
        let ending = if rest[end..].starts_with("\r\n") {
            2
        } else {
            1
        };
        let holder = starts.partition_point(|start| *start <= at) - 1;
        lines.push(Fragment {
            line: fragments[holder].line,
            text: rest[..end].to_owned(),
        });
        at += end + ending;
    }
    lines
}

/// Whether a character is one `\w` matches in a Python str.
type IsWord<'w> = &'w dyn Fn(char) -> bool;

/// IPython's own syntax where a statement starts: a magic, a shell escape or
/// a question about a name, or an assignment from one of the first two.
fn is_magic(line: &str, is_word: IsWord<'_>) -> bool {
    let named = |text: &str| {
        let name = text.strip_prefix('%').and_then(|rest| rest.chars().next());
        name.is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
    };
    let runs = |text: &str| text.starts_with('!') && !text.starts_with("!=");
    let line = line.trim_start_matches(is_space);
    if named(line) || line.strip_prefix('%').is_some_and(named) {
        return true;
    }
    if runs(line) || line.starts_with('?') {
        return true;
    }
    let Some((target, value)) = line.split_once('=') else {
        return false;
    };
    let value = value.trim_start_matches(is_space);
    let assigned = |held: char| matches!(held, '.' | '[' | ']' | ',' | ' ') || is_word(held);
    (named(value) || runs(value)) && !target.is_empty() && target.chars().all(assigned)
}

/// The name of the cell magic (`%%bash`) `line` starts with.
fn cell_magic<'l>(line: &'l str, is_word: IsWord<'_>) -> Option<&'l str> {
    let name = line.trim_start_matches(is_space).strip_prefix("%%")?;
    let first = name.chars().next()?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return None;
    }
    let end = name.find(|held| !is_word(held)).unwrap_or(name.len());
    Some(&name[..end])
}

/// What the cell's lines so far leave open, as Python reads them.
#[derive(Default)]
struct Open {
    /// What ends the string that is open: one quote, or three.
    string: Option<&'static str>,
    depth: usize,
    backslash: bool,
}

impl Open {
    fn at_statement_start(&self) -> bool {
        self.string.is_none() && self.depth == 0 && !self.backslash
    }

    fn advance(&mut self, line: &str) {
        if self.ends_in_comment(line) {
            self.backslash = false;
            return;
        }
        let continued = line.ends_with('\\');
        // A one-quote string ends with its line unless a backslash carries it.
        if self.string.is_some_and(|end| end.len() == 1) && !continued {
            self.string = None;
        }
        self.backslash = continued && self.string.is_none();
    }

    /// Follow the line's strings and brackets up to its end or its comment.
    fn ends_in_comment(&mut self, line: &str) -> bool {
        // No byte of a longer character is one of those asked about.
        let bytes = line.as_bytes();
        let mut at = 0;
        while let Some(byte) = bytes.get(at) {
            if let Some(end) = self.string {
                if *byte == b'\\' {
                    at += 2;
                } else if bytes[at..].starts_with(end.as_bytes()) {
                    self.string = None;
                    at += end.len();
                } else {
                    at += 1;
                }
                continue;
            }
            match byte {
                b'#' => return true,
                b'\'' | b'"' => {
                    let (one, three) = if *byte == b'"' {
                        ("\"", "\"\"\"")
                    } else {
                        ("'", "'''")
                    };
                    let triple = bytes[at..].starts_with(three.as_bytes());
                    let opened = if triple { three } else { one };
                    self.string = Some(opened);
                    at += opened.len();
                    continue;
                }
                b'(' | b'[' | b'{' => self.depth += 1,
                b')' | b']' | b'}' => self.depth = self.depth.saturating_sub(1),
                _ => {}
            }
            at += 1;
        }
        false
    }
}

/// The cell's lines with IPython's own syntax blanked out; none for a cell
/// that is not Python.
fn python_lines(fragments: &[Fragment], is_word: IsWord<'_>) -> Vec<Fragment> {
    let mut lines = lines_of(fragments);
    let written = lines.iter().find(|line| !is_blank(&line.text));
    let magic = written.and_then(|line| cell_magic(&line.text, is_word));
    if magic.is_some_and(|magic| !PYTHON_BODY_MAGICS.contains(&magic)) {
        return Vec::new();
    }
    let mut open = Open::default();
    for line in &mut lines {
        if open.at_statement_start() && is_magic(&line.text, is_word) {
            let code = line.text.trim_start_matches(is_space).len();
            line.text.truncate(line.text.len() - code);
            line.text.push_str(BLANKED);
        } else {
            open.advance(&line.text);
        }
    }
    lines
}

fn is_blank(text: &str) -> bool {
    text.chars().all(is_space)
}

/// The cells one after the other, each line on its own line of the notebook.
fn lay_out(cells: &[Vec<Fragment>], is_word: IsWord<'_>) -> Vec<u8> {
    let mut laid_out = String::new();
    let mut lines = 0;
    for cell in cells {
        let code = python_lines(cell, is_word);
        if code.iter().all(|line| is_blank(&line.text)) {
            continue;
        }
        for Fragment { line, text } in code {
            // Never above the line before: the lines of one string cannot
            // share the line it is on.
            for _ in lines + 1..line {
                laid_out.push('\n');
            }
            lines = line.max(lines + 1);
            laid_out.push_str(&encodable(&text));
            laid_out.push('\n');
        }
    }
    laid_out.into_bytes()
}

/// `text` with what UTF-8 has no bytes for replaced, as Python's `encode`
/// replaces it.
fn encodable(text: &str) -> Cow<'_, str> {
    if !holds_stand_in(text) {
        return Cow::Borrowed(text);
    }
    let replaced = |held: char| {
        let mut buffer = [0; 4];
        let lone = holds_stand_in(held.encode_utf8(&mut buffer));
        if lone {
            REPLACED
        } else {
            held
        }
    };
    Cow::Owned(text.chars().map(replaced).collect())
}

/// `read_notebook`: the Python source of the notebook `data`, or why there is
/// none. `is_word` says whether `\w` matches a character that is not ASCII.
pub fn read(data: &[u8], is_word: IsWord<'_>) -> Result<Vec<u8>, Skipped> {
    let document = document(&mut Cursor::new(data));
    let Some((Some(cells), language)) = document else {
        return Err(Skipped::Malformed);
    };
    if let Some(language) = language {
        let named = language.trim_matches(is_space).to_lowercase();
        if !PYTHON_KERNELS.contains(&named.as_str()) {
            return Err(Skipped::NotPython(language));
        }
    }
    let is_word = |held: char| {
        if held.is_ascii() {
            held.is_ascii_alphanumeric() || held == '_'
        } else {
            is_word(held)
        }
    };
    Ok(lay_out(&cells, &is_word))
}

#[cfg(test)]
mod tests;
