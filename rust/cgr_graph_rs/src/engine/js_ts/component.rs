//! The JS/TS view of a single-file component (`component_source` in
//! `codebase_rag/utils/component_source.py`): a `.vue`, `.svelte` or
//! `.astro` file with its markup and styles blanked, so the scripts and the
//! template's expressions parse as TSX at the bytes and lines they are
//! written at.
//!
//! The view is as long as the file and keeps its line ends. Delimiters
//! around an expression become statement separators, so no generated wrapper
//! shifts a site or is a caller of its own in the graph.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::LazyLock;

use regex::bytes::Regex;

use super::resolve::COMPONENT_EXTENSIONS;

const SPACE: u8 = b' ';
const SEPARATOR: u8 = b';';
/// Before an object, a function or a class: a value only inside an
/// expression, as on its own the first is a block and the others are
/// declarations.
const OPERATOR: u8 = b'!';
const VUE: &str = ".vue";
const SVELTE: &str = ".svelte";
const ASTRO: &str = ".astro";

const COMMENT: &[u8] = b"<!--";
const COMMENT_END: &[u8] = b"-->";
const VUE_OPEN: &[u8] = b"{{";
const VUE_CLOSE: &[u8] = b"}}";
const BLOCK_COMMENT: &[u8] = b"/*";
const BLOCK_END: &[u8] = b"*/";
const LINE_COMMENT: &[u8] = b"//";
const SCRIPT: &[u8] = b"script";
const STYLE: &[u8] = b"style";
const TEMPLATE: &[u8] = b"template";
const SCRIPT_LANGUAGES: [&[u8]; 7] = [
    b"",
    b"js",
    b"javascript",
    b"jsx",
    b"ts",
    b"typescript",
    b"tsx",
];
const SCRIPT_TYPES: [&[u8]; 5] = [
    b"",
    b"module",
    b"text/javascript",
    b"application/javascript",
    b"text/typescript",
];
const VUE_DIRECTIVE_PREFIXES: [&[u8]; 3] = [b":", b"@", b"v-"];
const VUE_FOR: &[u8] = b"v-for";
const VUE_SLOT: &[u8] = b"v-slot";
const SVELTE_EACH: &[u8] = b"#each";
const SVELTE_AWAIT: &[u8] = b"#await";
const SVELTE_BLOCK_MARKERS: &[u8] = b"#:/@";
/// How far back a slash looks for what makes it start a regular expression.
const BEFORE_REGEX_BYTES: usize = 32;

/// A pattern over bytes, `\s` and `\w` ASCII's as a Python bytes pattern's.
/// One led by `\A` is matched where a slice starts.
macro_rules! pattern {
    ($name:ident, $text:expr) => {
        static $name: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(concat!("(?-u)", $text)).expect("a written pattern"));
    };
}

pattern!(MARKER, r"[<{]");
pattern!(TAG, r"\A<(/?)([a-zA-Z][\w.:-]*)");
pattern!(ATTRIBUTE, r#"\A[^\s/>="'{}]+"#);
pattern!(UNQUOTED_VALUE, r"\A[^\s>]+");
pattern!(TOKEN, r#"[{}()\[\]'"`]|//|/\*|/"#);
// A regular expression up to its closing slash; a class may hold a bare one.
pattern!(
    REGEX,
    r"\A/(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\\[\r\n])+/"
);
// A slash after one of these starts a regular expression; after a value it
// divides, and after `<` it closes a tag of the markup in an expression.
pattern!(
    BEFORE_REGEX,
    r"(?:\A|[({\[,;:=!&|?+*%~^-]|=>|\b(?:return|typeof|case|in|of|void|delete|await|yield))\s*\z"
);
pattern!(SCRIPT_CLOSE, r"(?i)</script\s*>");
pattern!(STYLE_CLOSE, r"(?i)</style\s*>");
pattern!(
    SVELTE_CONTROL,
    r"\A(?:#(?:each|if|await|key)|:else\s+if|@(?:html|debug|const))\s+"
);
// What follows is a binding, not code of the expression before it.
pattern!(SVELTE_AWAIT_BINDING, r"\s(?:then|catch)(?:\s|\z)");
pattern!(SVELTE_EACH_BINDING, r"\sas\s");
pattern!(SVELTE_EACH_KEY, r"\((\s*)\)\s*\z");
pattern!(
    STATEMENT_START,
    r"\A\s*(?:\{|(?:async\s+)?function\b|class\b)"
);
pattern!(FRONTMATTER, r"(?m)^---[ \t]*\r?$");
pattern!(FRONTMATTER_OPEN, r"\A(?:\xef\xbb\xbf)?---[ \t]*\r?\n");
pattern!(COMPONENT_TAG, r"\A[A-Z][\w$]*\z");
pattern!(VUE_LOOP_SOURCE, r"\s(?:in|of)\s+");

/// `source` as the TSX grammar reads the file at `path`: itself unless the
/// file is a component.
pub fn viewed(source: Vec<u8>, path: &str) -> Vec<u8> {
    match COMPONENT_EXTENSIONS.iter().find(|ext| path.ends_with(*ext)) {
        Some(suffix) => component_source(&source, suffix),
        None => source,
    }
}

/// The view of a component whose suffix is `suffix`, one of
/// `COMPONENT_EXTENSIONS`.
pub fn component_source(source: &[u8], suffix: &str) -> Vec<u8> {
    View::new(source, suffix).read()
}

fn is_newline(byte: u8) -> bool {
    matches!(byte, b'\r' | b'\n')
}

/// Python's `bytes.isspace` characters, what `\s` matches.
fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t'..=b'\r')
}

fn blank(byte: u8) -> u8 {
    if is_newline(byte) {
        byte
    } else {
        SPACE
    }
}

fn starts_with(source: &[u8], at: usize, prefix: &[u8]) -> bool {
    source
        .get(at..)
        .is_some_and(|rest| rest.starts_with(prefix))
}

/// Where `needle`, never empty, starts in `source` from `at` on.
fn find(source: &[u8], needle: &[u8], at: usize) -> Option<usize> {
    let mut parts = source.get(at..)?.windows(needle.len());
    parts
        .position(|part| part == needle)
        .map(|found| at + found)
}

fn skip_space(source: &[u8], start: usize) -> usize {
    let rest = source.get(start..).unwrap_or_default();
    start + rest.iter().take_while(|byte| is_space(**byte)).count()
}

/// `_quoted_end`: after the string that starts here; after the quote alone
/// when its line ends first, as an apostrophe in the text of nested markup
/// does.
fn quoted_end(source: &[u8], start: usize) -> usize {
    let quote = source[start];
    let template = quote == b'`';
    let mut cursor = start + 1;
    while cursor < source.len() {
        let byte = source[cursor];
        if byte == b'\\' {
            cursor += 2;
        } else if byte == quote {
            return cursor + 1;
        } else if !template && is_newline(byte) {
            return start + 1;
        } else {
            cursor += 1;
        }
    }
    if template {
        source.len()
    } else {
        start + 1
    }
}

/// `_slash_end`: after the regular expression that starts here, or after the
/// slash.
fn slash_end(source: &[u8], start: usize, opened: usize) -> usize {
    let from = opened.max(start.saturating_sub(BEFORE_REGEX_BYTES));
    let before = source.get(from..start).unwrap_or_default();
    if BEFORE_REGEX.is_match(before) {
        if let Some(regex) = REGEX.find(&source[start..]) {
            return start + regex.end();
        }
    }
    start + 1
}

/// `_token_end`: after a string, comment or regular expression; None in an
/// open comment.
fn token_end(source: &[u8], token: &Range<usize>, opened: usize) -> Option<usize> {
    let start = token.start;
    match &source[token.clone()] {
        LINE_COMMENT => source[start..]
            .iter()
            .position(|byte| is_newline(*byte))
            .map(|end| start + end),
        BLOCK_COMMENT => find(source, BLOCK_END, token.end).map(|end| end + BLOCK_END.len()),
        b"/" => Some(slash_end(source, start, opened)),
        _ => Some(quoted_end(source, start)),
    }
}

/// The next bracket, quote, comment or slash of `source` in `from..end`.
fn next_token(source: &[u8], from: usize, end: usize) -> Option<Range<usize>> {
    let found = TOKEN.find(source.get(from..end)?)?;
    Some(from + found.start()..from + found.end())
}

/// `_brace_end`: after the brace that closes the one at `start`, never one
/// of a nested object or inside a string.
fn brace_end(source: &[u8], start: usize) -> Option<usize> {
    let mut cursor = start + 1;
    let mut depth = 1usize;
    while let Some(token) = next_token(source, cursor, source.len()) {
        match source[token.start] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(token.end);
                }
            }
            b'(' | b')' | b'[' | b']' => {}
            _ => {
                cursor = token_end(source, &token, start + 1)?;
                continue;
            }
        }
        cursor = token.end;
    }
    None
}

/// `_top_level`: the expression with all inside its brackets, strings,
/// comments and regular expressions blanked, so a keyword found in it is its
/// own.
fn top_level(source: &[u8], start: usize, end: usize) -> Vec<u8> {
    let mut shown: Vec<u8> = source[start..end].iter().copied().map(blank).collect();
    let mut cursor = Some(start);
    // Below zero past a bracket that closes none.
    let mut depth = 0isize;
    while let Some(from) = cursor.filter(|from| *from < end) {
        let token = next_token(source, from, end);
        if depth == 0 {
            let stop = token.as_ref().map_or(end, |token| token.start);
            shown[from - start..stop - start].copy_from_slice(&source[from..stop]);
        }
        let Some(token) = token else { break };
        let byte = source[token.start];
        let opener = matches!(byte, b'{' | b'(' | b'[');
        if !opener && !matches!(byte, b'}' | b')' | b']') {
            cursor = token_end(source, &token, start);
            continue;
        }
        depth += if opener { 1 } else { -1 };
        if depth == isize::from(opener) {
            shown[token.start - start] = byte;
        }
        cursor = Some(token.end);
    }
    shown
}

/// `_svelte_spans`: the code of a Svelte block's head, without the names it
/// binds, and the key of an `#each`.
fn svelte_spans(
    source: &[u8],
    head: Range<usize>,
    block: &[u8],
) -> (Range<usize>, Option<Range<usize>>) {
    if block != SVELTE_AWAIT && block != SVELTE_EACH {
        return (head, None);
    }
    let start = head.start;
    let shown = top_level(source, start, head.end);
    if block == SVELTE_AWAIT {
        let binding = SVELTE_AWAIT_BINDING.find(&shown);
        let end = binding.map_or(head.end, |binding| start + binding.start());
        return (start..end, None);
    }
    // A cast can come first: `items as Item[] as item`.
    let Some(binding) = SVELTE_EACH_BINDING.find_iter(&shown).last() else {
        return (head, None);
    };
    let from = start + binding.end();
    let key = SVELTE_EACH_KEY
        .captures(&shown[binding.end()..])
        .and_then(|key| key.get(1))
        .map(|key| from + key.start()..from + key.end());
    (start..start + binding.start(), key)
}

/// `_vue_expression`: a slot's value names what the slot hands over, a
/// binding and no code.
fn vue_expression(key: &[u8]) -> bool {
    VUE_DIRECTIVE_PREFIXES
        .iter()
        .any(|prefix| key.starts_with(prefix))
        && !key.starts_with(VUE_SLOT)
}

/// A tag's attributes, read from after its name.
struct Tag {
    end: usize,
    attributes: HashMap<Vec<u8>, Range<usize>>,
    expressions: Vec<Range<usize>>,
    closed: bool,
}

impl Tag {
    /// `_tag`: None if it never ends.
    fn read(source: &[u8], cursor: usize, vue: bool, braces: bool) -> Option<Tag> {
        let mut tag = Tag {
            end: cursor,
            attributes: HashMap::new(),
            expressions: Vec::new(),
            closed: false,
        };
        let mut after = cursor;
        while after < source.len() {
            let cursor = skip_space(source, after);
            if starts_with(source, cursor, b">") {
                tag.end = cursor + 1;
                return Some(tag);
            }
            if starts_with(source, cursor, b"/>") {
                tag.end = cursor + 2;
                tag.closed = true;
                return Some(tag);
            }
            if !starts_with(source, cursor, b"{") {
                after = tag.attribute(source, cursor, vue)?;
                continue;
            }
            if !braces {
                return None;
            }
            after = brace_end(source, cursor)?;
            if !vue {
                tag.expressions.push(cursor + 1..after - 1);
            }
        }
        None
    }

    /// `_attribute`: record the attribute at `cursor`; where to read on, a
    /// `{...}` value being left to the tag. None where there is none.
    fn attribute(&mut self, source: &[u8], cursor: usize, vue: bool) -> Option<usize> {
        let name = ATTRIBUTE.find(source.get(cursor..)?)?;
        let key = name.as_bytes().to_ascii_lowercase();
        let cursor = skip_space(source, cursor + name.end());
        if !starts_with(source, cursor, b"=") {
            self.attributes.insert(key, cursor..cursor);
            return Some(cursor);
        }
        let cursor = skip_space(source, cursor + 1);
        let first = *source.get(cursor)?;
        if first == b'{' {
            return Some(cursor);
        }
        if matches!(first, b'\'' | b'"') {
            let start = cursor + 1;
            let end = find(source, &[first], start)?;
            if vue && vue_expression(&key) {
                let source_at = VUE_LOOP_SOURCE
                    .find(&source[start..end])
                    .filter(|_| key == VUE_FOR)
                    .map_or(start, |keyword| start + keyword.end());
                self.expressions.push(source_at..end);
            }
            self.attributes.insert(key, start..end);
            return Some(end + 1);
        }
        let value = UNQUOTED_VALUE.find(&source[cursor..])?;
        let end = cursor + value.end();
        self.attributes.insert(key, cursor..end);
        Some(end)
    }

    /// `_script`: whether the script the tag opens is written here, in a
    /// language the grammar reads.
    fn is_script(&self, source: &[u8]) -> bool {
        let value = |key: &[u8]| {
            let span = self.attributes.get(key).cloned().unwrap_or_default();
            source[span].to_ascii_lowercase()
        };
        !self.attributes.contains_key(b"src".as_slice())
            && SCRIPT_LANGUAGES.contains(&value(b"lang").as_slice())
            && SCRIPT_TYPES.contains(&value(b"type").as_slice())
    }
}

/// The bytes of a component with its markup and styles blanked
/// (`_ComponentView`).
struct View<'s> {
    source: &'s [u8],
    suffix: &'s str,
    vue: bool,
    view: Vec<u8>,
    /// The Vue `<template>` elements around the cursor.
    templates: usize,
    /// Off once an expression never ends: the scripts after it still count,
    /// and no later brace is searched to the end of the file again.
    braces: bool,
}

impl<'s> View<'s> {
    fn new(source: &'s [u8], suffix: &'s str) -> View<'s> {
        View {
            source,
            suffix,
            vue: suffix == VUE,
            view: source.iter().copied().map(blank).collect(),
            templates: 0,
            braces: true,
        }
    }

    fn read(mut self) -> Vec<u8> {
        let mut cursor = if self.suffix == ASTRO {
            self.frontmatter()
        } else {
            Some(0)
        };
        while let Some(from) = cursor {
            let rest = self.source.get(from..).unwrap_or_default();
            let Some(marker) = MARKER.find(rest) else {
                break;
            };
            let at = from + marker.start();
            cursor = if self.source[at] == b'{' {
                Some(self.expression(at))
            } else {
                self.markup(at)
            };
        }
        self.view
    }

    /// `_keep`: show a span as statements of its own, or, with `value`, as
    /// the value it is.
    fn keep(&mut self, span: Range<usize>, value: bool) {
        if span.is_empty() {
            return;
        }
        let source = self.source;
        let mut mark = span.start - 1;
        if value && STATEMENT_START.is_match(&source[span.clone()]) {
            while mark > 0 && is_newline(source[mark]) {
                mark -= 1;
            }
            self.view[mark] = OPERATOR;
        } else if !is_newline(source[mark]) {
            self.view[mark] = SEPARATOR;
        }
        self.view[span.clone()].copy_from_slice(&source[span.clone()]);
        if !is_newline(source[span.end]) {
            self.view[span.end] = SEPARATOR;
        }
    }

    /// `_frontmatter`: show an Astro file's code fence; where to read on,
    /// None where the fence never closes.
    fn frontmatter(&mut self) -> Option<usize> {
        let source = self.source;
        let Some(opening) = FRONTMATTER_OPEN.find(source) else {
            return Some(0);
        };
        // The line end stays the code's.
        let start = opening.end() - 1;
        let closing = FRONTMATTER.find_at(source, start)?;
        let end = closing.start();
        self.view[start..end].copy_from_slice(&source[start..end]);
        self.view[end] = SEPARATOR;
        Some(closing.end())
    }

    /// `_expression`: show the `{...}` or `{{...}}` at `at`; where to read on.
    fn expression(&mut self, at: usize) -> usize {
        let source = self.source;
        let start = at + 1;
        let vue_expression = self.templates > 0 && starts_with(source, at, VUE_OPEN);
        if !self.braces || (self.vue && !vue_expression) {
            return start;
        }
        let start = start + usize::from(self.vue);
        let Some(end) = brace_end(source, start - 1) else {
            self.braces = false;
            return start;
        };
        if self.vue {
            if starts_with(source, end - 1, VUE_CLOSE) {
                self.keep(start..end - 1, true);
            }
            return end + 1;
        }
        if self.suffix != SVELTE || !SVELTE_BLOCK_MARKERS.contains(&source[start]) {
            self.keep(start..end - 1, true);
            return end;
        }
        let Some(control) = SVELTE_CONTROL.find(&source[start..]) else {
            return end;
        };
        let block = control.as_bytes().trim_ascii_end();
        let (code, key) = svelte_spans(source, start + control.end()..end - 1, block);
        self.keep(code, true);
        if let Some(key) = key {
            self.keep(key, true);
        }
        end
    }

    /// `_markup`: read the comment or tag at `at`; where to read on, None at
    /// the end.
    fn markup(&mut self, at: usize) -> Option<usize> {
        let source = self.source;
        if starts_with(source, at, COMMENT) {
            return find(source, COMMENT_END, at + 1).map(|close| close + COMMENT_END.len());
        }
        let Some(found) = TAG.captures(&source[at..]) else {
            return Some(at + 1);
        };
        let (closing, name) = (found.get(1)?, found.get(2)?);
        let name = at + name.start()..at + name.end();
        let Some(tag) = Tag::read(source, name.end, self.vue, self.braces) else {
            self.braces = false;
            return Some(name.end);
        };
        let key = source[name.clone()].to_ascii_lowercase();
        if !closing.is_empty() {
            if self.vue && key == TEMPLATE {
                self.templates = self.templates.saturating_sub(1);
            }
            return Some(tag.end);
        }
        match key.as_slice() {
            SCRIPT => self.raw(&SCRIPT_CLOSE, &tag, tag.is_script(source)),
            STYLE => self.raw(&STYLE_CLOSE, &tag, false),
            _ => {
                self.element(name, &key, &tag);
                Some(tag.end)
            }
        }
    }

    /// `_raw`: an element whose text is no markup, shown when it is a
    /// component's `script`.
    fn raw(&mut self, close: &Regex, tag: &Tag, script: bool) -> Option<usize> {
        if tag.closed {
            return Some(tag.end);
        }
        let close = close.find_at(self.source, tag.end)?;
        if script && self.templates == 0 {
            self.keep(tag.end..close.start(), false);
        }
        Some(close.end())
    }

    /// `_element`: show the component an element names and the expressions
    /// of its attributes.
    fn element(&mut self, name: Range<usize>, key: &[u8], tag: &Tag) {
        if self.vue && key == TEMPLATE && !tag.closed {
            self.templates += 1;
        }
        if self.vue && self.templates == 0 {
            return;
        }
        if COMPONENT_TAG.is_match(&self.source[name.clone()]) {
            self.keep(name, false);
        }
        for span in &tag.expressions {
            self.keep(span.clone(), true);
        }
    }
}

#[cfg(test)]
mod tests;
