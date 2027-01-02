//! Calls that name their target in a string literal
//! (`codebase_rag/parsers/string_call.py`): a dispatcher that the
//! repository's `.cgr.toml` declares is passed a routine's name, so no
//! callee names the routine, and the call pass writes the edge to it from
//! the literal. Which argument carries the name is the declaration's; the
//! literal is read as the string the program runs with, a JDBC escape
//! expression as the routine it calls, and the name as PostgreSQL folds it,
//! as the definition side registers it (`codebase_rag/sql_names.py`).

#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashMap};

use tree_sitter::Node;

use super::ignore::python_str::{is_space, split, strip};

const FIELD_ARGUMENTS: &str = "arguments";
const COMMENTS: [&str; 3] = ["comment", "line_comment", "block_comment"];
const QUOTES: [char; 3] = ['"', '\'', '`'];
const DOT: char = '.';
const CALL: &str = "call";
/// `sql_names.QUOTED_DOT`: a dot inside a quoted identifier, kept apart from
/// the ones that separate its parts.
const QUOTED_DOT: char = '\u{2024}';
/// `sql_names._ESCAPE`: what escapes itself and `QUOTED_DOT`.
const ESCAPE: char = '\u{2025}';

/// The dispatchers a run's `.cgr.toml` declares, and the functions and
/// methods a string can name, of every language.
#[derive(Debug, Default)]
pub struct StringCalls {
    /// Each dispatcher's name and which argument carries the target.
    specs: Vec<(String, usize)>,
    /// What each simple name finds (`FunctionRegistryTrie`'s lookup): its
    /// functions and methods, sorted. A name that finds only other
    /// definitions is held with none, as it still answers for itself.
    named: HashMap<String, Vec<Callable>>,
}

/// A function's or a method's qualified name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Callable {
    pub qualified_name: String,
    pub is_method: bool,
}

impl StringCalls {
    pub fn new(
        specs: Vec<(String, usize)>,
        named: impl IntoIterator<Item = (String, Vec<Callable>)>,
    ) -> StringCalls {
        StringCalls {
            specs,
            named: named
                .into_iter()
                .map(|(name, found)| {
                    let sorted: BTreeSet<Callable> = found.into_iter().collect();
                    (name, sorted.into_iter().collect())
                })
                .collect(),
        }
    }

    /// Whether the repository declares no dispatcher, so no call names its
    /// target this way.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// The functions and methods `call`, whose callee is written
    /// `call_name`, names in the argument its dispatcher declares, by
    /// qualified name; none for any other call.
    pub fn targets(&self, call: Node<'_>, call_name: &str, source: &[u8]) -> Vec<&Callable> {
        self.target_name(call, call_name, source)
            .map(|name| self.ending_with(&name))
            .unwrap_or_default()
    }

    /// `string_call_target`: the routine named by a declared dispatcher's
    /// argument. The first declaration of the call's last name decides.
    fn target_name(&self, call: Node<'_>, call_name: &str, source: &[u8]) -> Option<String> {
        let written = split(call_name).last()?;
        let name = written.rsplit(DOT).next().unwrap_or(written);
        let (_, place) = self.specs.iter().find(|(callee, _)| callee == name)?;
        let argument = arguments(call)?.into_iter().nth(*place)?;
        let literal = String::from_utf8_lossy(source.get(argument.byte_range())?);
        literal_target(&literal)
    }

    /// `find_ending_with`, of the functions and methods alone.
    fn ending_with(&self, suffix: &str) -> Vec<&Callable> {
        if let Some(found) = self.named.get(suffix) {
            return found.iter().collect();
        }
        let Some((_, tail)) = suffix.rsplit_once(DOT) else {
            return Vec::new();
        };
        self.named
            .get(tail)
            .into_iter()
            .flatten()
            .filter(|callable| {
                callable
                    .qualified_name
                    .strip_suffix(suffix)
                    .is_some_and(|before| before.ends_with(DOT))
            })
            .collect()
    }
}

/// `_call_argument_nodes`: the call's value arguments, or None when it
/// carries none at all.
fn arguments(call: Node<'_>) -> Option<Vec<Node<'_>>> {
    let mut cursor = call.walk();
    let list = call.child_by_field_name(FIELD_ARGUMENTS).or_else(|| {
        call.named_children(&mut cursor)
            .find(|child| child.kind().contains("argument") && !child.kind().contains("type"))
    })?;
    let mut cursor = list.walk();
    Some(
        list.named_children(&mut cursor)
            .filter(|child| !COMMENTS.contains(&child.kind()))
            .collect(),
    )
}

/// The routine an argument written `written` names, as the definition side
/// registers it; None for one that is no string literal, or names nothing.
pub fn literal_target(written: &str) -> Option<String> {
    let value = literal_value(written)?;
    let name = normalized_reference(unwrapped_jdbc_call(&value));
    (!name.is_empty()).then_some(name)
}

/// `_string_literal_value`: the string a literal holds at runtime. A
/// template with substitutions names a target only then, so it is none.
fn literal_value(written: &str) -> Option<String> {
    let written = strip(written);
    let quote = written.chars().next().filter(|c| QUOTES.contains(c))?;
    let value = strip(written.strip_prefix(quote)?.strip_suffix(quote)?);
    if value.is_empty() || value.contains("${") || value.contains("%s") {
        return None;
    }
    if !value.contains('\\') {
        return Some(value.to_owned());
    }
    unescaped(&with_braced_escapes(value)?)
}

/// `_decode_braced_escapes`: each `\u{...}` as its character. An escaped
/// backslash stays spelled, for `unescaped` to read. None for a number past
/// Unicode's last, and for half of a surrogate pair, which no name holds.
fn with_braced_escapes(value: &str) -> Option<String> {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(c) = rest.chars().next() {
        let after = &rest[c.len_utf8()..];
        if c != '\\' {
            out.push(c);
            rest = after;
        } else if let Some(after) = after.strip_prefix('\\') {
            out.push_str("\\\\");
            rest = after;
        } else if let Some((digits, after)) = braced_digits(after) {
            out.push(char::from_u32(u32::from_str_radix(digits, 16).ok()?)?);
            rest = after;
        } else {
            out.push(c);
            rest = after;
        }
    }
    Some(out)
}

/// `_BRACED_TAIL`: the one to six hex digits of a `u{...}` that `text`
/// starts with, and what follows it.
fn braced_digits(text: &str) -> Option<(&str, &str)> {
    let (digits, after) = text.strip_prefix("u{")?.split_once('}')?;
    let hex = (1..=6).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_hexdigit());
    hex.then_some((digits, after))
}

/// `value.encode("latin-1", "backslashreplace").decode("unicode_escape")`:
/// the backslash escapes Python's string literals have, an unknown one kept
/// as written. None where Python raises, and for the two spellings no
/// routine's name holds: half of a surrogate pair, and a character by its
/// Unicode name (`\N{...}`), which only a Python literal can write.
fn unescaped(value: &str) -> Option<String> {
    // A character past Latin-1 is spelled as its escape first, so after a
    // backslash of its own it reads as the escape's letters.
    let mut spelled = String::with_capacity(value.len());
    for c in value.chars() {
        match u32::from(c) {
            0..=0xff => spelled.push(c),
            code @ 0x100..=0xffff => spelled.push_str(&format!("\\u{code:04x}")),
            code => spelled.push_str(&format!("\\U{code:08x}")),
        }
    }
    let mut out = String::with_capacity(spelled.len());
    let mut rest = spelled.as_str();
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        if c != '\\' {
            out.push(c);
            continue;
        }
        let escape = rest.chars().next()?;
        let after = &rest[escape.len_utf8()..];
        let (read, left) = match escape {
            '\n' => (None, after),
            '\\' | '\'' | '"' => (Some(escape), after),
            'a' => (Some('\u{7}'), after),
            'b' => (Some('\u{8}'), after),
            't' => (Some('\t'), after),
            'n' => (Some('\n'), after),
            'v' => (Some('\u{b}'), after),
            'f' => (Some('\u{c}'), after),
            'r' => (Some('\r'), after),
            '0'..='7' => {
                let digits = rest
                    .bytes()
                    .take(3)
                    .take_while(|b| (b'0'..=b'7').contains(b));
                let (octal, left) = rest.split_at(digits.count());
                (Some(code_point(octal, 8)?), left)
            }
            'x' => hex_escape(after, 2)?,
            'u' => hex_escape(after, 4)?,
            'U' => hex_escape(after, 8)?,
            'N' => return None,
            _ => {
                out.push('\\');
                (Some(escape), after)
            }
        };
        out.extend(read);
        rest = left;
    }
    Some(out)
}

fn hex_escape(text: &str, digits: usize) -> Option<(Option<char>, &str)> {
    let hex = text.get(..digits)?;
    // `from_str_radix` takes a sign, which is no digit.
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some((Some(code_point(hex, 16)?), &text[digits..]))
}

fn code_point(digits: &str, radix: u32) -> Option<char> {
    char::from_u32(u32::from_str_radix(digits, radix).ok()?)
}

/// `_unwrap_jdbc_call`: the routine of `{call name(...)}` or `{? = call
/// name(...)}`; any other value as it is.
fn unwrapped_jdbc_call(value: &str) -> &str {
    if !value.ends_with('}') {
        return value;
    }
    jdbc_routine(value).unwrap_or(value)
}

/// `_JDBC_CALL_HEAD`'s group.
fn jdbc_routine(value: &str) -> Option<&str> {
    let head = value.strip_prefix('{')?.trim_start_matches(is_space);
    let head = match head.strip_prefix('?') {
        Some(result) => result
            .trim_start_matches(is_space)
            .strip_prefix('=')?
            .trim_start_matches(is_space),
        None => head,
    };
    let keyword = head.get(..CALL.len())?;
    let after = &head[CALL.len()..];
    let name = after.trim_start_matches(is_space);
    if !keyword.eq_ignore_ascii_case(CALL) || name.len() == after.len() {
        return None;
    }
    let end = name
        .find(|c| is_space(c) || matches!(c, '(' | '{' | '}'))
        .unwrap_or(name.len());
    (end > 0).then(|| &name[..end])
}

/// `normalize_sql_reference`: the parts between the dots outside quotes, an
/// unquoted one in lower case and a quoted one as it is written. Whitespace
/// outside quotes at a part's edges (`app . "MyFunc"`) is not part of the
/// identifier, unlike whitespace inside the quotes.
pub fn normalized_reference(reference: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut part = String::new();
    // Whitespace outside quotes, kept only between a part's characters.
    let mut pending = String::new();
    let mut in_quotes = false;
    let mut quoted = false;
    let mut chars = reference.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                chars.next();
                part.push('"');
            }
            '"' => {
                if !in_quotes {
                    part.push_str(&pending);
                    pending.clear();
                }
                in_quotes = !in_quotes;
                quoted = true;
            }
            DOT if !in_quotes => {
                parts.push(settled_part(&part, quoted));
                part.clear();
                pending.clear();
                quoted = false;
            }
            _ if !in_quotes && is_space(c) => {
                if !part.is_empty() {
                    pending.push(c);
                }
            }
            _ => {
                part.push_str(&pending);
                pending.clear();
                part.push(c);
            }
        }
    }
    parts.push(settled_part(&part, quoted));
    parts.retain(|part| !part.is_empty());
    parts.join(".")
}

fn settled_part(part: &str, quoted: bool) -> String {
    if !quoted {
        return strip(part).to_lowercase();
    }
    let mut settled = String::with_capacity(part.len());
    for c in part.chars() {
        match c {
            ESCAPE | QUOTED_DOT => settled.extend([ESCAPE, c]),
            DOT => settled.push(QUOTED_DOT),
            _ => settled.push(c),
        }
    }
    settled
}
