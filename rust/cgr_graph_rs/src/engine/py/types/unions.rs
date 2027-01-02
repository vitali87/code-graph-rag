//! The members of a union as an annotation spells it (`python_union_members`
//! in `codebase_rag/parsers/py/variable_analyzer.py`).

use super::annotations::{is_word, COMMA, UNION};
use crate::engine::ignore::python_str::strip;
use crate::engine::py::Interpreter;

const DOT: char = '.';
const NONE: &str = "None";
/// What spells a union with its members in brackets.
const WRAPPERS: [&str; 2] = ["Union", "Optional"];
const QUOTES: [char; 2] = ['\'', '"'];

/// `_split_top_level`: `text` by the separators outside any brackets, each
/// part as it is written.
fn parts(text: &str, separator: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut from) = (0_usize, 0);
    for (at, character) in text.char_indices() {
        match character {
            '(' | '[' => depth += 1,
            ')' | ']' if depth > 0 => depth -= 1,
            _ if character == separator && depth == 0 => {
                parts.push(&text[from..at]);
                from = at + character.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&text[from..]);
    parts
}

/// Whether the bracket `text` opens with is closed by its last.
fn is_wrapped(text: &str) -> bool {
    if !(text.starts_with('(') && text.ends_with(')')) {
        return false;
    }
    let mut depth = 0_i64;
    text[..text.len() - 1].chars().all(|character| {
        match character {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => return true,
        }
        depth != 0 || matches!(character, '(' | '[')
    })
}

/// `_strip_outer_parens`.
fn without_parens(mut text: &str) -> &str {
    while is_wrapped(text) {
        text = strip(&text[1..text.len() - 1]);
    }
    text
}

/// What `Union[...]` or `Optional[...]` holds (`_UNION_WRAPPER_RE`).
fn wrapped<'t>(text: &'t str, interpreter: &dyn Interpreter) -> Option<&'t str> {
    let (head, inner) = text.split_once('[')?;
    let inner = inner.strip_suffix(']')?;
    let (module, name) = head
        .rsplit_once(DOT)
        .map_or((None, head), |(module, name)| (Some(module), name));
    let is_path = module.is_none_or(|module| {
        let mut held = module.chars();
        !module.is_empty() && held.all(|held| held == DOT || is_word(held, interpreter))
    });
    (WRAPPERS.contains(&name) && is_path && !inner.is_empty() && !inner.contains('\n'))
        .then_some(inner)
}

fn collect(text: &str, members: &mut Vec<String>, interpreter: &dyn Interpreter) {
    let mut text = without_parens(strip(text));
    let quoted = QUOTES.iter().find_map(|quote| {
        let inner = text.strip_prefix(*quote)?;
        inner.strip_suffix(*quote)
    });
    if let Some(quoted) = quoted {
        text = without_parens(strip(quoted));
    }
    if text.is_empty() || text == NONE {
        return;
    }
    let alternatives = parts(text, UNION);
    if alternatives.len() > 1 {
        for part in alternatives {
            collect(part, members, interpreter);
        }
        return;
    }
    if let Some(inner) = wrapped(text, interpreter) {
        for part in parts(inner, COMMA) {
            collect(part, members, interpreter);
        }
        return;
    }
    if members.iter().all(|known| known != text) {
        members.push(text.to_owned());
    }
}

/// `python_union_members`: the members of a union but `None`, in order.
pub fn union_members(spelled: &str, interpreter: &dyn Interpreter) -> Vec<String> {
    let mut members = Vec::new();
    collect(spelled, &mut members, interpreter);
    members
}
