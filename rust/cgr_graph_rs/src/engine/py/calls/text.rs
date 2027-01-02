//! What is read off a call's name as it is written.

use crate::engine::ignore::python_str::strip;

pub const DOT: char = '.';
pub const OPEN: char = '(';
pub const CLOSE: char = ')';
/// Between the members of a union.
const UNION: char = '|';
/// What a type may be besides a class (`cs.PY_NONE`).
const NONE: &str = "None";
/// How many parts a receiver may have (`cs.MAX_RECEIVER_CHAIN_HOPS`).
const MAX_HOPS: usize = 64;

pub fn joined(owner: &str, member: &str) -> String {
    format!("{owner}{DOT}{member}")
}

/// `name.partition(".")`: what is before the first dot and after it.
pub fn head_and_rest(name: &str) -> (&str, Option<&str>) {
    match name.split_once(DOT) {
        Some((head, rest)) => (head, Some(rest)),
        None => (name, None),
    }
}

/// `_split_receiver_chain`: the parts between the dots that stand outside any
/// bracket; None for more of them than any receiver has.
pub fn chain(text: &str) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0_usize, 0);
    for (at, character) in text.char_indices() {
        match character {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            DOT if depth == 0 => {
                parts.push(&text[start..at]);
                if parts.len() >= MAX_HOPS {
                    return None;
                }
                start = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&text[start..]);
    Some(parts)
}

/// `_is_method_chain`: whether a member of what a call gives is named.
pub fn is_method_chain(name: &str) -> bool {
    if !name.contains(OPEN) || !name.contains(CLOSE) {
        return false;
    }
    let mut parts = chain(name).unwrap_or_else(|| name.split(DOT).collect());
    parts[0] = parts[0].trim_start_matches(OPEN);
    let is_call = |part: &&str| part.contains(OPEN) && part.contains(CLOSE);
    parts.len() > 1 && parts.iter().any(is_call)
}

/// What a chain ends in and what that is asked of (`_CHAINED_METHOD_PATTERN`).
pub fn last_member(name: &str) -> Option<(&str, &str)> {
    let (receiver, member) = name.rsplit_once(DOT)?;
    let is_name = !member.is_empty() && !member.contains([OPEN, CLOSE]);
    is_name.then_some((receiver, member))
}

/// What is called in `part`, without its arguments.
pub fn called(part: &str) -> &str {
    part.split(OPEN).next().unwrap_or(part)
}

/// `_trie_search_name`: the name a definition is looked for by.
pub fn own_name(name: &str) -> &str {
    name.rsplit([DOT, ':']).next().unwrap_or(name)
}

/// `_strip_optional`: the one class of a union with `None`.
pub fn without_none(found: &str) -> &str {
    if !found.contains(UNION) {
        return found;
    }
    let members = found.split(UNION).map(strip);
    let mut classes = members.filter(|member| !member.is_empty() && *member != NONE);
    match (classes.next(), classes.next()) {
        (Some(only), None) => only,
        _ => found,
    }
}
