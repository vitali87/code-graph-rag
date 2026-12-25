//! A manifest's or tsconfig's JSON as Python's `json.loads` gives it to
//! module resolution (`state::json::document_kept`): a str holding a lone
//! surrogate is kept, as a str, and an object is read as the `dict` it
//! becomes, each key at its first place with its last value.

use std::collections::HashMap;

use crate::engine::state::json::{document_kept, Node};

/// The document `text` holds, or None where `json.loads` raises.
pub fn parse(text: &str) -> Option<Node> {
    document_kept(text).ok()
}

/// An object's members as its `dict` iterates them; None for any other
/// value.
pub fn members(node: &Node) -> Option<Vec<(&str, &Node)>> {
    let Node::Object(written) = node else {
        return None;
    };
    let mut members: Vec<(&str, &Node)> = Vec::with_capacity(written.len());
    let mut at: HashMap<&str, usize> = HashMap::with_capacity(written.len());
    for (key, value) in written {
        let key = key.as_deref().unwrap_or_default();
        match at.get(key) {
            Some(&place) => members[place].1 = value,
            None => {
                at.insert(key, members.len());
                members.push((key, value));
            }
        }
    }
    Some(members)
}

/// `dict.get(key)` on an object: the last value written for `key`; None
/// for an absent key or a value that is no object.
pub fn get<'a>(node: &'a Node, key: &str) -> Option<&'a Node> {
    let Node::Object(written) = node else {
        return None;
    };
    written
        .iter()
        .rev()
        .find(|(name, _)| name.as_deref() == Some(key))
        .map(|(_, value)| value)
}

/// A str's text; None for any other value.
pub fn text(node: &Node) -> Option<&str> {
    match node {
        Node::Str(text) => text.as_deref(),
        _ => None,
    }
}

/// Whether `node` is an object, as `isinstance(node, dict)` holds.
pub fn is_object(node: &Node) -> bool {
    matches!(node, Node::Object(_))
}

/// Whether `node` is an object holding a member, as `bool(dict)` holds.
pub fn is_full_object(node: &Node) -> bool {
    matches!(node, Node::Object(written) if !written.is_empty())
}
