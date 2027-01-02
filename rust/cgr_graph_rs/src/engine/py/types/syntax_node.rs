//! A node of a parsed Python file, with the file it is in: what Python's
//! `Node` gives by itself, its text among it.

use std::borrow::Cow;

use tree_sitter::Node;

use super::files::File;
use crate::engine::go::extract::{children, named_children};
use crate::engine::py::syntax as py;

/// A node and its file.
#[derive(Clone, Copy)]
pub struct Syn<'f> {
    pub node: Node<'f>,
    pub file: &'f File<'f>,
}

impl PartialEq for Syn<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
    }
}

impl<'f> Syn<'f> {
    fn of(self, node: Node<'f>) -> Self {
        Syn {
            node,
            file: self.file,
        }
    }

    pub fn kind(self) -> &'f str {
        self.node.kind()
    }

    pub fn is(self, kind: &str) -> bool {
        self.kind() == kind
    }

    pub fn one_of(self, kinds: &[&str]) -> bool {
        kinds.contains(&self.kind())
    }

    pub fn id(self) -> usize {
        self.node.id()
    }

    pub fn start(self) -> usize {
        self.node.start_byte()
    }

    pub fn end(self) -> usize {
        self.node.end_byte()
    }

    /// `safe_decode_text(node)`: decoded with `errors="replace"`.
    pub fn text(self) -> Cow<'f, str> {
        String::from_utf8_lossy(&self.file.source[self.node.byte_range()])
    }

    /// Whether its text is `name`.
    pub fn spells(self, name: &str) -> bool {
        self.file.source[self.node.byte_range()] == *name.as_bytes()
    }

    pub fn field(self, name: &str) -> Option<Self> {
        self.node
            .child_by_field_name(name)
            .map(|node| self.of(node))
    }

    /// `children_by_field_name`.
    pub fn fields(self, name: &str) -> Vec<Self> {
        let mut cursor = self.node.walk();
        let found: Vec<Node<'f>> = self
            .node
            .children_by_field_name(name, &mut cursor)
            .collect();
        found.into_iter().map(|node| self.of(node)).collect()
    }

    pub fn children(self) -> Vec<Self> {
        let found = children(self.node).into_iter();
        found.map(|node| self.of(node)).collect()
    }

    pub fn named(self) -> Vec<Self> {
        let found = named_children(self.node).into_iter();
        found.map(|node| self.of(node)).collect()
    }

    /// Its first named child.
    pub fn first(self) -> Option<Self> {
        self.node.named_child(0).map(|node| self.of(node))
    }

    /// Its last named child.
    pub fn last(self) -> Option<Self> {
        self.named().pop()
    }

    /// Its one named child; None when it has none or several.
    pub fn only(self) -> Option<Self> {
        (self.node.named_child_count() == 1)
            .then(|| self.first())
            .flatten()
    }

    pub fn parent(self) -> Option<Self> {
        self.file.parent(self.node).map(|node| self.of(node))
    }

    /// Each node around it, innermost first.
    pub fn around(self) -> impl Iterator<Item = Self> {
        std::iter::successors(self.parent(), |node| node.parent())
    }

    /// Its `name` as text; None where it has none or an empty one.
    pub fn name(self) -> Option<Cow<'f, str>> {
        self.field_text(py::FIELD_NAME)
    }

    /// The text of its child `field`, unless that is empty.
    pub fn field_text(self, field: &str) -> Option<Cow<'f, str>> {
        let text = self.field(field)?.text();
        (!text.is_empty()).then_some(text)
    }
}
