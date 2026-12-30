//! Each node's parent in one JS/TS file, read off one walk of its tree.
//!
//! `Node::parent` in the pinned tree-sitter runtime finds a node's parent
//! by descending from the root, so a walk from a node out to the module
//! costs the square of the node's depth. The passes that name a function
//! or class by the scopes around it walk out from every capture, which
//! cost a file that nests deeply the cube of its depth: 800 nested blocks
//! each assigning one arrow took seconds. The table is filled once per
//! file by one cursor walk, and each step out is then a lookup.

use std::collections::HashMap;

use tree_sitter::Node;

/// The parent of each node of a file's tree that has children. Only such a
/// node is a parent, so only it is a step of a walk out; a leaf, where a
/// walk may start, costs one descent.
pub struct Ancestry<'t> {
    parents: HashMap<usize, Node<'t>>,
}

impl<'t> Ancestry<'t> {
    /// The table of the tree under `root`.
    pub fn of(root: Node<'t>) -> Self {
        let mut parents = HashMap::new();
        let mut cursor = root.walk();
        // The nodes around the cursor's, innermost last.
        let mut around: Vec<Node<'t>> = Vec::new();
        'walk: loop {
            let here = cursor.node();
            if cursor.goto_first_child() {
                if let Some(parent) = around.last() {
                    parents.insert(here.id(), *parent);
                }
                around.push(here);
                continue;
            }
            while !cursor.goto_next_sibling() {
                if !cursor.goto_parent() {
                    break 'walk;
                }
                around.pop();
            }
        }
        Ancestry { parents }
    }

    /// A table of nothing, whose every step out descends from the root: for
    /// a file asked about a few nodes.
    pub fn unread() -> Self {
        Ancestry {
            parents: HashMap::new(),
        }
    }

    /// `node.parent()`.
    pub fn parent(&self, node: Node<'t>) -> Option<Node<'t>> {
        match self.parents.get(&node.id()) {
            Some(parent) => Some(*parent),
            None => node.parent(),
        }
    }

    /// Whether the table holds `node`'s parent.
    #[cfg(test)]
    pub fn knows(&self, node: Node<'t>) -> bool {
        self.parents.contains_key(&node.id())
    }
}
