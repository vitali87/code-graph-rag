//! A Go definition's documentation and its file's, as pass 2 writes them on
//! the nodes (`docstring`): ports of `extract_definition_docstring` in
//! `codebase_rag/parsers/definition_docstring.py` and of
//! `extract_module_docstring` in `codebase_rag/parsers/module_docstring.py`,
//! for Go's `ModuleDocSpec` alone, rule for rule.
//!
//! Go marks neither with anything but `//`: tree-sitter calls a doc comment
//! and a `// TODO` the same `comment`, and a `/* ... */` one too, which
//! carries no Go doc marker. So adjacency decides. A definition's doc is
//! the run of `//` comments directly above it, none trailing the line
//! before, with no blank line before the definition; a file's is the run
//! of `//` comments that opens the file and touches `package`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::extract::{children, text};
use super::syntax::{COMMENT, PACKAGE_CLAUSE, TYPE_DECLARATION};
use crate::engine::ignore::python_str::{is_space, strip};

/// What marks a Go doc comment (`ModuleDocSpec.line_markers`).
const LINE_MARKER: &str = "//";
/// The one character a separator rule repeats (`_is_separator`).
const MARKER_CHAR: char = '/';
/// The prefixes `_DIRECTIVE` reads as an instruction to tooling, after an
/// optional `//` and spaces: `//go:generate`, `//lint:`, `//nolint`.
const DIRECTIVE_PREFIXES: [&str; 3] = ["go:", "lint:", "nolint"];
/// The directive words `_DIRECTIVE` wants a space after: `//export f`,
/// `//cgo ...`.
const DIRECTIVE_WORDS: [&str; 2] = ["export", "cgo"];
/// The generated-file banner `_DIRECTIVE` matches whole.
const GENERATED_OPEN: &str = "Code generated ";
const GENERATED_CLOSE: &str = " DO NOT EDIT.";
const LINE_FEED: char = '\n';
/// Between a doc's lines, as Python joins them.
const LINE_BREAK: &str = "\n";
const CARRIAGE_RETURN: char = '\r';

/// `safe_decode_with_fallback(node).strip()`.
fn stripped_text(node: Node<'_>, source: &[u8]) -> String {
    strip(&text(node, source)).to_owned()
}

/// A `comment` written with Go's doc marker: the only kind Go's spec reads
/// as documentation (`line_types` and `line_markers`; it has no block form).
fn is_marked_comment(node: Node<'_>, stripped: &str) -> bool {
    node.kind() == COMMENT && stripped.starts_with(LINE_MARKER)
}

/// `_is_separator`: a comment that is only its marker's character repeated,
/// longer than the marker (`////////`), is decoration; a bare `//` is a
/// doc block's blank line.
fn is_separator(text: &str) -> bool {
    let stripped = strip(text);
    stripped.is_empty()
        || (stripped.chars().all(|c| c == MARKER_CHAR) && stripped.len() > LINE_MARKER.len())
}

/// `_is_directive`: `_DIRECTIVE.search(text.strip())`, the pattern
/// `^(?://)?\s*(?:go:|lint:|nolint|export\s|cgo\s)|^Code generated .* DO NOT EDIT\.$`
/// read by hand. A stripped text has no space to lead with, so the
/// optional `//` either opens it or the first branch needs its word at once.
pub(crate) fn is_directive(text: &str) -> bool {
    let stripped = strip(text);
    let rest = stripped
        .strip_prefix(LINE_MARKER)
        .unwrap_or(stripped)
        .trim_start_matches(is_space);
    let tooling = DIRECTIVE_PREFIXES
        .iter()
        .any(|prefix| rest.starts_with(prefix))
        || DIRECTIVE_WORDS.iter().any(|word| {
            rest.strip_prefix(word)
                .and_then(|after| after.chars().next())
                .is_some_and(is_space)
        });
    tooling || is_generated_banner(stripped)
}

/// `^Code generated .* DO NOT EDIT\.$`: `.` takes no line feed, and the two
/// literal parts may not share their spaces.
fn is_generated_banner(text: &str) -> bool {
    text.len() >= GENERATED_OPEN.len() + GENERATED_CLOSE.len()
        && text.starts_with(GENERATED_OPEN)
        && text.ends_with(GENERATED_CLOSE)
        && !text[GENERATED_OPEN.len()..text.len() - GENERATED_CLOSE.len()].contains(LINE_FEED)
}

/// `_strip_line`: the comment's text past its marker, stripped.
fn strip_line(text: &str) -> String {
    strip(text.strip_prefix(LINE_MARKER).unwrap_or(text)).to_owned()
}

/// `"\n".join(lines).strip() or None`, its empty lines at either end
/// dropped first.
fn joined(mut lines: Vec<String>) -> Option<String> {
    while lines.first().is_some_and(String::is_empty) {
        lines.remove(0);
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    let joined = lines.join(LINE_BREAK);
    let doc = strip(&joined);
    (!doc.is_empty()).then(|| doc.to_owned())
}

// ------------------------------------------------------------ definitions

/// `extract_definition_docstring(node, GO)`: the doc comment above the
/// definition, or None. A `type_spec` alone in its `type_declaration` is
/// documented above the declaration (`_climb_wrappers`).
pub fn definition_docstring<'t>(
    node: Node<'t>,
    source: &[u8],
    index: &SiblingIndex<'t>,
) -> Option<String> {
    documented_at(climb_wrappers(node), source, index)
}

/// `_climb_wrappers`: up through each `type_declaration` holding exactly one
/// child of the node's kind. A grouped `type ( A ...; B ... )` is not
/// climbed, so each member's doc is its own sibling inside the group.
fn climb_wrappers(node: Node<'_>) -> Node<'_> {
    let mut node = node;
    while let Some(parent) = node
        .parent()
        .filter(|parent| parent.kind() == TYPE_DECLARATION)
    {
        let same = children(parent)
            .into_iter()
            .filter(|child| child.kind() == node.kind())
            .count();
        if same != 1 {
            break;
        }
        node = parent;
    }
    node
}

/// Where a node sits among its siblings is found by its extent and kind
/// (`_position_key`); a key two siblings share names no place.
type PositionKey = ((usize, usize), (usize, usize), String);

fn position_key(node: Node<'_>) -> PositionKey {
    let (start, end) = (node.start_position(), node.end_position());
    (
        (start.row, start.column),
        (end.row, end.column),
        node.kind().to_owned(),
    )
}

/// A parent's children, and the place of each position key among them: none
/// for a key two siblings share.
struct Siblings<'t> {
    nodes: Vec<Node<'t>>,
    places: HashMap<PositionKey, Option<usize>>,
}

/// Each parent's siblings, gathered once per file (`_sibling_index`): a file
/// of N declarations asks for N docs among the same siblings, and gathering
/// them per ask made that N squared.
#[derive(Default)]
pub struct SiblingIndex<'t> {
    parents: RefCell<HashMap<usize, Rc<Siblings<'t>>>>,
}

impl<'t> SiblingIndex<'t> {
    fn of(&self, parent: Node<'t>) -> Rc<Siblings<'t>> {
        if let Some(known) = self.parents.borrow().get(&parent.id()) {
            return Rc::clone(known);
        }
        let nodes = children(parent);
        let mut places: HashMap<PositionKey, Option<usize>> = HashMap::new();
        for (at, node) in nodes.iter().enumerate() {
            places
                .entry(position_key(*node))
                .and_modify(|place| *place = None)
                .or_insert(Some(at));
        }
        let siblings = Rc::new(Siblings { nodes, places });
        self.parents
            .borrow_mut()
            .insert(parent.id(), Rc::clone(&siblings));
        siblings
    }
}

/// `_documented_at`: the doc block among `node`'s siblings above it.
fn documented_at<'t>(node: Node<'t>, source: &[u8], index: &SiblingIndex<'t>) -> Option<String> {
    let siblings = index.of(node.parent()?);
    let target = (*siblings.places.get(&position_key(node))?)?;
    let start = doc_block_start(&siblings.nodes, target, source)?;
    line_doc_for(&siblings.nodes, start, target, source)
}

/// `_last_row`: a node's last row, a trailing newline in its extent left
/// out.
fn last_row(node: Node<'_>) -> usize {
    let end = node.end_position();
    if end.column == 0 && end.row > node.start_position().row {
        end.row - 1
    } else {
        end.row
    }
}

/// `_is_trailing`: whether the sibling at `index` starts on the row the one
/// before it ends on.
fn is_trailing(siblings: &[Node<'_>], index: usize) -> bool {
    index > 0 && last_row(siblings[index - 1]) == siblings[index].start_position().row
}

/// Whether `below` starts more than one row past where `above` ends: a
/// blank line between them. Rows as Python subtracts them, signed.
fn detached(above_row: usize, below: Node<'_>) -> bool {
    below.start_position().row as i64 - above_row as i64 > 1
}

/// `_doc_block_start`: the first comment of the block documenting
/// `siblings[target]`, walking up from it; Go interleaves nothing between a
/// doc and its declaration.
fn doc_block_start(siblings: &[Node<'_>], target: usize, source: &[u8]) -> Option<usize> {
    let index = target.checked_sub(1)?;
    let last = siblings[index];
    if is_trailing(siblings, index) {
        return None;
    }
    if !is_marked_comment(last, &stripped_text(last, source)) {
        return None;
    }
    if detached(last_row(last), siblings[index + 1]) {
        return None;
    }
    let mut index = index;
    while index >= 1 && continues_block(siblings, index, source) {
        index -= 1;
    }
    Some(index)
}

/// `_continues_block`: whether the comment above `siblings[index]` belongs
/// to the same doc block.
fn continues_block(siblings: &[Node<'_>], index: usize, source: &[u8]) -> bool {
    let above = siblings[index - 1];
    is_marked_comment(above, &stripped_text(above, source))
        && !detached(last_row(above), siblings[index])
        && !is_trailing(siblings, index - 1)
}

/// `_line_doc_for`: the content of the line comments from `start` up to
/// `target`, decoration and directives passed over.
fn line_doc_for(
    siblings: &[Node<'_>],
    start: usize,
    target: usize,
    source: &[u8],
) -> Option<String> {
    let mut lines = Vec::new();
    for candidate in &siblings[start..target] {
        let text = stripped_text(*candidate, source);
        if !is_marked_comment(*candidate, &text) || is_separator(&text) || is_directive(&text) {
            continue;
        }
        lines.push(strip_line(&text));
    }
    joined(lines)
}

// ----------------------------------------------------------------- module

/// `extract_module_docstring(root, GO)`: the run of `//` comments opening
/// the file, when it touches the `package` clause below it; None for a
/// detached one, a licence header by Go's convention. Go's spec skips
/// shebang nodes first, which the Go grammar has none of (the tests check),
/// so the first child is the one read.
pub fn module_docstring(root: Node<'_>, source: &[u8]) -> Option<String> {
    let children = children(root);
    let first = *children.first()?;
    if !is_marked_comment(first, &stripped_text(first, source)) {
        return None;
    }
    let (lines, last) = collect_line_block(&children, source);
    if !anchored(&children, last, source) {
        return None;
    }
    joined(lines)
}

/// `_collect_line_block` from the first child: the consecutive marked line
/// comments' content, and the last comment taken.
fn collect_line_block<'t>(children: &[Node<'t>], source: &[u8]) -> (Vec<String>, Node<'t>) {
    let mut lines = Vec::new();
    let mut last = children[0];
    for candidate in children {
        let text = stripped_text(*candidate, source);
        if ends_the_block(*candidate, &text, !lines.is_empty(), last, source) {
            break;
        }
        if !is_separator(&text) {
            let content = strip_line(&text);
            if !is_directive(&content) {
                lines.push(content);
            }
        }
        last = *candidate;
    }
    (lines, last)
}

/// `_ends_the_block`.
fn ends_the_block(
    candidate: Node<'_>,
    text: &str,
    begun: bool,
    last: Node<'_>,
    source: &[u8],
) -> bool {
    if !is_marked_comment(candidate, text) {
        return true;
    }
    if begun && candidate.start_position().row > content_end_row(last, source) + 1 {
        return true;
    }
    begun && is_separator(text)
}

/// `_content_end_row`: a node's last row carrying text, one up when its
/// extent ends in a newline.
fn content_end_row(node: Node<'_>, source: &[u8]) -> usize {
    let text = text(node, source);
    let trailing = &text[text.trim_end_matches([CARRIAGE_RETURN, LINE_FEED]).len()..];
    node.end_position()
        .row
        .saturating_sub(usize::from(trailing.contains(LINE_FEED)))
}

/// `_anchored`: whether the first child past the comment block is the
/// `package` clause, on the row right after it.
fn anchored(children: &[Node<'_>], last: Node<'_>, source: &[u8]) -> bool {
    let end_row = content_end_row(last, source);
    children
        .iter()
        .find(|candidate| candidate.start_position().row > end_row)
        .is_some_and(|candidate| {
            candidate.kind() == PACKAGE_CLAUSE && candidate.start_position().row == end_row + 1
        })
}

#[cfg(test)]
mod tests;
