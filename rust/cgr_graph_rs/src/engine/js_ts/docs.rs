//! A JS/TS definition's documentation and its file's, as pass 2 writes them
//! on the nodes (`docstring`): ports of `extract_definition_docstring` in
//! `codebase_rag/parsers/definition_docstring.py` and of
//! `extract_module_docstring` in `codebase_rag/parsers/module_docstring.py`,
//! for the JS/TS `ModuleDocSpec` alone, rule for rule.
//!
//! JS/TS documents with JSDoc alone: a block comment opened `/**` (or
//! Doxygen's `/*!`). A `//` comment is never documentation, nor is `///`,
//! which is TypeScript's reference directive. A definition's doc is the
//! block comment directly above it, or above the one declaration that wraps
//! it (`export`, `const f = ...`, `exports.f = ...`); a file's is the block
//! comment that opens it, unless it touches the declaration below it, whose
//! doc it then is.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use regex::Regex;
use std::sync::OnceLock;
use tree_sitter::Node;

use super::syntax as sx;
use crate::engine::go::docs::is_directive;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::ignore::python_str::{rstrip, splitlines, strip};

/// The node kinds a doc comment can be (`_C_STYLE_BLOCK`).
const BLOCK_TYPES: [&str; 2] = [sx::COMMENT, "block_comment"];
/// What marks one as documentation (`_DOC_BLOCK_MARKERS`).
const BLOCK_MARKERS: [&str; 2] = ["/**", "/*!"];
/// What may precede a file's doc (`_SHEBANGS`).
const SHEBANGS: [&str; 3] = [sx::HASH_BANG_LINE, "shebang", "shebang_directive"];
/// The declarations a doc touching them documents (`_JS_DECLS`).
const DECLARATIONS: [&str; 8] = [
    sx::CLASS_DECLARATION,
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::ENUM_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::AMBIENT_DECLARATION,
];
/// The statements that may bind a function or class (`_JS_BINDINGS`).
const BINDINGS: [&str; 3] = [
    sx::LEXICAL_DECLARATION,
    sx::VARIABLE_DECLARATION,
    sx::EXPRESSION_STATEMENT,
];
/// What a value passes through unchanged (`_JS_TRANSPARENT`).
const TRANSPARENT: [&str; 5] = [
    sx::PARENTHESIZED_EXPRESSION,
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::TYPE_ASSERTION,
];
/// The values that make a binding a definition (`_JS_FUNCTION_VALUES`).
const DEFINITION_VALUES: [&str; 5] = [
    sx::ARROW_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    "function",
    sx::GENERATOR_FUNCTION,
    sx::CLASS,
];
/// The wrappers a definition's doc is written above (`_JS_WRAPPERS`).
const WRAPPERS: [&str; 11] = [
    sx::EXPORT_STATEMENT,
    sx::LEXICAL_DECLARATION,
    sx::VARIABLE_DECLARATION,
    sx::VARIABLE_DECLARATOR,
    sx::EXPRESSION_STATEMENT,
    sx::ASSIGNMENT_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::TYPE_ASSERTION,
];
const LINE_FEED: char = '\n';
const CARRIAGE_RETURN: char = '\r';
/// Between a doc's lines, as Python joins them.
const LINE_BREAK: &str = "\n";
/// What closes a block comment (`_strip_block_close`).
const CLOSE: char = '/';
const STAR: char = '*';

fn kind_in(node: Node<'_>, kinds: &[&str]) -> bool {
    kinds.contains(&node.kind())
}

/// `safe_decode_with_fallback(node).strip()`.
fn stripped_text(node: Node<'_>, source: &[u8]) -> String {
    strip(&text(node, source)).to_owned()
}

/// `_is_marked(text, _DOC_BLOCK_MARKERS)` of a block comment.
fn is_doc_block(node: Node<'_>, stripped: &str) -> bool {
    kind_in(node, &BLOCK_TYPES) && BLOCK_MARKERS.iter().any(|m| stripped.starts_with(m))
}

/// `_BLOCK_OPEN`, `^/\*+!?`, and `_BLOCK_LINE_PREFIX`, `^\s*\*+/?\s?`, as
/// Python's `re` reads them: its `\s` is `str.isspace`, which also takes
/// the information separators U+001C to U+001F that Unicode's White_Space
/// leaves out (`python_str::is_space`).
fn block_open() -> &'static Regex {
    static OPEN: OnceLock<Regex> = OnceLock::new();
    OPEN.get_or_init(|| Regex::new(r"^/\*+!?").expect("a valid pattern"))
}

fn block_line_prefix() -> &'static Regex {
    static PREFIX: OnceLock<Regex> = OnceLock::new();
    PREFIX
        .get_or_init(|| Regex::new(r"^[\s\x1c-\x1f]*\*+/?[\s\x1c-\x1f]?").expect("a valid pattern"))
}

/// `_strip_block_close`: a trailing `*/`, all its asterisks, taken off.
fn strip_block_close(body: &str) -> &str {
    if !body.ends_with(CLOSE) {
        return body;
    }
    let mut index = body.len() - 1;
    while index > 0 && body[..index].ends_with(STAR) {
        index -= 1;
    }
    &body[..index]
}

/// `_clean_block` of a C-style block comment: its delimiters and each
/// line's leading asterisks gone, blank lines at either end dropped.
pub fn clean_block(text: &str) -> String {
    let opened = block_open().replace(text, "");
    let body = strip_block_close(&opened);
    let lines: Vec<String> = splitlines(body)
        .map(|line| block_line_prefix().replace(line, "").into_owned())
        .collect();
    // The blank lines at either end are dropped by slicing, not by removing
    // them one at a time, which shifts the rest each time: a block of many
    // blank lines would cost their square.
    let is_text = |line: &String| !strip(line).is_empty();
    let Some(first) = lines.iter().position(is_text) else {
        return String::new();
    };
    let last = lines.iter().rposition(is_text).unwrap_or(first);
    let joined = lines[first..=last]
        .iter()
        .map(|line| rstrip(line))
        .collect::<Vec<_>>()
        .join(LINE_BREAK);
    strip(&joined).to_owned()
}

/// A cleaned block as the doc it is: None for an empty one or a directive.
fn as_doc(cleaned: String) -> Option<String> {
    (!cleaned.is_empty() && !is_directive(&cleaned)).then_some(cleaned)
}

// ------------------------------------------------------------ definitions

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

/// A parent's children, and the place of each position key among them.
struct Siblings<'t> {
    nodes: Vec<Node<'t>>,
    places: HashMap<PositionKey, Option<usize>>,
    /// How many of them are of each kind, which says whether a wrapper
    /// holds one definition alone (`climb_wrappers`).
    kinds: HashMap<&'t str, usize>,
}

/// Each parent's siblings, gathered once per file (`_sibling_index`).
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
        let mut kinds: HashMap<&'t str, usize> = HashMap::new();
        for (at, node) in nodes.iter().enumerate() {
            places
                .entry(position_key(*node))
                .and_modify(|place| *place = None)
                .or_insert(Some(at));
            *kinds.entry(node.kind()).or_default() += 1;
        }
        let siblings = Rc::new(Siblings {
            nodes,
            places,
            kinds,
        });
        self.parents
            .borrow_mut()
            .insert(parent.id(), Rc::clone(&siblings));
        siblings
    }
}

/// `extract_definition_docstring(node, JS)`: the doc comment above the
/// definition or the one declaration wrapping it, or None.
pub fn definition_docstring<'t>(
    node: Node<'t>,
    source: &[u8],
    index: &SiblingIndex<'t>,
) -> Option<String> {
    documented_at(climb_wrappers(node, index), source, index)
}

/// `_climb_wrappers`: up through each wrapper holding exactly one child of
/// the node's kind, so `const a = () => {}, b = () => {}` is not climbed.
/// Each wrapper's children are counted by kind once (`SiblingIndex`), so a
/// declaration binding many functions is not read whole for each of them.
fn climb_wrappers<'t>(node: Node<'t>, index: &SiblingIndex<'t>) -> Node<'t> {
    let mut node = node;
    while let Some(parent) = node.parent().filter(|parent| kind_in(*parent, &WRAPPERS)) {
        let same = index
            .of(parent)
            .kinds
            .get(node.kind())
            .copied()
            .unwrap_or_default();
        if same != 1 {
            break;
        }
        node = parent;
    }
    node
}

/// `_documented_at`: the doc block among `node`'s siblings above it.
fn documented_at<'t>(node: Node<'t>, source: &[u8], index: &SiblingIndex<'t>) -> Option<String> {
    let siblings = index.of(node.parent()?);
    let target = (*siblings.places.get(&position_key(node))?)?;
    let start = doc_block_start(&siblings.nodes, target, source)?;
    as_doc(clean_block(&stripped_text(siblings.nodes[start], source)))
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

/// `_doc_block_start` for a spec with no line form: the doc block right
/// above `siblings[target]`, touching it; JS/TS interleaves nothing between
/// a doc and its declaration.
fn doc_block_start(siblings: &[Node<'_>], target: usize, source: &[u8]) -> Option<usize> {
    let index = target.checked_sub(1)?;
    let last = siblings[index];
    if is_trailing(siblings, index) || !is_doc_block(last, &stripped_text(last, source)) {
        return None;
    }
    let gap = siblings[index + 1].start_position().row as i64 - last_row(last) as i64;
    (gap <= 1).then_some(index)
}

// ----------------------------------------------------------------- module

/// `extract_module_docstring(root, JS)`: the block doc opening the file,
/// past a shebang, when it describes the file rather than the declaration
/// it touches.
pub fn module_docstring(root: Node<'_>, source: &[u8]) -> Option<String> {
    let children = children(root);
    let index = children
        .iter()
        .position(|child| !kind_in(*child, &SHEBANGS))?;
    let node = children[index];
    let stripped = stripped_text(node, source);
    if !is_doc_block(node, &stripped) || documents_declaration(&children, index, node, source) {
        return None;
    }
    as_doc(clean_block(&stripped))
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

/// `_documents_declaration`: whether the first node past the comment, on
/// its row or the next, is a declaration, a bare definition, or a binding
/// of one.
fn documents_declaration(
    children: &[Node<'_>],
    index: usize,
    last: Node<'_>,
    source: &[u8],
) -> bool {
    let end_row = content_end_row(last, source);
    let end_column = last.end_position().column;
    for candidate in &children[index..] {
        let start = candidate.start_position();
        if start.row < end_row || (start.row == end_row && start.column <= end_column) {
            continue;
        }
        if start.row > end_row + 1 {
            return false;
        }
        let unwrapped = unwrap_transparent(unwrap_export(*candidate));
        return kind_in(unwrapped, &DECLARATIONS)
            || kind_in(unwrapped, &DEFINITION_VALUES)
            || binds_a_definition(unwrapped);
    }
    false
}

/// `_binds_a_definition`: a binding statement any of whose values is a
/// function or class.
fn binds_a_definition(node: Node<'_>) -> bool {
    if !kind_in(node, &BINDINGS) {
        return false;
    }
    let (holder, field) = if node.kind() == sx::EXPRESSION_STATEMENT {
        (sx::ASSIGNMENT_EXPRESSION, sx::FIELD_RIGHT)
    } else {
        (sx::VARIABLE_DECLARATOR, sx::FIELD_VALUE)
    };
    children(node)
        .into_iter()
        .filter(|child| child.kind() == holder)
        .filter_map(|child| child.child_by_field_name(field))
        .any(|value| kind_in(unwrap_transparent(value), &DEFINITION_VALUES))
}

/// `_unwrap_transparent`: the value inside the transparent wrappers, the
/// first named child of each that is not its type arguments.
fn unwrap_transparent(node: Node<'_>) -> Node<'_> {
    let mut node = node;
    while kind_in(node, &TRANSPARENT) {
        let Some(inner) = children(node)
            .into_iter()
            .find(|child| child.is_named() && child.kind() != sx::TYPE_ARGUMENTS)
        else {
            return node;
        };
        node = inner;
    }
    node
}

/// `_unwrap_export`: the declaration an `export` wraps, its last named
/// child.
fn unwrap_export(node: Node<'_>) -> Node<'_> {
    let mut node = node;
    while node.kind() == sx::EXPORT_STATEMENT {
        let Some(last) = named_children(node).pop() else {
            return node;
        };
        node = last;
    }
    node
}

#[cfg(test)]
mod tests;
