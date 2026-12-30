//! What a write or a test in a JS/TS body says of the code after it:
//! `write_reach` (`codebase_rag/parsers/utils.py`), the reads a write comes
//! before, and `guarded_regions` (`type_guards.py`), the code that runs only
//! when a test holds.

use tree_sitter::Node;

use super::file::File;
use super::nodes::field_text;
use crate::engine::go::extract::named_children;
use crate::engine::js_ts::extract::{kind_in, same};
use crate::engine::js_ts::syntax as sx;

const AND: &str = "&&";
const OR: &str = "||";
/// The operators whose right side may not run (`_SHORT_CIRCUIT_OPERATORS`).
const SHORT_CIRCUIT: [&str; 6] = [AND, OR, "??", "&&=", "||=", "??="];
/// The statements control never passes the end of (`_CASE_TERMINATORS`).
const TERMINATORS: [&str; 4] = [
    sx::BREAK_STATEMENT,
    sx::RETURN_STATEMENT,
    sx::THROW_STATEMENT,
    sx::CONTINUE_STATEMENT,
];
const BRANCHES: [&str; 2] = [sx::IF_STATEMENT, sx::TERNARY_EXPRESSION];

/// A stretch of source after a write, and whether the write ran whenever
/// control is there.
pub struct Reach {
    pub start: usize,
    pub end: usize,
    pub is_certain: bool,
}

/// `write_reach`: the stretches from a write to `end`. Past a branch that
/// may have skipped the write it is no longer certain.
pub fn write_reach<'t>(file: &File<'t>, write: Node<'t>, end: usize) -> Vec<Reach> {
    let mut found = Vec::new();
    let mut start = write.end_byte();
    let mut is_certain = true;
    let mut current = write;
    while let Some(parent) = file
        .parent(current)
        .filter(|parent| parent.end_byte() <= end)
    {
        if let Some(join) = skipped_join(current, parent, file.source) {
            if start < current.end_byte() {
                found.push(Reach {
                    start,
                    end: current.end_byte(),
                    is_certain,
                });
            }
            start = join;
            is_certain = false;
        }
        current = parent;
    }
    if start < end {
        found.push(Reach {
            start,
            end,
            is_certain,
        });
    }
    found
}

/// `_skipped_write_join`: the byte from which a write in `current` may not
/// have run, `parent` running `current` only sometimes.
fn skipped_join(current: Node<'_>, parent: Node<'_>, source: &[u8]) -> Option<usize> {
    let holds = |field: &str| {
        parent
            .child_by_field_name(field)
            .is_some_and(|held| same(held, current))
    };
    match parent.kind() {
        sx::IF_STATEMENT | sx::TERNARY_EXPRESSION => {
            (!holds(sx::FIELD_CONDITION)).then(|| parent.end_byte())
        }
        sx::SWITCH_BODY => Some(if falls_through(current) {
            current.end_byte()
        } else {
            parent.end_byte()
        }),
        sx::BINARY_EXPRESSION | sx::AUGMENTED_ASSIGNMENT_EXPRESSION => {
            let operator = field_text(parent, sx::FIELD_OPERATOR, source)?;
            (SHORT_CIRCUIT.contains(&operator.as_str()) && holds(sx::FIELD_RIGHT))
                .then(|| parent.end_byte())
        }
        sx::WHILE_STATEMENT | sx::FOR_IN_STATEMENT => {
            holds(sx::FIELD_BODY).then(|| parent.end_byte())
        }
        sx::FOR_STATEMENT => {
            (holds(sx::FIELD_BODY) || holds(sx::FIELD_INCREMENT)).then(|| current.end_byte())
        }
        sx::TRY_STATEMENT => (current.kind() == sx::CATCH_CLAUSE).then(|| current.end_byte()),
        _ => None,
    }
}

/// `_switch_case_falls_through`: whether control can pass a case's end into
/// the next case.
fn falls_through(case: Node<'_>) -> bool {
    let mut current = case;
    loop {
        let last = named_children(current)
            .into_iter()
            .rfind(|child| child.kind() != sx::COMMENT);
        match last {
            None => return true,
            Some(last) if last.kind() == sx::STATEMENT_BLOCK => current = last,
            Some(last) => return !kind_in(last, &TERMINATORS),
        }
    }
}

/// `guarded_regions`: the code that runs only when `test` holds, followed
/// out while its truth decides the branch.
pub fn guarded_regions<'t>(file: &File<'t>, test: Node<'t>) -> Vec<(usize, usize)> {
    let mut regions = Vec::new();
    let mut is_true = true;
    let mut current = test;
    while let Some(parent) = file.parent(current) {
        if kind_in(parent, &BRANCHES) {
            branch_regions(file, parent, current, is_true, &mut regions);
            break;
        }
        if is_negation(parent) {
            is_true = !is_true;
        } else if requires(parent, is_true, file.source) {
            // A left operand decides whether the right one is read at all.
            if current.end_byte() < parent.end_byte() {
                regions.push((current.end_byte(), parent.end_byte()));
            }
        } else if parent.kind() != sx::PARENTHESIZED_EXPRESSION {
            break;
        }
        current = parent;
    }
    regions
}

fn is_negation(node: Node<'_>) -> bool {
    node.kind() == sx::UNARY_EXPRESSION
        && node.child(0).is_some_and(|token| token.kind() == sx::NOT)
}

/// `_requires`: whether each operand's truth is known from the whole's.
fn requires(node: Node<'_>, is_true: bool, source: &[u8]) -> bool {
    node.kind() == sx::BINARY_EXPRESSION
        && field_text(node, sx::FIELD_OPERATOR, source).as_deref()
            == Some(if is_true { AND } else { OR })
}

/// `_branch_regions`: the arm a condition chooses, and what follows an `if`
/// whose body leaves the block.
fn branch_regions<'t>(
    file: &File<'t>,
    branch: Node<'t>,
    test: Node<'t>,
    is_true: bool,
    regions: &mut Vec<(usize, usize)>,
) {
    let Some(consequence) = branch.child_by_field_name(sx::FIELD_CONSEQUENCE) else {
        return;
    };
    let is_condition = branch
        .child_by_field_name(sx::FIELD_CONDITION)
        .is_none_or(|condition| same(condition, test));
    if test.end_byte() > consequence.start_byte() || !is_condition {
        return;
    }
    let chosen = if is_true {
        sx::FIELD_CONSEQUENCE
    } else {
        sx::FIELD_ALTERNATIVE
    };
    let mut cursor = branch.walk();
    let mut parts = branch.children_by_field_name(chosen, &mut cursor);
    if let Some(first) = parts.next() {
        let last = parts.last().unwrap_or(first);
        regions.push((first.start_byte(), last.end_byte()));
    }
    if !is_true && exits(consequence) {
        let block = file
            .parent(branch)
            .filter(|block| block.kind() == sx::STATEMENT_BLOCK);
        regions.extend(block.map(|block| (branch.end_byte(), block.end_byte())));
    }
}

/// `_exits`: whether an arm ends in a `return` or a `throw`.
fn exits(arm: Node<'_>) -> bool {
    let last = (arm.kind() == sx::STATEMENT_BLOCK)
        .then(|| named_children(arm).pop())
        .flatten()
        .unwrap_or(arm);
    kind_in(last, &[sx::RETURN_STATEMENT, sx::THROW_STATEMENT])
}
