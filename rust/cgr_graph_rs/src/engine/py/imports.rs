//! The import statements of a Python module as they are written: the modules
//! and names each takes, where it stands, whether it runs when the module is
//! imported and whether it may not run at all (`_parse_python_imports` in
//! `codebase_rag/parsers/import_processor.py`, before it resolves anything).
//!
//! Which module a statement means is not read here: that needs the files of
//! the project (docs/reports/PHASE4_PYTHON.md, section 4).

use tree_sitter::Node;

use super::extract::may_hold_statements;
use super::guards::Guards;
use super::scopes::is_field;
use super::syntax as py;
use crate::engine::go::extract::{children, named_children, text};
use crate::trees::Preorder;

/// Where a statement stands: its line from 1, its column, and its end's.
pub type Site = (usize, usize, usize, usize);

/// Why an import does not run when its module is imported
/// (`cs.ImportScope`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// A function or lambda body runs when it is called.
    Function,
    /// An `if TYPE_CHECKING:` body never runs (issue #2685).
    TypeChecking,
}

impl Scope {
    /// Its value in Python.
    pub fn value(self) -> &'static str {
        match self {
            Scope::Function => "function",
            Scope::TypeChecking => "type_checking",
        }
    }
}

/// A name a statement binds and what it is called where it comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    /// The name it is bound to here: an alias, else `name`.
    pub local: String,
}

/// What a statement imports, as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Written {
    /// `import a.b, c as d`: each module, and its alias.
    Modules(Vec<(String, Option<String>)>),
    /// `from ..a import b, c as d`, or `from a import *`.
    From {
        /// How many dots lead, 0 for an absolute import.
        dots: usize,
        /// The module after them, "" for none.
        module: String,
        items: Vec<Item>,
        star: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportStatement {
    pub site: Site,
    pub scope: Option<Scope>,
    /// Under an `if` or a `try`, so its names may be bound by another
    /// statement instead (`_is_conditional_import_node`).
    pub conditional: bool,
    pub written: Written,
}

/// An import statement's node, and the nodes around it, the outermost first.
struct Found<'t> {
    node: Node<'t>,
    around: Vec<Node<'t>>,
}

/// Every import of the module that binds or loads something, in the order
/// pass 2 reads them: the `import`s, then the `from` imports. With them, the
/// module's tests of the flag.
pub fn imports<'t>(root: Node<'t>, source: &'t [u8]) -> (Vec<ImportStatement>, Guards<'t>) {
    let (mut found, from): (Vec<Found<'_>>, Vec<Found<'_>>) = statements(root)
        .into_iter()
        .partition(|found| found.node.kind() == py::IMPORT_STATEMENT);
    found.extend(from);
    let nodes: Vec<Node<'_>> = found.iter().map(|found| found.node).collect();
    let mut guards = Guards::new(root, source, &nodes);
    let statements = found
        .into_iter()
        .filter_map(|Found { node, around }| {
            let written = written(node, source)?;
            let (start, end) = (node.start_position(), node.end_position());
            Some(ImportStatement {
                site: (start.row + 1, start.column, end.row + 1, end.column),
                scope: scope(node, &around, &mut guards),
                conditional: around
                    .iter()
                    .any(|node| [py::IF_STATEMENT, py::TRY_STATEMENT].contains(&node.kind())),
                written,
            })
        })
        .collect();
    (statements, guards)
}

fn statements(root: Node<'_>) -> Vec<Found<'_>> {
    let mut found = Vec::new();
    let mut around: Vec<Node<'_>> = Vec::new();
    let mut walk = Preorder::new(root);
    while let Some(node) = walk.next() {
        around.truncate(walk.depth());
        if [py::IMPORT_STATEMENT, py::IMPORT_FROM_STATEMENT].contains(&node.kind()) {
            found.push(Found {
                node,
                around: around.clone(),
            });
        }
        if may_hold_statements(node) {
            around.push(node);
        } else {
            walk.skip_children();
        }
    }
    found
}

/// `_python_import_scope`.
fn scope<'t>(import: Node<'t>, around: &[Node<'t>], guards: &mut Guards<'t>) -> Option<Scope> {
    let mut child = import;
    for (depth, node) in around.iter().enumerate().rev() {
        if [py::FUNCTION_DEFINITION, py::LAMBDA].contains(&node.kind()) {
            return Some(Scope::Function);
        }
        if never_runs(*node, child, &around[..depth], guards) {
            return Some(Scope::TypeChecking);
        }
        child = *node;
    }
    None
}

/// `_is_dead_type_checking_branch`: whether `branch` of an `if` or `elif`
/// runs only while a type checker reads the module.
fn never_runs<'t>(
    statement: Node<'t>,
    branch: Node<'t>,
    around: &[Node<'t>],
    guards: &mut Guards<'t>,
) -> bool {
    let condition = || statement.child_by_field_name(py::FIELD_CONDITION);
    let is_body = || is_field(statement, py::FIELD_CONSEQUENCE, branch);
    match statement.kind() {
        py::IF_STATEMENT if is_body() => guards.is_false(condition(), around),
        py::IF_STATEMENT => {
            [py::ELIF_CLAUSE, py::ELSE_CLAUSE].contains(&branch.kind())
                && guards.is_true(condition(), around)
        }
        py::ELIF_CLAUSE => is_body() && guards.is_false(condition(), around),
        _ => false,
    }
}

/// A field's text; None for a node without it or one that holds no text.
fn field(node: Node<'_>, name: &str, source: &[u8]) -> Option<String> {
    named(node.child_by_field_name(name)?, source)
}

fn named(node: Node<'_>, source: &[u8]) -> Option<String> {
    Some(text(node, source)).filter(|text| !text.is_empty())
}

/// What `statement` imports; None when it names nothing, as a damaged one
/// may.
fn written(statement: Node<'_>, source: &[u8]) -> Option<Written> {
    if statement.kind() == py::IMPORT_STATEMENT {
        let module = |child: Node<'_>| match child.kind() {
            py::ALIASED_IMPORT => {
                let name = field(child, py::FIELD_NAME, source)?;
                Some((name, Some(field(child, py::FIELD_ALIAS, source)?)))
            }
            py::DOTTED_NAME => Some((named(child, source)?, None)),
            _ => None,
        };
        let modules: Vec<_> = named_children(statement)
            .into_iter()
            .filter_map(module)
            .collect();
        return (!modules.is_empty()).then_some(Written::Modules(modules));
    }
    let (dots, module) = module_of(statement, source)?;
    let star = children(statement)
        .iter()
        .any(|child| child.kind() == py::WILDCARD_IMPORT);
    let mut cursor = statement.walk();
    let items: Vec<Item> = statement
        .children_by_field_name(py::FIELD_NAME, &mut cursor)
        .filter_map(|name| item(name, source))
        .collect();
    (star || !items.is_empty()).then_some(Written::From {
        dots,
        module,
        items,
        star,
    })
}

/// `_extract_python_from_module_name`, and the part of
/// `_resolve_relative_import` that reads the statement.
fn module_of(statement: Node<'_>, source: &[u8]) -> Option<(usize, String)> {
    let module = statement.child_by_field_name(py::FIELD_MODULE_NAME)?;
    match module.kind() {
        py::DOTTED_NAME => Some((0, named(module, source)?)),
        py::RELATIVE_IMPORT => {
            let (mut dots, mut name) = (0, String::new());
            for child in children(module) {
                match (child.kind(), named(child, source)) {
                    (py::IMPORT_PREFIX, Some(prefix)) => dots = prefix.chars().count(),
                    (py::DOTTED_NAME, Some(written)) => name = written,
                    _ => {}
                }
            }
            Some((dots, name))
        }
        _ => None,
    }
}

/// `_extract_single_python_import`.
fn item(node: Node<'_>, source: &[u8]) -> Option<Item> {
    let (name, local) = match node.kind() {
        py::DOTTED_NAME => {
            let name = named(node, source)?;
            (name.clone(), name)
        }
        py::ALIASED_IMPORT => (
            field(node, py::FIELD_NAME, source)?,
            field(node, py::FIELD_ALIAS, source)?,
        ),
        _ => return None,
    };
    Some(Item { name, local })
}

#[cfg(test)]
mod tests;
