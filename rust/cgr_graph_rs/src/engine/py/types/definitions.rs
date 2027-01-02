//! Where a Python file defines each class, top-level function and method
//! (`codebase_rag/parsers/py/definition_index.py`): type inference reads a
//! callee's definition to learn what it returns, and finds it by its name.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::files::File;
use super::syntax_node::Syn;
use crate::engine::py::{kind_of, syntax as py};
use crate::trees::Preorder;

/// Statements that hold others of the same scope, and the two definitions,
/// which end the walk (`cs.PY_STATEMENT_CONTAINERS`).
const CONTAINERS: [&str; 15] = [
    py::BLOCK,
    py::CASE_CLAUSE,
    py::CLASS_DEFINITION,
    py::DECORATED_DEFINITION,
    py::ELIF_CLAUSE,
    py::ELSE_CLAUSE,
    py::EXCEPT_CLAUSE,
    py::FINALLY_CLAUSE,
    py::FOR_STATEMENT,
    py::FUNCTION_DEFINITION,
    py::IF_STATEMENT,
    py::MATCH_STATEMENT,
    py::TRY_STATEMENT,
    py::WHILE_STATEMENT,
    py::WITH_STATEMENT,
];
/// What a definition's path is made of.
const DEFINITIONS: [&str; 2] = [py::CLASS_DEFINITION, py::FUNCTION_DEFINITION];

/// The nodes of definitions by name, each name's in source order.
pub type NodesByName<'t> = HashMap<String, Vec<Node<'t>>>;
/// A class's methods by name, each the first of its name.
type Methods<'f> = HashMap<String, Syn<'f>>;

/// One file's definitions by name, each part found when it is first asked.
#[derive(Default)]
pub struct Definitions<'f> {
    assigned: OnceCell<HashMap<String, Option<Syn<'f>>>>,
    methods: RefCell<HashMap<String, Rc<Methods<'f>>>>,
}

/// `definition_name`.
pub fn definition_name(node: Syn<'_>) -> Option<String> {
    Some(node.field(py::FIELD_NAME)?.text().into_owned())
}

/// `_by_name`: every definition of the kind under `scope` in `source`, itself
/// included.
pub fn nodes_by_name<'t>(scope: Node<'t>, source: &[u8], kind: &str) -> NodesByName<'t> {
    let mut found: NodesByName<'t> = HashMap::new();
    for node in Preorder::new(scope).filter(|node| kind_of(*node) == kind) {
        if let Some(name) = node.child_by_field_name(py::FIELD_NAME) {
            let name = String::from_utf8_lossy(&source[name.byte_range()]);
            found.entry(name.into_owned()).or_default().push(node);
        }
    }
    found
}

/// `_enclosing_definition_path`: the names of the definitions from the
/// outermost in to `node`; none when one of them has none.
fn definition_path(node: Syn<'_>) -> Vec<String> {
    let own = std::iter::once(node).chain(node.around());
    let named = own.filter(|node| node.one_of(&DEFINITIONS));
    let mut names: Vec<String> = match named.map(definition_name).collect() {
        Some(names) => names,
        None => return Vec::new(),
    };
    names.reverse();
    names
}

impl<'f> File<'f> {
    fn index(&'f self) -> &'f Definitions<'f> {
        self.definitions.get_or_init(Definitions::default)
    }

    /// `_module_bindings`: the names the module's own statements define or
    /// assign, each with what it is assigned if that is its one assignment,
    /// made on every way through the module.
    fn module_bindings(&'f self) -> &'f HashMap<String, Option<Syn<'f>>> {
        self.index().assigned.get_or_init(|| {
            let root = self.root();
            let mut bindings = HashMap::new();
            let mut pending = root.named();
            while let Some(statement) = pending.pop() {
                if statement.one_of(&DEFINITIONS) {
                    if let Some(name) = statement.name() {
                        bindings.insert(name.into_owned(), None);
                    }
                } else if statement.one_of(&CONTAINERS) {
                    pending.extend(statement.named());
                } else if statement.is(py::EXPRESSION_STATEMENT) {
                    bind_assignment(statement, root, &mut bindings);
                }
            }
            bindings
        })
    }

    /// `assigned_value`: the right side of the name's one assignment in the
    /// module.
    pub fn assigned_value(&'f self, name: &str) -> Option<Syn<'f>> {
        *self.module_bindings().get(name)?
    }

    /// `annotation_alias`: what `Build = Callable[..., T]` stands for.
    pub fn annotation_alias(&'f self, name: &str) -> Option<String> {
        let value = self.assigned_value(name)?;
        value.is(py::SUBSCRIPT).then(|| value.text().into_owned())
    }

    /// `redefines_import`.
    pub fn redefines_import(&'f self, name: &str) -> bool {
        self.module_bindings().contains_key(name)
    }

    fn classes_named(&'f self, name: &str) -> impl Iterator<Item = Syn<'f>> {
        let classes = self.held.classes().get(name).into_iter().flatten();
        classes.map(|class| self.at(*class))
    }

    /// `class_node`: the first class of the name, at any depth.
    pub fn class_named(&'f self, name: &str) -> Option<Syn<'f>> {
        self.classes_named(name).next()
    }

    /// `qualified_class_node`: the first class that stands where the
    /// definitions named `path` lead.
    pub fn class_at(&'f self, path: &[&str]) -> Option<Syn<'f>> {
        self.classes_named(path.last()?)
            .find(|class| definition_path(*class) == path)
    }

    /// `top_level_function`: the first function of the name with no class or
    /// function around it.
    pub fn top_level_function(&'f self, name: &str) -> Option<Syn<'f>> {
        let functions = self.held.functions().get(name)?.iter();
        functions
            .map(|function| self.at(*function))
            .find(|function| !function.around().any(|node| node.one_of(&DEFINITIONS)))
    }

    /// `method`: the first function named `method` in the body of the first
    /// class named `class` that has one.
    pub fn method(&'f self, class: &str, method: &str) -> Option<Syn<'f>> {
        let known = self.index().methods.borrow().get(class).cloned();
        let methods = known.unwrap_or_else(|| {
            let mut methods: Methods<'f> = HashMap::new();
            let bodies = self.classes_named(class);
            for body in bodies.filter_map(|class| class.field(py::FIELD_BODY)) {
                for (name, nodes) in nodes_by_name(body.node, self.source, py::FUNCTION_DEFINITION)
                {
                    methods.entry(name).or_insert(self.at(nodes[0]));
                }
            }
            let methods = Rc::new(methods);
            let mut held = self.index().methods.borrow_mut();
            held.insert(class.to_owned(), Rc::clone(&methods));
            methods
        });
        methods.get(method).copied()
    }
}

/// `_bind_assignment`.
fn bind_assignment<'f>(
    statement: Syn<'f>,
    root: Syn<'f>,
    bindings: &mut HashMap<String, Option<Syn<'f>>>,
) {
    let Some(assignment) = statement.first() else {
        return;
    };
    if !assignment.one_of(&[py::ASSIGNMENT, py::AUGMENTED_ASSIGNMENT]) {
        return;
    }
    let target = assignment.field(py::FIELD_LEFT);
    let Some(target) = target.filter(|left| left.is(py::IDENTIFIER)) else {
        return;
    };
    let name = target.text();
    if name.is_empty() {
        return;
    }
    let is_plain = assignment.is(py::ASSIGNMENT) && statement.parent() == Some(root);
    let value = (is_plain && !bindings.contains_key(name.as_ref()))
        .then(|| assignment.field(py::FIELD_RIGHT))
        .flatten();
    bindings.insert(name.into_owned(), value);
}
