//! Whether a Python module's `TYPE_CHECKING` test is surely false when the
//! module is imported (`_PythonTypingGuardIndex` in
//! `codebase_rag/parsers/import_processor.py`): what a name may be bound to
//! where the test reads it, in the class bodies around the test and in the
//! module, statement by statement.

use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::scopes::first_named;
use super::syntax as py;
use crate::engine::go::extract::named_children;

/// The flag only a type checker sets (`cs.PY_TYPE_CHECKING`) and the modules
/// that hold it (`_PY_TYPING_MODULES`).
const TYPE_CHECKING: &str = "TYPE_CHECKING";
const TYPING_MODULES: [&str; 2] = ["typing", "typing_extensions"];
const FALSE: &[u8] = b"False";
const DOT: char = '.';

/// Statements whose body may not run, so a binding inside one may not be the
/// one in force at a later test (`_PY_BRANCHING`).
const BRANCHING: [&str; 5] = [
    py::IF_STATEMENT,
    py::FOR_STATEMENT,
    py::WHILE_STATEMENT,
    py::TRY_STATEMENT,
    py::MATCH_STATEMENT,
];
/// What holds statements of the scope it sits in (`_PY_SCOPE_CONTAINERS`).
const CONTAINERS: [&str; 12] = [
    py::BLOCK,
    py::IF_STATEMENT,
    py::ELIF_CLAUSE,
    py::ELSE_CLAUSE,
    py::TRY_STATEMENT,
    py::EXCEPT_CLAUSE,
    py::FINALLY_CLAUSE,
    py::WITH_STATEMENT,
    py::FOR_STATEMENT,
    py::WHILE_STATEMENT,
    py::MATCH_STATEMENT,
    py::CASE_CLAUSE,
];
const DEFINITIONS: [&str; 2] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION];
/// The targets an unpacking assignment pairs with a value's parts
/// (`cs.PY_UNPACKING_TARGET_TYPES`, `cs.PY_UNPACKING_VALUE_TYPES`).
const UNPACKING_TARGETS: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];
const UNPACKING_VALUES: [&str; 3] = [py::EXPRESSION_LIST, py::TUPLE, py::LIST];

/// What a name may be bound to, as a set: a guard asks only whether all of
/// it is one of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Bound(u8);

impl Bound {
    /// A name spelled `TYPE_CHECKING` that nothing the walk sees binds.
    const NAMED: Bound = Bound(1);
    /// `= False`.
    const FALSE: Bound = Bound(1 << 1);
    /// The constant of a typing module.
    const FLAG: Bound = Bound(1 << 2);
    /// A typing module.
    const MODULE: Bound = Bound(1 << 3);
    const OTHER: Bound = Bound(1 << 4);

    fn with(self, other: Bound) -> Bound {
        Bound(self.0 | other.0)
    }

    fn is_within(self, other: Bound) -> bool {
        self.0 & !other.0 == 0
    }

    /// What a name is bound to that an import binds to `target`, or that
    /// nothing binds and is spelled `target`.
    fn to(target: &[u8]) -> Bound {
        let Ok(target) = std::str::from_utf8(target) else {
            return Bound::OTHER;
        };
        let flag = target
            .strip_suffix(TYPE_CHECKING)
            .and_then(|module| module.strip_suffix(DOT));
        if target == TYPE_CHECKING {
            Bound::NAMED
        } else if TYPING_MODULES.contains(&target) {
            Bound::MODULE
        } else if flag.is_some_and(|module| TYPING_MODULES.contains(&module)) {
            Bound::FLAG
        } else {
            Bound::OTHER
        }
    }
}

/// One statement's binding of a name: where the statement starts, whether it
/// may not run, and what it binds the name to.
#[derive(Debug, Clone, Copy)]
struct Binding {
    start: usize,
    branched: bool,
    bound: Bound,
}

/// What each name of one scope may be bound to after each statement that
/// binds it (`_ScopeBindingTable`): the statements' starts with the set, in
/// source order.
type Table<'t> = HashMap<&'t [u8], Vec<(usize, Bound)>>;

/// `_build_active_table`.
fn in_force(mut bindings: Vec<Binding>) -> Vec<(usize, Bound)> {
    bindings.sort_by_key(|binding| binding.start);
    let mut table: Vec<(usize, Bound)> = Vec::new();
    let mut active = Bound::default();
    for Binding {
        start,
        branched,
        bound,
    } in bindings
    {
        active = if branched { active.with(bound) } else { bound };
        match table.last_mut() {
            Some((at, held)) if *at == start => *held = active,
            _ => table.push((start, active)),
        }
    }
    table
}

/// `unparenthesized`.
pub fn in_parens(node: Option<Node<'_>>) -> Option<Node<'_>> {
    let mut node = node?;
    while node.kind() == py::PARENTHESIZED_EXPRESSION {
        node = first_named(node)?;
    }
    Some(node)
}

/// The module's tests of the flag. Its scopes are read once a test asks.
pub struct Guards<'t> {
    root: Node<'t>,
    source: &'t [u8],
    /// The names an import anywhere in the module binds to the flag or to a
    /// typing module, which no other name can be read as.
    flags: HashSet<&'t [u8]>,
    modules: HashSet<&'t [u8]>,
    scopes: HashMap<usize, Table<'t>>,
}

impl<'t> Guards<'t> {
    /// `_PythonTypingGuardIndex.from_imports`: the guards of a module that
    /// holds the import statements `imports`.
    pub fn new(root: Node<'t>, source: &'t [u8], imports: &[Node<'t>]) -> Self {
        let mut guards = Guards {
            root,
            source,
            flags: HashSet::from([TYPE_CHECKING.as_bytes()]),
            modules: TYPING_MODULES.iter().map(|name| name.as_bytes()).collect(),
            scopes: HashMap::new(),
        };
        for statement in imports {
            for (name, bound) in guards.bindings(*statement) {
                if bound == Bound::FLAG {
                    guards.flags.insert(name);
                } else if bound == Bound::MODULE {
                    guards.modules.insert(name);
                }
            }
        }
        guards
    }

    fn text(&self, node: Node<'t>) -> &'t [u8] {
        &self.source[node.byte_range()]
    }

    fn field_text(&self, node: Node<'t>, field: &str) -> &'t [u8] {
        node.child_by_field_name(field)
            .map_or(&[], |found| self.text(found))
    }

    /// `_is_type_checking_test`: whether `condition` is the flag, alone or as
    /// a typing module's attribute. `around` are the nodes around it, the
    /// outermost first.
    pub fn is_false(&mut self, condition: Option<Node<'t>>, around: &[Node<'t>]) -> bool {
        let Some(test) = in_parens(condition) else {
            return false;
        };
        match test.kind() {
            py::IDENTIFIER => {
                let name = self.text(test);
                if !self.flags.contains(name) {
                    return false;
                }
                let bound = self.bound_at(test, name, around);
                let harmless = if name == TYPE_CHECKING.as_bytes() {
                    Bound::NAMED.with(Bound::FALSE).with(Bound::FLAG)
                } else {
                    Bound::FLAG
                };
                bound.is_within(harmless)
            }
            py::ATTRIBUTE => {
                let owner = in_parens(test.child_by_field_name(py::FIELD_OBJECT))
                    .filter(|owner| owner.kind() == py::IDENTIFIER);
                let Some(owner) = owner else {
                    return false;
                };
                let head = self.text(owner);
                self.field_text(test, py::FIELD_ATTRIBUTE) == TYPE_CHECKING.as_bytes()
                    && self.modules.contains(head)
                    && self.bound_at(test, head, around).is_within(Bound::MODULE)
            }
            _ => false,
        }
    }

    /// `_is_negated_type_checking_test`: `not` of the same.
    pub fn is_true(&mut self, condition: Option<Node<'t>>, around: &[Node<'t>]) -> bool {
        in_parens(condition)
            .filter(|test| test.kind() == py::NOT_OPERATOR)
            .is_some_and(|test| self.is_false(test.child_by_field_name(py::FIELD_ARGUMENT), around))
    }

    /// What `name` may be bound to at `test`: by the innermost class body
    /// around it that binds it before, else by the module.
    fn bound_at(&mut self, test: Node<'t>, name: &'t [u8], around: &[Node<'t>]) -> Bound {
        let classes = around
            .iter()
            .rev()
            .filter(|node| node.kind() == py::CLASS_DEFINITION)
            .filter_map(|class| class.child_by_field_name(py::FIELD_BODY));
        let scopes: Vec<Node<'t>> = classes.chain([self.root]).collect();
        for scope in scopes {
            let table = self.table(scope).get(name);
            let before = table.and_then(|table| {
                let at = table.partition_point(|(start, _)| *start < test.start_byte());
                table[..at].last()
            });
            if let Some((_, bound)) = before {
                return *bound;
            }
        }
        Bound::to(name)
    }

    fn table(&mut self, scope: Node<'t>) -> &Table<'t> {
        if !self.scopes.contains_key(&scope.id()) {
            let table = self.scan(scope);
            self.scopes.insert(scope.id(), table);
        }
        &self.scopes[&scope.id()]
    }

    /// `_scan_python_scope_bindings`: one walk of a scope's statements, those
    /// of a definition inside it left out. Of the module only the names bound
    /// to the flag or to a typing module are kept: a guard asks for no other.
    fn scan(&self, scope: Node<'t>) -> Table<'t> {
        let mut bindings: HashMap<&'t [u8], Vec<Binding>> = HashMap::new();
        let mut pending: Vec<(Node<'t>, bool)> = Vec::new();
        let reversed = |node: Node<'t>, branched: bool| {
            let children = named_children(node).into_iter().rev();
            children.map(move |child| (child, branched))
        };
        pending.extend(reversed(scope, false));
        while let Some((statement, branched)) = pending.pop() {
            let start = statement.start_byte();
            let mut bind = |name, bound| {
                let binding = Binding {
                    start,
                    branched,
                    bound,
                };
                bindings.entry(name).or_default().push(binding);
            };
            if let Some(definition) = definition(statement) {
                let name = self.field_text(definition, py::FIELD_NAME);
                if !name.is_empty() {
                    bind(name, Bound::OTHER);
                }
                continue;
            }
            for (name, bound) in self.bindings(statement) {
                bind(name, bound);
            }
            if CONTAINERS.contains(&statement.kind()) {
                let inner = branched || BRANCHING.contains(&statement.kind());
                pending.extend(reversed(statement, inner));
            }
        }
        let is_root = scope.id() == self.root.id();
        let asked = |name: &[u8], bindings: &[Binding]| {
            !is_root
                || name == TYPE_CHECKING.as_bytes()
                || Bound::to(name) == Bound::MODULE
                || bindings
                    .iter()
                    .any(|binding| [Bound::FLAG, Bound::MODULE].contains(&binding.bound))
        };
        bindings
            .into_iter()
            .filter(|(name, bindings)| asked(name, bindings))
            .map(|(name, bindings)| (name, in_force(bindings)))
            .collect()
    }

    /// `_collect_statement_bindings`: the names a statement binds and what
    /// to.
    fn bindings(&self, statement: Node<'t>) -> Vec<(&'t [u8], Bound)> {
        let mut found = match statement.kind() {
            py::IMPORT_STATEMENT => self.imported_modules(statement),
            py::IMPORT_FROM_STATEMENT => self.imported_names(statement),
            py::EXPRESSION_STATEMENT => named_children(statement)
                .into_iter()
                .filter(|child| child.kind() == py::ASSIGNMENT)
                .flat_map(|assignment| self.assigned(assignment))
                .collect(),
            py::DELETE_STATEMENT => named_children(statement)
                .into_iter()
                .filter_map(|child| in_parens(Some(child)))
                .filter(|target| target.kind() == py::IDENTIFIER)
                .map(|target| (self.text(target), Bound::OTHER))
                .collect(),
            _ => Vec::new(),
        };
        found.retain(|(name, _)| !name.is_empty());
        found
    }

    fn imported_modules(&self, statement: Node<'t>) -> Vec<(&'t [u8], Bound)> {
        let bound = |child: Node<'t>| match child.kind() {
            py::ALIASED_IMPORT => Some((
                self.field_text(child, py::FIELD_ALIAS),
                Bound::to(self.field_text(child, py::FIELD_NAME)),
            )),
            py::DOTTED_NAME => {
                let module = self.text(child);
                let head = module.split(|byte| *byte == b'.').next()?;
                Some((head, Bound::to(head)))
            }
            _ => None,
        };
        named_children(statement)
            .into_iter()
            .filter_map(bound)
            .collect()
    }

    fn imported_names(&self, statement: Node<'t>) -> Vec<(&'t [u8], Bound)> {
        let module = self.field_text(statement, py::FIELD_MODULE_NAME);
        let mut cursor = statement.walk();
        let names = statement.children_by_field_name(py::FIELD_NAME, &mut cursor);
        names
            .map(|name| {
                let member = name.child_by_field_name(py::FIELD_NAME).unwrap_or(name);
                let target = name.child_by_field_name(py::FIELD_ALIAS).unwrap_or(name);
                let full = [module, self.text(member)].join(&b'.');
                (self.text(target), Bound::to(&full))
            })
            .collect()
    }

    /// `_collect_single_assignment_bindings`: what `a = b = value` binds.
    fn assigned(&self, assignment: Node<'t>) -> Vec<(&'t [u8], Bound)> {
        let mut targets = Vec::new();
        let mut value = assignment;
        while value.kind() == py::ASSIGNMENT {
            let Some(right) = value.child_by_field_name(py::FIELD_RIGHT) else {
                return Vec::new();
            };
            targets.extend(value.child_by_field_name(py::FIELD_LEFT));
            value = right;
        }
        targets
            .into_iter()
            .flat_map(|target| self.assigned_to(target, value))
            .collect()
    }

    /// `_collect_target_assignment_bindings`.
    fn assigned_to(&self, left: Node<'t>, right: Node<'t>) -> Vec<(&'t [u8], Bound)> {
        let bound = |value: Node<'t>| {
            if self.text(value) == FALSE {
                Bound::FALSE
            } else {
                Bound::OTHER
            }
        };
        if let Some(name) = in_parens(Some(left)).filter(|name| name.kind() == py::IDENTIFIER) {
            return vec![(self.text(name), bound(right))];
        }
        if !UNPACKING_TARGETS.contains(&left.kind()) {
            return Vec::new();
        }
        let targets = named_children(left);
        let values = if UNPACKING_VALUES.contains(&right.kind()) {
            named_children(right)
        } else {
            Vec::new()
        };
        let paired = values.len() == targets.len();
        targets
            .into_iter()
            .enumerate()
            .map(|(at, target)| {
                let value = if paired { values[at] } else { right };
                (self.text(target), bound(value))
            })
            .collect()
    }
}

/// `_python_definition`: the function or class a statement defines, through
/// its decorators.
fn definition(statement: Node<'_>) -> Option<Node<'_>> {
    let defined = if statement.kind() == py::DECORATED_DEFINITION {
        statement
            .child_by_field_name(py::FIELD_DEFINITION)
            .unwrap_or(statement)
    } else {
        statement
    };
    DEFINITIONS.contains(&defined.kind()).then_some(defined)
}
