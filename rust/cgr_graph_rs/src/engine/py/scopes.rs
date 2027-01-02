//! What each occurrence of a name in a Python module does with it and whose
//! name it is, by Python's scope rules (`_python_name_use` and its helpers
//! in `codebase_rag/parsers/import_processor.py`), which the reader of
//! `__all__` (`dunder_all`) goes by.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use tree_sitter::Node;

use super::syntax as py;
use crate::engine::go::extract::{children, named_children};
use crate::trees::Preorder;

/// Nodes whose `left` field holds what they bind (`cs.PY_LEFT_BINDERS`, and
/// a comprehension's `for`).
const LEFT_BINDERS: [&str; 4] = [
    py::ASSIGNMENT,
    py::AUGMENTED_ASSIGNMENT,
    py::FOR_STATEMENT,
    py::FOR_IN_CLAUSE,
];
/// Nodes whose `name` field does (`cs.PY_NAME_BINDERS`, and the parameters
/// with a default).
const NAME_BINDERS: [&str; 5] = [
    py::NAMED_EXPRESSION,
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
    py::DEFAULT_PARAMETER,
    py::TYPED_DEFAULT_PARAMETER,
];
/// Nodes whose `alias` field does.
const ALIAS_BINDERS: [&str; 2] = [py::AS_PATTERN, py::ALIASED_IMPORT];
/// Nodes that bind every name they hold (`_PY_BINDING_HOLDERS`).
const BINDING_HOLDERS: [&str; 6] = [
    py::PARAMETERS,
    py::LAMBDA_PARAMETERS,
    py::DELETE_STATEMENT,
    py::CASE_PATTERN,
    py::KEYWORD_PATTERN,
    py::SPLAT_PATTERN,
];
const IMPORTS: [&str; 2] = [py::IMPORT_STATEMENT, py::IMPORT_FROM_STATEMENT];
/// The shapes a target is spelled in, climbed to reach what binds it
/// (`_PY_TARGET_SHAPES`).
const TARGET_SHAPES: [&str; 12] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::AS_PATTERN_TARGET,
    py::TUPLE,
    py::LIST,
    py::PARENTHESIZED_EXPRESSION,
    py::EXPRESSION_LIST,
    py::DOTTED_NAME,
    py::TYPED_PARAMETER,
    py::DICTIONARY_SPLAT_PATTERN,
];
/// Parameters whose `value` is a default (`cs.PY_NAMED_PARAMETER_TYPES`).
pub const NAMED_PARAMETERS: [&str; 2] = [py::DEFAULT_PARAMETER, py::TYPED_DEFAULT_PARAMETER];
/// What runs when it is called (`cs.PY_CALLABLE_CLOSURE_TYPES`).
const CALLABLES: [&str; 2] = [py::FUNCTION_DEFINITION, py::LAMBDA];
const COMPREHENSIONS: [&str; 4] = [
    py::LIST_COMPREHENSION,
    py::SET_COMPREHENSION,
    py::DICTIONARY_COMPREHENSION,
    py::GENERATOR_EXPRESSION,
];
const LOOPS: [&str; 2] = [py::FOR_STATEMENT, py::WHILE_STATEMENT];
/// The builtin whose call makes a new list, and the condition that never
/// holds besides `False`.
const LIST_BUILTIN: &[u8] = b"list";
const ZERO: &[u8] = b"0";

/// How one occurrence of a name uses it (`_NameUse`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    Bind,
    Mutate,
    Global,
    Read,
}

/// The uses a scope makes of a name that decide whose it is.
#[derive(Debug, Clone, Copy, Default)]
struct Seen {
    binds: bool,
    declares_global: bool,
}

/// By the scope's node id.
#[derive(Debug, Default)]
pub struct Uses(HashMap<usize, Seen>);

impl Uses {
    fn add(&mut self, scope: Node<'_>, used: Use) {
        let seen = self.0.entry(scope.id()).or_default();
        seen.binds |= used == Use::Bind;
        seen.declares_global |= used == Use::Global;
    }

    fn of(&self, scope: Node<'_>) -> Seen {
        self.0.get(&scope.id()).copied().unwrap_or_default()
    }
}

/// One occurrence of a name: its identifier, its use and its scope.
#[derive(Debug, Clone, Copy)]
pub struct Site<'t> {
    pub node: Node<'t>,
    pub used: Use,
    scope: Node<'t>,
}

/// What a class body does to a name it binds, as places in the source.
#[derive(Debug, Default)]
struct Bindings {
    /// Where each plain assignment of a new list to it ends.
    assigned: Vec<usize>,
    /// Where each `del` of it that may run stands.
    deleted: Vec<usize>,
    /// From where on a binding of it may have run, any kind counted.
    bound_from: Option<usize>,
}

/// Each occurrence of a name in a statement, and the uses each scope makes
/// of it (`_NameSites`).
#[derive(Default)]
pub struct Sites<'t> {
    pub found: Vec<Site<'t>>,
    uses: Uses,
    /// By the class's node id, once asked for.
    bindings: RefCell<HashMap<usize, Rc<Bindings>>>,
}

/// Each operand of a comparison by its id, with the one or two operators
/// beside it: the left side, the operator and the right side. None where
/// damage left an operator without its operands.
type Compared<'t> = Option<HashMap<usize, Vec<(Node<'t>, Node<'t>, Node<'t>)>>>;

/// Whether `child` is what `node` holds in `field`.
pub fn is_field(node: Node<'_>, field: &str, child: Node<'_>) -> bool {
    node.child_by_field_name(field)
        .is_some_and(|found| found.id() == child.id())
}

/// The first named child, which an expression statement's expression and
/// what a parenthesised one holds are.
pub fn first_named(node: Node<'_>) -> Option<Node<'_>> {
    node.named_child(0)
}

/// Those of `nodes`, which are in source order, that `within` holds.
fn held<'n, 't>(nodes: &'n [Node<'t>], within: Node<'t>) -> &'n [Node<'t>] {
    let first = nodes.partition_point(|node| node.start_byte() < within.start_byte());
    let past = nodes.partition_point(|node| node.end_byte() <= within.end_byte());
    nodes.get(first..past).unwrap_or_default()
}

/// `_python_entries`: a literal's entries, a call's arguments or a
/// comparison's operands.
pub fn entries(node: Node<'_>) -> Vec<Node<'_>> {
    named_children(node)
        .into_iter()
        .filter(|child| child.kind() != py::COMMENT)
        .collect()
}

/// A module's tree and its bare names, read in one walk. `Node::parent`
/// descends from the root to the node, past every statement before its own,
/// so each node's parent is kept here by the node's id.
pub struct Module<'t> {
    pub root: Node<'t>,
    pub source: &'t [u8],
    statements: Vec<Node<'t>>,
    parents: HashMap<usize, Node<'t>>,
    /// The bare names in source order, and each spelling's own. An attribute
    /// (`ns.name`) is not one (`_python_names`).
    names: Vec<Node<'t>>,
    spelled: HashMap<&'t [u8], Vec<Node<'t>>>,
    /// By the ids of the statement and of the name's first occurrence in it:
    /// each use of a name in a statement asks for all of them.
    sites: RefCell<HashMap<(usize, usize), Rc<Sites<'t>>>>,
    /// By the comparison's id: each of its operands asks for its own.
    compared: RefCell<HashMap<usize, Rc<Compared<'t>>>>,
}

impl<'t> Module<'t> {
    pub fn new(root: Node<'t>, source: &'t [u8]) -> Self {
        let mut module = Module {
            root,
            source,
            statements: children(root),
            parents: HashMap::new(),
            names: Vec::new(),
            spelled: HashMap::new(),
            sites: RefCell::default(),
            compared: RefCell::default(),
        };
        let mut path: Vec<Node<'t>> = Vec::new();
        let mut walk = Preorder::new(root);
        while let Some(node) = walk.next() {
            path.truncate(walk.depth());
            if let Some(parent) = path.last() {
                module.parents.insert(node.id(), *parent);
                // One the parser made up spells nothing.
                let is_name = node.kind() == py::IDENTIFIER && node.start_byte() < node.end_byte();
                if is_name && !is_field(*parent, py::FIELD_ATTRIBUTE, node) {
                    module.names.push(node);
                    let text = &source[node.byte_range()];
                    module.spelled.entry(text).or_default().push(node);
                }
            }
            path.push(node);
        }
        module
    }

    pub fn text(&self, node: Node<'t>) -> &'t [u8] {
        &self.source[node.byte_range()]
    }

    pub fn parent(&self, node: Node<'t>) -> Option<Node<'t>> {
        self.parents.get(&node.id()).copied()
    }

    /// Each occurrence of the bare name `name` under `within`
    /// (`_python_names`).
    pub fn names(&self, within: Node<'t>, name: &[u8]) -> &[Node<'t>] {
        let spelled = self.spelled.get(name);
        spelled.map_or(&[], |nodes| held(nodes, within))
    }

    /// What the bare names under `within` are spelled, each once.
    pub fn spellings(&self, within: Node<'t>) -> HashSet<&'t [u8]> {
        let names = held(&self.names, within).iter();
        names.map(|name| self.text(*name)).collect()
    }

    /// The operators of `comparison` by the operands beside them.
    pub fn compared(&self, comparison: Node<'t>) -> Rc<Compared<'t>> {
        if let Some(held) = self.compared.borrow().get(&comparison.id()) {
            return Rc::clone(held);
        }
        let mut cursor = comparison.walk();
        let operators: Vec<Node<'t>> = comparison
            .children_by_field_name(py::FIELD_OPERATORS, &mut cursor)
            .collect();
        let tokens: HashSet<usize> = operators.iter().map(Node::id).collect();
        let mut operands = entries(comparison);
        operands.retain(|node| !tokens.contains(&node.id()));
        let compared = (operands.len() == operators.len() + 1).then(|| {
            let mut beside: HashMap<usize, Vec<_>> = HashMap::new();
            for (pair, operator) in operands.windows(2).zip(operators) {
                let compared = (pair[0], operator, pair[1]);
                beside.entry(pair[0].id()).or_default().push(compared);
                beside.entry(pair[1].id()).or_default().push(compared);
            }
            beside
        });
        let compared = Rc::new(compared);
        let mut held = self.compared.borrow_mut();
        held.insert(comparison.id(), Rc::clone(&compared));
        compared
    }

    /// The module's statements that hold the bare name `name`, in order.
    pub fn statements_with(&self, name: &[u8]) -> Vec<Node<'t>> {
        let mut found: Vec<Node<'t>> = Vec::new();
        for occurrence in self.names(self.root, name) {
            let end = occurrence.end_byte();
            let ends_before = |statement: &Node<'t>| statement.end_byte() < end;
            let at = self.statements.partition_point(ends_before);
            let holder = self.statements.get(at).copied();
            found
                .extend(holder.filter(|new| found.last().is_none_or(|last| last.id() != new.id())));
        }
        found
    }

    /// `_python_name_use`: how one occurrence uses its name.
    pub fn name_use(&self, identifier: Node<'t>) -> Use {
        let mut child = identifier;
        let mut at = self.parent(identifier);
        let mut held = false;
        while let Some(node) = at {
            if node.kind() == py::ATTRIBUTE && is_field(node, py::FIELD_OBJECT, child) {
                if self.parent(node).is_some_and(|call| {
                    call.kind() == py::CALL && is_field(call, py::FIELD_FUNCTION, node)
                }) {
                    return Use::Mutate;
                }
                held = true;
            } else if node.kind() == py::SUBSCRIPT && is_field(node, py::FIELD_VALUE, child) {
                held = true;
            } else if !TARGET_SHAPES.contains(&node.kind()) {
                break;
            }
            child = node;
            at = self.parent(node);
        }
        match at.map_or(Use::Read, |node| binding_use(node, child)) {
            Use::Bind if held => Use::Mutate,
            used => used,
        }
    }

    /// `_python_is_walrus_target`.
    fn in_walrus(&self, name: Node<'t>) -> bool {
        self.parent(name)
            .is_some_and(|parent| parent.kind() == py::NAMED_EXPRESSION)
    }

    /// `_python_name_scope`: the def, class body, lambda or comprehension
    /// whose names `node` is one of, else the module. A walrus target's is
    /// the scope around its comprehension.
    pub fn name_scope(&self, node: Node<'t>, walrus: bool) -> Node<'t> {
        let mut child = node;
        let mut at = self.parent(node);
        let mut in_default = false;
        while let Some(current) = at {
            let Some(outer) = self.parent(current) else {
                return current;
            };
            let kind = current.kind();
            if NAMED_PARAMETERS.contains(&kind) && is_field(current, py::FIELD_VALUE, child) {
                in_default = true;
            } else if in_default && CALLABLES.contains(&kind) {
                // The def or lambda that owns the default is passed over.
                in_default = false;
            } else if match kind {
                py::LAMBDA => true,
                py::FUNCTION_DEFINITION => !is_field(current, py::FIELD_NAME, child),
                py::CLASS_DEFINITION => is_field(current, py::FIELD_BODY, child),
                _ => COMPREHENSIONS.contains(&kind) && !walrus,
            } {
                return current;
            }
            child = current;
            at = Some(outer);
        }
        node
    }

    fn is_root(&self, node: Node<'t>) -> bool {
        node.id() == self.root.id()
    }

    /// `_python_module_owns`: whether the name `scope` reads is the module's.
    fn module_owns(&self, scope: Node<'t>, uses: &Uses) -> bool {
        let mut scope = scope;
        let mut from_inner = false;
        while !self.is_root(scope) {
            let is_class = scope.kind() == py::CLASS_DEFINITION;
            if !(from_inner && is_class) {
                let seen = uses.of(scope);
                if seen.declares_global || seen.binds {
                    return seen.declares_global;
                }
            }
            from_inner |= !is_class;
            scope = self.name_scope(scope, false);
        }
        true
    }

    /// `_runs_later`: whether `node` sits in a def or lambda body inside
    /// `statement`, which runs whenever it is called.
    pub fn runs_later(&self, node: Node<'t>, statement: Node<'t>) -> bool {
        self.outermost_callable(node, statement).is_some()
    }

    /// `_python_outermost_callable`: the outermost def or lambda of
    /// `statement` whose body holds `identifier`.
    pub fn outermost_callable(
        &self,
        identifier: Node<'t>,
        statement: Node<'t>,
    ) -> Option<Node<'t>> {
        let mut outermost = None;
        let mut child = identifier;
        while child.id() != statement.id() {
            let Some(current) = self.parent(child) else {
                break;
            };
            if CALLABLES.contains(&current.kind()) && is_field(current, py::FIELD_BODY, child) {
                outermost = Some(current);
            }
            child = current;
        }
        outermost
    }

    /// `_python_name_sites`.
    pub fn sites(&self, statement: Node<'t>, name: &[u8]) -> Rc<Sites<'t>> {
        let names = self.names(statement, name);
        let Some(first) = names.first() else {
            return Rc::default();
        };
        let key = (statement.id(), first.id());
        if let Some(held) = self.sites.borrow().get(&key) {
            return Rc::clone(held);
        }
        let mut sites = Sites::default();
        for node in names.iter().copied() {
            let used = self.name_use(node);
            let walrus = used == Use::Bind && self.in_walrus(node);
            let scope = self.name_scope(node, walrus);
            sites.uses.add(scope, used);
            sites.found.push(Site { node, used, scope });
        }
        let sites = Rc::new(sites);
        self.sites.borrow_mut().insert(key, Rc::clone(&sites));
        sites
    }

    /// Whether the module owns the scope's name, as its sites have it.
    pub fn owns(&self, site: &Site<'t>, sites: &Sites<'t>) -> bool {
        self.module_owns(site.scope, &sites.uses)
    }

    /// `_NameSites.reaches_module`: whether the occurrence is the module's
    /// name, not one a scope around it binds as its own.
    pub fn reaches_module(&self, site: &Site<'t>, sites: &Sites<'t>) -> bool {
        let reads_first = match site.used {
            Use::Read | Use::Mutate => true,
            Use::Bind => self.is_augmented_target(site.node),
            Use::Global => false,
        };
        self.owns(site, sites) || (reads_first && self.class_body_reaches_module(site, sites))
    }

    /// `_is_augmented_assign_target`: the target of `x += ...`, which reads
    /// and mutates a list before it rebinds the name.
    pub fn is_augmented_target(&self, identifier: Node<'t>) -> bool {
        let mut child = identifier;
        while let Some(parent) = self.parent(child) {
            if parent.kind() != py::PARENTHESIZED_EXPRESSION {
                return parent.kind() == py::AUGMENTED_ASSIGNMENT
                    && is_field(parent, py::FIELD_LEFT, child);
            }
            child = parent;
        }
        false
    }

    /// `_python_class_body_reaches_module`: whether a name in a class body
    /// that also binds it is still the module's when it runs: before a plain
    /// assignment of a new list ends, or after a `del` unbinds it.
    pub fn class_body_reaches_module(&self, site: &Site<'t>, sites: &Sites<'t>) -> bool {
        let scope = site.scope;
        let seen = sites.uses.of(scope);
        if scope.kind() != py::CLASS_DEFINITION
            || !seen.binds
            || seen.declares_global
            || !self.module_owns(self.name_scope(scope, false), &sites.uses)
        {
            return false;
        }
        let start = site.node.start_byte();
        let bindings = self.bindings(scope, sites);
        let before = |places: &[usize], limit: usize| {
            let past = places.partition_point(|place| *place < limit);
            places[..past].last().copied()
        };
        // An assignment that ended by then counts unless a `del` followed it.
        let assigned = before(&bindings.assigned, start + 1);
        let deleted = before(&bindings.deleted, start);
        assigned.is_none_or(|end| deleted.is_some_and(|at| end <= at))
    }

    /// What the class `scope` does to the name `sites` are of.
    fn bindings(&self, scope: Node<'t>, sites: &Sites<'t>) -> Rc<Bindings> {
        if let Some(held) = sites.bindings.borrow().get(&scope.id()) {
            return Rc::clone(held);
        }
        let mut bindings = Bindings::default();
        let here = |site: &&Site<'t>| site.scope.id() == scope.id();
        for site in sites.found.iter().filter(here) {
            if site.used == Use::Bind {
                if self.class_assigns(site.node, scope) {
                    bindings.assigned.push(self.statement_end(site.node));
                }
                let from = self.bound_from(site.node, scope);
                let earlier = bindings.bound_from.map_or(from, |held| held.min(from));
                bindings.bound_from = Some(earlier);
            }
            if self.deletes(site.node) && !self.never_runs(site.node, scope) {
                bindings.deleted.push(site.node.start_byte());
            }
        }
        bindings.assigned.sort_unstable();
        let bindings = Rc::new(bindings);
        let mut held = sites.bindings.borrow_mut();
        held.insert(scope.id(), Rc::clone(&bindings));
        bindings
    }

    /// `_python_deletes`: whether `name` is a target of a `del`.
    fn deletes(&self, name: Node<'t>) -> bool {
        let mut at = self.parent(name);
        while let Some(node) = at.filter(|node| TARGET_SHAPES.contains(&node.kind())) {
            at = self.parent(node);
        }
        at.is_some_and(|node| node.kind() == py::DELETE_STATEMENT)
    }

    /// `_python_never_runs`: whether `node` sits, inside `scope`, in the body
    /// of an `if False:` or `if 0:`.
    pub fn never_runs(&self, node: Node<'t>, scope: Node<'t>) -> bool {
        let mut child = node;
        while let Some(current) = self.parent(child).filter(|at| at.id() != scope.id()) {
            if current.kind() == py::IF_STATEMENT
                && is_field(current, py::FIELD_CONSEQUENCE, child)
                && current
                    .child_by_field_name(py::FIELD_CONDITION)
                    .is_some_and(|condition| match condition.kind() {
                        py::FALSE => true,
                        py::INTEGER => self.text(condition) == ZERO,
                        _ => false,
                    })
            {
                return true;
            }
            child = current;
        }
        false
    }

    /// `_python_statement_end`: where the statement holding `node` ends, so a
    /// use inside an assignment's value runs before its target binds.
    fn statement_end(&self, node: Node<'t>) -> usize {
        let mut current = node;
        while current.kind() != py::EXPRESSION_STATEMENT {
            match self.parent(current) {
                Some(parent) => current = parent,
                None => break,
            }
        }
        current.end_byte()
    }

    /// `_python_class_assigns`: whether `name` is the target of a plain
    /// assignment that is a statement of `class`'s body and binds a new list.
    fn class_assigns(&self, name: Node<'t>, class: Node<'t>) -> bool {
        let Some(assignment) = self.parent(name).filter(|parent| {
            parent.kind() == py::ASSIGNMENT && is_field(*parent, py::FIELD_LEFT, name)
        }) else {
            return false;
        };
        let mut value = assignment.child_by_field_name(py::FIELD_RIGHT);
        while let Some(chained) = value.filter(|value| value.kind() == py::ASSIGNMENT) {
            value = chained.child_by_field_name(py::FIELD_RIGHT);
        }
        if !value.is_some_and(|value| self.is_fresh_list(value)) {
            return false;
        }
        let Some(statement) = self.chained_from(assignment) else {
            return false;
        };
        statement.kind() == py::EXPRESSION_STATEMENT
            && self.parent(statement).is_some_and(|block| {
                block.kind() == py::BLOCK && is_field(class, py::FIELD_BODY, block)
            })
    }

    /// What holds the whole `a = b = value` that `assignment` is a part of;
    /// None where an assignment is a target's part, not another's value.
    pub fn chained_from(&self, assignment: Node<'t>) -> Option<Node<'t>> {
        let mut child = assignment;
        loop {
            let parent = self.parent(child)?;
            if parent.kind() != py::ASSIGNMENT {
                return Some(parent);
            }
            if !is_field(parent, py::FIELD_RIGHT, child) {
                return None;
            }
            child = parent;
        }
    }

    /// `_python_fresh_list`: whether `value` builds a new list each time it
    /// runs.
    fn is_fresh_list(&self, value: Node<'t>) -> bool {
        let mut value = value;
        while value.kind() == py::PARENTHESIZED_EXPRESSION {
            match first_named(value) {
                Some(inner) => value = inner,
                None => return false,
            }
        }
        match value.kind() {
            py::LIST | py::LIST_COMPREHENSION => true,
            py::CALL => value
                .child_by_field_name(py::FIELD_FUNCTION)
                .is_some_and(|function| {
                    function.kind() == py::IDENTIFIER
                        && self.text(function) == LIST_BUILTIN
                        && self.names_builtin(function)
                }),
            _ => false,
        }
    }

    /// `_python_names_builtin`: whether the bare name `name` reads the
    /// builtin of that name. A binding that can only run after the read does
    /// not count.
    pub fn names_builtin(&self, name: Node<'t>) -> bool {
        let mut uses = Uses::default();
        let sites = self.sites(self.root, self.text(name));
        let decides = |site: &&Site<'t>| matches!(site.used, Use::Bind | Use::Global);
        for found in sites.found.iter().filter(decides) {
            let after = found.used == Use::Bind && self.binds_after(found.node, name, found.scope);
            if !after {
                uses.add(found.scope, found.used);
            }
        }
        if uses
            .0
            .values()
            .any(|seen| seen.declares_global && seen.binds)
        {
            return false;
        }
        let mut scope = self.name_scope(name, false);
        let mut from_inner = false;
        loop {
            let is_class = scope.kind() == py::CLASS_DEFINITION;
            let seen = uses.of(scope);
            if !(from_inner && is_class) && (seen.binds || seen.declares_global) {
                return false;
            }
            if self.is_root(scope) {
                return true;
            }
            from_inner |= !is_class;
            scope = self.name_scope(scope, false);
        }
    }

    /// `_python_binds_after`: whether `bound`, a binding in the module or
    /// class body `scope`, sits in a later statement of that body than the
    /// one holding `read`, which reads the name as its statement runs.
    fn binds_after(&self, bound: Node<'t>, read: Node<'t>, scope: Node<'t>) -> bool {
        if !self.is_root(scope) && scope.kind() != py::CLASS_DEFINITION {
            return false;
        }
        let Some(reading) = self.body_statement(read, scope) else {
            return false;
        };
        let Some(binding) = self.body_statement(bound, scope) else {
            return false;
        };
        !self.runs_later(read, reading) && binding.start_byte() >= reading.end_byte()
    }

    /// `_python_body_statement`: the statement of the module or class body
    /// `scope` that holds `node`.
    pub fn body_statement(&self, node: Node<'t>, scope: Node<'t>) -> Option<Node<'t>> {
        let body = if self.is_root(scope) {
            scope
        } else {
            scope.child_by_field_name(py::FIELD_BODY)?
        };
        let mut child = node;
        loop {
            let current = self.parent(child)?;
            if current.id() == body.id() {
                return Some(child);
            }
            child = current;
        }
    }

    /// `_python_callable_may_run`: whether a def or lambda may be called
    /// while the module runs.
    pub fn may_run(&self, callable: Node<'t>) -> bool {
        let decorated = self
            .parent(callable)
            .is_some_and(|parent| parent.kind() == py::DECORATED_DEFINITION);
        if decorated {
            return true;
        }
        let names = self.callable_names(callable);
        names.is_empty() || names.iter().any(|name| self.may_call(*name, &names))
    }

    /// `_python_callable_names`: the names a def, or a lambda a plain
    /// assignment binds, is called by; none when anything else holds it.
    fn callable_names(&self, callable: Node<'t>) -> Vec<Node<'t>> {
        if callable.kind() == py::FUNCTION_DEFINITION {
            let name = callable.child_by_field_name(py::FIELD_NAME);
            return name.into_iter().collect();
        }
        let mut child = callable;
        let mut at = self.parent(callable);
        while let Some(node) = at.filter(|node| node.kind() == py::PARENTHESIZED_EXPRESSION) {
            child = node;
            at = self.parent(node);
        }
        let mut names = Vec::new();
        while let Some(node) = at
            .filter(|node| node.kind() == py::ASSIGNMENT && is_field(*node, py::FIELD_RIGHT, child))
        {
            match node.child_by_field_name(py::FIELD_LEFT) {
                Some(left) if left.kind() == py::IDENTIFIER => names.push(left),
                _ => return Vec::new(),
            }
            child = node;
            at = self.parent(node);
        }
        if at.is_some_and(|node| node.kind() == py::EXPRESSION_STATEMENT) {
            names
        } else {
            Vec::new()
        }
    }

    /// `_python_may_call`: whether anything but `names` uses the callable
    /// `name` binds once it is bound; a name of a class body is taken to be
    /// used.
    fn may_call(&self, name: Node<'t>, names: &[Node<'t>]) -> bool {
        let scope = self.name_scope(name, false);
        let is_name = |site: &Site<'t>| names.iter().any(|name| name.id() == site.node.id());
        scope.kind() == py::CLASS_DEFINITION
            || self
                .sites(self.root, self.text(name))
                .found
                .iter()
                .any(|site| {
                    matches!(site.used, Use::Read | Use::Mutate)
                        && !is_name(site)
                        && !self.binds_after(name, site.node, scope)
                })
    }

    /// `_python_is_module_alias_read`, for an identifier spelled as a tracked
    /// name: whether it reads the module's, not a binding around it.
    pub fn reads_modules(&self, node: Node<'t>, statement: Node<'t>) -> bool {
        let sites = self.sites(statement, self.text(node));
        let scope = self.name_scope(node, false);
        if self.module_owns(scope, &sites.uses) {
            return true;
        }
        if scope.kind() != py::CLASS_DEFINITION
            || sites.uses.of(scope).declares_global
            || !self.module_owns(self.name_scope(scope, false), &sites.uses)
        {
            return false;
        }
        let bound_from = self.bindings(scope, &sites).bound_from;
        !bound_from.is_some_and(|from| from <= node.start_byte())
    }

    /// `_python_may_bind_before`: from where on `bound` may have run: the end
    /// of its statement, or any place at all where it stands in a loop.
    fn bound_from(&self, bound: Node<'t>, scope: Node<'t>) -> usize {
        let mut at = self.parent(bound);
        while let Some(node) = at.filter(|node| node.id() != scope.id()) {
            if LOOPS.contains(&node.kind()) {
                return 0;
            }
            at = self.parent(node);
        }
        if self.in_walrus(bound) {
            bound.start_byte()
        } else {
            self.statement_end(bound)
        }
    }
}

/// `_python_binding_use`: how `node` uses the target shape `child` it holds.
fn binding_use(node: Node<'_>, child: Node<'_>) -> Use {
    let kind = node.kind();
    if kind == py::GLOBAL_STATEMENT {
        return Use::Global;
    }
    let holds = if BINDING_HOLDERS.contains(&kind) {
        true
    } else if IMPORTS.contains(&kind) {
        !is_field(node, py::FIELD_MODULE_NAME, child)
    } else if LEFT_BINDERS.contains(&kind) {
        is_field(node, py::FIELD_LEFT, child)
    } else if NAME_BINDERS.contains(&kind) {
        is_field(node, py::FIELD_NAME, child)
    } else {
        ALIAS_BINDERS.contains(&kind) && is_field(node, py::FIELD_ALIAS, child)
    };
    if holds {
        Use::Bind
    } else {
        Use::Read
    }
}

/// Whether `word` is anywhere in `bytes`.
pub fn holds(bytes: &[u8], word: &[u8]) -> bool {
    bytes.windows(word.len()).any(|window| window == word)
}
