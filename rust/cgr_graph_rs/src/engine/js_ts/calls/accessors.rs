//! The getters and setters a JS/TS caller reads and writes
//! (`_ingest_js_ts_getter_reads`): `box.size` is no call, but runs the
//! getter `size` of `Box`, so each such access is a REFERENCES edge to it.
//!
//! The walk goes through the caller's source in order and keeps, for each
//! scope, what class each variable holds there: a declaration or an
//! assignment sets it, and one that may not have run, in a branch, a loop
//! or a function handed on, leaves it unknown. The receiver's class then
//! says which accessor an access runs, its own or the nearest it inherits,
//! static or not as the access is.

use std::cell::RefCell;
use std::rc::Rc;

use tree_sitter::Node;

use super::locals::{
    declaration_of, FileScopes, Reading, Visible, DECLARATIONS, JAVASCRIPT_CLASSES,
};
use super::names::{Env, Name, NameSet, UNKNOWN};
use super::nodes::{field_text, is_static_member, name_of, preorder};
use super::types::Types;
use super::view::Marks;
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::extract::{arrow_binding_name, kind_in, same, span};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// The operators that may leave their right side unread
/// (`cs.JS_SHORT_CIRCUIT_OPERATORS`).
const SHORT_CIRCUIT: [&str; 3] = ["||", "??", "&&"];
/// The loops whose body may run many times or never.
const LOOPS: [&str; 3] = [sx::FOR_IN_STATEMENT, sx::WHILE_STATEMENT, sx::DO_STATEMENT];
/// What runs one of its parts, or some.
const BRANCHES: [&str; 4] = [
    sx::IF_STATEMENT,
    sx::SWITCH_STATEMENT,
    sx::TRY_STATEMENT,
    sx::TERNARY_EXPRESSION,
];
const WRITES: [&str; 3] = [
    sx::ASSIGNMENT_EXPRESSION,
    sx::AUGMENTED_ASSIGNMENT_EXPRESSION,
    sx::UPDATE_EXPRESSION,
];
const FIELDS: [&str; 2] = [sx::PUBLIC_FIELD_DEFINITION, sx::FIELD_DEFINITION];
/// The functions whose `this` is not their surroundings'
/// (`_JS_THIS_REBINDING_FUNC_TYPES`).
const REBINDING: [&str; 4] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
];

/// An access that runs an accessor: where it is, the accessor's label and
/// name, and whether it is one of several its member's name is held by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessorUse {
    pub start: usize,
    pub end: usize,
    pub label: Label,
    pub target: String,
    pub is_overload: bool,
}

/// A caller whose accesses are read (`caller_spec`, `class_context`,
/// `include_root`).
pub struct Caller<'a, 't> {
    pub node: Node<'t>,
    pub qualified_name: &'a str,
    pub class_context: Option<&'a str>,
    /// Whether the node is read itself, as a field's value is, and not its
    /// children alone.
    pub include_root: bool,
    /// Its variables' types (`types`), None for a field's value.
    pub local_types: Option<&'a Types>,
}

/// The types of a scope's variables, which the scopes in it write to.
type Shared = Rc<RefCell<Env>>;

/// A block around another in one function: a write of a name reaches out
/// to the block that declares it (`enclosing_blocks`).
struct Outward {
    lexical: Rc<NameSet>,
    types: Shared,
    next: Option<Rc<Outward>>,
}

impl Drop for Outward {
    /// One block after another: dropping the innermost would drop the rest
    /// from inside it, a stack frame each.
    fn drop(&mut self) {
        let mut next = self.next.take();
        while let Some(mut block) = next.and_then(Rc::into_inner) {
            next = block.next.take();
        }
    }
}

/// Where the walk is (`_JsTsAccessorScope`).
#[derive(Clone)]
struct Scope {
    types: Shared,
    type_parameters: Rc<NameSet>,
    class_context: Option<Rc<str>>,
    reassigned: Rc<NameSet>,
    /// The types of the function's body, which a `var` is one of.
    function_types: Option<Shared>,
    lexical: Rc<NameSet>,
    outward: Option<Rc<Outward>>,
    visible: Option<Rc<Visible>>,
}

impl Scope {
    /// The scope with types of its own, whose writes stay in it.
    fn apart(&self, types: Env) -> Scope {
        Scope {
            types: Rc::new(RefCell::new(types)),
            function_types: None,
            outward: None,
            ..self.clone()
        }
    }

    /// `_js_ts_write_binding`: `name` holds `class` from here on, out to the
    /// scope that declares it.
    fn write(&self, name: Name, class: Name) {
        self.types.borrow_mut().insert(name, class);
        if self.lexical.contains(&name) {
            return;
        }
        let mut outward = self.outward.as_ref();
        while let Some(block) = outward {
            block.types.borrow_mut().insert(name, class);
            if block.lexical.contains(&name) {
                return;
            }
            outward = block.next.as_ref();
        }
        if let Some(types) = &self.function_types {
            types.borrow_mut().insert(name, class);
        }
    }

    /// Whether a variable of the name is visible, as a construction of it
    /// asks.
    fn hides(&self, name: Name) -> bool {
        self.types.borrow().contains_key(&name)
            || self
                .visible
                .as_ref()
                .is_some_and(|visible| visible.holds(name))
    }
}

/// What the walk has left to do, last first.
enum Step<'a, 't> {
    /// Read a node.
    Read(Node<'t>, Rc<Scope>),
    /// Read one that may not run: its writes stay in it.
    ReadBranch(Node<'t>, Rc<Scope>),
    /// A declarator has run: the scope's types and, for a `var`, the
    /// function's.
    Declared(Node<'t>, Rc<Reading<'a>>, Shared, Option<Shared>),
    /// A statement has run.
    Ran(Node<'t>, bool, Shared),
    /// An assignment has run.
    Wrote(Node<'t>, Rc<Scope>),
    /// What may not have run, or not once, is behind.
    Left(Node<'t>, Rc<Scope>),
    /// A loop's later rounds may have written these.
    Forget(Vec<Name>, Shared),
}

struct Walk<'a, 'c, 't> {
    scopes: &'a FileScopes<'c, 't>,
    caller: &'a Caller<'a, 't>,
    /// The names around the caller and of its parameters.
    outer: Rc<Env>,
    /// Where the last access of an accessor's name starts: nothing after it
    /// is read.
    last: usize,
    steps: Vec<Step<'a, 't>>,
    found: Vec<AccessorUse>,
}

/// Where each member access of an accessor's name starts, in order.
pub fn candidates(scopes: &FileScopes<'_, '_>) -> Vec<usize> {
    let view = scopes.typer.view;
    if view.has_no_accessor() {
        return Vec::new();
    }
    preorder(scopes.typer.file.root)
        .filter(|node| {
            node.kind() == sx::MEMBER_EXPRESSION
                && field_text(*node, sx::FIELD_PROPERTY, scopes.source())
                    .is_some_and(|name| view.is_accessor_name(&name))
        })
        .map(|node| node.start_byte())
        .collect()
}

/// The accessors a caller runs, in the order it writes them.
pub fn accessor_uses<'t>(
    scopes: &FileScopes<'_, 't>,
    candidates: &[usize],
    caller: &Caller<'_, 't>,
) -> Vec<AccessorUse> {
    let node = caller.node;
    let until = candidates.partition_point(|start| *start < node.end_byte());
    let Some(last) = candidates[..until]
        .last()
        .copied()
        .filter(|start| *start >= node.start_byte())
    else {
        return Vec::new();
    };
    let around = scopes.around(node);
    let type_parameters = scopes.with_type_parameters(&around.type_parameters, node);
    let mut types = Env::clone(&around.types);
    types.extend(scopes.parameter_types(node, &type_parameters));
    let scope = Rc::new(Scope {
        types: Rc::new(RefCell::new(types.clone())),
        type_parameters,
        class_context: caller.class_context.map(Rc::from),
        reassigned: Rc::clone(&scopes.nothing),
        function_types: None,
        lexical: Rc::clone(&scopes.nothing),
        outward: None,
        visible: None,
    });
    let mut walk = Walk {
        scopes,
        caller,
        outer: Rc::new(types),
        last,
        steps: Vec::new(),
        found: Vec::new(),
    };
    if caller.include_root || node.kind() == sx::PROGRAM {
        walk.steps.push(Step::Read(node, scope));
    } else {
        walk.read_children(node, &scope);
    }
    walk.run();
    walk.found
}

impl<'a, 't> Walk<'a, '_, 't> {
    fn run(&mut self) {
        while let Some(step) = self.steps.pop() {
            match step {
                Step::Read(node, scope) => self.read(node, scope),
                Step::ReadBranch(node, scope) => {
                    let types = scope.types.borrow().clone();
                    self.read(node, Rc::new(scope.apart(types)));
                }
                Step::Declared(declarator, reading, types, function_types) => {
                    let found = self
                        .scopes
                        .declarator_types(declarator, &reading, &types.borrow());
                    if let Some(function_types) = function_types {
                        function_types.borrow_mut().extend(found.iter().copied());
                    }
                    types.borrow_mut().extend(found);
                }
                Step::Ran(statement, is_program, types) => {
                    let name = declaration_of(statement)
                        .and_then(|declared| self.scopes.declared_name(declared, is_program));
                    types.borrow_mut().extend(name.map(|name| (name, UNKNOWN)));
                }
                Step::Wrote(expression, scope) => {
                    let found = self.scopes.assigned_types(
                        expression,
                        |name| scope.hides(name),
                        &scope.types.borrow(),
                    );
                    for (name, class) in found {
                        scope.write(name, class);
                    }
                }
                Step::Left(node, scope) => self.leave(node, &scope),
                Step::Forget(names, types) => {
                    types
                        .borrow_mut()
                        .extend(names.into_iter().map(|name| (name, UNKNOWN)));
                }
            }
        }
    }

    fn read_children(&mut self, node: Node<'t>, scope: &Rc<Scope>) {
        let children = named_children(node).into_iter().rev();
        self.steps
            .extend(children.map(|child| Step::Read(child, Rc::clone(scope))));
    }

    /// `_js_ts_visit_walk_node`.
    fn read(&mut self, node: Node<'t>, scope: Rc<Scope>) {
        if node.start_byte() > self.last || self.scopes.kinds.is_class(node) {
            return;
        }
        if self.scopes.kinds.is_function(node) {
            if !self.has_own_pass(node) {
                self.enter_function(node, &scope);
            }
            return;
        }
        match node.kind() {
            sx::STATEMENT_BLOCK | sx::PROGRAM => return self.enter_block(node, &scope),
            sx::FOR_STATEMENT => return self.enter_for(node, &scope),
            sx::CALL_EXPRESSION => {
                self.steps.push(Step::Left(node, Rc::clone(&scope)));
                return self.read_children(node, &scope);
            }
            sx::BINARY_EXPRESSION if self.short_circuits(node) => {
                return self.enter_operands(node, &scope)
            }
            kind if BRANCHES.contains(&kind) => return self.enter_branches(node, &scope),
            kind if LOOPS.contains(&kind) => {
                self.steps.push(Step::Left(node, Rc::clone(&scope)));
                let inside = Rc::new(self.in_loop(node, &scope));
                return self.read_children(node, &inside);
            }
            _ => {}
        }
        let mut scope = scope;
        if node.kind() == sx::CATCH_CLAUSE {
            let caught = self.scopes.caught(node);
            if !caught.is_empty() {
                let mut types = scope.types.borrow().clone();
                types.extend(caught.into_iter().map(|name| (name, UNKNOWN)));
                scope = Rc::new(scope.apart(types));
            }
        }
        if node.kind() == sx::MEMBER_EXPRESSION {
            self.find_accessors(node, &scope);
        }
        if kind_in(node, &WRITES) {
            self.steps.push(Step::Wrote(node, Rc::clone(&scope)));
        }
        self.read_children(node, &scope);
    }

    /// `_js_ts_owns_accessor_pass`: whether a function is a caller itself.
    fn has_own_pass(&self, function: Node<'t>) -> bool {
        let file = self.scopes.typer.file;
        self.scopes.own_name(function).is_some()
            || arrow_binding_name(function, file.source, file.ancestry())
                .is_some_and(|name| !name.is_empty())
            || self
                .scopes
                .typer
                .view
                .recorded(&file.module_qn, span(function))
                .is_some_and(|location| location.is_named)
    }

    /// A function that is no caller is read where it is written, whenever it
    /// runs: what is written again around it is unknown in it.
    fn enter_function(&mut self, function: Node<'t>, scope: &Rc<Scope>) {
        let type_parameters = self
            .scopes
            .with_type_parameters(&scope.type_parameters, function);
        let mut types = scope.types.borrow().clone();
        types.extend(scope.reassigned.iter().map(|name| (*name, UNKNOWN)));
        types.extend(self.scopes.parameter_types(function, &type_parameters));
        let nothing = &self.scopes.nothing;
        let inside = Scope {
            types: Rc::new(RefCell::new(types)),
            type_parameters,
            class_context: scope
                .class_context
                .clone()
                .filter(|_| function.kind() == sx::ARROW_FUNCTION),
            reassigned: Rc::clone(nothing),
            function_types: None,
            lexical: Rc::clone(nothing),
            outward: None,
            visible: None,
        };
        self.read_children(function, &Rc::new(inside));
    }

    /// `_js_ts_push_block_frames`.
    fn enter_block(&mut self, block: Node<'t>, scope: &Rc<Scope>) {
        let entered = scope.types.borrow().clone();
        let types = Rc::new(RefCell::new(entered.clone()));
        let (function_types, outward) = self.reach_of(block, &types, scope);
        let visible = Rc::new(Visible {
            entered: Rc::new(entered),
            bound: self.scopes.bound(block, false),
        });
        let reassigned = joined(&scope.reassigned, self.scopes.written(block));
        let reading = Rc::new(Reading {
            local_types: self.caller.local_types,
            outer: Rc::clone(&self.outer),
            visible: Rc::clone(&visible),
            type_parameters: Rc::clone(&scope.type_parameters),
            reassigned: Rc::clone(&reassigned),
            is_program: block.kind() == sx::PROGRAM,
        });
        let inside = Rc::new(Scope {
            types,
            type_parameters: Rc::clone(&scope.type_parameters),
            class_context: scope.class_context.clone(),
            reassigned,
            function_types,
            lexical: self.scopes.bound(block, true),
            outward,
            visible: Some(visible),
        });
        for statement in named_children(block).into_iter().rev() {
            self.read_statement(statement, &reading, &inside);
        }
    }

    /// `_js_ts_block_var_lineage`: what a write in a block reaches beyond
    /// it: the function's body for its own, the blocks around for one
    /// written among their statements, nothing for a branch's or a loop's.
    fn reach_of(
        &self,
        block: Node<'t>,
        types: &Shared,
        scope: &Scope,
    ) -> (Option<Shared>, Option<Rc<Outward>>) {
        let parent = self.scopes.parent(block);
        let Some(parent) = parent.filter(|parent| !self.scopes.kinds.is_function(*parent)) else {
            return (Some(Rc::clone(types)), None);
        };
        if !kind_in(parent, &[sx::STATEMENT_BLOCK, sx::PROGRAM]) {
            return (None, None);
        }
        let outward = Outward {
            lexical: Rc::clone(&scope.lexical),
            types: Rc::clone(&scope.types),
            next: scope.outward.clone(),
        };
        (scope.function_types.clone(), Some(Rc::new(outward)))
    }

    /// `_js_ts_push_stmt_frame`: a statement, then what it declares.
    fn read_statement(
        &mut self,
        statement: Node<'t>,
        reading: &Rc<Reading<'a>>,
        scope: &Rc<Scope>,
    ) {
        let declaration =
            declaration_of(statement).filter(|declared| kind_in(*declared, &DECLARATIONS));
        let Some(declaration) = declaration else {
            self.steps.push(Step::Ran(
                statement,
                reading.is_program,
                Rc::clone(&scope.types),
            ));
            self.steps.push(Step::Read(statement, Rc::clone(scope)));
            return;
        };
        let function_types = scope
            .function_types
            .as_ref()
            .filter(|_| declaration.kind() == sx::VARIABLE_DECLARATION);
        self.read_declaration(declaration, reading, scope, function_types);
    }

    /// Each declarator, then what it binds.
    fn read_declaration(
        &mut self,
        declaration: Node<'t>,
        reading: &Rc<Reading<'a>>,
        scope: &Rc<Scope>,
        function_types: Option<&Shared>,
    ) {
        for child in named_children(declaration).into_iter().rev() {
            if child.kind() == sx::VARIABLE_DECLARATOR {
                self.steps.push(Step::Declared(
                    child,
                    Rc::clone(reading),
                    Rc::clone(&scope.types),
                    function_types.map(Rc::clone),
                ));
            }
            self.steps.push(Step::Read(child, Rc::clone(scope)));
        }
    }

    /// `_js_ts_loop_nested_scope`: a loop's body in any of its rounds: what
    /// the loop writes is unknown but for the variable each round sets.
    fn in_loop(&self, node: Node<'t>, scope: &Scope) -> Scope {
        let entered = scope.types.borrow().clone();
        let visible = Rc::new(Visible {
            entered: Rc::new(entered.clone()),
            bound: Rc::new(self.scopes.loop_names(node).into_iter().collect()),
        });
        let written = self.scopes.written(node);
        let reading = Reading {
            local_types: self.caller.local_types,
            outer: Rc::clone(&self.outer),
            visible: Rc::clone(&visible),
            type_parameters: Rc::clone(&scope.type_parameters),
            reassigned: joined(&scope.reassigned, written),
            is_program: false,
        };
        let mut types = entered;
        types.extend(written.iter().map(|name| (*name, UNKNOWN)));
        if node.kind() == sx::FOR_IN_STATEMENT {
            let before = scope.types.borrow();
            types.extend(self.scopes.loop_types(node, &reading, &before));
            if let Some(body) = node.child_by_field_name(sx::FIELD_BODY) {
                let again = self.scopes.written(body);
                types.extend(again.iter().map(|name| (*name, UNKNOWN)));
            }
        }
        Scope {
            visible: Some(visible),
            ..scope.apart(types)
        }
    }

    /// `_js_ts_push_for_stmt_frames`: a `for`'s head once, then its test,
    /// body and step in any round.
    fn enter_for(&mut self, node: Node<'t>, scope: &Rc<Scope>) {
        self.steps.push(Step::Left(node, Rc::clone(scope)));
        let initializer = node.child_by_field_name(sx::FIELD_INITIALIZER);
        let rounds: Vec<Node<'t>> = named_children(node)
            .into_iter()
            .filter(|child| initializer.is_none_or(|initializer| !same(*child, initializer)))
            .collect();
        let written: NameSet = rounds
            .iter()
            .flat_map(|child| self.scopes.written(*child).iter().copied())
            .collect();
        let entered = scope.types.borrow().clone();
        let visible = Rc::new(Visible {
            entered: Rc::new(entered.clone()),
            bound: Rc::new(self.scopes.loop_names(node).into_iter().collect()),
        });
        let inside = Rc::new(Scope {
            lexical: Rc::clone(&self.scopes.nothing),
            visible: Some(Rc::clone(&visible)),
            ..scope.apart(entered)
        });
        for child in rounds.into_iter().rev() {
            self.steps.push(Step::Read(child, Rc::clone(&inside)));
        }
        if !written.is_empty() {
            self.steps.push(Step::Forget(
                written.iter().copied().collect(),
                Rc::clone(&inside.types),
            ));
        }
        let Some(initializer) = initializer else {
            return;
        };
        if !kind_in(initializer, &DECLARATIONS) {
            self.steps.push(Step::Read(initializer, inside));
            return;
        }
        let reading = Rc::new(Reading {
            local_types: self.caller.local_types,
            outer: Rc::clone(&self.outer),
            visible,
            type_parameters: Rc::clone(&scope.type_parameters),
            reassigned: joined(&scope.reassigned, &Rc::new(written)),
            is_program: false,
        });
        self.read_declaration(initializer, &reading, &inside, None);
    }

    fn short_circuits(&self, node: Node<'t>) -> bool {
        field_text(node, sx::FIELD_OPERATOR, self.scopes.source())
            .is_some_and(|operator| SHORT_CIRCUIT.contains(&operator.as_str()))
    }

    /// `_js_ts_push_short_circuit_frames`.
    fn enter_operands(&mut self, node: Node<'t>, scope: &Rc<Scope>) {
        if let Some(right) = node.child_by_field_name(sx::FIELD_RIGHT) {
            self.steps.push(Step::Left(right, Rc::clone(scope)));
            self.steps.push(Step::ReadBranch(right, Rc::clone(scope)));
        }
        if let Some(left) = node.child_by_field_name(sx::FIELD_LEFT) {
            self.steps.push(Step::Read(left, Rc::clone(scope)));
        }
    }

    /// `_js_ts_push_branch_children`: the test always runs, the rest may
    /// not.
    fn enter_branches(&mut self, node: Node<'t>, scope: &Rc<Scope>) {
        self.steps.push(Step::Left(node, Rc::clone(scope)));
        let field = if node.kind() == sx::SWITCH_STATEMENT {
            sx::FIELD_VALUE
        } else {
            sx::FIELD_CONDITION
        };
        let test = node.child_by_field_name(field);
        for child in named_children(node).into_iter().rev() {
            let step = if test.is_some_and(|test| same(test, child)) {
                Step::Read
            } else {
                Step::ReadBranch
            };
            self.steps.push(step(child, Rc::clone(scope)));
        }
    }

    /// `_js_ts_apply_branch_exit`: past what may not have run, what it
    /// writes is unknown. A `for (var x of ..)` leaves its last element.
    fn leave(&self, node: Node<'t>, scope: &Scope) {
        for name in self.scopes.written(node).iter() {
            scope.write(*name, UNKNOWN);
        }
        let is_var = node
            .child_by_field_name(sx::FIELD_KIND)
            .is_some_and(|kind| text(kind, self.scopes.source()) == sx::VAR);
        if node.kind() != sx::FOR_IN_STATEMENT || !is_var || !self.scopes.walks_values(node) {
            return;
        }
        let walked = self
            .scopes
            .identifier(node.child_by_field_name(sx::FIELD_LEFT));
        let is_written_in_body = |name: Name| {
            node.child_by_field_name(sx::FIELD_BODY)
                .is_some_and(|body| self.scopes.written(body).contains(&name))
        };
        let Some(name) = walked.filter(|name| !is_written_in_body(*name)) else {
            return;
        };
        let class = self
            .scopes
            .array_class(node.child_by_field_name(sx::FIELD_RIGHT), |name| {
                scope.hides(name)
            });
        if class != UNKNOWN {
            scope.write(name, class);
        }
    }

    /// `_emit_js_ts_getter_read`: the accessors of the receiver's side an
    /// access runs: a read the getters, a write the setters.
    fn find_accessors(&mut self, access: Node<'t>, scope: &Scope) {
        let view = self.scopes.typer.view;
        let name = field_text(access, sx::FIELD_PROPERTY, self.scopes.source());
        let Some(name) = name.filter(|name| view.is_accessor_name(name)) else {
            return;
        };
        let Some((member, is_static)) = self.accessed(access, &name, scope) else {
            return;
        };
        let label = view.label(&member).unwrap_or(Label::Method);
        let accessors: Vec<(&str, Marks)> = view
            .variants(&member)
            .into_iter()
            .filter(|(_, marks)| marks.is_static == is_static)
            .collect();
        let (reads, writes) = self.access_kind(access);
        let mut found = Vec::new();
        let mut add = |is_wanted: bool, runs: fn(Marks) -> bool| {
            let targets: Vec<&str> = accessors
                .iter()
                .filter(|(_, marks)| is_wanted && runs(*marks))
                .map(|(target, _)| *target)
                .collect();
            let is_overload = targets.len() > 1;
            let others = targets
                .into_iter()
                .filter(|target| *target != self.caller.qualified_name);
            found.extend(others.map(|target| AccessorUse {
                start: access.start_byte(),
                end: access.end_byte(),
                label,
                target: target.to_owned(),
                is_overload,
            }));
        };
        add(reads, |marks| marks.is_getter);
        add(writes, |marks| marks.is_setter);
        self.found.extend(found);
    }

    /// `_resolve_js_ts_accessor`: the member an access reaches, and whether
    /// on the class itself or on an instance.
    fn accessed(&self, access: Node<'t>, name: &str, scope: &Scope) -> Option<(String, bool)> {
        let typer = self.scopes.typer;
        let receiver = receiver_of(access);
        if let Receiver::Value(receiver) = receiver {
            if receiver.kind() == sx::SUPER {
                let class = self.enclosing_class(access, scope)?;
                let member = typer.inherited_member(class, name)?;
                return Some((member, self.is_in_static_member(access)));
            }
        }
        let (class, is_static) = self.receiver_class(access, receiver, scope)?;
        let member = typer.member(&class, name)?;
        let has_side = typer
            .view
            .variants(&member)
            .iter()
            .any(|(_, marks)| marks.is_static == is_static);
        let above = (!has_side)
            .then(|| typer.inherited_member(&class, name))
            .flatten();
        Some((above.unwrap_or(member), is_static))
    }

    /// `_js_ts_getter_read_class_qn`: the class a receiver is, or is an
    /// instance of.
    fn receiver_class(
        &self,
        access: Node<'t>,
        receiver: Receiver<'t>,
        scope: &Scope,
    ) -> Option<(String, bool)> {
        let scopes = self.scopes;
        let receiver = match receiver {
            Receiver::Unknown => return None,
            Receiver::Cast(written) => {
                let written = written
                    .map(|written| text(written, scopes.source()))
                    .unwrap_or_default();
                let class =
                    scopes.class_named(&written, Some(&scope.type_parameters), Some(access));
                return (class != UNKNOWN).then(|| (scopes.names.text(class).to_string(), false));
            }
            Receiver::Value(receiver) => receiver,
        };
        match receiver.kind() {
            sx::THIS => {
                let class = self.enclosing_class(access, scope)?;
                Some((class.to_owned(), self.is_in_static_member(access)))
            }
            sx::IDENTIFIER => {
                let written = name_of(receiver, scopes.source())?;
                let held = scope
                    .types
                    .borrow()
                    .get(&scopes.names.of(&written))
                    .copied();
                let class = match held {
                    Some(UNKNOWN) => return None,
                    Some(class) => scopes.typer.type_named(&scopes.names.text(class)),
                    None => scopes.typer.type_named(&written),
                };
                Some((class?, held.is_none()))
            }
            _ => None,
        }
    }

    /// The class `this` and `super` speak of at a node, None in a function
    /// or an object's method with a `this` of its own
    /// (`_js_this_binds_to_enclosing_class`).
    fn enclosing_class<'s>(&self, node: Node<'t>, scope: &'s Scope) -> Option<&'s str> {
        let class = scope
            .class_context
            .as_deref()
            .filter(|class| !class.is_empty())?;
        let mut current = self.scopes.parent(node);
        while let Some(here) = current {
            if here.kind() == sx::METHOD_DEFINITION {
                return self.is_class_member(here).then_some(class);
            }
            if kind_in(here, &JAVASCRIPT_CLASSES) {
                return Some(class);
            }
            if kind_in(here, &REBINDING) {
                return None;
            }
            current = self.scopes.parent(here);
        }
        None
    }

    fn is_class_member(&self, member: Node<'t>) -> bool {
        self.scopes
            .parent(member)
            .is_some_and(|parent| parent.kind() == sx::CLASS_BODY)
    }

    /// `_js_ts_is_static_context`.
    fn is_in_static_member(&self, node: Node<'t>) -> bool {
        let mut current = self.scopes.parent(node);
        while let Some(here) = current {
            if here.kind() == sx::CLASS_STATIC_BLOCK {
                return true;
            }
            let is_member = here.kind() == sx::METHOD_DEFINITION || kind_in(here, &FIELDS);
            if is_member && self.is_class_member(here) {
                return is_static_member(here);
            }
            if kind_in(here, &JAVASCRIPT_CLASSES) || kind_in(here, &REBINDING) {
                return false;
            }
            current = self.scopes.parent(here);
        }
        false
    }

    /// `_js_ts_member_access_kind`: whether an access reads and whether it
    /// writes. `x.n = 1` writes, `x.n += 1` and `x.n++` do both, and
    /// `x.n.m = 1` reads `x.n`.
    fn access_kind(&self, access: Node<'t>) -> (bool, bool) {
        let mut child = access;
        let mut current = self.scopes.parent(access);
        while let Some(here) = current {
            let is_field = |field: &str| {
                here.child_by_field_name(field)
                    .is_some_and(|held| same(held, child))
            };
            match here.kind() {
                sx::ASSIGNMENT_EXPRESSION | sx::FOR_IN_STATEMENT => {
                    let is_target = is_field(sx::FIELD_LEFT);
                    return (!is_target, is_target);
                }
                sx::AUGMENTED_ASSIGNMENT_EXPRESSION => return (true, is_field(sx::FIELD_LEFT)),
                sx::UPDATE_EXPRESSION => return (true, is_field(sx::FIELD_ARGUMENT)),
                _ if passes_target(here, child) => {}
                _ => return (true, false),
            }
            child = here;
            current = self.scopes.parent(here);
        }
        (true, false)
    }
}

/// `_js_ts_is_write_pattern_wrapper`: whether what assigns to `parent`
/// assigns to `child`.
fn passes_target(parent: Node<'_>, child: Node<'_>) -> bool {
    let held = match parent.kind() {
        sx::PARENTHESIZED_EXPRESSION
        | sx::ARRAY_PATTERN
        | sx::OBJECT_PATTERN
        | sx::REST_PATTERN => return true,
        sx::NON_NULL_EXPRESSION | sx::AS_EXPRESSION | sx::SATISFIES_EXPRESSION => {
            parent.named_child(0)
        }
        sx::TYPE_ASSERTION => named_children(parent).pop(),
        sx::PAIR_PATTERN => parent.child_by_field_name(sx::FIELD_VALUE),
        sx::ASSIGNMENT_PATTERN => parent.child_by_field_name(sx::FIELD_LEFT),
        _ => None,
    };
    held.is_some_and(|held| same(held, child))
}

/// What an access is made on, under the wrappers that keep its type.
#[derive(Clone, Copy)]
enum Receiver<'t> {
    Unknown,
    Value(Node<'t>),
    /// `x as T`: a `T`, whatever `x` is.
    Cast(Option<Node<'t>>),
}

/// `_peel_ts_getter_receiver`.
fn receiver_of(access: Node<'_>) -> Receiver<'_> {
    let mut receiver = access.child_by_field_name(sx::FIELD_OBJECT);
    while let Some(here) = receiver {
        match here.kind() {
            sx::PARENTHESIZED_EXPRESSION | sx::NON_NULL_EXPRESSION | sx::SATISFIES_EXPRESSION => {
                receiver = here.named_child(0);
            }
            sx::AS_EXPRESSION => return Receiver::Cast(named_children(here).pop()),
            _ => return Receiver::Value(here),
        }
    }
    Receiver::Unknown
}

/// The names of both sets, one of them itself when it holds the other's.
fn joined(held: &Rc<NameSet>, more: &Rc<NameSet>) -> Rc<NameSet> {
    if more.is_subset(held) {
        return Rc::clone(held);
    }
    if held.is_empty() {
        return Rc::clone(more);
    }
    Rc::new(held.union(more).copied().collect())
}
