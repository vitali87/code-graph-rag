//! What the blocks, loops, catches and callables of a file bind, and which
//! class a declarator, an assignment or an annotation gives a variable, as
//! the getter reads follow them (`call_processor.py`, `_js_ts_*`).
//!
//! It is not `types`, which gives a variable one class for a whole caller:
//! here each scope holds its own, a binding of no known class hides the one
//! around it, and only a construction, a class's annotation or another
//! variable gives one.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::captured::Around;
use super::loops::BlockBindings;
use super::names::{Env, Name, NameSet, Names, UNKNOWN};
use super::nodes::{
    annotated_parameters, enclosing_type, field_name, name_of, pattern_names, unparenthesized,
    CALLABLES, DOT, HOISTED,
};
use super::types::{Typer, Types};
use super::writes::Writes;
use crate::engine::go::extract::{named_children, text};
use crate::engine::ignore::python_str::strip;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;
use crate::engine::js_ts::Grammar;
use crate::engine::merge::Label;

/// The statements that declare variables.
pub const DECLARATIONS: [&str; 2] = [sx::LEXICAL_DECLARATION, sx::VARIABLE_DECLARATION];
/// Between a type's name and its arguments.
const TYPE_ARGUMENTS_OPEN: char = '<';
/// Before an annotation's type.
const ANNOTATION: char = ':';

/// The kinds a grammar's language registers as functions
/// (`function_node_types`): the walk reads one with a pass of its own no
/// further.
const TYPESCRIPT_FUNCTIONS: [&str; 7] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
    sx::FUNCTION_SIGNATURE,
];
/// The kinds registered as classes (`class_node_types`), whose members have
/// passes of their own: JavaScript's, which `cs.JS_TS_CLASS_NODES` names,
/// and TypeScript's.
pub const JAVASCRIPT_CLASSES: [&str; 2] = [sx::CLASS_DECLARATION, sx::CLASS];
const TYPESCRIPT_CLASSES: [&str; 7] = [
    sx::CLASS_DECLARATION,
    sx::CLASS,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::ENUM_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::INTERNAL_MODULE,
];

/// The kinds a walk does not go into: a file's language's, or JavaScript's.
#[derive(Clone, Copy)]
pub struct Kinds {
    pub functions: &'static [&'static str],
    pub classes: &'static [&'static str],
}

impl Kinds {
    /// `cs.JS_TS_FUNCTION_NODES` and `cs.JS_TS_CLASS_NODES`.
    pub const JAVASCRIPT: Kinds = Kinds {
        functions: &CALLABLES,
        classes: &JAVASCRIPT_CLASSES,
    };

    pub(super) fn of(grammar: Grammar) -> Kinds {
        if grammar.is_typescript() {
            Kinds {
                functions: &TYPESCRIPT_FUNCTIONS,
                classes: &TYPESCRIPT_CLASSES,
            }
        } else {
            Kinds::JAVASCRIPT
        }
    }

    pub fn is_function(self, node: Node<'_>) -> bool {
        kind_in(node, self.functions)
    }

    pub fn is_class(self, node: Node<'_>) -> bool {
        kind_in(node, self.classes)
    }
}

/// The names visible where a statement is read: those of the scope as it
/// was entered, and what its block binds.
pub struct Visible {
    pub entered: Rc<Env>,
    pub bound: Rc<NameSet>,
}

impl Visible {
    pub fn holds(&self, name: Name) -> bool {
        self.entered.contains_key(&name) || self.bound.contains(&name)
    }
}

/// What a declaration is read with (`_JsTsDeclCtx`).
pub struct Reading<'a> {
    /// The caller's variables' types (`types`), None outside its body.
    pub local_types: Option<&'a Types>,
    /// The names the caller captures or takes, which `local_types` does not
    /// speak for.
    pub outer: Rc<Env>,
    pub visible: Rc<Visible>,
    pub type_parameters: Rc<NameSet>,
    /// The names written again around here, whose one type says nothing.
    pub reassigned: Rc<NameSet>,
    pub is_program: bool,
}

/// One file's scopes, each worked out once.
pub struct FileScopes<'c, 't> {
    pub typer: Typer<'c, 't>,
    pub names: Rc<Names>,
    pub kinds: Kinds,
    pub nothing: Rc<NameSet>,
    bound: RefCell<HashMap<(usize, bool), Rc<NameSet>>>,
    writes: OnceCell<Writes>,
    javascript_writes: OnceCell<Writes>,
    pub(super) around: RefCell<HashMap<usize, Rc<Around>>>,
    pub(super) block_bindings: RefCell<HashMap<usize, Rc<BlockBindings<'t>>>>,
    /// The class of the elements each function called for them hands back.
    pub(super) elements: RefCell<HashMap<usize, Name>>,
}

/// The statement an `export` declares, or the statement itself; None for an
/// `export` of names or a value.
pub fn declaration_of(statement: Node<'_>) -> Option<Node<'_>> {
    if statement.kind() == sx::EXPORT_STATEMENT {
        return statement.child_by_field_name(sx::FIELD_DECLARATION);
    }
    Some(statement)
}

/// The declarators of a statement that declares variables.
pub fn declarators(statement: Node<'_>) -> impl Iterator<Item = Node<'_>> {
    named_children(statement)
        .into_iter()
        .filter(|child| child.kind() == sx::VARIABLE_DECLARATOR)
}

/// The name a type is found by, without the members and arguments after it.
fn type_root(written: &str) -> &str {
    let end = written.find([DOT, TYPE_ARGUMENTS_OPEN]);
    strip(&written[..end.unwrap_or(written.len())])
}

/// The first name of a member path.
pub fn path_root(path: &str) -> &str {
    path.split(DOT).next().unwrap_or(path)
}

/// `_js_ts_is_class_expr`: a program's `const A = class {}` declares a class,
/// not a variable.
fn is_class_expression(declarator: Node<'_>) -> bool {
    unparenthesized(declarator.child_by_field_name(sx::FIELD_VALUE))
        .is_some_and(|value| value.kind() == sx::CLASS)
}

impl<'c, 't> FileScopes<'c, 't> {
    pub fn new(typer: Typer<'c, 't>, names: Rc<Names>) -> FileScopes<'c, 't> {
        FileScopes {
            typer,
            names,
            kinds: Kinds::of(typer.file.grammar),
            nothing: Rc::default(),
            bound: RefCell::default(),
            writes: OnceCell::new(),
            javascript_writes: OnceCell::new(),
            around: RefCell::default(),
            block_bindings: RefCell::default(),
            elements: RefCell::default(),
        }
    }

    pub fn source(&self) -> &'t [u8] {
        self.typer.source()
    }

    pub fn parent(&self, node: Node<'t>) -> Option<Node<'t>> {
        self.typer.file.parent(node)
    }

    /// An identifier's name, when the node is one.
    pub fn identifier(&self, node: Option<Node<'t>>) -> Option<Name> {
        node.filter(|node| node.kind() == sx::IDENTIFIER)
            .and_then(|node| name_of(node, self.source()))
            .map(|name| self.names.of(&name))
    }

    /// The name a declaration's `name` field spells.
    pub fn own_name(&self, node: Node<'t>) -> Option<Name> {
        field_name(node, sx::FIELD_NAME, self.source()).map(|name| self.names.of(&name))
    }

    /// `js_ts_pattern_names`.
    pub fn pattern(&self, target: Option<Node<'t>>) -> Vec<Name> {
        target
            .map(|target| pattern_names(target, self.source()))
            .into_iter()
            .flatten()
            .map(|name| self.names.of(&name))
            .collect()
    }

    /// The names a node's field binds.
    pub fn field_pattern(&self, node: Node<'t>, field: &str) -> Vec<Name> {
        self.pattern(node.child_by_field_name(field))
    }

    /// `_js_ts_param_names`.
    pub fn parameter_names(&self, callable: Node<'t>) -> Vec<Name> {
        let single = callable.child_by_field_name(sx::FIELD_PARAMETER);
        self.pattern(single.or_else(|| callable.child_by_field_name(sx::FIELD_PARAMETERS)))
    }

    /// `_js_ts_type_param_names`: a declaration's own type parameters.
    pub fn type_parameters(&self, node: Node<'t>) -> Vec<Name> {
        node.child_by_field_name(sx::FIELD_TYPE_PARAMETERS)
            .map(named_children)
            .into_iter()
            .flatten()
            .filter(|parameter| parameter.kind() == sx::TYPE_PARAMETER)
            .filter_map(|parameter| self.own_name(parameter))
            .collect()
    }

    /// `_js_ts_enclosing_type_params`: those a node and what holds it
    /// declare.
    pub fn enclosing_type_parameters(&self, node: Node<'t>) -> NameSet {
        let mut found = NameSet::new();
        let mut current = Some(node);
        while let Some(here) = current {
            found.extend(self.type_parameters(here));
            current = self.parent(here);
        }
        found
    }

    /// `_js_ts_collect_var_decl_names`.
    pub fn declared(&self, statement: Node<'t>, is_program: bool) -> Vec<Name> {
        declarators(statement)
            .filter(|declarator| !(is_program && is_class_expression(*declarator)))
            .flat_map(|declarator| self.field_pattern(declarator, sx::FIELD_NAME))
            .collect()
    }

    /// `_js_ts_block_bound_names`: what a block's own statements bind, a
    /// `var` of theirs left out when `lexical`.
    pub fn bound(&self, block: Node<'t>, lexical: bool) -> Rc<NameSet> {
        let key = (block.id(), lexical);
        if let Some(known) = self.bound.borrow().get(&key) {
            return Rc::clone(known);
        }
        let is_program = block.kind() == sx::PROGRAM;
        let mut found = NameSet::new();
        for statement in named_children(block).into_iter().filter_map(declaration_of) {
            let is_declaration = statement.kind() == sx::LEXICAL_DECLARATION
                || (!lexical && statement.kind() == sx::VARIABLE_DECLARATION);
            if is_declaration {
                found.extend(self.declared(statement, is_program));
            } else {
                found.extend(self.declared_name(statement, is_program));
            }
        }
        let found = Rc::new(found);
        self.bound.borrow_mut().insert(key, Rc::clone(&found));
        found
    }

    /// The name a function or, below the program, a class declaration binds
    /// to no class.
    pub fn declared_name(&self, statement: Node<'t>, is_program: bool) -> Option<Name> {
        let binds = kind_in(statement, &HOISTED)
            || (statement.kind() == sx::CLASS_DECLARATION && !is_program);
        binds.then(|| self.own_name(statement)).flatten()
    }

    /// `_js_ts_for_loop_names`: what a loop's head binds or walks.
    pub fn loop_names(&self, node: Node<'t>) -> Vec<Name> {
        match node.kind() {
            sx::FOR_IN_STATEMENT => self.field_pattern(node, sx::FIELD_LEFT),
            sx::FOR_STATEMENT => node
                .child_by_field_name(sx::FIELD_INITIALIZER)
                .filter(|initializer| kind_in(*initializer, &DECLARATIONS))
                .map(|initializer| self.declared(initializer, false))
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// `_js_ts_catch_shadows`.
    pub fn caught(&self, clause: Node<'t>) -> Vec<Name> {
        self.field_pattern(clause, sx::FIELD_PARAMETER)
    }

    /// `_js_ts_reassigned_names`: what is written under a node, by the
    /// file's language's kinds.
    pub fn written(&self, node: Node<'t>) -> &Rc<NameSet> {
        self.writes
            .get_or_init(|| Writes::read(self, self.kinds))
            .under(node)
    }

    /// The same by JavaScript's kinds, which stop at no namespace and no
    /// abstract class.
    pub fn written_as_javascript(&self, node: Node<'t>) -> &Rc<NameSet> {
        if !self.typer.file.grammar.is_typescript() {
            return self.written(node);
        }
        self.javascript_writes
            .get_or_init(|| Writes::read(self, Kinds::JAVASCRIPT))
            .under(node)
    }

    /// `_js_ts_resolve_class_type_name`: the project's class a type's text
    /// names, `UNKNOWN` for any other type, a type parameter and one a scope
    /// around `site` declares.
    pub fn class_named(
        &self,
        written: &str,
        type_parameters: Option<&NameSet>,
        site: Option<Node<'t>>,
    ) -> Name {
        let root = type_root(written);
        if root.is_empty() || self.is_shadowed_type(root, type_parameters, site) {
            return UNKNOWN;
        }
        self.typer
            .type_named(written)
            .filter(|found| self.typer.view.label(found) == Some(Label::Class))
            .map_or(UNKNOWN, |found| self.names.of(&found))
    }

    /// Whether a type's name is a type parameter, or a scope below the
    /// module around `site` declares it.
    pub fn is_shadowed_type(
        &self,
        root: &str,
        type_parameters: Option<&NameSet>,
        site: Option<Node<'t>>,
    ) -> bool {
        type_parameters.is_some_and(|held| held.contains(&self.names.of(root)))
            || site.is_some_and(|site| enclosing_type(self.typer.file, site, root).is_some())
    }

    /// `_js_ts_new_expr_class_type`: the class a `new` constructs, unless a
    /// variable hides its name.
    pub fn constructed(&self, value: Option<Node<'t>>, hides: impl Fn(Name) -> bool) -> Name {
        let written = unparenthesized(value)
            .filter(|value| value.kind() == sx::NEW_EXPRESSION)
            .and_then(|value| field_name(value, sx::FIELD_CONSTRUCTOR, self.source()));
        let Some(written) = written else {
            return UNKNOWN;
        };
        let written = strip(&written);
        if written.is_empty() || hides(self.names.of(path_root(written))) {
            return UNKNOWN;
        }
        self.class_named(written, None, None)
    }

    /// `_js_ts_annotated_class_params`: what a callable's parameters hold, a
    /// class where the annotation names one.
    pub fn parameter_types(
        &self,
        callable: Node<'t>,
        type_parameters: &NameSet,
    ) -> Vec<(Name, Name)> {
        let mut found: Vec<(Name, Name)> = self
            .parameter_names(callable)
            .into_iter()
            .map(|name| (name, UNKNOWN))
            .collect();
        let Some(parameters) = callable.child_by_field_name(sx::FIELD_PARAMETERS) else {
            return found;
        };
        for (name, written) in annotated_parameters(parameters, self.source()) {
            let class = self.class_named(&written, Some(type_parameters), Some(parameters));
            if class != UNKNOWN {
                found.push((self.names.of(&name), class));
            }
        }
        found
    }

    /// `_js_ts_declared_annotation_class`: the class an annotation names,
    /// `UNKNOWN` for a type of a scope around it, None for any other type.
    fn annotated_class(&self, annotation: Node<'t>, reading: &Reading<'_>) -> Option<Name> {
        let written = text(annotation, self.source());
        let written = strip(written.trim_start_matches(ANNOTATION));
        let root = type_root(written);
        if self.is_shadowed_type(root, Some(&reading.type_parameters), Some(annotation)) {
            return Some(UNKNOWN);
        }
        let class = self.class_named(written, Some(&reading.type_parameters), Some(annotation));
        Some(class).filter(|class| *class != UNKNOWN)
    }

    /// `_js_ts_declarator_type`: a construction's class whatever the
    /// annotation says, else the annotation's, else that of the variable it
    /// copies, else the caller's one type of the name.
    fn declarator_class(
        &self,
        declarator: Node<'t>,
        name: Name,
        reading: &Reading<'_>,
        types: &Env,
    ) -> Name {
        let value = declarator.child_by_field_name(sx::FIELD_VALUE);
        if value.is_some_and(|value| value.kind() == sx::NEW_EXPRESSION) {
            return self.constructed(value, |name| reading.visible.holds(name));
        }
        let annotated = declarator
            .child_by_field_name(sx::FIELD_TYPE)
            .and_then(|annotation| self.annotated_class(annotation, reading));
        if let Some(class) = annotated {
            return class;
        }
        if value.is_none() {
            return UNKNOWN;
        }
        if let Some(copied) = self.identifier(value).and_then(|from| types.get(&from)) {
            return *copied;
        }
        self.local_type(name, reading).unwrap_or(UNKNOWN)
    }

    /// The caller's one type of a variable, where it speaks for the name.
    pub fn local_type(&self, name: Name, reading: &Reading<'_>) -> Option<Name> {
        if reading.outer.contains_key(&name) || reading.reassigned.contains(&name) {
            return None;
        }
        let found = reading.local_types?.get(&*self.names.text(name))?;
        Some(self.names.of(found))
    }

    /// `_js_ts_apply_declarator_shadow`: what each name a declarator binds
    /// holds after it, given what the scope's variables hold before.
    pub fn declarator_types(
        &self,
        declarator: Node<'t>,
        reading: &Reading<'_>,
        types: &Env,
    ) -> Vec<(Name, Name)> {
        if reading.is_program && is_class_expression(declarator) {
            return Vec::new();
        }
        let target = declarator.child_by_field_name(sx::FIELD_NAME);
        let is_plain = target.is_some_and(|target| target.kind() == sx::IDENTIFIER);
        self.pattern(target)
            .into_iter()
            .map(|name| {
                let class = if is_plain {
                    self.declarator_class(declarator, name, reading, types)
                } else {
                    UNKNOWN
                };
                (name, class)
            })
            .collect()
    }

    /// `_js_ts_apply_assignment_effect`: what each name an assignment or an
    /// update writes holds after it.
    pub fn assigned_types(
        &self,
        expression: Node<'t>,
        hides: impl Fn(Name) -> bool,
        types: &Env,
    ) -> Vec<(Name, Name)> {
        let unknown = |names: Vec<Name>| names.into_iter().map(|name| (name, UNKNOWN)).collect();
        if expression.kind() == sx::UPDATE_EXPRESSION {
            let target = expression.child_by_field_name(sx::FIELD_ARGUMENT);
            return unknown(self.identifier(target).into_iter().collect());
        }
        let target = expression.child_by_field_name(sx::FIELD_LEFT);
        let is_plain = target.is_some_and(|target| target.kind() == sx::IDENTIFIER);
        if expression.kind() != sx::ASSIGNMENT_EXPRESSION || !is_plain {
            return unknown(self.pattern(target));
        }
        let value = unparenthesized(expression.child_by_field_name(sx::FIELD_RIGHT));
        let class = match self.constructed(value, hides) {
            UNKNOWN => self
                .identifier(value)
                .and_then(|from| types.get(&from))
                .copied()
                .unwrap_or(UNKNOWN),
            constructed => constructed,
        };
        let name = self.identifier(target);
        name.into_iter().map(|name| (name, class)).collect()
    }
}
