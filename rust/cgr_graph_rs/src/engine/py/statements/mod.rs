//! The statements of a Python module and what they do to its names, which the
//! import a name means at a place in it is read from (`visible`): what
//! `codebase_rag/parsers/py/name_facts.py` and the `_py_*` functions of
//! `codebase_rag/parsers/call_resolver.py` read off Python's `ast` nodes.
//!
//! The nodes are made from the grammar's tree (`lower`), by the rules
//! `codebase_rag/parsers/py/grammar_ast.py` makes `ast` nodes by where the
//! interpreter cannot read a file, and hold only what is asked: the
//! statements, the functions, classes and lambdas, and where each stands.
//! They stand in one list in the order they are written, each with where its
//! own end is, so what stands in a statement is a stretch of the list. What
//! binds a name is listed by the name, each with the node it stands in and
//! the scope it binds it in: whether a statement binds a name is a search in
//! the name's own short list, where Python walks the statement.

use std::collections::{HashMap, HashSet};

mod bindings;
mod lower;
mod places;

pub use bindings::{Bound, State};
pub use places::{Branch, Closures, Kind as BoundHow};

/// A node's place in the list.
pub type Id = u32;
/// A line from 1 and a column in bytes, as `ast` counts them.
pub type Position = (u32, u32);

/// A name of the module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Name(u32);

/// What a star import binds: any name.
const STAR: Name = Name(0);
const GLOB: &str = "*";
const DOT: char = '.';

/// A name as it is asked about; a module that never writes it has no `Name`
/// for it, and only a star import can bind it there.
#[derive(Debug, Clone, Copy)]
pub struct Asked<'n> {
    pub text: &'n str,
    name: Option<Name>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub start: Position,
    pub end: Position,
}

impl Place {
    /// `_py_stmt_contains_pos`: its end counts as in it.
    pub fn contains(&self, position: Position) -> bool {
        self.start <= position && position <= self.end
    }
}

/// Which body a name is bound in: the module's, a function's, a class's or a
/// lambda's.
type ScopeId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Owner {
    Module,
    Function(Id),
    Class(Id),
    Lambda,
}

/// How many headers a node stands in within its scope: the decorators,
/// defaults, annotations and bases that are evaluated where a function, a
/// class or a lambda is defined.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Headers {
    all: u16,
    /// Those of functions and lambdas.
    closures: u16,
}

#[derive(Debug)]
pub struct Node {
    /// None for what `ast` gives no place: a comprehension's clauses, a
    /// `with`'s items, a `match`'s cases, a function's parameters. What looks
    /// for a place enters none of them.
    pub place: Option<Place>,
    /// Where the nodes in it end.
    end: Id,
    scope: ScopeId,
    headers: Headers,
    pub kind: Kind,
}

#[derive(Debug)]
pub enum Kind {
    Function(Box<Function>),
    Class(Box<Class>),
    Lambda(Box<Lambda>),
    Import(Box<Import>),
    If(Box<If>),
    /// A `for` or a `while`.
    Loop,
    With(Box<With>),
    Try(Box<Try>),
    Match(Box<Match>),
    /// An assignment or a `del`, with the names it surely binds or deletes.
    Write(Vec<Name>),
    Other,
}

/// Whose variable a function says a name is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outer {
    Global,
    Nonlocal,
}

#[derive(Debug)]
pub struct Function {
    pub name: Name,
    parameters: Vec<Name>,
    /// The line of the first decorator.
    decorated_at: Option<u32>,
    pub body: Vec<Id>,
    header_end: Id,
    scope: ScopeId,
    /// What its body declares `global` or `nonlocal`, the last one of a name.
    declared: HashMap<Name, Outer>,
}

#[derive(Debug)]
pub struct Class {
    name: Name,
    decorated_at: Option<u32>,
    pub body: Vec<Id>,
    header_end: Id,
}

#[derive(Debug)]
pub struct Lambda {
    parameters: Vec<Name>,
    body: Id,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alias {
    pub name: String,
    /// The name it is bound to, where the statement gives one.
    pub bound_as: Option<String>,
}

impl Alias {
    /// What an `import` of it binds.
    fn first_part(&self) -> &str {
        let name = self.bound_as.as_deref();
        name.unwrap_or_else(|| self.name.split(DOT).next().unwrap_or_default())
    }

    /// What a `from` import of it binds.
    fn whole(&self) -> &str {
        self.bound_as.as_deref().unwrap_or(&self.name)
    }
}

/// Where a `from` import takes its names from: the module as written, None
/// for dots alone, and how many dots lead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct From {
    pub module: Option<String>,
    pub dots: usize,
}

#[derive(Debug)]
pub struct Import {
    /// None for a plain `import`.
    pub from: Option<From>,
    pub names: Vec<Alias>,
    /// `from module import *`.
    pub star: bool,
}

impl Import {
    /// The last of its names that is bound to `name` (`_py_resolve_ast_import_target`).
    pub fn alias(&self, name: &str) -> Option<&Alias> {
        let bound = |alias: &&Alias| match self.from {
            None => alias.first_part() == name,
            Some(_) => alias.whole() == name,
        };
        self.names.iter().rev().find(bound)
    }

    /// `_py_import_effect`: whether it binds `name` itself, a star not
    /// counted.
    fn binds(&self, name: &str) -> bool {
        self.names.iter().any(|alias| alias.first_part() == name)
    }
}

#[derive(Debug)]
pub struct If {
    test: Id,
    body: Vec<Id>,
    orelse: Vec<Id>,
}

#[derive(Debug)]
struct WithItem {
    context: Id,
    /// What it is bound to, and the names that surely binds.
    bound: Option<(Id, Vec<Name>)>,
}

#[derive(Debug)]
pub struct With {
    items: Vec<WithItem>,
    body: Vec<Id>,
}

#[derive(Debug)]
struct Handler {
    caught: Option<Id>,
    name: Option<Name>,
    body: Vec<Id>,
}

#[derive(Debug)]
pub struct Try {
    /// `except*`, of which several handlers may run.
    star: bool,
    body: Vec<Id>,
    handlers: Vec<Handler>,
    orelse: Vec<Id>,
    last: Vec<Id>,
}

/// What a `case`'s pattern does with names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Pattern {
    binds: Vec<Name>,
    /// The name it gives whatever it is held to, or whatever one key has: it
    /// cannot bind that and fail (`_py_pattern_is_total_capture`).
    total: Option<Name>,
}

#[derive(Debug)]
struct Case {
    pattern: Pattern,
    guard: Option<Id>,
    body: Vec<Id>,
}

#[derive(Debug)]
pub struct Match {
    subject: Id,
    cases: Vec<Case>,
}

/// What binds a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum By {
    /// A `def` or a class of that name, which is the node it stands in.
    Definition,
    Import,
    Other,
}

/// One place where a name is bound or deleted.
#[derive(Debug, Clone, Copy)]
struct Touch {
    /// The innermost node it stands in.
    at: Id,
    scope: ScopeId,
    headers: u16,
    by: By,
}

/// The statements of one module.
#[derive(Debug)]
pub struct Statements {
    nodes: Vec<Node>,
    pub body: Vec<Id>,
    /// For each of `body`, whether running it may run a function somebody
    /// defined before it (`_py_node_has_init_exec`).
    runs_code: Vec<bool>,
    scopes: Vec<Owner>,
    names: HashMap<Box<str>, Name>,
    /// Every place a name is bound at, in the order of the nodes.
    touches: HashMap<Name, Vec<Touch>>,
    /// The functions that declare a name to be somebody else's.
    declarers: HashMap<Name, Vec<Id>>,
    /// The names imported or declared `global` or `nonlocal` in a function or
    /// a class, and the parameters of lambdas
    /// (`_py_collect_local_import_names`).
    local_names: HashSet<Name>,
    /// The imports that run with the module, those in its classes among them
    /// (`_py_init_scope_imports`).
    pub initial_imports: Vec<Id>,
    /// Whether anything in it spells `__all__`.
    pub may_define_all: bool,
    /// Where each line starts.
    line_starts: Vec<u32>,
}

impl Statements {
    pub fn node(&self, id: Id) -> &Node {
        &self.nodes[id as usize]
    }

    /// `name`, as what binds it in this module is looked up.
    pub fn asked<'n>(&self, name: &'n str) -> Asked<'n> {
        Asked {
            text: name,
            name: self.names.get(name).copied(),
        }
    }

    pub fn function(&self, id: Id) -> Option<&Function> {
        match &self.node(id).kind {
            Kind::Function(function) => Some(function),
            _ => None,
        }
    }

    pub fn import(&self, id: Id) -> Option<&Import> {
        match &self.node(id).kind {
            Kind::Import(import) => Some(import),
            _ => None,
        }
    }

    /// The nodes right in `id`.
    fn children(&self, id: Id) -> impl Iterator<Item = Id> + '_ {
        let end = self.node(id).end;
        let first = Some(id + 1).filter(|child| *child < end);
        std::iter::successors(first, move |child| {
            Some(self.node(*child).end).filter(|next| *next < end)
        })
    }

    /// Whether a call that stands in a function or a lambda may mean what an
    /// import there binds.
    pub fn is_local_name(&self, name: Asked<'_>) -> bool {
        name.name
            .is_some_and(|name| self.local_names.contains(&name))
    }

    /// `_py_call_pos`: the line and the column of a place in the source.
    pub fn position(&self, byte: usize) -> Position {
        let byte = u32::try_from(byte).unwrap_or(u32::MAX);
        let line = self.line_starts.partition_point(|start| *start <= byte);
        let line = line.saturating_sub(1);
        let start = self.line_starts.get(line).copied().unwrap_or_default();
        let number = u32::try_from(line).unwrap_or(u32::MAX).saturating_add(1);
        (number, byte.saturating_sub(start))
    }
}

#[cfg(test)]
mod tests;
