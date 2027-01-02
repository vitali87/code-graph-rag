//! A module's statements made from its tree, by the rules of
//! `codebase_rag/parsers/py/grammar_ast.py`, which has the same methods.

use std::collections::HashMap;

use tree_sitter::Node as Tree;

use super::{
    Alias, By, Case, Class, From, Function, Handler, Headers, Id, If, Import, Kind, Lambda, Match,
    Name, Node, Outer, Owner, Pattern, Place, Position, ScopeId, Statements, Touch, Try, With,
    WithItem, DOT, GLOB, STAR,
};
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::py::syntax as py;

/// How deep statements, lambdas and comprehensions may stand in one another
/// (`grammar_ast.MOST_NESTED`).
const MOST_NESTED: usize = 100;
const DUNDER_ALL: &str = "__all__";
const FUTURE: &str = "__future__";
const BOM: &[u8] = b"\xef\xbb\xbf";
const COMMA: &str = ",";
const EQUALS: &str = "=";
const BYTES_PREFIXES: [char; 2] = ['b', 'B'];
const STATEMENTS: [&str; 20] = [
    py::ASSIGNMENT,
    py::AUGMENTED_ASSIGNMENT,
    py::CLASS_DEFINITION,
    py::DECORATED_DEFINITION,
    py::DELETE_STATEMENT,
    py::EXPRESSION_STATEMENT,
    py::FOR_STATEMENT,
    py::FUNCTION_DEFINITION,
    py::FUTURE_IMPORT_STATEMENT,
    py::GLOBAL_STATEMENT,
    py::IF_STATEMENT,
    py::IMPORT_FROM_STATEMENT,
    py::IMPORT_STATEMENT,
    py::MATCH_STATEMENT,
    py::NONLOCAL_STATEMENT,
    py::RAISE_STATEMENT,
    py::TRY_STATEMENT,
    py::TYPE_ALIAS_STATEMENT,
    py::WHILE_STATEMENT,
    py::WITH_STATEMENT,
];
const ASSIGNMENTS: [&str; 2] = [py::ASSIGNMENT, py::AUGMENTED_ASSIGNMENT];
const COMPREHENSIONS: [&str; 4] = [
    py::LIST_COMPREHENSION,
    py::SET_COMPREHENSION,
    py::DICTIONARY_COMPREHENSION,
    py::GENERATOR_EXPRESSION,
];
const STRINGS: [&str; 2] = [py::STRING, py::CONCATENATED_STRING];
/// What binds each name in it, and what binds the one thing in it
/// (`cs.PY_TARGET_LIST_TYPES`, `cs.PY_TARGET_WRAPPER_TYPES`).
const TARGET_LISTS: [&str; 6] = [
    py::EXPRESSION_LIST,
    py::LIST,
    py::LIST_PATTERN,
    py::PATTERN_LIST,
    py::TUPLE,
    py::TUPLE_PATTERN,
];
/// The expressions whose last part takes an `as` that stands after them.
const TAKE_THE_AS: [&str; 2] = [py::LAMBDA, py::CONDITIONAL_EXPRESSION];
const TARGET_WRAPPERS: [&str; 4] = [
    py::AS_PATTERN_TARGET,
    py::LIST_SPLAT,
    py::LIST_SPLAT_PATTERN,
    py::PARENTHESIZED_EXPRESSION,
];
/// The parameters with a type or a default, and what else spells one
/// (`cs.PY_PARAMETER_TYPES`, `cs.PY_PARAMETER_NAME_TYPES`).
const PARAMETERS: [&str; 3] = [
    py::DEFAULT_PARAMETER,
    py::TYPED_DEFAULT_PARAMETER,
    py::TYPED_PARAMETER,
];
const PARAMETER_NAMES: [&str; 4] = [
    py::DICTIONARY_SPLAT_PATTERN,
    py::IDENTIFIER,
    py::LIST_SPLAT_PATTERN,
    py::TUPLE_PATTERN,
];
/// The patterns that are their parts (`cs.PY_PATTERN_LIST_TYPES`).
const PATTERN_LISTS: [&str; 4] = [
    py::CASE_PATTERN,
    py::LIST_PATTERN,
    py::TUPLE_PATTERN,
    py::UNION_PATTERN,
];
const FIELD_ALTERNATIVE: &str = "alternative";
const FIELD_KEY: &str = "key";

/// What stands around the node being made.
#[derive(Debug, Clone, Copy, Default)]
struct Around {
    scope: ScopeId,
    headers: Headers,
    /// In the body of a function or a lambda, which runs when it is called.
    is_called: bool,
    /// In a function or a lambda, its header too.
    in_closure: bool,
    /// In a function or a class.
    in_definition: bool,
}

struct Lowering<'t> {
    source: &'t [u8],
    bom_columns: usize,
    depth: usize,
    around: Around,
    /// The innermost node being made.
    open: Id,
    runs_code: bool,
    /// What the bodies of the functions being made declare so far.
    declared: HashMap<Id, HashMap<Name, Outer>>,
    made: Statements,
}

/// What a pattern of a `case` is, as far as it is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// A name alone, which takes whatever is there.
    Capture(Name),
    /// A mapping of one key, whose value is a name alone.
    Entry(Name),
    Other,
}

impl Shape {
    fn total(self) -> Option<Name> {
        match self {
            Shape::Capture(name) | Shape::Entry(name) => Some(name),
            Shape::Other => None,
        }
    }
}

impl Statements {
    /// Those of the module `root` is the tree of.
    pub fn of(root: Tree<'_>, source: &[u8]) -> Statements {
        let bom_columns = if source.starts_with(BOM) {
            BOM.len()
        } else {
            0
        };
        let mut lowering = Lowering {
            source,
            bom_columns,
            depth: 0,
            around: Around::default(),
            open: 0,
            runs_code: false,
            declared: HashMap::new(),
            made: Statements {
                nodes: Vec::new(),
                body: Vec::new(),
                runs_code: Vec::new(),
                scopes: vec![Owner::Module],
                names: HashMap::from([(GLOB.into(), STAR)]),
                touches: HashMap::new(),
                declarers: HashMap::new(),
                local_names: Default::default(),
                initial_imports: Vec::new(),
                may_define_all: false,
                line_starts: line_starts(source, bom_columns),
            },
        };
        for statement in parts(root) {
            lowering.runs_code = false;
            let id = lowering.statement(statement);
            lowering.made.body.push(id);
            let runs_code = lowering.runs_code;
            lowering.made.runs_code.push(runs_code);
        }
        let mut made = lowering.made;
        for touches in made.touches.values_mut() {
            touches.sort_by_key(|touch| touch.at);
        }
        made
    }
}

/// `_py_line_starts`, where the first line starts after a byte order mark.
fn line_starts(source: &[u8], bom_columns: usize) -> Vec<u32> {
    let after = source.iter().enumerate();
    let after = after.filter(|(_, byte)| **byte == b'\n');
    std::iter::once(bom_columns)
        .chain(after.map(|(at, _)| at + 1))
        .map(|start| u32::try_from(start).unwrap_or(u32::MAX))
        .collect()
}

/// The named nodes in `node` that are no comments.
fn parts(node: Tree<'_>) -> Vec<Tree<'_>> {
    let mut parts = named_children(node);
    parts.retain(|part| part.kind() != py::COMMENT);
    parts
}

fn first(node: Tree<'_>) -> Option<Tree<'_>> {
    parts(node).into_iter().next()
}

fn fields<'t>(node: Tree<'t>, name: &str) -> Vec<Tree<'t>> {
    let mut cursor = node.walk();
    node.children_by_field_name(name, &mut cursor).collect()
}

/// The `as` of an expression: the grammar puts that of `lambda: f() as x` and
/// of `a if b else c as x` into the last part of the expression.
fn as_pattern(value: Tree<'_>) -> Option<Tree<'_>> {
    let mut last = Some(value);
    while let Some(node) = last.filter(|node| TAKE_THE_AS.contains(&node.kind())) {
        last = parts(node).pop();
    }
    last.filter(|node| node.kind() == py::AS_PATTERN)
}

/// An expression and what its `as` binds.
fn held_as(value: Tree<'_>) -> (Option<Tree<'_>>, Option<Tree<'_>>) {
    let Some(pattern) = as_pattern(value) else {
        return (Some(value), None);
    };
    let manager = if pattern.id() == value.id() {
        first(pattern)
    } else {
        Some(value)
    };
    (manager, pattern.child_by_field_name(py::FIELD_ALIAS))
}

fn holds_token(node: Tree<'_>, token: &str) -> bool {
    children(node).iter().any(|child| child.kind() == token)
}

/// The block of a clause that has no field for it.
fn block_of(clause: Tree<'_>) -> Option<Tree<'_>> {
    let mut parts = parts(clause).into_iter();
    parts.find(|part| part.kind() == py::BLOCK)
}

/// The body of the first `else` of `node`.
fn else_of(node: Tree<'_>) -> Option<Tree<'_>> {
    let mut parts = parts(node).into_iter();
    parts
        .find(|part| part.kind() == py::ELSE_CLAUSE)?
        .child_by_field_name(py::FIELD_BODY)
}

/// What the escape `spelled` writes, where that is a character of `__all__`, or
/// none, as a line end behind a backslash does (`cs.PY_DUNDER_ALL_ESCAPES`).
fn escaped(spelled: &str) -> Option<&'static str> {
    match spelled.to_lowercase().as_str() {
        r"\x5f" | r"\u005f" | r"\u0000005f" | r"\137" | r"\n{low line}" => Some("_"),
        r"\x61" | r"\u0061" | r"\u00000061" | r"\141" | r"\n{latin small letter a}" => Some("a"),
        r"\x6c" | r"\u006c" | r"\u0000006c" | r"\154" | r"\n{latin small letter l}" => Some("l"),
        "\\\n" | "\\\r\n" | "\\\r" => Some(""),
        _ => None,
    }
}

/// Whether `_Lowering.statements` has a method for the kind.
fn is_statement(kind: &str) -> bool {
    STATEMENTS.contains(&kind)
}

/// The field an attribute's or a keyword argument's own expression is in.
fn sole_field(kind: &str) -> Option<&'static str> {
    match kind {
        py::ATTRIBUTE => Some(py::FIELD_OBJECT),
        py::KEYWORD_ARGUMENT => Some(py::FIELD_VALUE),
        _ => None,
    }
}

impl<'t> Lowering<'t> {
    fn text(&self, node: Option<Tree<'t>>) -> String {
        node.map(|node| text(node, self.source)).unwrap_or_default()
    }

    /// `a . b` as `ast` has it, `a.b`.
    fn dotted(&self, node: Option<Tree<'t>>) -> String {
        match node {
            Some(node) if node.kind() == py::DOTTED_NAME => {
                let parts = parts(node).into_iter();
                let parts: Vec<String> = parts.map(|part| text(part, self.source)).collect();
                parts.join(".")
            }
            node => self.text(node),
        }
    }

    fn place(&self, start: Tree<'t>, end: Tree<'t>) -> Place {
        let at = |row: usize, column: usize| -> Position {
            let column = if row == 0 {
                column.saturating_sub(self.bom_columns)
            } else {
                column
            };
            let number = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
            (number(row + 1), number(column))
        };
        let (start, end) = (start.start_position(), end.end_position());
        Place {
            start: at(start.row, start.column),
            end: at(end.row, end.column),
        }
    }

    fn name(&mut self, text: &str) -> Name {
        if let Some(name) = self.made.names.get(text) {
            return *name;
        }
        let name = Name(u32::try_from(self.made.names.len()).unwrap_or(u32::MAX));
        self.made.names.insert(text.into(), name);
        name
    }

    /// The name `node` spells.
    fn spelled(&mut self, node: Option<Tree<'t>>) -> Name {
        let text = self.text(node);
        self.name(&text)
    }

    /// Makes a node and what `fill` puts in it, which says what it is.
    fn node(&mut self, place: Option<Place>, fill: impl FnOnce(&mut Self, Id) -> Kind) -> Id {
        let id = u32::try_from(self.made.nodes.len()).unwrap_or(u32::MAX);
        self.made.nodes.push(Node {
            place,
            end: id,
            scope: self.around.scope,
            headers: self.around.headers,
            kind: Kind::Other,
        });
        let outer = std::mem::replace(&mut self.open, id);
        let kind = fill(self, id);
        self.open = outer;
        let end = u32::try_from(self.made.nodes.len()).unwrap_or(u32::MAX);
        if let Some(node) = self.made.nodes.get_mut(id as usize) {
            node.end = end;
            node.kind = kind;
        }
        id
    }

    /// Makes nodes in the scope of its own that `owner` has.
    fn in_scope<R>(&mut self, owner: Owner, fill: impl FnOnce(&mut Self) -> R) -> (ScopeId, R) {
        let scope = u32::try_from(self.made.scopes.len()).unwrap_or(u32::MAX);
        self.made.scopes.push(owner);
        let outer = self.around;
        self.around.scope = scope;
        self.around.headers = Headers::default();
        if !matches!(owner, Owner::Class(_)) {
            self.around.is_called = true;
            self.around.in_closure = true;
        }
        if !matches!(owner, Owner::Lambda) {
            self.around.in_definition = true;
        }
        let filled = fill(self);
        self.around = outer;
        (scope, filled)
    }

    /// Makes what is evaluated where a function, a class or a lambda is
    /// defined.
    fn in_header(&mut self, is_closure: bool, fill: impl FnOnce(&mut Self)) {
        let outer = self.around;
        self.around.headers.all += 1;
        self.around.headers.closures += u16::from(is_closure);
        self.around.in_closure |= is_closure;
        fill(self);
        self.around = outer;
    }

    fn touch(&mut self, name: Name, by: By) {
        let touch = Touch {
            at: self.open,
            scope: self.around.scope,
            headers: self.around.headers.all,
            by,
        };
        self.made.touches.entry(name).or_default().push(touch);
    }

    fn nested<R>(&mut self, make: impl FnOnce(&mut Self) -> R) -> Option<R> {
        if self.depth >= MOST_NESTED {
            return None;
        }
        self.depth += 1;
        let made = make(self);
        self.depth -= 1;
        Some(made)
    }

    /// What runs code that may call a function defined before it.
    fn runs(&mut self) {
        self.runs_code |= !self.around.is_called;
    }

    // The expressions.

    /// What the expressions `nodes` hold, as one that stands where they do.
    fn held(&mut self, nodes: &[Tree<'t>]) -> Id {
        let ends = nodes.first().zip(nodes.last());
        let place = ends.map(|(start, end)| self.place(*start, *end));
        self.node(place, |this, _| {
            for node in nodes {
                this.found(*node);
            }
            Kind::Other
        })
    }

    fn held_field(&mut self, node: Tree<'t>, field: &str) -> Id {
        let held = node.child_by_field_name(field);
        self.held(held.as_slice())
    }

    /// The nodes under `top`, itself among them, that are asked about.
    fn found(&mut self, top: Tree<'t>) {
        let mut pending = vec![top];
        while let Some(node) = pending.pop() {
            let kind = node.kind();
            if is_statement(kind) {
                self.nested(|this| this.lowered(node));
            } else if kind == py::LAMBDA {
                self.nested(|this| this.lambda(node));
            } else if COMPREHENSIONS.contains(&kind) {
                self.nested(|this| this.comprehension(node));
            } else if kind == py::IDENTIFIER {
                self.spells_all(node);
            } else if kind == py::NAMED_EXPRESSION {
                if let Some(name) = node.child_by_field_name(py::FIELD_NAME) {
                    self.target(name);
                }
                pending.extend(node.child_by_field_name(py::FIELD_VALUE));
            } else if let Some(field) = sole_field(kind) {
                pending.extend(node.child_by_field_name(field));
            } else {
                if [py::CALL, py::AWAIT].contains(&kind) {
                    self.runs();
                } else if STRINGS.contains(&kind) && self.string_spells_all(node) {
                    self.made.may_define_all = true;
                }
                pending.extend(parts(node));
            }
        }
    }

    fn spells_all(&mut self, name: Tree<'t>) {
        self.made.may_define_all |= self.source[name.byte_range()] == *DUNDER_ALL.as_bytes();
    }

    /// `spells_dunder_all`: whether a string, or strings written side by
    /// side, hold just `__all__`, whole or between two of an f-string's
    /// expressions.
    fn string_spells_all(&self, node: Tree<'t>) -> bool {
        let strings = if node.kind() == py::CONCATENATED_STRING {
            parts(node)
        } else {
            vec![node]
        };
        let mut held = String::new();
        for child in strings.into_iter().flat_map(children) {
            match child.kind() {
                py::STRING_START if self.text(Some(child)).contains(BYTES_PREFIXES) => {
                    return false;
                }
                py::STRING_CONTENT => self.all_in(child, &mut held),
                py::INTERPOLATION => {
                    if held == DUNDER_ALL {
                        // `{name=}` writes the name into the text before it.
                        return !holds_token(child, EQUALS);
                    }
                    held.clear();
                }
                _ => {}
            }
        }
        held == DUNDER_ALL
    }

    /// `_all_in`: what a piece of a string holds, with the escapes that write
    /// a character of `__all__` read, added to `held`.
    fn all_in(&self, content: Tree<'t>, held: &mut String) {
        let mut past = content.start_byte();
        for escape in named_children(content) {
            let spelled = self.text(Some(escape));
            held.push_str(&String::from_utf8_lossy(
                &self.source[past..escape.start_byte()],
            ));
            held.push_str(escaped(&spelled).unwrap_or(&spelled));
            past = escape.end_byte();
        }
        held.push_str(&String::from_utf8_lossy(
            &self.source[past..content.end_byte()],
        ));
    }

    /// What an assignment, a loop, a `with` or a `del` binds or deletes, and
    /// the names it surely does.
    fn target(&mut self, node: Tree<'t>) -> (Id, Vec<Name>) {
        let kind = node.kind();
        let place = Some(self.place(node, node));
        let mut names = Vec::new();
        if kind == py::IDENTIFIER {
            self.spells_all(node);
            let name = self.spelled(Some(node));
            names.push(name);
            let id = self.node(place, |this, _| {
                this.touch(name, By::Other);
                Kind::Other
            });
            return (id, names);
        }
        if TARGET_LISTS.contains(&kind) {
            let id = self.node(place, |this, _| {
                for part in parts(node) {
                    let made = this.nested(|this| this.target(part));
                    names.extend(made.into_iter().flat_map(|(_, names)| names));
                }
                Kind::Other
            });
            return (id, names);
        }
        if TARGET_WRAPPERS.contains(&kind) {
            let inner = first(node);
            let made = inner.and_then(|inner| self.nested(|this| this.target(inner)));
            return made.unwrap_or_else(|| (self.held(&[]), names));
        }
        (self.held(&[node]), names)
    }

    /// The name an annotated or an augmented assignment writes, where it
    /// writes just one.
    fn sole_target(&self, node: Tree<'t>) -> Option<Tree<'t>> {
        let mut node = node;
        for _ in self.depth..=MOST_NESTED {
            let parts = match node.kind() {
                py::IDENTIFIER => return Some(node),
                kind if TARGET_LISTS.contains(&kind) => parts(node),
                kind if TARGET_WRAPPERS.contains(&kind) => first(node).into_iter().collect(),
                _ => return None,
            };
            let [part] = parts[..] else {
                return None;
            };
            node = part;
        }
        None
    }

    fn lambda(&mut self, node: Tree<'t>) {
        // An `as` after it is not its own.
        let end = as_pattern(node).and_then(first);
        let place = Some(self.place(node, end.unwrap_or(node)));
        self.node(place, |this, _| {
            let mut parameters = Vec::new();
            this.in_header(true, |this| {
                let written = node.child_by_field_name(py::FIELD_PARAMETERS);
                parameters = this.arguments(written);
            });
            let (_, body) =
                this.in_scope(Owner::Lambda, |this| this.held_field(node, py::FIELD_BODY));
            this.made.local_names.extend(&parameters);
            Kind::Lambda(Box::new(Lambda { parameters, body }))
        });
    }

    fn comprehension(&mut self, node: Tree<'t>) {
        let place = Some(self.place(node, node));
        let parts = parts(node);
        let clauses = parts
            .iter()
            .position(|part| part.kind() == py::FOR_IN_CLAUSE)
            .unwrap_or(parts.len());
        let is_clause = |at: usize, part: Tree<'t>| {
            part.kind() == py::FOR_IN_CLAUSE || (part.kind() == py::IF_CLAUSE && at > clauses)
        };
        self.node(place, |this, _| {
            let all = || parts.iter().copied().enumerate();
            let body = all().filter(|(at, part)| !is_clause(*at, *part));
            let body: Vec<Tree<'t>> = body.map(|(_, part)| part).collect();
            this.held(&body);
            // `ast` gives a clause no place.
            this.node(None, |this, _| {
                for (_, clause) in all().filter(|(at, part)| is_clause(*at, *part)) {
                    if clause.kind() == py::IF_CLAUSE {
                        this.held(&[clause]);
                        continue;
                    }
                    if let Some(target) = clause.child_by_field_name(py::FIELD_LEFT) {
                        this.target(target);
                    }
                    this.held(&fields(clause, py::FIELD_RIGHT));
                }
                Kind::Other
            });
            Kind::Other
        });
    }

    /// The names a function or a lambda takes. What defining it reads for
    /// them, the annotations and the defaults, stands in a node `ast` gives no
    /// place.
    fn arguments(&mut self, node: Option<Tree<'t>>) -> Vec<Name> {
        let mut names = Vec::new();
        self.node(None, |this, _| {
            for child in node.map(parts).unwrap_or_default() {
                let mut name = Some(child);
                if PARAMETERS.contains(&child.kind()) {
                    let named = child.child_by_field_name(py::FIELD_NAME);
                    name = named.or_else(|| first(child));
                    let typed = child.child_by_field_name(py::FIELD_TYPE);
                    let default = child.child_by_field_name(py::FIELD_VALUE);
                    for read in typed.into_iter().chain(default) {
                        this.held(&[read]);
                    }
                } else if !PARAMETER_NAMES.contains(&child.kind()) {
                    this.held(&[child]);
                    continue;
                }
                this.parameter_names(name, &mut names);
            }
            Kind::Other
        });
        names
    }

    /// The name of a parameter, or those of a Python 2 one in parentheses.
    fn parameter_names(&mut self, node: Option<Tree<'t>>, names: &mut Vec<Name>) {
        let mut pending: Vec<Tree<'t>> = node.into_iter().collect();
        while let Some(inner) = pending.pop() {
            if inner.kind() == py::IDENTIFIER {
                names.push(self.spelled(Some(inner)));
            } else if PARAMETER_NAMES.contains(&inner.kind()) {
                pending.extend(parts(inner));
            }
        }
    }

    // The statements.

    fn block(&mut self, node: Option<Tree<'t>>) -> Vec<Id> {
        let statements = node.map(parts).unwrap_or_default().into_iter();
        statements
            .map(|statement| self.statement(statement))
            .collect()
    }

    fn statement(&mut self, node: Tree<'t>) -> Id {
        let is_lowered = is_statement(node.kind());
        let made = is_lowered.then(|| self.nested(|this| this.lowered(node)));
        made.flatten().unwrap_or_else(|| {
            let place = Some(self.place(node, node));
            self.node(place, |this, _| {
                if !is_lowered {
                    this.found(node);
                }
                Kind::Other
            })
        })
    }

    /// The statement `node` is, one of those `is_statement` names.
    fn lowered(&mut self, node: Tree<'t>) -> Id {
        match node.kind() {
            py::EXPRESSION_STATEMENT => self.expression_statement(node),
            py::DECORATED_DEFINITION => self.decorated(node),
            py::FUNCTION_DEFINITION => self.function(node, &[]),
            py::CLASS_DEFINITION => self.class(node, &[]),
            py::IF_STATEMENT => self.if_statement(node),
            kind => {
                let place = Some(self.place(node, node));
                self.node(place, |this, _| match kind {
                    py::ASSIGNMENT => this.assignment(node),
                    py::AUGMENTED_ASSIGNMENT => this.augmented(node),
                    py::DELETE_STATEMENT => this.delete(node),
                    py::FOR_STATEMENT => this.for_statement(node),
                    py::WHILE_STATEMENT => this.while_statement(node),
                    py::GLOBAL_STATEMENT => this.declaration(node, Outer::Global),
                    py::NONLOCAL_STATEMENT => this.declaration(node, Outer::Nonlocal),
                    py::IMPORT_STATEMENT => this.import(node, None),
                    py::IMPORT_FROM_STATEMENT | py::FUTURE_IMPORT_STATEMENT => {
                        let from = this.import_source(node);
                        this.import(node, Some(from))
                    }
                    py::MATCH_STATEMENT => this.match_statement(node),
                    py::RAISE_STATEMENT => {
                        this.runs();
                        this.held(&parts(node));
                        Kind::Other
                    }
                    py::TRY_STATEMENT => this.try_statement(node),
                    py::TYPE_ALIAS_STATEMENT => this.type_alias(node),
                    _ => this.with_statement(node),
                })
            }
        }
    }

    fn expression_statement(&mut self, node: Tree<'t>) -> Id {
        let parts = parts(node);
        if let [assignment] = parts[..] {
            if ASSIGNMENTS.contains(&assignment.kind()) {
                return self.lowered(assignment);
            }
        }
        let place = Some(self.place(node, node));
        self.node(place, |this, _| {
            this.held(&parts);
            Kind::Other
        })
    }

    fn assignment(&mut self, node: Tree<'t>) -> Kind {
        let left = node.child_by_field_name(py::FIELD_LEFT);
        let mut value = node.child_by_field_name(py::FIELD_RIGHT);
        if let Some(annotation) = node.child_by_field_name(py::FIELD_TYPE) {
            return self.annotated(left, annotation, value);
        }
        let mut targets: Vec<Tree<'t>> = left.into_iter().collect();
        while let Some(chained) = value.filter(|value| value.kind() == py::ASSIGNMENT) {
            targets.extend(chained.child_by_field_name(py::FIELD_LEFT));
            value = chained.child_by_field_name(py::FIELD_RIGHT);
        }
        let names = self.targets(&targets);
        self.held(value.as_slice());
        Kind::Write(names)
    }

    fn targets(&mut self, targets: &[Tree<'t>]) -> Vec<Name> {
        let targets = targets.iter();
        targets.flat_map(|target| self.target(*target).1).collect()
    }

    fn annotated(
        &mut self,
        left: Option<Tree<'t>>,
        annotation: Tree<'t>,
        value: Option<Tree<'t>>,
    ) -> Kind {
        let sole = left.and_then(|left| self.sole_target(left));
        let mut names = Vec::new();
        if let (Some(name), None) = (sole, value) {
            // `x: int` alone binds nothing.
            self.spells_all(name);
        } else if let Some(target) = left {
            names = self.target(target).1;
        }
        self.held(&[annotation]);
        self.held(value.as_slice());
        if sole.is_none() {
            names.clear();
        }
        Kind::Write(names)
    }

    fn augmented(&mut self, node: Tree<'t>) -> Kind {
        let left = node.child_by_field_name(py::FIELD_LEFT);
        let mut names = self.targets(left.as_slice());
        if left.and_then(|left| self.sole_target(left)).is_none() {
            names.clear();
        }
        self.held_field(node, py::FIELD_RIGHT);
        Kind::Write(names)
    }

    fn delete(&mut self, node: Tree<'t>) -> Kind {
        let mut deleted = parts(node);
        if let [list] = deleted[..] {
            if list.kind() == py::EXPRESSION_LIST {
                deleted = parts(list);
            }
        }
        Kind::Write(self.targets(&deleted))
    }

    fn type_alias(&mut self, node: Tree<'t>) -> Kind {
        let left = node.child_by_field_name(py::FIELD_LEFT);
        let mut name = left.and_then(first);
        if let Some(generic) = name.filter(|name| name.kind() == py::GENERIC_TYPE) {
            name = first(generic);
        }
        let mut names = Vec::new();
        if let Some(name) = name.filter(|name| name.kind() == py::IDENTIFIER) {
            names = self.targets(&[name]);
        } else {
            // `type(mock).spec = checked` is a call's member set, which the
            // grammar takes for an alias of that odd name.
            self.runs();
            self.held(left.as_slice());
        }
        self.held_field(node, py::FIELD_RIGHT);
        Kind::Write(names)
    }

    fn declaration(&mut self, node: Tree<'t>, outer: Outer) -> Kind {
        let names = parts(node).into_iter();
        let names = names.filter(|name| name.kind() == py::IDENTIFIER);
        for name in names.collect::<Vec<_>>() {
            let name = self.spelled(Some(name));
            if self.around.in_definition {
                self.made.local_names.insert(name);
            }
            self.declare(name, outer);
        }
        Kind::Other
    }

    /// `outer_declarations` and `_class_globals`: a function's body says whose
    /// a name is, and a class's that it binds the module's.
    fn declare(&mut self, name: Name, outer: Outer) {
        let (mut scope, mut headers) = (self.around.scope, self.around.headers);
        let owner = |this: &Self, scope: ScopeId| this.made.scopes[scope as usize];
        if let (Owner::Function(id), 0) = (owner(self, scope), headers.all) {
            self.declared.entry(id).or_default().insert(name, outer);
        }
        while let (Owner::Class(id), 0, Outer::Global) =
            (owner(self, scope), headers.closures, outer)
        {
            let class = self.made.node(id);
            (scope, headers) = (class.scope, class.headers);
            let touch = Touch {
                at: id,
                scope,
                headers: headers.all + 1,
                by: By::Other,
            };
            self.made.touches.entry(name).or_default().push(touch);
        }
    }

    fn aliases(&self, node: Tree<'t>) -> Vec<Alias> {
        let alias = |child: Tree<'t>| {
            if child.kind() != py::ALIASED_IMPORT {
                return Alias {
                    name: self.dotted(Some(child)),
                    bound_as: None,
                };
            }
            let bound_as = self.text(child.child_by_field_name(py::FIELD_ALIAS));
            Alias {
                name: self.dotted(child.child_by_field_name(py::FIELD_NAME)),
                bound_as: Some(bound_as).filter(|name| !name.is_empty()),
            }
        };
        let names = fields(node, py::FIELD_NAME).into_iter();
        names.map(alias).collect()
    }

    /// The module a `from` import names, and the dots before it.
    fn import_source(&self, node: Tree<'t>) -> From {
        let module = node.child_by_field_name(py::FIELD_MODULE_NAME);
        if node.kind() == py::FUTURE_IMPORT_STATEMENT {
            return From {
                module: Some(FUTURE.to_owned()),
                dots: 0,
            };
        }
        let Some(relative) = module.filter(|module| module.kind() == py::RELATIVE_IMPORT) else {
            return From {
                module: Some(self.dotted(module)).filter(|name| !name.is_empty()),
                dots: 0,
            };
        };
        let parts = parts(relative);
        let prefixes = parts.iter().filter(|part| part.kind() == py::IMPORT_PREFIX);
        let dots = prefixes.map(|part| self.text(Some(*part)).matches(DOT).count());
        let named = parts.iter().find(|part| part.kind() == py::DOTTED_NAME);
        From {
            module: named.map(|name| self.dotted(Some(*name))),
            dots: dots.sum(),
        }
    }

    fn import(&mut self, node: Tree<'t>, from: Option<From>) -> Kind {
        let import = Import {
            star: from.is_some()
                && named_children(node)
                    .iter()
                    .any(|child| child.kind() == py::WILDCARD_IMPORT),
            names: self.aliases(node),
            from,
        };
        for alias in &import.names {
            let spelled = [Some(&alias.name), alias.bound_as.as_ref()];
            let mut spelled = spelled.into_iter().flatten();
            self.made.may_define_all |= spelled.any(|name| name == DUNDER_ALL);
            let bound = self.name(alias.first_part());
            self.touch(bound, By::Import);
            if self.around.in_definition {
                let local = match import.from {
                    Some(_) => self.name(alias.whole()),
                    None => bound,
                };
                self.made.local_names.insert(local);
            }
        }
        if import.star {
            self.touch(STAR, By::Import);
        }
        if !self.around.in_closure {
            self.made.initial_imports.push(self.open);
        }
        Kind::Import(Box::new(import))
    }

    fn decorated(&mut self, node: Tree<'t>) -> Id {
        let decorators = parts(node).into_iter();
        let decorators = decorators.filter(|part| part.kind() == py::DECORATOR);
        let decorators = decorators
            .map(parts)
            .filter(|decorator| !decorator.is_empty());
        let decorators: Vec<Vec<Tree<'t>>> = decorators.collect();
        let definition = node.child_by_field_name(py::FIELD_DEFINITION);
        match definition.map(|definition| (definition, definition.kind())) {
            Some((definition, py::FUNCTION_DEFINITION)) => self.function(definition, &decorators),
            Some((definition, py::CLASS_DEFINITION)) => self.class(definition, &decorators),
            _ => {
                let place = Some(self.place(node, node));
                self.node(place, |this, _| {
                    this.decorators(&decorators);
                    Kind::Other
                })
            }
        }
    }

    fn decorators(&mut self, decorators: &[Vec<Tree<'t>>]) {
        for decorator in decorators {
            self.held(decorator);
        }
    }

    /// The line the first of `decorators` stands on.
    fn decorated_at(&self, decorators: &[Vec<Tree<'t>>]) -> Option<u32> {
        let first = *decorators.first()?.first()?;
        Some(self.place(first, first).start.0)
    }

    /// The name a definition binds.
    fn defined(&mut self, node: Tree<'t>) -> Name {
        let name = node.child_by_field_name(py::FIELD_NAME);
        if let Some(name) = name {
            self.spells_all(name);
        }
        let name = self.spelled(name);
        self.touch(name, By::Definition);
        name
    }

    fn function(&mut self, node: Tree<'t>, decorators: &[Vec<Tree<'t>>]) -> Id {
        let place = Some(self.place(node, node));
        self.node(place, |this, id| {
            let name = this.defined(node);
            if !decorators.is_empty() {
                this.runs();
            }
            let mut parameters = Vec::new();
            let was_in_definition = std::mem::replace(&mut this.around.in_definition, true);
            this.in_header(true, |this| {
                this.decorators(decorators);
                parameters = this.arguments(node.child_by_field_name(py::FIELD_PARAMETERS));
                if let Some(returns) = node.child_by_field_name(py::FIELD_RETURN_TYPE) {
                    this.held(&[returns]);
                }
            });
            this.around.in_definition = was_in_definition;
            let header_end = this.next();
            let (scope, body) = this.in_scope(Owner::Function(id), |this| {
                this.block(node.child_by_field_name(py::FIELD_BODY))
            });
            let declared = this.declared.remove(&id).unwrap_or_default();
            for name in declared.keys() {
                this.made.declarers.entry(*name).or_default().push(id);
            }
            Kind::Function(Box::new(Function {
                name,
                parameters,
                decorated_at: this.decorated_at(decorators),
                body,
                header_end,
                scope,
                declared,
            }))
        })
    }

    /// The node that is made next.
    fn next(&self) -> Id {
        u32::try_from(self.made.nodes.len()).unwrap_or(u32::MAX)
    }

    fn class(&mut self, node: Tree<'t>, decorators: &[Vec<Tree<'t>>]) -> Id {
        let place = Some(self.place(node, node));
        let bases = node.child_by_field_name(py::FIELD_SUPERCLASSES);
        let bases = bases.map(parts).unwrap_or_default();
        self.node(place, |this, id| {
            let name = this.defined(node);
            if !decorators.is_empty() || !bases.is_empty() {
                this.runs();
            }
            let was_in_definition = std::mem::replace(&mut this.around.in_definition, true);
            this.in_header(false, |this| {
                this.decorators(decorators);
                for base in &bases {
                    this.held(&[*base]);
                }
            });
            this.around.in_definition = was_in_definition;
            let header_end = this.next();
            let (_, body) = this.in_scope(Owner::Class(id), |this| {
                this.block(node.child_by_field_name(py::FIELD_BODY))
            });
            Kind::Class(Box::new(Class {
                name,
                decorated_at: this.decorated_at(decorators),
                body,
                header_end,
            }))
        })
    }

    /// An `if` and each of its `elif`s, which `ast` has in the `else` of the
    /// one before it. However many there are, they are made in a loop.
    fn if_statement(&mut self, node: Tree<'t>) -> Id {
        let mut branches = vec![node];
        let mut orelse = None;
        for branch in fields(node, FIELD_ALTERNATIVE) {
            if branch.kind() == py::ELSE_CLAUSE {
                orelse = Some(branch);
                break;
            }
            branches.push(branch);
        }
        let first = self.next();
        let outer = self.open;
        let mut made: Vec<(Id, Id, Vec<Id>)> = Vec::new();
        for branch in &branches {
            let place = Some(self.place(*branch, node));
            let id = self.node(place, |_, _| Kind::Other);
            self.open = id;
            let test = self.held_field(*branch, py::FIELD_CONDITION);
            let body = self.block(branch.child_by_field_name(py::FIELD_CONSEQUENCE));
            made.push((id, test, body));
        }
        let last = orelse.and_then(|branch| branch.child_by_field_name(py::FIELD_BODY));
        let mut orelse = self.block(last);
        self.open = outer;
        let end = self.next();
        for (id, test, body) in made.into_iter().rev() {
            let inner = std::mem::replace(&mut orelse, vec![id]);
            let node = &mut self.made.nodes[id as usize];
            node.end = end;
            node.kind = Kind::If(Box::new(If {
                test,
                body,
                orelse: inner,
            }));
        }
        first
    }

    fn for_statement(&mut self, node: Tree<'t>) -> Kind {
        self.runs();
        if let Some(target) = node.child_by_field_name(py::FIELD_LEFT) {
            self.target(target);
        }
        self.held_field(node, py::FIELD_RIGHT);
        self.block(node.child_by_field_name(py::FIELD_BODY));
        self.block(else_of(node));
        Kind::Loop
    }

    fn while_statement(&mut self, node: Tree<'t>) -> Kind {
        self.runs();
        self.held_field(node, py::FIELD_CONDITION);
        self.block(node.child_by_field_name(py::FIELD_BODY));
        self.block(else_of(node));
        Kind::Loop
    }

    fn with_statement(&mut self, node: Tree<'t>) -> Kind {
        self.runs();
        let clauses = parts(node).into_iter();
        let clauses = clauses.filter(|part| part.kind() == py::WITH_CLAUSE);
        let items = clauses.flat_map(parts);
        let items = items.filter(|item| item.kind() == py::WITH_ITEM);
        let items: Vec<Tree<'t>> = items.collect();
        let items = items
            .into_iter()
            .map(|item| self.with_item(item.child_by_field_name(py::FIELD_VALUE)))
            .collect();
        let body = self.block(node.child_by_field_name(py::FIELD_BODY));
        Kind::With(Box::new(With { items, body }))
    }

    /// An item of a `with`, in a node `ast` gives no place.
    fn with_item(&mut self, value: Option<Tree<'t>>) -> WithItem {
        // `with (f() as x):`
        let item = match value {
            Some(value) if value.kind() == py::PARENTHESIZED_EXPRESSION => first(value),
            value => value,
        };
        let (context, alias) = match item.map(held_as) {
            Some((manager, alias @ Some(_))) => (manager, alias),
            _ => (value, None),
        };
        let mut item = None;
        self.node(None, |this, _| {
            let context = this.held(context.as_slice());
            let bound = alias.map(|alias| this.target(alias));
            item = Some((context, bound));
            Kind::Other
        });
        let (context, bound) = item.unwrap_or_default();
        WithItem { context, bound }
    }

    fn try_statement(&mut self, node: Tree<'t>) -> Kind {
        let parts = parts(node);
        let last = |kind: &str| parts.iter().rev().find(|part| part.kind() == kind).copied();
        let handlers = parts.iter().filter(|part| part.kind() == py::EXCEPT_CLAUSE);
        let handlers: Vec<Tree<'t>> = handlers.copied().collect();
        let body = self.block(last(py::BLOCK));
        Kind::Try(Box::new(Try {
            star: handlers.iter().any(|handler| holds_token(*handler, GLOB)),
            body,
            handlers: handlers
                .into_iter()
                .map(|handler| self.handler(handler))
                .collect(),
            orelse: self.block(else_of(node)),
            last: self.block(last(py::FINALLY_CLAUSE).and_then(block_of)),
        }))
    }

    fn handler(&mut self, node: Tree<'t>) -> Handler {
        let mut caught = fields(node, py::FIELD_VALUE);
        let mut bound = None;
        if let [pattern] = caught[..] {
            let (held, alias) = held_as(pattern);
            bound = alias.and_then(first);
            caught = held.into_iter().collect();
        }
        let mut made = Handler {
            caught: None,
            name: None,
            body: Vec::new(),
        };
        let place = Some(self.place(node, node));
        self.node(place, |this, _| {
            if let Some(name) = bound.filter(|name| name.kind() == py::IDENTIFIER) {
                let name = this.spelled(Some(name));
                this.touch(name, By::Other);
                made.name = Some(name);
            }
            if !caught.is_empty() {
                made.caught = Some(this.held(&caught));
            }
            made.body = this.block(block_of(node));
            Kind::Other
        });
        made
    }

    // `match` and its patterns.

    fn match_statement(&mut self, node: Tree<'t>) -> Kind {
        let subject = self.held(&fields(node, py::FIELD_SUBJECT));
        let body = node.child_by_field_name(py::FIELD_BODY);
        let clauses = body.map(parts).unwrap_or_default().into_iter();
        let clauses = clauses.filter(|clause| clause.kind() == py::CASE_CLAUSE);
        let clauses: Vec<Tree<'t>> = clauses.collect();
        let cases = clauses.into_iter().map(|clause| self.case(clause));
        Kind::Match(Box::new(Match {
            subject,
            cases: cases.collect(),
        }))
    }

    /// A `case`, which `ast` gives no place.
    fn case(&mut self, node: Tree<'t>) -> Case {
        let patterns = parts(node).into_iter();
        let patterns = patterns.filter(|part| part.kind() == py::CASE_PATTERN);
        let patterns: Vec<Tree<'t>> = patterns.collect();
        let mut made = Case {
            pattern: Pattern::default(),
            guard: None,
            body: Vec::new(),
        };
        self.node(None, |this, _| {
            for pattern in &patterns {
                made.pattern.total = this.pattern(*pattern, &mut made.pattern.binds).total();
            }
            if patterns.len() != 1 || holds_token(node, COMMA) {
                made.pattern.total = None;
            }
            for name in made.pattern.binds.clone() {
                this.touch(name, By::Other);
            }
            let guard = node.child_by_field_name(py::FIELD_GUARD);
            made.guard = guard.map(|guard| this.held(&[guard]));
            made.body = this.block(node.child_by_field_name(py::FIELD_CONSEQUENCE));
            Kind::Other
        });
        made
    }

    /// What a pattern is, and the names it binds.
    fn pattern(&mut self, node: Tree<'t>, binds: &mut Vec<Name>) -> Shape {
        // Parentheses and `case_pattern` nodes around one pattern are that
        // pattern, however many there are.
        let mut node = node;
        loop {
            let is_group = node.kind() == py::CASE_PATTERN
                || (node.kind() == py::TUPLE_PATTERN && !holds_token(node, COMMA));
            let parts = parts(node);
            let ([only], true) = (&parts[..], is_group) else {
                break;
            };
            node = *only;
        }
        self.nested(|this| this.ungrouped(node, binds))
            .unwrap_or(Shape::Other)
    }

    fn ungrouped(&mut self, node: Tree<'t>, binds: &mut Vec<Name>) -> Shape {
        let parts = parts(node);
        match (node.kind(), &parts[..]) {
            (py::CASE_PATTERN, []) => {}
            (py::DOTTED_NAME, [name]) => {
                let name = self.spelled(Some(*name));
                binds.push(name);
                return Shape::Capture(name);
            }
            (py::AS_PATTERN, [inner, .., name]) => {
                self.pattern(*inner, binds);
                binds.push(self.spelled(Some(*name)));
            }
            (py::SPLAT_PATTERN, parts) => {
                if let Some(name) = parts.first() {
                    binds.push(self.spelled(Some(*name)));
                }
            }
            (py::DICT_PATTERN, _) => return self.mapping(node, &parts, binds),
            (py::KEYWORD_PATTERN, [_, values @ ..]) => self.patterns(values, binds),
            (py::CLASS_PATTERN, parts) => {
                let named = parts.len().min(1);
                self.held(&parts[..named]);
                self.patterns(&parts[named..], binds);
            }
            (kind, parts) if PATTERN_LISTS.contains(&kind) => self.patterns(parts, binds),
            (py::KEYWORD_PATTERN, []) => {}
            _ => {
                self.held(&[node]);
            }
        }
        Shape::Other
    }

    fn patterns(&mut self, patterns: &[Tree<'t>], binds: &mut Vec<Name>) {
        for pattern in patterns {
            self.pattern(*pattern, binds);
        }
    }
    fn mapping(&mut self, node: Tree<'t>, parts: &[Tree<'t>], binds: &mut Vec<Name>) -> Shape {
        let rest = parts.iter().find(|part| part.kind() == py::SPLAT_PATTERN);
        let rest = rest.and_then(|rest| first(*rest));
        for key in fields(node, FIELD_KEY) {
            self.held(&[key]);
        }
        let values = fields(node, py::FIELD_VALUE);
        let values = values.into_iter().map(|value| self.pattern(value, binds));
        let values: Vec<Shape> = values.collect();
        if let Some(rest) = rest {
            binds.push(self.spelled(Some(rest)));
            return Shape::Other;
        }
        match values[..] {
            [Shape::Capture(name)] => Shape::Entry(name),
            _ => Shape::Other,
        }
    }
}
