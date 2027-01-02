//! What a Python scope binds and where, as the type inference asks it
//! (`codebase_rag/parsers/py/ast_analyzer.py`). The facts of a whole scope
//! are `trees::scopes`', by the rules Python hands its tree bridge, written
//! here as they are in `codebase_rag/constants/ast_python.py`.

use std::collections::HashSet;
use std::rc::Rc;
use std::sync::LazyLock;

use super::syntax_node::Syn;
use crate::engine::py::syntax as py;
use crate::trees::scopes::{inner_scope_only_names, scope_facts, ScopeFacts, ScopeRules};
use crate::trees::NodeTypes;

const DOT: &str = ".";
/// A body of its own (`cs.PY_NESTED_SCOPE_TYPES`).
pub const NESTED_SCOPES: [&str; 3] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION, py::LAMBDA];
/// Whose body a name is bound in (`cs.PY_SCOPE_TYPES`).
pub const SCOPES: [&str; 3] = [py::FUNCTION_DEFINITION, py::CLASS_DEFINITION, py::MODULE];
/// `cs.PY_LEFT_BINDERS`.
pub const LEFT_BINDERS: [&str; 3] = [py::ASSIGNMENT, py::AUGMENTED_ASSIGNMENT, py::FOR_STATEMENT];
/// `cs.PY_NAME_BINDERS`.
const NAME_BINDERS: [&str; 3] = [
    py::NAMED_EXPRESSION,
    py::FUNCTION_DEFINITION,
    py::CLASS_DEFINITION,
];
/// `cs.PY_IMPORT_TYPES`.
pub const IMPORTS: [&str; 2] = [py::IMPORT_STATEMENT, py::IMPORT_FROM_STATEMENT];
/// Targets gone into for the names they bind (`cs.PY_BINDING_PATTERN_TYPES`).
pub const PATTERNS: [&str; 7] = [
    py::AS_PATTERN_TARGET,
    py::LIST,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::PATTERN_LIST,
    py::TUPLE,
    py::TUPLE_PATTERN,
];
/// `cs.PY_COMPREHENSION_TYPES`.
pub const COMPREHENSIONS: [&str; 4] = [
    py::DICTIONARY_COMPREHENSION,
    py::GENERATOR_EXPRESSION,
    py::LIST_COMPREHENSION,
    py::SET_COMPREHENSION,
];

static RULES: LazyLock<ScopeRules> = LazyLock::new(|| {
    let bytes = |text: &str| text.as_bytes().to_vec();
    let types = |kinds: &[&str]| -> NodeTypes { kinds.iter().map(|kind| bytes(kind)).collect() };
    ScopeRules {
        identifier: bytes(py::IDENTIFIER),
        nested_scopes: types(&NESTED_SCOPES),
        left_binders: types(&LEFT_BINDERS),
        name_binders: types(&NAME_BINDERS),
        imports: types(&IMPORTS),
        patterns: types(&PATTERNS),
        declarations: types(&[py::GLOBAL_STATEMENT, py::NONLOCAL_STATEMENT]),
        comprehensions: types(&COMPREHENSIONS),
        nonlocal_statement: bytes(py::NONLOCAL_STATEMENT),
        with_statement: bytes(py::WITH_STATEMENT),
        except_clause: bytes(py::EXCEPT_CLAUSE),
        case_pattern: bytes(py::CASE_PATTERN),
        as_pattern: bytes(py::AS_PATTERN),
        aliased_import: bytes(py::ALIASED_IMPORT),
        dotted_name: bytes(py::DOTTED_NAME),
        wildcard: py::WILDCARD.to_owned(),
        function_definition: bytes(py::FUNCTION_DEFINITION),
        class_definition: bytes(py::CLASS_DEFINITION),
        lambda: bytes(py::LAMBDA),
        for_in_clause: bytes(py::FOR_IN_CLAUSE),
        attribute: bytes(py::ATTRIBUTE),
        keyword_argument: bytes(py::KEYWORD_ARGUMENT),
        separator: DOT.to_owned(),
        left_field: bytes(py::FIELD_LEFT),
        name_field: bytes(py::FIELD_NAME),
        value_field: bytes(py::FIELD_VALUE),
        alias_field: bytes(py::FIELD_ALIAS),
        module_field: bytes(py::FIELD_MODULE_NAME),
        parameters_field: bytes(py::FIELD_PARAMETERS),
        body_field: bytes(py::FIELD_BODY),
        attribute_field: bytes(py::FIELD_ATTRIBUTE),
    }
});

impl ScopeFacts {
    /// Whether the scope's own body binds `name` (`ScopeFacts.bound`).
    pub fn binds(&self, name: &str) -> bool {
        self.plain
            .binary_search_by(|held| (**held).cmp(name))
            .is_ok()
            || self.conditional.iter().any(|(held, _)| held == name)
    }

    /// Whether one of its parameters is `name`.
    pub fn takes(&self, name: &str) -> bool {
        self.params.iter().any(|held| held == name)
    }

    /// Whether the body binds any name.
    pub fn binds_any(&self) -> bool {
        !self.plain.is_empty() || !self.conditional.is_empty()
    }

    /// Whether the scope declares `name` its own `nonlocal`.
    pub fn is_nonlocal(&self, name: &str) -> bool {
        self.nonlocals
            .binary_search_by(|held| (**held).cmp(name))
            .is_ok()
    }
}

impl<'f> Syn<'f> {
    /// `scope_facts(scope)`, read once.
    pub fn facts(self) -> Rc<ScopeFacts> {
        if let Some(known) = self.file.scopes.borrow().get(&self.id()) {
            return Rc::clone(known);
        }
        let facts = Rc::new(scope_facts(self.node, self.file.source, &RULES));
        let mut scopes = self.file.scopes.borrow_mut();
        scopes.insert(self.id(), Rc::clone(&facts));
        facts
    }

    /// `inner_scope_only_names(node)`.
    pub fn inner_scope_only_names(self) -> HashSet<String> {
        if !self.file.held.has_inner_scope(self.node.byte_range()) {
            return HashSet::new();
        }
        let names = inner_scope_only_names(self.node, self.file.source, &RULES);
        names.into_iter().collect()
    }

    /// `_scope_of`: the def, class or module whose body it sits in directly.
    pub fn scope(self) -> Option<Syn<'f>> {
        self.around().find(|node| node.one_of(&SCOPES))
    }
}

/// `pattern_names`: the identifiers a target binds: itself, or every one in a
/// pattern, in order; none for an attribute or a subscript.
pub fn pattern_names(target: Syn<'_>) -> Vec<Syn<'_>> {
    let mut found = Vec::new();
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        if node.is(py::IDENTIFIER) {
            found.push(node);
        } else if node.one_of(&PATTERNS) {
            pending.extend(node.named().into_iter().rev());
        }
    }
    found
}

/// `_with_aliases`: the `as` targets of a with statement's items.
fn with_aliases(statement: Syn<'_>) -> Vec<Syn<'_>> {
    let items = statement.named().into_iter().flat_map(Syn::named);
    items
        .filter_map(|item| item.field(py::FIELD_VALUE))
        .filter(|value| value.is(py::AS_PATTERN))
        .filter_map(|value| value.field(py::FIELD_ALIAS))
        .collect()
}

/// `_except_aliases`: the `as` target of an except clause.
fn except_aliases(clause: Syn<'_>) -> Vec<Syn<'_>> {
    let patterns = clause.named().into_iter();
    patterns
        .filter(|child| child.is(py::AS_PATTERN))
        .filter_map(|child| child.field(py::FIELD_ALIAS))
        .collect()
}

/// `_import_targets`: what an import binds: `a` for `import a.b`, `y` for
/// `from m import y`, the alias of `... as z`; never a `from`'s module.
fn import_targets(statement: Syn<'_>) -> Vec<Syn<'_>> {
    let module = statement.field(py::FIELD_MODULE_NAME).map(Syn::id);
    let items = statement.named().into_iter();
    items
        .filter(|child| Some(child.id()) != module)
        .filter_map(|child| match child.kind() {
            py::ALIASED_IMPORT => child.field(py::FIELD_ALIAS),
            py::DOTTED_NAME => child.first(),
            _ => None,
        })
        .collect()
}

/// `_capture_targets`: the names a `case` pattern captures: a bare one, which
/// is a `dotted_name` of one segment. `_` captures nothing; `Color.RED`
/// matches a value.
pub fn capture_targets(pattern: Syn<'_>) -> Vec<Syn<'_>> {
    let names = pattern.named().into_iter();
    names
        .filter(|child| child.is(py::DOTTED_NAME) && !child.spells(py::WILDCARD))
        .filter_map(Syn::only)
        .collect()
}

/// `binding_targets`: the targets one statement or expression binds, without
/// its body's.
pub fn binding_targets(node: Syn<'_>) -> Vec<Syn<'_>> {
    let field = |name: &str| node.field(name).into_iter().collect();
    match node.kind() {
        kind if LEFT_BINDERS.contains(&kind) => field(py::FIELD_LEFT),
        kind if NAME_BINDERS.contains(&kind) => field(py::FIELD_NAME),
        kind if IMPORTS.contains(&kind) => import_targets(node),
        py::WITH_STATEMENT => with_aliases(node),
        py::EXCEPT_CLAUSE => except_aliases(node),
        py::CASE_PATTERN => capture_targets(node),
        _ => Vec::new(),
    }
}

/// `_bindings_in(scope)`: each node directly in `scope` that binds a name and
/// the identifier it binds, without entering a nested def, class or lambda.
/// The last child of a node comes before the others, as in Python.
pub fn bindings_in(scope: Syn<'_>) -> Vec<(Syn<'_>, Syn<'_>)> {
    let mut found = Vec::new();
    let mut pending = scope.children();
    while let Some(node) = pending.pop() {
        for target in binding_targets(node) {
            found.extend(pattern_names(target).into_iter().map(|name| (node, name)));
        }
        if !node.one_of(&NESTED_SCOPES) {
            pending.extend(node.children());
        }
    }
    found
}

/// `_parameter_names(function)`: each parameter's name, and its own first
/// identifier.
pub fn parameter_names(function: Syn<'_>) -> Vec<String> {
    let parameters = function.field(py::FIELD_PARAMETERS);
    let each = parameters.into_iter().flat_map(Syn::named);
    each.filter_map(own_identifier)
        .map(|name| name.text().into_owned())
        .filter(|name| !name.is_empty())
        .collect()
}

/// A parameter itself when it is an identifier, else its first child that
/// is one; a bare `/` or `*` has none.
pub fn own_identifier(parameter: Syn<'_>) -> Option<Syn<'_>> {
    if parameter.is(py::IDENTIFIER) {
        return Some(parameter);
    }
    let children = parameter.named().into_iter();
    children.into_iter().find(|child| child.is(py::IDENTIFIER))
}
