//! A JS/TS file's imports (`_parse_js_ts_imports`,
//! `_parse_js_side_effect_calls` and `_ingest_missing_import_patterns` in
//! `codebase_rag/parsers/import_processor.py` and
//! `codebase_rag/parsers/js_ts/module_system.py`), in two halves.
//!
//! The read, on the pool, finds every import statement and what it binds,
//! in the order Python walks them (`read`): each `import` statement (a
//! default, named and namespace binding, or none: a side-effect import),
//! each declaration binding a `require` (the whole module, or names
//! destructured from it), each `export ... from` (`*`, named and namespace
//! re-exports), then each module-level destructuring of a name an import
//! bound, each `import("./x")` wherever it stands, each statement that is
//! only `require("./x")` (with the directory the loader resolves from,
//! `loader`), and each name
//! destructured from a `require` that the import map may not hold. None of
//! it is resolved: each names its specifier, and whether a `require` reads
//! it, as a `Request`.
//!
//! Module resolution is Python's until it moves (docs/reports/PHASE4_JSTS.md,
//! section 4): the engine hands the run's requests to the import processor,
//! with the tsconfig and workspace rules it already read, and takes back
//! each one's `Target`. The tables are then built from the two (`build`),
//! as the import processor fills them: the import map, each binding's site,
//! the bare and package imports, the imports that bind no local name (a
//! side-effect import, an `export * as ns`), the relative specifiers that
//! name no file, and the IMPORTS edges the missing patterns defer.

use std::collections::{BTreeSet, HashMap, HashSet};

use tree_sitter::Node;

use super::extras::{site, Site};
use super::loader::{LocalBindings, CURRENT};
use super::queries::{Captures, Pass};
use super::syntax as sx;
use super::Grammar;
use crate::engine::go::extract::{children, named_children, text};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// The name a default import binds the module's default export by
/// (`cs.IMPORT_DEFAULT_SUFFIX`, `cs.TS_EXPORT_DEFAULT`).
const DEFAULT_SUFFIX: &str = ".default";
const DEFAULT: &str = "default";
/// The same for `import Box = require("./box")`, which binds what
/// `export = ...` assigns (`cs.IMPORT_EXPORT_ASSIGNMENT_SUFFIX`,
/// `cs.TS_EXPORT_ASSIGNMENT_TOKEN`).
const ASSIGNED_SUFFIX: &str = ".=";
const ASSIGNED: &str = "=";
/// The imported name of a binding to the whole module
/// (`cs.IMPORTED_NAME_WILDCARD`).
const WILDCARD: &str = "*";
const REQUIRE: &str = "require";
/// The operator of `void import("./x")` (`cs.JS_VOID_OPERATOR`).
const VOID: &str = "void";
/// The schemes that name no first-party code (`cs.JS_EXTERNAL_IMPORT_SCHEMES`).
const EXTERNAL_SCHEMES: [&str; 9] = [
    "node", "npm", "jsr", "bun", "http", "https", "data", "file", "blob",
];
const IMPORT: &str = "import";
const STATEMENT: &str = "statement";
const DYNAMIC_IMPORT: &str = "dynamic_import";
const VARIABLE_DECLARATOR: &str = "variable_declarator";

/// A specifier as written, and whether a `require` reads it (a dual
/// package's exports map is read from the side that loads it).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Request {
    pub specifier: String,
    pub require: bool,
}

/// What the import processor resolves a request to in a module: the module
/// or external name, whether it is a workspace package, and whether the
/// specifier is relative and names no file (`_note_unresolved_js_specifier`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub module_qn: String,
    pub is_package: bool,
    pub unresolved: bool,
}

/// One binding an `import` clause makes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Clause {
    Default(String),
    /// TypeScript's `import Box = require("./box")`.
    Assigned(String),
    Named {
        local: String,
        imported: String,
    },
    Namespace(String),
}

/// What a declaration binds a `require` to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Required {
    Whole(String),
    /// `const local = require("./x").imported`.
    Member {
        local: String,
        imported: String,
    },
    Names(Vec<(String, String)>),
    Nothing,
}

/// One part of an `export ... from`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reexport {
    Star,
    Named { exported: String, original: String },
    Namespace(String),
}

/// One step of the imports pass, in Python's order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// An `import` statement: its bindings, or None when its clause binds
    /// nothing (`import "./x"`, `import {} from "./x"`).
    Import {
        request: Request,
        site: Site,
        clauses: Option<Vec<Clause>>,
    },
    Require {
        request: Request,
        site: Site,
        bound: Required,
    },
    Reexport {
        request: Request,
        site: Site,
        parts: Vec<Reexport>,
    },
    /// `const { pad } = U` at module level, with `U` as written.
    Destructure {
        namespace: String,
        site: Site,
        names: Vec<(String, String)>,
    },
    /// A statement that is only a `require`, or an `import(...)` wherever it
    /// stands, with the byte it starts at (`dynamic`).
    SideEffect {
        request: Request,
        site: Site,
        dynamic: Option<usize>,
    },
    /// An `import(...)` of no literal specifier, by the byte it starts at.
    Unnamed { start: usize },
    /// A name destructured from a `require` (`_process_commonjs_import`).
    Missing { request: Request, name: String },
}

impl Step {
    /// The specifier the step resolves, if any.
    pub fn request(&self) -> Option<&Request> {
        match self {
            Step::Import { request, .. }
            | Step::Require { request, .. }
            | Step::Reexport { request, .. }
            | Step::SideEffect { request, .. }
            | Step::Missing { request, .. } => Some(request),
            Step::Destructure { .. } | Step::Unnamed { .. } => None,
        }
    }
}

/// `safe_decode_with_fallback(string).strip("'\"")`.
fn specifier_of(string: Node<'_>, source: &[u8]) -> String {
    text(string, source)
        .trim_matches(|c| c == '\'' || c == '"')
        .to_owned()
}

/// `_js_destructured_names`: the (local, imported) pairs an object pattern
/// binds.
pub(super) fn destructured_names(pattern: Node<'_>, source: &[u8]) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for entry in named_children(pattern) {
        let child = if entry.kind() == sx::OBJECT_ASSIGNMENT_PATTERN {
            entry.child_by_field_name(sx::FIELD_LEFT)
        } else {
            Some(entry)
        };
        let Some(child) = child else {
            continue;
        };
        if child.kind() == sx::SHORTHAND_PROPERTY_IDENTIFIER_PATTERN {
            let name = text(child, source);
            if !name.is_empty() {
                found.push((name.clone(), name));
            }
        } else if child.kind() == sx::PAIR_PATTERN {
            let key = child.child_by_field_name(sx::FIELD_KEY);
            let mut value = child.child_by_field_name(sx::FIELD_VALUE);
            if let Some(assigned) = value.filter(|value| value.kind() == sx::ASSIGNMENT_PATTERN) {
                value = assigned.child_by_field_name(sx::FIELD_LEFT);
            }
            let (Some(key), Some(value)) = (key, value) else {
                continue;
            };
            if value.kind() != sx::IDENTIFIER {
                continue;
            }
            let (imported, local) = (text(key, source), text(value, source));
            if !imported.is_empty() && !local.is_empty() {
                found.push((local, imported));
            }
        }
    }
    found
}

/// The string naming a statement's source, and whether a `require` reads it
/// (`_js_statement_source`): the first among its children, or the one in the
/// `require("./x")` of an import assignment.
fn statement_source<'t>(statement: Node<'t>) -> Option<(Node<'t>, bool)> {
    children(statement).into_iter().find_map(|child| {
        let require = child.kind() == sx::IMPORT_REQUIRE_CLAUSE;
        let literal = if require {
            child.child_by_field_name(sx::FIELD_SOURCE)
        } else {
            Some(child)
        };
        literal
            .filter(|literal| literal.kind() == sx::STRING)
            .map(|literal| (literal, require))
    })
}

/// `_js_clause_binds`.
fn clause_binds(clause: Node<'_>) -> bool {
    named_children(clause).into_iter().any(|child| {
        child.kind() == sx::IDENTIFIER
            || child.kind() == sx::NAMESPACE_IMPORT
            || (child.kind() == sx::NAMED_IMPORTS
                && named_children(child)
                    .iter()
                    .any(|specifier| specifier.kind() == sx::IMPORT_SPECIFIER))
    })
}

/// `_parse_js_import_statement`.
fn import_statement(statement: Node<'_>, source: &[u8]) -> Option<Step> {
    let (string, require) = statement_source(statement)?;
    let request = Request {
        specifier: specifier_of(string, source),
        require,
    };
    let site = site(statement);
    let clause_nodes: Vec<Node<'_>> = children(statement)
        .into_iter()
        .filter(|child| matches!(child.kind(), sx::IMPORT_CLAUSE | sx::IMPORT_REQUIRE_CLAUSE))
        .collect();
    if !clause_nodes.iter().any(|clause| clause_binds(*clause)) {
        return Some(Step::Import {
            request,
            site,
            clauses: None,
        });
    }
    let mut clauses = Vec::new();
    for clause in clause_nodes {
        let assigned = clause.kind() == sx::IMPORT_REQUIRE_CLAUSE;
        for child in children(clause) {
            match child.kind() {
                sx::IDENTIFIER if assigned => clauses.push(Clause::Assigned(text(child, source))),
                sx::IDENTIFIER => clauses.push(Clause::Default(text(child, source))),
                sx::NAMED_IMPORTS => {
                    for specifier in children(child)
                        .into_iter()
                        .filter(|specifier| specifier.kind() == sx::IMPORT_SPECIFIER)
                    {
                        let Some(name) = specifier.child_by_field_name(sx::FIELD_NAME) else {
                            continue;
                        };
                        let imported = text(name, source);
                        let local = specifier
                            .child_by_field_name(sx::FIELD_ALIAS)
                            .map_or_else(|| imported.clone(), |alias| text(alias, source));
                        clauses.push(Clause::Named { local, imported });
                    }
                }
                sx::NAMESPACE_IMPORT => {
                    if let Some(identifier) = children(child)
                        .into_iter()
                        .find(|part| part.kind() == sx::IDENTIFIER)
                    {
                        clauses.push(Clause::Namespace(text(identifier, source)));
                    }
                }
                _ => {}
            }
        }
    }
    Some(Step::Import {
        request,
        site,
        clauses: Some(clauses),
    })
}

/// The call a declarator binds, and the property it reads of what the call
/// returns (`const Local = require("./shape").Shape`).
fn required_value<'t>(
    name: Node<'t>,
    value: Node<'t>,
    source: &[u8],
) -> Option<(Node<'t>, Option<String>)> {
    let is_call = |node: &Node<'t>| node.kind() == sx::CALL_EXPRESSION;
    if value.kind() != sx::MEMBER_EXPRESSION {
        return is_call(&value).then_some((value, None));
    }
    let object = value
        .child_by_field_name(sx::FIELD_OBJECT)
        .filter(is_call)?;
    let property = text(value.child_by_field_name(sx::FIELD_PROPERTY)?, source);
    (name.kind() == sx::IDENTIFIER && !property.is_empty()).then_some((object, Some(property)))
}

/// `_parse_js_require`: each declarator binding a `require("...")` that
/// loads a module, its specifier relative to the module's own directory.
fn requires<'t>(
    declaration: Node<'t>,
    root: Node<'t>,
    source: &'t [u8],
    bindings: &mut Option<LocalBindings<'t>>,
    steps: &mut Vec<Step>,
) {
    for declarator in children(declaration)
        .into_iter()
        .filter(|child| child.kind() == sx::VARIABLE_DECLARATOR)
    {
        let name = declarator.child_by_field_name(sx::FIELD_NAME);
        let value = declarator.child_by_field_name(sx::FIELD_VALUE);
        let (Some(name), Some(value)) = (name, value) else {
            continue;
        };
        let Some((value, member)) = required_value(name, value, source) else {
            continue;
        };
        let function = value.child_by_field_name(sx::FIELD_FUNCTION);
        let arguments = value.child_by_field_name(sx::FIELD_ARGUMENTS);
        let (Some(function), Some(arguments)) = (function, arguments) else {
            continue;
        };
        if function.kind() != sx::IDENTIFIER || text(function, source) != REQUIRE {
            continue;
        }
        let Some(string) = children(arguments)
            .into_iter()
            .find(|argument| argument.kind() == sx::STRING)
        else {
            continue;
        };
        let loader = bindings.get_or_insert_with(|| LocalBindings::new(root, source));
        let Some(base) = loader.loader_base(function) else {
            continue;
        };
        let bound = match name.kind() {
            sx::IDENTIFIER => match member {
                Some(imported) => Required::Member {
                    local: text(name, source),
                    imported,
                },
                None => Required::Whole(text(name, source)),
            },
            sx::OBJECT_PATTERN => Required::Names(destructured_names(name, source)),
            _ => Required::Nothing,
        };
        steps.push(Step::Require {
            request: Request {
                specifier: rebased(specifier_of(string, source), &base),
                require: true,
            },
            site: site(declaration),
            bound,
        });
    }
}

/// `_parse_js_reexport`: an export statement with a `from` source. The
/// string of `export default "./x"` or `export = "./x"` is the value it
/// exports, and names no module.
fn reexport(statement: Node<'_>, source: &[u8]) -> Option<Step> {
    statement.child_by_field_name(sx::FIELD_SOURCE)?;
    let (string, require) = statement_source(statement)?;
    let mut parts = Vec::new();
    for child in children(statement) {
        match child.kind() {
            sx::STAR => parts.push(Reexport::Star),
            sx::EXPORT_CLAUSE => {
                for specifier in children(child)
                    .into_iter()
                    .filter(|specifier| specifier.kind() == sx::EXPORT_SPECIFIER)
                {
                    let Some(name) = specifier.child_by_field_name(sx::FIELD_NAME) else {
                        continue;
                    };
                    let original = text(name, source);
                    let exported = specifier
                        .child_by_field_name(sx::FIELD_ALIAS)
                        .map_or_else(|| original.clone(), |alias| text(alias, source));
                    parts.push(Reexport::Named { exported, original });
                }
            }
            sx::NAMESPACE_EXPORT => {
                let name = children(child)
                    .into_iter()
                    .find(|part| part.kind() == sx::IDENTIFIER)
                    .map(|identifier| text(identifier, source))
                    .filter(|name| !name.is_empty());
                parts.extend(name.map(Reexport::Namespace));
            }
            _ => {}
        }
    }
    Some(Step::Reexport {
        request: Request {
            specifier: specifier_of(string, source),
            require,
        },
        site: site(statement),
        parts,
    })
}

/// `_js_at_module_level`.
fn at_module_level(declaration: Node<'_>) -> bool {
    let mut holder = declaration.parent();
    if let Some(export) = holder.filter(|holder| holder.kind() == sx::EXPORT_STATEMENT) {
        holder = export.parent();
    }
    holder.is_some_and(|holder| holder.kind() == sx::PROGRAM)
}

/// `_parse_js_namespace_destructure`, read: each declarator of a
/// module-level declaration, with its value as written.
fn namespace_destructures(declaration: Node<'_>, source: &[u8], steps: &mut Vec<Step>) {
    if !at_module_level(declaration) {
        return;
    }
    for declarator in children(declaration)
        .into_iter()
        .filter(|child| child.kind() == sx::VARIABLE_DECLARATOR)
    {
        let name = declarator.child_by_field_name(sx::FIELD_NAME);
        let value = declarator.child_by_field_name(sx::FIELD_VALUE);
        let (Some(name), Some(value)) = (name, value) else {
            continue;
        };
        if value.byte_range().is_empty() {
            continue;
        }
        let names = destructured_names(name, source);
        // A declarator that binds no names (`export const data = "…"`)
        // keeps its step, whose place among the steps counts, but not its
        // value: a generated module's large initialisers would otherwise
        // be held for every file until the fold.
        let namespace = if names.is_empty() {
            String::new()
        } else {
            text(value, source)
        };
        steps.push(Step::Destructure {
            namespace,
            site: site(declaration),
            names,
        });
    }
}

/// The specifier a loader's call names: its first argument, when that is a
/// string.
fn loaded_specifier(call: Node<'_>, source: &[u8]) -> Option<String> {
    named_children(call.child_by_field_name(sx::FIELD_ARGUMENTS)?)
        .into_iter()
        .find(|argument| argument.kind() != sx::COMMENT)
        .filter(|argument| argument.kind() == sx::STRING)
        .map(|argument| specifier_of(argument, source))
}

/// `_js_side_effect_call`: the specifier of a statement that is only a
/// `require` call, and its callee. An `import()` is read as an expression,
/// wherever it stands (`_parse_js_dynamic_import`).
fn side_effect_require<'t>(statement: Node<'t>, source: &[u8]) -> Option<(String, Node<'t>)> {
    if statement.kind() != sx::EXPRESSION_STATEMENT {
        return None;
    }
    let mut call = statement.named_child(0);
    if let Some(unary) = call.filter(|call| call.kind() == sx::UNARY_EXPRESSION) {
        let operator = unary
            .child_by_field_name(sx::FIELD_OPERATOR)
            .map(|operator| text(operator, source));
        if operator.as_deref() == Some(VOID) {
            call = unary.child_by_field_name(sx::FIELD_ARGUMENT);
        }
    }
    if let Some(awaited) = call.filter(|call| call.kind() == sx::AWAIT_EXPRESSION) {
        call = awaited.named_child(0);
    }
    let call = call.filter(|call| call.kind() == sx::CALL_EXPRESSION)?;
    let function = call.child_by_field_name(sx::FIELD_FUNCTION)?;
    if function.kind() != sx::IDENTIFIER || text(function, source) != REQUIRE {
        return None;
    }
    Some((loaded_specifier(call, source)?, function))
}

/// `_rebased_js_specifier`.
fn rebased(specifier: String, base: &str) -> String {
    if base == CURRENT || !specifier.starts_with(CURRENT) {
        specifier
    } else {
        format!("{base}/{specifier}")
    }
}

/// `_extract_require_module_name`: the specifier of `const { ... } =
/// require("...")`.
fn require_module_name(declarator: Node<'_>, source: &[u8]) -> Option<String> {
    declarator
        .child_by_field_name(sx::FIELD_NAME)
        .filter(|name| name.kind() == sx::OBJECT_PATTERN)?;
    let value = declarator
        .child_by_field_name(sx::FIELD_VALUE)
        .filter(|value| value.kind() == sx::CALL_EXPRESSION)?;
    value
        .child_by_field_name(sx::FIELD_FUNCTION)
        .filter(|function| {
            function.kind() == sx::IDENTIFIER && text(*function, source) == REQUIRE
        })?;
    let arguments = value.child_by_field_name(sx::FIELD_ARGUMENTS)?;
    let string = children(arguments)
        .into_iter()
        .find(|argument| argument.kind() == sx::STRING)?;
    Some(specifier_of(string, source))
}

/// `_ingest_missing_import_patterns`: each name a `const { ... } =
/// require("...")` destructures.
fn missing_patterns(root: Node<'_>, grammar: Grammar, source: &[u8], steps: &mut Vec<Step>) {
    let captures = Captures::of(Pass::CommonjsDestructure, grammar, root, source);
    for declarator in captures.get(VARIABLE_DECLARATOR) {
        let Some(specifier) =
            require_module_name(*declarator, source).filter(|name| !name.is_empty())
        else {
            continue;
        };
        let Some(pattern) = declarator.child_by_field_name(sx::FIELD_NAME) else {
            continue;
        };
        for child in children(pattern) {
            let name = match child.kind() {
                sx::SHORTHAND_PROPERTY_IDENTIFIER_PATTERN => Some(text(child, source)),
                sx::PAIR_PATTERN => {
                    let keyed = child
                        .child_by_field_name(sx::FIELD_KEY)
                        .is_some_and(|key| key.kind() == sx::PROPERTY_IDENTIFIER);
                    child
                        .child_by_field_name(sx::FIELD_VALUE)
                        .filter(|value| keyed && value.kind() == sx::IDENTIFIER)
                        .map(|value| text(value, source))
                }
                _ => None,
            };
            if let Some(name) = name.filter(|name| !name.is_empty()) {
                steps.push(Step::Missing {
                    request: Request {
                        specifier: specifier.clone(),
                        require: true,
                    },
                    name,
                });
            }
        }
    }
}

/// The imports pass of one file, read: each step in Python's order.
pub fn read(root: Node<'_>, grammar: Grammar, source: &[u8]) -> Vec<Step> {
    let mut steps = Vec::new();
    let captures = Captures::of(Pass::Imports, grammar, root, source);
    let mut declarations = Vec::new();
    let mut bindings: Option<LocalBindings<'_>> = None;
    for statement in captures.get(IMPORT) {
        match statement.kind() {
            sx::IMPORT_STATEMENT => steps.extend(import_statement(*statement, source)),
            sx::LEXICAL_DECLARATION | sx::VARIABLE_DECLARATION => {
                requires(*statement, root, source, &mut bindings, &mut steps);
                declarations.push(*statement);
            }
            sx::EXPORT_STATEMENT => steps.extend(reexport(*statement, source)),
            _ => {}
        }
    }
    for declaration in declarations {
        namespace_destructures(declaration, source, &mut steps);
    }
    let calls = Captures::of(Pass::CallStatement, grammar, root, source);
    for expression in calls.get(DYNAMIC_IMPORT) {
        let start = expression.start_byte();
        steps.push(match loaded_specifier(*expression, source) {
            Some(specifier) => Step::SideEffect {
                request: Request {
                    specifier,
                    require: false,
                },
                site: site(*expression),
                dynamic: Some(start),
            },
            None => Step::Unnamed { start },
        });
    }
    for statement in calls.get(STATEMENT) {
        let Some((specifier, callee)) = side_effect_require(*statement, source) else {
            continue;
        };
        let loader = bindings.get_or_insert_with(|| LocalBindings::new(root, source));
        let Some(base) = loader.loader_base(callee) else {
            continue;
        };
        steps.push(Step::SideEffect {
            request: Request {
                specifier: rebased(specifier, &base),
                require: true,
            },
            site: site(*statement),
            dynamic: None,
        });
    }
    missing_patterns(root, grammar, source, &mut steps);
    steps
}

// ------------------------------------------------------------- the tables

/// Where an import binding is written (`_import_site_props`): its span, the
/// local name unless it is a sentinel key, and the name it imports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportSite {
    pub site: Site,
    pub alias: Option<String>,
    pub imported: Option<String>,
}

impl ImportSite {
    fn new(local: &str, site: Site, imported: Option<&str>) -> Self {
        let alias =
            (!local.starts_with(WILDCARD) && !local.starts_with(DOT)).then(|| local.to_owned());
        ImportSite {
            site,
            alias,
            imported: imported.filter(|name| !name.is_empty()).map(str::to_owned),
        }
    }

    /// `_js_binds_whole_module`: a namespace import and `export *` import
    /// the wildcard, a bare `require` no name.
    pub fn binds_whole_module(&self) -> bool {
        self.imported.as_deref().is_none_or(|name| name == WILDCARD)
    }

    /// Where a side-effect import is written, which names nothing.
    fn unnamed(site: Site) -> Self {
        ImportSite {
            site,
            alias: None,
            imported: None,
        }
    }
}

/// A module's import tables, as the import processor fills them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Imports {
    /// `import_mapping[module]`, in insertion order: a later binding of a
    /// name replaces its target in place.
    pub mapping: Vec<(String, String)>,
    /// `_import_sites[module]`, by local name.
    pub sites: Vec<(String, ImportSite)>,
    /// `js_ts_bare_imports[module]`.
    pub bare: Vec<String>,
    /// `js_ts_package_imports[module]`.
    pub package: Vec<String>,
    /// `js_member_imports[module]`: the locals destructured from a module's
    /// object, sorted.
    pub members: Vec<String>,
    /// `_js_unbound_imports[module]`: each import that binds no local name (a
    /// side-effect import, an `export * as ns`), its target and site.
    pub unbound: Vec<(String, ImportSite)>,
    /// `unresolved_specifiers[module]`, sorted.
    pub unresolved: Vec<String>,
    /// The IMPORTS edges the missing patterns defer, in order.
    pub missing: Vec<String>,
    /// `js_dynamic_imports[module]`: each `import(...)` by the byte it
    /// starts at, with the module it loads, None for one a literal does not
    /// name or resolution leads nowhere.
    pub dynamic: Vec<(usize, Option<String>)>,
}

/// `_has_aliased_scheme`: a scheme outside the external ones.
pub fn has_aliased_scheme(specifier: &str) -> bool {
    let Some((scheme, _)) = specifier.split_once(':') else {
        return false;
    };
    let mut letters = scheme.chars();
    let valid = letters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && letters.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-'));
    valid && !EXTERNAL_SCHEMES.contains(&scheme.to_ascii_lowercase().as_str())
}

/// The tables being filled.
struct Tables {
    mapping: Vec<(String, String)>,
    at: HashMap<String, usize>,
    sites: Vec<(String, ImportSite)>,
    site_at: HashMap<String, usize>,
    bare: BTreeSet<String>,
    package: BTreeSet<String>,
    members: BTreeSet<String>,
    unbound: Vec<(String, ImportSite)>,
    unresolved: BTreeSet<String>,
    missing: Vec<String>,
    dynamic: Vec<(usize, Option<String>)>,
}

impl Tables {
    fn bind(&mut self, local: &str, target: String) {
        match self.at.get(local) {
            Some(at) => self.mapping[*at].1 = target,
            None => {
                self.at.insert(local.to_owned(), self.mapping.len());
                self.mapping.push((local.to_owned(), target));
            }
        }
    }

    fn get(&self, local: &str) -> Option<&String> {
        self.at.get(local).map(|at| &self.mapping[*at].1)
    }

    /// `_record_import_site`.
    fn site(&mut self, local: &str, site: Site, imported: Option<&str>) {
        let found = ImportSite::new(local, site, imported);
        match self.site_at.get(local) {
            Some(at) => self.sites[*at].1 = found,
            None => {
                self.site_at.insert(local.to_owned(), self.sites.len());
                self.sites.push((local.to_owned(), found));
            }
        }
    }

    /// `_note_js_package_import`.
    fn package(&mut self, local: &str, is_package: bool) {
        if is_package {
            self.package.insert(local.to_owned());
        } else {
            self.package.remove(local);
        }
    }

    /// `_note_js_member_import`.
    fn member(&mut self, local: &str, is_member: bool) {
        if is_member {
            self.members.insert(local.to_owned());
        } else {
            self.members.remove(local);
        }
    }

    /// `binds_js_whole_module` or `is_js_member_import`: whether a name
    /// destructured from the local is a property of a module's object.
    fn holds_members(&self, local: &str) -> bool {
        self.members.contains(local)
            || self
                .site_at
                .get(local)
                .is_some_and(|at| self.sites[*at].1.binds_whole_module())
    }

    /// One binding with its site and package note, and whether it is a
    /// module object's property.
    fn record(
        &mut self,
        local: &str,
        target: String,
        site: Site,
        imported: Option<&str>,
        (is_package, is_member): (bool, bool),
    ) {
        self.bind(local, target);
        self.site(local, site, imported);
        self.package(local, is_package);
        self.member(local, is_member);
    }
}

/// The module's tables from its steps, each request's target given by
/// `resolve` (`_resolve_js_import_target` and the unresolved note).
pub fn build<'r>(
    module_qn: &str,
    steps: &[Step],
    resolve: impl Fn(&Request) -> &'r Target,
) -> Imports {
    let mut builder = Builder::new(module_qn);
    for step in steps {
        builder.take(step, step.request().map(&resolve));
    }
    builder.finish()
}

/// The module's tables as the imports pass fills them, one step at a time.
struct Builder<'m> {
    module_qn: &'m str,
    tables: Tables,
    deferred: HashSet<String>,
}

impl<'m> Builder<'m> {
    fn new(module_qn: &'m str) -> Builder<'m> {
        Builder {
            module_qn,
            tables: Tables {
                mapping: Vec::new(),
                at: HashMap::new(),
                sites: Vec::new(),
                site_at: HashMap::new(),
                bare: BTreeSet::new(),
                package: BTreeSet::new(),
                members: BTreeSet::new(),
                unbound: Vec::new(),
                unresolved: BTreeSet::new(),
                missing: Vec::new(),
                dynamic: Vec::new(),
            },
            deferred: HashSet::new(),
        }
    }

    /// The next step taken, its request resolved to `target`.
    fn take(&mut self, step: &Step, target: Option<&Target>) {
        let tables = &mut self.tables;
        if let (Some(request), Some(target)) = (step.request(), target) {
            if target.unresolved && !matches!(step, Step::Missing { .. }) {
                tables.unresolved.insert(request.specifier.clone());
            }
        }
        match (step, target) {
            (
                Step::Import {
                    request,
                    site,
                    clauses,
                },
                Some(target),
            ) => {
                import(tables, request, *site, clauses.as_deref(), target);
            }
            (Step::Require { site, bound, .. }, Some(target)) => match bound {
                Required::Whole(local) => {
                    tables.record(
                        local,
                        target.module_qn.clone(),
                        *site,
                        None,
                        (target.is_package, false),
                    );
                }
                Required::Member { local, imported } => {
                    let full = format!("{}{DOT}{imported}", target.module_qn);
                    let notes = (target.is_package, true);
                    tables.record(local, full, *site, Some(imported), notes);
                }
                Required::Names(names) => {
                    for (local, imported) in names {
                        let full = format!("{}{DOT}{imported}", target.module_qn);
                        let notes = (target.is_package, true);
                        tables.record(local, full, *site, Some(imported), notes);
                    }
                }
                Required::Nothing => {}
            },
            (Step::Reexport { site, parts, .. }, Some(target)) if !target.module_qn.is_empty() => {
                reexports(tables, *site, parts, &target.module_qn);
            }
            (
                Step::Destructure {
                    namespace,
                    site,
                    names,
                },
                None,
            ) => {
                let Some(module) = tables.get(namespace).cloned() else {
                    return;
                };
                let notes = (
                    tables.package.contains(namespace),
                    tables.holds_members(namespace),
                );
                for (local, imported) in names {
                    let full = format!("{module}{DOT}{imported}");
                    tables.record(local, full, *site, Some(imported), notes);
                }
            }
            (Step::SideEffect { site, dynamic, .. }, Some(target)) => {
                let loaded = Some(&target.module_qn).filter(|loaded| !loaded.is_empty());
                if let Some(start) = dynamic {
                    tables.dynamic.push((*start, loaded.cloned()));
                }
                if let Some(loaded) = loaded {
                    let site = ImportSite::unnamed(*site);
                    tables.unbound.push((loaded.clone(), site));
                }
            }
            (Step::Unnamed { start }, _) => tables.dynamic.push((*start, None)),
            (Step::Missing { name, .. }, Some(target)) => {
                let resolved = &target.module_qn;
                let bound = tables.get(name).is_some_and(|bound| {
                    bound == resolved || bound.starts_with(&format!("{resolved}{DOT}"))
                });
                if !bound
                    && self
                        .deferred
                        .insert(format!("{}->{resolved}", self.module_qn))
                {
                    tables.missing.push(resolved.clone());
                }
            }
            _ => {}
        }
    }

    /// The tables once every step is taken.
    fn finish(self) -> Imports {
        let tables = self.tables;
        Imports {
            mapping: tables.mapping,
            sites: tables.sites,
            bare: tables.bare.into_iter().collect(),
            package: tables.package.into_iter().collect(),
            members: tables.members.into_iter().collect(),
            unbound: tables.unbound,
            unresolved: tables.unresolved.into_iter().collect(),
            missing: tables.missing,
            dynamic: tables.dynamic,
        }
    }
}

/// `_parse_js_import_statement` once its source resolved.
fn import(
    tables: &mut Tables,
    request: &Request,
    site: Site,
    clauses: Option<&[Clause]>,
    target: &Target,
) {
    if target.module_qn.is_empty() {
        return;
    }
    let Some(clauses) = clauses else {
        let site = ImportSite::unnamed(site);
        tables.unbound.push((target.module_qn.clone(), site));
        return;
    };
    let aliased = has_aliased_scheme(&request.specifier);
    for clause in clauses {
        let (local, full, imported) = match clause {
            Clause::Default(local) => (
                local,
                format!("{}{DEFAULT_SUFFIX}", target.module_qn),
                DEFAULT,
            ),
            Clause::Assigned(local) => (
                local,
                format!("{}{ASSIGNED_SUFFIX}", target.module_qn),
                ASSIGNED,
            ),
            Clause::Named { local, imported } => (
                local,
                format!("{}{DOT}{imported}", target.module_qn),
                imported.as_str(),
            ),
            Clause::Namespace(local) => {
                tables.record(
                    local,
                    target.module_qn.clone(),
                    site,
                    Some(WILDCARD),
                    (target.is_package, false),
                );
                continue;
            }
        };
        tables.bind(local, full);
        tables.site(local, site, Some(imported));
        if aliased {
            tables.bare.insert(local.clone());
        }
        tables.package(local, target.is_package);
        tables.member(local, false);
    }
}

/// `_parse_js_reexport` once its source resolved to `source_module`.
fn reexports(tables: &mut Tables, site: Site, parts: &[Reexport], source_module: &str) {
    for part in parts {
        match part {
            Reexport::Star => {
                let key = format!("{WILDCARD}{source_module}");
                tables.bind(&key, source_module.to_owned());
                tables.site(&key, site, Some(WILDCARD));
            }
            Reexport::Named { exported, original } => {
                tables.bind(exported, format!("{source_module}{DOT}{original}"));
                tables.site(exported, site, Some(original));
                tables.member(exported, false);
            }
            Reexport::Namespace(name) => {
                let site = ImportSite::new(name, site, Some(WILDCARD));
                tables.unbound.push((source_module.to_owned(), site));
            }
        }
    }
}
