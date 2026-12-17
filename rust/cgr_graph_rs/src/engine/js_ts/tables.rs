//! JS/TS's own tables, keyed by module (docs/reports/PHASE4_JSTS.md,
//! section 3, stage 4): what each module exports under each name
//! (`js_export_bindings`, the re-export walk's input) and the Symbol
//! constants it mints (`js_symbol_constants`).
//!
//! The export table is filled as the imports pass fills it
//! (`_parse_js_ts_imports` in `codebase_rag/parsers/import_processor.py`):
//! each `export` statement in the order the imports query captures it, a
//! `* as ns` re-export first (`_record_js_namespace_reexport`), then what
//! the statement publishes (`_record_js_export_bindings`): a default
//! export's local name, each specifier (a re-exported one by what the
//! import map has just bound its name to), and each name the statement
//! declares; then, for a CommonJS module, what `module.exports` publishes
//! (`_record_commonjs_export_bindings`, read by `commonjs`). A later entry
//! of a name replaces an earlier one, as Python's dict does. The statements
//! are read on the pool (`export_statements`); the table is built once the
//! module's specifiers are resolved (`export_table`).
//!
//! A Symbol constant is a module-level binding or key whose value is
//! `Symbol(...)` or `Symbol.for(...)` (`_collect_symbol_declarator`,
//! `_collect_symbol_pair` in `call_processor.py`), outside every function.

use std::collections::{BTreeSet, HashMap};

use tree_sitter::Node;

use super::extract::kind_in;
use super::imports::{self, Request, Step, Target};
use super::syntax as sx;
use crate::engine::go::extract::{children, named_children, text};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// The name a default export publishes under (`cs.TS_EXPORT_DEFAULT`).
const DEFAULT: &str = "default";
/// What mints a Symbol (`cs.JS_SYMBOL_GLOBAL`).
const SYMBOL: &str = "Symbol";
/// The functions a Symbol constant must be outside of
/// (`cs.JS_TS_FUNCTION_NODES`).
const FUNCTIONS: [&str; 6] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
/// A key and its value: an object literal's pair, or a class field.
const KEYED: [&str; 3] = [sx::PAIR, sx::PUBLIC_FIELD_DEFINITION, sx::FIELD_DEFINITION];

/// What one `export` statement says about its module's export table, read
/// off the tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportStatement {
    /// Where it starts (line from 1, column), which places it among the
    /// imports pass's steps.
    pub start: (usize, usize),
    /// Its first string, which the imports pass resolves as its source
    /// (`_js_statement_source`).
    pub request: Option<Request>,
    /// Whether it has a `from` clause (its `source` field).
    pub reexport: bool,
    /// The `ns` of each `* as ns`.
    pub namespaces: Vec<String>,
    /// The local name an `export default` publishes, when it has one.
    pub default_local: Option<String>,
    /// Each `local as exported` specifier.
    pub specifiers: Vec<(String, String)>,
    /// The names it declares and exports.
    pub declared: Vec<String>,
}

/// What an exported name stands for (`JsExport`, `JsNamespaceExport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    /// One of the module's own bindings.
    Local,
    /// A name another module exports.
    Reexport,
    /// A whole module.
    Namespace,
}

impl ExportKind {
    /// Each, by its `cs.JsExportKind` member, as a test holds them to
    /// Python's.
    pub const ALL: [(&'static str, ExportKind); 3] = [
        ("LOCAL", ExportKind::Local),
        ("REEXPORT", ExportKind::Reexport),
        ("NAMESPACE", ExportKind::Namespace),
    ];

    /// Its name in the hand-off (`cs.JsExportKind`).
    pub fn name(self) -> &'static str {
        match self {
            ExportKind::Local => "local",
            ExportKind::Reexport => "reexport",
            ExportKind::Namespace => "namespace",
        }
    }
}

/// An exported name's target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub target: String,
    pub kind: ExportKind,
}

/// A name's entry, in the order first set, a later one replacing it.
pub type Exports = Vec<(String, Export)>;

/// `Exports` as it is filled, each name's place found by the name: a scan
/// of the entries per name costs a module of many exports the square of
/// their number.
#[derive(Default)]
struct Table {
    entries: Exports,
    places: HashMap<String, usize>,
}

impl Table {
    /// The name's entry set to `export`, in its first place.
    fn set(&mut self, name: &str, export: Export) {
        match self.places.get(name) {
            Some(&at) => self.entries[at].1 = export,
            None => {
                self.places.insert(name.to_owned(), self.entries.len());
                self.entries.push((name.to_owned(), export));
            }
        }
    }
}

/// `safe_decode_text`, None for no node or no text.
fn named(node: Option<Node<'_>>, source: &[u8]) -> Option<String> {
    node.map(|node| text(node, source))
        .filter(|name| !name.is_empty())
}

/// `_js_default_export_local`: a declaration's name, else an identifier
/// value's.
fn default_local(statement: Node<'_>, source: &[u8]) -> Option<String> {
    if let Some(declaration) = statement.child_by_field_name(sx::FIELD_DECLARATION) {
        return named(declaration.child_by_field_name(sx::FIELD_NAME), source);
    }
    statement
        .child_by_field_name(sx::FIELD_VALUE)
        .filter(|value| value.kind() == sx::IDENTIFIER)
        .and_then(|value| named(Some(value), source))
}

/// `_js_export_specifiers`.
fn specifiers(statement: Node<'_>, source: &[u8]) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for clause in named_children(statement) {
        if clause.kind() != sx::EXPORT_CLAUSE {
            continue;
        }
        for specifier in named_children(clause) {
            let Some(local) = named(specifier.child_by_field_name(sx::FIELD_NAME), source) else {
                continue;
            };
            let exported = named(specifier.child_by_field_name(sx::FIELD_ALIAS), source)
                .unwrap_or_else(|| local.clone());
            found.push((local, exported));
        }
    }
    found
}

/// `_js_declared_export_names`, in the order its stack yields them.
fn declared(statement: Node<'_>, is_default: bool, source: &[u8]) -> Vec<String> {
    let mut found = Vec::new();
    if is_default {
        return found;
    }
    let mut pending: Vec<Node<'_>> = statement
        .child_by_field_name(sx::FIELD_DECLARATION)
        .into_iter()
        .collect();
    while let Some(node) = pending.pop() {
        if let Some(name) = node.child_by_field_name(sx::FIELD_NAME) {
            if node.kind() == sx::VARIABLE_DECLARATOR && name.kind() != sx::IDENTIFIER {
                continue;
            }
            found.extend(named(Some(name), source));
            continue;
        }
        pending.extend(named_children(node));
    }
    found
}

/// The `ns` of each `* as ns` (`_js_namespace_export_name`).
fn namespaces(statement: Node<'_>, source: &[u8]) -> Vec<String> {
    children(statement)
        .into_iter()
        .filter(|child| child.kind() == sx::NAMESPACE_EXPORT)
        .filter_map(|child| {
            let identifier = children(child)
                .into_iter()
                .find(|part| part.kind() == sx::IDENTIFIER);
            named(identifier, source)
        })
        .collect()
}

/// One statement's export facts.
fn export_statement(statement: Node<'_>, source: &[u8]) -> ExportStatement {
    let start = statement.start_position();
    let request = children(statement)
        .into_iter()
        .find(|child| child.kind() == sx::STRING)
        .map(|string| Request {
            specifier: text(string, source)
                .trim_matches(|c| c == '\'' || c == '"')
                .to_owned(),
            require: false,
        });
    let reexport = statement.child_by_field_name(sx::FIELD_SOURCE).is_some();
    let is_default = children(statement)
        .iter()
        .any(|child| child.kind() == sx::DEFAULT);
    ExportStatement {
        start: (start.row + 1, start.column),
        request,
        reexport,
        namespaces: namespaces(statement, source),
        default_local: (is_default && !reexport)
            .then(|| default_local(statement, source))
            .flatten(),
        specifiers: specifiers(statement, source),
        declared: declared(statement, is_default, source),
    }
}

/// `_js_inside_callable`.
fn inside_function(node: Node<'_>) -> bool {
    let mut current = node.parent();
    while let Some(here) = current {
        if kind_in(here, &FUNCTIONS) {
            return true;
        }
        current = here.parent();
    }
    false
}

/// `_js_is_symbol_mint`: `Symbol(...)` or `Symbol.for(...)`.
fn mints_symbol(value: Option<Node<'_>>, source: &[u8]) -> bool {
    let Some(function) = value
        .filter(|value| value.kind() == sx::CALL_EXPRESSION)
        .and_then(|call| call.child_by_field_name(sx::FIELD_FUNCTION))
    else {
        return false;
    };
    match function.kind() {
        sx::IDENTIFIER => text(function, source) == SYMBOL,
        sx::MEMBER_EXPRESSION => {
            function
                .child_by_field_name(sx::FIELD_OBJECT)
                .is_some_and(|object| {
                    object.kind() == sx::IDENTIFIER && text(object, source) == SYMBOL
                })
        }
        _ => false,
    }
}

/// The Symbol constant a declarator or a keyed value mints, if any.
fn symbol_constant(node: Node<'_>, source: &[u8]) -> Option<String> {
    if node.kind() == sx::VARIABLE_DECLARATOR {
        let target = node
            .child_by_field_name(sx::FIELD_NAME)
            .filter(|target| target.kind() == sx::IDENTIFIER)?;
        if !mints_symbol(node.child_by_field_name(sx::FIELD_VALUE), source) || inside_function(node)
        {
            return None;
        }
        return named(Some(target), source);
    }
    if !kind_in(node, &KEYED) {
        return None;
    }
    let key = node
        .child_by_field_name(sx::FIELD_KEY)
        .or_else(|| node.child_by_field_name(sx::FIELD_NAME))
        .or_else(|| node.child_by_field_name(sx::FIELD_PROPERTY))
        .filter(|key| key.kind() == sx::PROPERTY_IDENTIFIER)?;
    let value = node.child_by_field_name(sx::FIELD_VALUE)?;
    if !mints_symbol(Some(value), source) || inside_function(node) {
        return None;
    }
    named(Some(key), source)
}

/// A file's export statements in the order the imports query captures
/// them, and the names of the Symbol constants it mints, sorted.
pub fn read(root: Node<'_>, source: &[u8]) -> (Vec<ExportStatement>, Vec<String>) {
    let mut statements = Vec::new();
    let mut symbols = BTreeSet::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        if node.is_named() {
            if node.kind() == sx::EXPORT_STATEMENT {
                statements.push(export_statement(node, source));
            }
            symbols.extend(symbol_constant(node, source));
        }
        let mut found = children(node);
        found.reverse();
        pending.extend(found);
    }
    (statements, symbols.into_iter().collect())
}

/// What `module.exports` publishes under one name: the module binding it
/// stands for, and whether a top-level `require` or `import` declares it
/// (`CommonjsBinding`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Published {
    pub name: String,
    pub binding: String,
    pub imported: bool,
}

/// The import pass's map as it stood before each re-export whose source
/// resolves to nothing, filled one step at a time as the statements come
/// in order: building it again from the first step for each such
/// statement costs a module of many the square of their number.
struct MapBefore<'s, 'm> {
    module_qn: &'m str,
    steps: &'s [Step],
    taken: usize,
    start: (usize, usize),
    builder: imports::Builder<'m>,
}

impl<'s, 'm> MapBefore<'s, 'm> {
    fn new(module_qn: &'m str, steps: &'s [Step]) -> MapBefore<'s, 'm> {
        MapBefore {
            module_qn,
            steps,
            taken: 0,
            start: (0, 0),
            builder: imports::Builder::new(module_qn),
        }
    }

    /// The map once the steps before `start` were taken: the leading
    /// imports, requires and re-exports that start no later.
    fn at<'r>(
        &mut self,
        start: (usize, usize),
        resolve: &impl Fn(&Request) -> &'r Target,
    ) -> &imports::Builder<'m> {
        if start < self.start {
            // A statement before the last one read: the map it saw has
            // fewer steps than this one holds.
            *self = MapBefore::new(self.module_qn, self.steps);
        }
        self.start = start;
        while let Some(step) = self.steps.get(self.taken) {
            let site = match step {
                Step::Import { site, .. }
                | Step::Require { site, .. }
                | Step::Reexport { site, .. } => site,
                _ => break,
            };
            if (site.0, site.1) > start {
                break;
            }
            self.builder.take(step, step.request().map(resolve));
            self.taken += 1;
        }
        &self.builder
    }
}

/// The module's export table from its export statements, its imports
/// pass's steps, each request's target given by `resolve`, what it
/// publishes as a CommonJS module, and its final import map, which a
/// published import is read through.
pub fn export_table<'r>(
    module_qn: &str,
    steps: &[Step],
    statements: &[ExportStatement],
    commonjs: Option<&[Published]>,
    mapping: &[(String, String)],
    resolve: impl Fn(&Request) -> &'r Target,
) -> Exports {
    let own = |name: &str| format!("{module_qn}{DOT}{name}");
    let mut table = Table::default();
    let mut before = MapBefore::new(module_qn, steps);
    for statement in statements {
        let source_module = statement
            .request
            .as_ref()
            .map(|request| resolve(request).module_qn.as_str())
            .filter(|module| !module.is_empty());
        for namespace in source_module.map_or(&[][..], |_| &statement.namespaces[..]) {
            let target = source_module.unwrap_or_default().to_owned();
            let export = Export {
                target,
                kind: ExportKind::Namespace,
            };
            table.set(namespace, export);
        }
        for (name, export) in
            statement_exports(module_qn, statement, source_module, &mut before, &resolve)
        {
            table.set(&name, export);
        }
    }
    let commonjs = commonjs.unwrap_or_default();
    // What the map binds each local name to first, read once: a scan per
    // published import costs a module of many the square of their number.
    let mut bound: HashMap<&str, &str> = HashMap::new();
    if commonjs.iter().any(|published| published.imported) {
        for (local, target) in mapping {
            bound.entry(local.as_str()).or_insert(target.as_str());
        }
    }
    for published in commonjs {
        let export = if published.imported {
            let Some(target) = bound.get(published.binding.as_str()) else {
                continue;
            };
            Export {
                target: (*target).to_owned(),
                kind: ExportKind::Reexport,
            }
        } else {
            Export {
                target: own(&published.binding),
                kind: ExportKind::Local,
            }
        };
        table.set(&published.name, export);
    }
    table.entries
}

/// What one statement publishes (`_record_js_export_bindings`), in order:
/// a default export's local name, each specifier and each name it declares.
/// A re-exported specifier is what the import map has just bound its name
/// to: the source's binding of the last specifier exporting that name, or,
/// when the source resolves to nothing, what the map bound the name to
/// before the statement.
fn statement_exports<'r>(
    module_qn: &str,
    statement: &ExportStatement,
    source_module: Option<&str>,
    before: &mut MapBefore<'_, '_>,
    resolve: &impl Fn(&Request) -> &'r Target,
) -> Exports {
    let own = |name: &str| format!("{module_qn}{DOT}{name}");
    let mut exported = Table::default();
    if let Some(local) = &statement.default_local {
        let export = Export {
            target: own(local),
            kind: ExportKind::Local,
        };
        exported.set(DEFAULT, export);
    }
    let reexported = statement
        .reexport
        .then(|| reexport_targets(statement, source_module, before, resolve));
    for (local, name) in &statement.specifiers {
        let export = match &reexported {
            None => Export {
                target: own(local),
                kind: ExportKind::Local,
            },
            Some(targets) => {
                let Some(target) = targets.get(name.as_str()) else {
                    continue;
                };
                Export {
                    target: target.clone(),
                    kind: ExportKind::Reexport,
                }
            }
        };
        exported.set(name, export);
    }
    for name in &statement.declared {
        let export = Export {
            target: own(name),
            kind: ExportKind::Local,
        };
        exported.set(name, export);
    }
    exported.entries
}

/// Each name a re-export statement publishes with its target, read once
/// for the statement: a search of its specifiers per name costs a
/// statement of many names the square of their number.
fn reexport_targets<'r>(
    statement: &ExportStatement,
    source_module: Option<&str>,
    before: &mut MapBefore<'_, '_>,
    resolve: &impl Fn(&Request) -> &'r Target,
) -> HashMap<String, String> {
    let mut targets = HashMap::new();
    let Some(source) = source_module else {
        // What the map bound each exported name to before the statement.
        let map = before.at(statement.start, resolve);
        for (_, exported) in &statement.specifiers {
            if let Some(target) = map.bound(exported) {
                targets.insert(exported.clone(), target.clone());
            }
        }
        return targets;
    };
    // The last specifier exporting each name: the import map's binding of
    // it once the statement is applied.
    for (original, exported) in &statement.specifiers {
        targets.insert(exported.clone(), format!("{source}{DOT}{original}"));
    }
    targets
}
