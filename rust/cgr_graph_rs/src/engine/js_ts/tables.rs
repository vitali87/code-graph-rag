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
//! export's local name, each specifier (a re-exported one as its source's
//! export, and none from a source naming no module), and each name the
//! statement declares; then, for a CommonJS module, what `module.exports`
//! publishes (`_record_commonjs_export_bindings`, read by `commonjs`). A
//! later entry of a name replaces an earlier one, as Python's dict does.
//! The statements are read on the pool (`read`); the table is built once
//! the module's specifiers are resolved (`export_table`).
//!
//! A Symbol constant is a module-level binding or key whose value is
//! `Symbol(...)` or `Symbol.for(...)` (`_collect_symbol_declarator`,
//! `_collect_symbol_pair` in `call_processor.py`), outside every function.
//! A value given to a bare name's key (`{ [kX]: value }`, `o[kX] = value`)
//! may be installed under one, wherever it stands: the names of a file's
//! keys tell the call pass which files to read for them.

use std::collections::{BTreeSet, HashMap, HashSet};

use tree_sitter::Node;

use super::commonjs::is_object_export_assignment;
use super::extract::kind_in;
use super::imports::{Request, Target};
use super::syntax as sx;
use crate::engine::go::extract::{children, named_children, text};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// The name a default export publishes under (`cs.TS_EXPORT_DEFAULT`).
const DEFAULT: &str = "default";
/// The name TypeScript's `export = ...` publishes the whole module under
/// (`cs.TS_EXPORT_ASSIGNMENT_TOKEN`).
pub const ASSIGNED: &str = "=";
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
    /// Whether it is `export = { ... }`, whose object is the module's own
    /// names (`is_object_export_assignment`).
    pub object_assignment: bool,
    /// Each `local as exported` specifier.
    pub specifiers: Vec<(String, String)>,
    /// The names it declares and exports.
    pub declared: Vec<String>,
}

/// What an exported name stands for (`JsExport`, `JsNamespaceExport`,
/// `JsMemberExport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    /// One of the module's own bindings.
    Local,
    /// A name another module exports.
    Reexport,
    /// A whole module.
    Namespace,
    /// A property a CommonJS module destructured from another module's
    /// object and publishes: its `.default` is the property of that name,
    /// not what an ES default import reads.
    Member,
}

impl ExportKind {
    /// Each, by its `cs.JsExportKind` member, as a test holds them to
    /// Python's.
    pub const ALL: [(&'static str, ExportKind); 4] = [
        ("LOCAL", ExportKind::Local),
        ("REEXPORT", ExportKind::Reexport),
        ("NAMESPACE", ExportKind::Namespace),
        ("MEMBER", ExportKind::Member),
    ];

    /// Its name in the hand-off (`cs.JsExportKind`).
    pub fn name(self) -> &'static str {
        match self {
            ExportKind::Local => "local",
            ExportKind::Reexport => "reexport",
            ExportKind::Namespace => "namespace",
            ExportKind::Member => "member",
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
        object_assignment: is_object_export_assignment(statement),
        specifiers: specifiers(statement, source),
        declared: declared(statement, is_default, source),
    }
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

/// The key of an object literal's pair or of a class's field.
fn key_of(node: Node<'_>) -> Option<Node<'_>> {
    [sx::FIELD_KEY, sx::FIELD_NAME, sx::FIELD_PROPERTY]
        .iter()
        .find_map(|field| node.child_by_field_name(field))
}

/// The bare name a value is installed under and the value: `[key]: value`
/// (`_collect_computed_symbol_pair`) or `held[key] = value`
/// (`_collect_symbol_subscript_assignment`).
pub fn symbol_installation(node: Node<'_>) -> Option<(Node<'_>, Node<'_>)> {
    let (key, value) = if kind_in(node, &KEYED) {
        let key = key_of(node).filter(|key| key.kind() == sx::COMPUTED_PROPERTY_NAME)?;
        let name = named_children(key)
            .into_iter()
            .find(|child| child.kind() != sx::COMMENT);
        (name, node.child_by_field_name(sx::FIELD_VALUE))
    } else if node.kind() == sx::ASSIGNMENT_EXPRESSION {
        let held = node
            .child_by_field_name(sx::FIELD_LEFT)
            .filter(|left| left.kind() == sx::SUBSCRIPT_EXPRESSION)?;
        let key = held.child_by_field_name(sx::FIELD_INDEX);
        (key, node.child_by_field_name(sx::FIELD_RIGHT))
    } else {
        return None;
    };
    key.filter(|key| key.kind() == sx::IDENTIFIER).zip(value)
}

/// What a file says of Symbols: the names of the constants it mints, and
/// those of the keys it installs values under, sorted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Symbols {
    pub minted: Vec<String>,
    pub installed: Vec<String>,
}

/// The Symbol constant a declarator or a keyed value outside every
/// function mints, if any.
fn minted_symbol(node: Node<'_>, source: &[u8]) -> Option<String> {
    if node.kind() == sx::VARIABLE_DECLARATOR {
        let target = node
            .child_by_field_name(sx::FIELD_NAME)
            .filter(|target| target.kind() == sx::IDENTIFIER)?;
        if !mints_symbol(node.child_by_field_name(sx::FIELD_VALUE), source) {
            return None;
        }
        return named(Some(target), source);
    }
    if !kind_in(node, &KEYED) {
        return None;
    }
    let key = key_of(node).filter(|key| key.kind() == sx::PROPERTY_IDENTIFIER)?;
    let value = node.child_by_field_name(sx::FIELD_VALUE)?;
    if !mints_symbol(Some(value), source) {
        return None;
    }
    named(Some(key), source)
}

/// A file's export statements in the order the imports query captures
/// them, and what it says of Symbols.
///
/// Each node is held with whether a function is around it
/// (`_js_inside_callable`), passed down the walk: asking each mint's
/// ancestors instead costs a descent from the root per step, which a file
/// minting many Symbols deep in nested blocks paid in the cube of its depth.
pub fn read(root: Node<'_>, source: &[u8]) -> (Vec<ExportStatement>, Symbols) {
    let mut statements = Vec::new();
    let mut minted = BTreeSet::new();
    let mut installed = BTreeSet::new();
    let mut pending = vec![(root, false)];
    while let Some((node, in_function)) = pending.pop() {
        if node.is_named() {
            if node.kind() == sx::EXPORT_STATEMENT {
                statements.push(export_statement(node, source));
            }
            if !in_function {
                minted.extend(minted_symbol(node, source));
            }
            let key = symbol_installation(node).map(|(key, _)| key);
            installed.extend(named(key, source));
        }
        let below = in_function || kind_in(node, &FUNCTIONS);
        let mut found = children(node);
        found.reverse();
        pending.extend(found.into_iter().map(|child| (child, below)));
    }
    let symbols = Symbols {
        minted: minted.into_iter().collect(),
        installed: installed.into_iter().collect(),
    };
    (statements, symbols)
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

/// The module's export table from its export statements, each source's
/// target given by `resolve`, what it publishes as a CommonJS module, and
/// its final import map, which a published import is read through, with the
/// locals of it that hold a module object's property (`members`).
pub fn export_table<'r>(
    module_qn: &str,
    statements: &[ExportStatement],
    commonjs: Option<&[Published]>,
    mapping: &[(String, String)],
    members: &[String],
    resolve: impl Fn(&Request) -> &'r Target,
) -> Exports {
    let own = |name: &str| format!("{module_qn}{DOT}{name}");
    let mut table = Table::default();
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
        for (name, export) in statement_exports(module_qn, statement, source_module) {
            table.set(&name, export);
        }
    }
    let commonjs = commonjs.unwrap_or_default();
    // What the map binds each local name to first, read once: a scan per
    // published import costs a module of many the square of their number.
    let mut bound: HashMap<&str, &str> = HashMap::new();
    let mut held: HashSet<&str> = HashSet::new();
    if commonjs.iter().any(|published| published.imported) {
        held.extend(members.iter().map(String::as_str));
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
                kind: if held.contains(published.binding.as_str()) {
                    ExportKind::Member
                } else {
                    ExportKind::Reexport
                },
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
/// a default export's local name, the module itself for `export = { ... }`,
/// each specifier and each name it declares.
/// A re-exported specifier passes on its source's export of the name it
/// lists, the last specifier exporting a name standing; a re-export whose
/// source names no module publishes none of them. It binds no local name,
/// so the import map is never read for it: a source naming nothing leaves
/// the map's entry under the name whatever the module imported for itself,
/// which it does not export (#4006).
fn statement_exports(
    module_qn: &str,
    statement: &ExportStatement,
    source_module: Option<&str>,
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
    if statement.object_assignment {
        let export = Export {
            target: module_qn.to_owned(),
            kind: ExportKind::Namespace,
        };
        exported.set(ASSIGNED, export);
    }
    let reexported = statement
        .reexport
        .then(|| reexport_targets(statement, source_module));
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
/// statement of many names the square of their number. The last specifier
/// exporting a name gives its target; none, when the source names no
/// module.
fn reexport_targets(
    statement: &ExportStatement,
    source_module: Option<&str>,
) -> HashMap<String, String> {
    let Some(source) = source_module else {
        return HashMap::new();
    };
    statement
        .specifiers
        .iter()
        .map(|(original, exported)| (exported.clone(), format!("{source}{DOT}{original}")))
        .collect()
}
