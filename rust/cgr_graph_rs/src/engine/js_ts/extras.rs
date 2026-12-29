//! What pass 2 registers of a JS/TS file after its class pass
//! (`_ingest_js_ts_module_extras` in
//! `codebase_rag/parsers/definition_processor.py`), in its order:
//!
//! - the object literals' methods (`_ingest_object_literal_methods`);
//! - the CommonJS exports (`_ingest_commonjs_exports`), the direct
//!   `module.exports = function ...` held for the end;
//! - the ES exports (`_ingest_es6_exports`);
//! - the arrows and functions assigned to members and object keys
//!   (`_ingest_assignment_arrow_functions`);
//! - the prototype links and methods (`_ingest_prototype_inheritance`);
//! - the functions with no name no pass claimed
//!   (`_flush_deferred_js_anonymous`);
//! - the direct exports, finalised by their span
//!   (`_finalise_direct_module_exports`): the module's one export is
//!   exported, and an invoked one is called at load;
//! - the definition the ESM default export names
//!   (`record_esm_default_export`).
//!
//! Each pass reads its query's capture lists and zips them by position, as
//! Python does (`queries`), and every registration goes through the span
//! claims (`_span_claimed_for_qn`, `_claim_function_span`): a pass deriving
//! the name another pass already gave a function's span skips it, and the
//! first claim of a span holds.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use tree_sitter::Node;

use super::ancestry::Ancestry;
use super::extract::{
    arrow_binding_name, enclosing_parent, kind_in, named_expression_binding, object_member_marks,
    qualified, register_function, span, Containment, File, Kind, Location, PROTOTYPE,
};
use super::props;
use super::prototypes::prototype_link;
use super::queries::{Captures, Pass};
use super::syntax as sx;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::go::props::{NodeRow, Value, IS_EXPORTED};

/// Between a qualified name's parts (`cs.SEPARATOR_DOT`).
const DOT: &str = ".";
/// The name of a function exported with none (`cs.PREFIX_ANONYMOUS`).
const ANONYMOUS: &str = "anonymous_";
/// CommonJS's export objects (`cs.JS_EXPORTS_KEYWORD`,
/// `cs.JS_MODULE_KEYWORD`).
const EXPORTS: &str = "exports";
const MODULE: &str = "module";
const WHOLE_MODULE: &str = "module.exports";
/// The export name a default export's specifier spells
/// (`cs.TS_EXPORT_DEFAULT`).
const DEFAULT: &str = "default";
/// The function types the qualified-name walks read a name from
/// (`function_node_types`, TypeScript's holding its signatures too).
const FUNCTION_TYPES: [&str; 7] = [
    sx::FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION_DECLARATION,
    sx::GENERATOR_FUNCTION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
    sx::FUNCTION_SIGNATURE,
];
/// The class types they read one from (`class_node_types`).
const CLASS_TYPES: [&str; 7] = [
    sx::CLASS_DECLARATION,
    sx::CLASS,
    sx::ABSTRACT_CLASS_DECLARATION,
    sx::ENUM_DECLARATION,
    sx::INTERFACE_DECLARATION,
    sx::TYPE_ALIAS_DECLARATION,
    sx::INTERNAL_MODULE,
];
/// What an object member's walk passes over (`skip_types` of
/// `_build_object_method_qualified_name`).
const OBJECT_SKIPS: [&str; 5] = [
    sx::OBJECT,
    sx::VARIABLE_DECLARATOR,
    sx::LEXICAL_DECLARATION,
    sx::ASSIGNMENT_EXPRESSION,
    sx::PAIR,
];
/// What an assigned function's walk passes over
/// (`_build_assignment_arrow_function_qualified_name`).
const ASSIGNMENT_SKIPS: [&str; 2] = [sx::EXPRESSION_STATEMENT, sx::STATEMENT_BLOCK];
/// The functions an export inside of runs only when they do
/// (`is_export_inside_function`).
const EXPORT_SCOPES: [&str; 4] = [
    sx::FUNCTION_DECLARATION,
    sx::FUNCTION_EXPRESSION,
    sx::ARROW_FUNCTION,
    sx::METHOD_DEFINITION,
];
/// Where a scope walk stops: the module, and a TypeScript `module` block
/// (`cs.TS_PROGRAM`, `cs.TS_MODULE`).
const MODULE_SCOPES: [&str; 2] = [sx::PROGRAM, sx::MODULE];
/// What a default export's value is wrapped in (`_LEADING_VALUE_WRAPPERS`).
const VALUE_WRAPPERS: [&str; 4] = [
    sx::AS_EXPRESSION,
    sx::SATISFIES_EXPRESSION,
    sx::NON_NULL_EXPRESSION,
    sx::PARENTHESIZED_EXPRESSION,
];

/// The capture names the passes read.
const METHOD_NAME: &str = "method_name";
const METHOD_FUNCTION: &str = "method_function";
const MEMBER_EXPR: &str = "member_expr";
const ARROW_FUNCTION: &str = "arrow_function";
const FUNCTION_EXPR: &str = "function_expr";
const CONSTRUCTOR_NAME: &str = "constructor_name";
const PROTOTYPE_LINK: &str = "prototype_link";
const EXPORTS_OBJ: &str = "exports_obj";
const MODULE_OBJ: &str = "module_obj";
const EXPORTS_PROP: &str = "exports_prop";
const EXPORT_NAME: &str = "export_name";
const EXPORT_FUNCTION: &str = "export_function";

/// Where a node is written: its start line from 1 and byte column, and its
/// end's (`node_site_properties`).
pub type Site = (usize, usize, usize, usize);

/// A node's site.
pub fn site(node: Node<'_>) -> Site {
    let (start, end) = (node.start_position(), node.end_position());
    (start.row + 1, start.column, end.row + 1, end.column)
}

/// A prototype link (`_process_prototype_inheritance_captures`): the
/// constructor's qualified name, the base as written, and the local its
/// `inherits` is read from, which the imports must bind to Node's `util`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrototypeLink {
    pub child: String,
    pub written: String,
    pub util: Option<String>,
}

/// The tables the module extras fill for the file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Extras {
    /// The definition a direct `module.exports = function ...` exports
    /// (`commonjs_direct_exports`): the last one's.
    pub direct_export: Option<String>,
    /// Each definition a direct export marked exported at the end of the
    /// file that was registered not exported. Pass 2 marks such a
    /// definition its module's own as it registers it
    /// (`mark_js_ts_module_private`), and the end of the file, which
    /// rewrites its row, leaves that mark: the rows no longer say it.
    pub registered_unexported: HashSet<String>,
    /// What an invoked direct export calls when the module loads: the
    /// label and name of each (the Module's CALLS rows).
    pub load_calls: Vec<(&'static str, String)>,
    /// The definition the ESM default export names (`esm_default_exports`).
    pub default_export: Option<String>,
    /// The prototype links, in the order Python records them.
    pub prototype_links: Vec<PrototypeLink>,
    /// The functions the direct exports mark exported, in order: pass 2
    /// writes each a second time with that mark alone, over what its first
    /// row held, which `unmarked` keeps for the rows (`rows`).
    pub exported: Vec<(&'static str, String)>,
    /// Each row the direct exports marked, by its place among the file's
    /// rows, with what it held of the mark before, if anything.
    pub unmarked: Vec<(usize, Option<Value>)>,
}

/// What a module-extras registration writes besides the common properties.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    None,
    ObjectMember,
    Exported,
}

/// What contains a function the module extras register, as each pass has
/// it.
enum Within<'a> {
    /// The module (`ingest_exported_function`).
    Module,
    /// The function written around it, else the module
    /// (`_lexical_defines_fallback`, then `_emit_or_defer_defines`).
    Lexical,
    /// The constructor whose prototype it is assigned to, deferred, the
    /// function written around it to fall back on
    /// (`_process_prototype_method_captures`).
    Constructor(&'a str),
}

/// The module extras of `file`, in `_ingest_js_ts_module_extras`' order.
pub fn module_extras(file: &mut File<'_, '_>) -> Extras {
    let mut extras = Extras::default();
    object_literal_methods(file);
    let pending = commonjs_exports(file);
    es6_exports(file);
    assignment_functions(file);
    prototypes(file, &mut extras);
    flush_anonymous(file);
    finalise_direct_exports(file, &pending, &mut extras);
    extras.default_export = esm_default_export(file);
    extras
}

fn text_of<'t>(node: Node<'t>, file: &File<'_, 't>) -> String {
    text(node, file.reader.source)
}

/// `_span_claimed_for_qn`: a pass names the span as another already did.
fn claimed_for<'t>(file: &File<'_, 't>, node: Node<'t>, candidate: &str) -> bool {
    file.locations
        .get(&span(node))
        .is_some_and(|location| natural_qn(&location.qualified_name) == candidate)
}

/// `_claim_function_span`: the first claim of a span holds. Another name for
/// the same function (`X.prototype.m = function m() {}`) is its twin.
fn claim<'t>(file: &mut File<'_, 't>, node: Node<'t>, qualified_name: &str) {
    match file.locations.entry(span(node)) {
        Entry::Vacant(unclaimed) => {
            unclaimed.insert(Location {
                kind: Kind::Function,
                qualified_name: qualified_name.to_owned(),
                is_named: true,
            });
        }
        Entry::Occupied(claimed) if claimed.get().qualified_name != qualified_name => {
            let first = claimed.get().qualified_name.clone();
            file.same_definitions
                .push((first, qualified_name.to_owned()));
        }
        Entry::Occupied(_) => {}
    }
}

/// `qn_markers.natural_qn`: the last part's `@line` or `@line_column`
/// marker taken off.
pub fn natural_qn(qualified_name: &str) -> &str {
    let (head, last) = match qualified_name.rfind(DOT) {
        Some(at) => (&qualified_name[..=at], &qualified_name[at + 1..]),
        None => ("", qualified_name),
    };
    let stripped = strip_marker(last);
    &qualified_name[..head.len() + stripped.len()]
}

/// `strip_dup_marker`: an `@` and digits, then perhaps `_` and digits, at
/// the end.
fn strip_marker(name: &str) -> &str {
    let bytes = name.as_bytes();
    let digits_before = |end: usize| {
        let mut start = end;
        while start > 0 && bytes[start - 1].is_ascii_digit() {
            start -= 1;
        }
        start
    };
    let end = bytes.len();
    let first = digits_before(end);
    if first == end {
        return name;
    }
    if first > 0 && bytes[first - 1] == b'@' {
        return &name[..first - 1];
    }
    if first > 0 && bytes[first - 1] == b'_' {
        let line = digits_before(first - 1);
        if line < first - 1 && line > 0 && bytes[line - 1] == b'@' {
            return &name[..line - 1];
        }
    }
    name
}

/// A function the module extras register: its name from the registry, the
/// module function's properties with `mark`'s, the entry, the claim, and
/// what contains it, read once it is claimed.
fn register<'t>(
    file: &mut File<'_, 't>,
    node: Node<'t>,
    (name, natural): (&str, &str),
    keep_beside_type: bool,
    mark: Mark,
    within: Within<'_>,
) -> String {
    let start = node.start_position();
    let qualified_name = if keep_beside_type {
        file.names
            .register(natural, start.row + 1, start.column, Kind::Function)
    } else {
        file.names
            .register_function(natural, start.row + 1, start.column)
    };
    let mut properties = props::module_function(node, name, &file.reader);
    match mark {
        Mark::ObjectMember => object_member_marks(
            node,
            &qualified_name,
            file.reader.source,
            &mut file.writes,
            &mut properties,
        ),
        Mark::Exported => {
            for (key, value) in properties.iter_mut() {
                if *key == IS_EXPORTED {
                    *value = Value::Bool(true);
                }
            }
        }
        Mark::None => {}
    }
    let row = NodeRow::new(Kind::Function.label(), &qualified_name, properties);
    claim(file, node, &qualified_name);
    let containment = match within {
        Within::Module => Containment::Module,
        Within::Lexical => Containment::of(enclosing_parent(file, node, &qualified_name)),
        Within::Constructor(constructor) => Containment::Deferred {
            qualified_name: constructor.to_owned(),
            fallback: enclosing_parent(file, node, &qualified_name),
        },
    };
    file.push(row, containment);
    qualified_name
}

// ------------------------------------------------------ the scope walks

/// `_js_nameless_binding_name`: the binding, key or assignment target a
/// function with no `name` is the value of.
fn nameless_binding_name<'t>(
    node: Node<'t>,
    source: &[u8],
    ancestry: &Ancestry<'t>,
) -> Option<String> {
    if let Some(name) = arrow_binding_name(node, source, ancestry) {
        return Some(name);
    }
    let parent = ancestry.parent(node)?;
    let binding = match parent.kind() {
        sx::PAIR => parent.child_by_field_name(sx::FIELD_KEY),
        sx::ASSIGNMENT_EXPRESSION => parent.child_by_field_name(sx::FIELD_LEFT),
        _ => None,
    }?;
    if binding.kind() != sx::IDENTIFIER && binding.kind() != sx::PROPERTY_IDENTIFIER {
        return None;
    }
    let name = text(binding, source);
    (!name.is_empty()).then_some(name)
}

/// `_js_extract_ancestor_name`.
fn ancestor_name<'t>(node: Node<'t>, source: &[u8], ancestry: &Ancestry<'t>) -> Option<String> {
    if !kind_in(node, &FUNCTION_TYPES) && !kind_in(node, &CLASS_TYPES) {
        return None;
    }
    if let Some(bound) =
        named_expression_binding(node, source, ancestry).filter(|bound| !bound.is_empty())
    {
        return Some(bound);
    }
    match node.child_by_field_name(sx::FIELD_NAME) {
        Some(name) if !name.byte_range().is_empty() => Some(text(name, source)),
        _ => nameless_binding_name(node, source, ancestry),
    }
}

/// `_js_collect_ancestor_path_parts` then `_js_format_qualified_name`: the
/// names of the functions and classes from `start` out to the module,
/// passing over `skips`, outermost first, before `name`.
fn ancestor_qn<'t>(
    start: Option<Node<'t>>,
    skips: &[&str],
    file: &File<'_, 't>,
    name: &str,
) -> String {
    let (source, ancestry) = (file.reader.source, &file.reader.ancestry);
    let mut parts = Vec::new();
    let mut current = start;
    while let Some(here) = current.filter(|here| here.kind() != sx::PROGRAM) {
        if !kind_in(here, skips) {
            if let Some(part) =
                ancestor_name(here, source, ancestry).filter(|part| !part.is_empty())
            {
                parts.push(part);
            }
        }
        current = ancestry.parent(here);
    }
    parts.reverse();
    qualified(file.module_qn, &parts, name)
}

/// `is_class_method`: a class body comes before the module on the way up.
fn is_class_method<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if here.kind() == sx::CLASS_BODY {
            return true;
        }
        if kind_in(here, &MODULE_SCOPES) {
            return false;
        }
        current = ancestry.parent(here);
    }
    false
}

/// `is_inside_method_with_object_literals`: an object, then a method, before
/// a class body.
fn is_inside_method_with_object_literals<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    let mut found_object = false;
    while let Some(here) = current {
        match here.kind() {
            sx::OBJECT => found_object = true,
            sx::METHOD_DEFINITION if found_object => return true,
            sx::CLASS_BODY => break,
            _ => {}
        }
        current = ancestry.parent(here);
    }
    false
}

/// `is_export_inside_function`.
fn is_export_inside_function<'t>(node: Node<'t>, ancestry: &Ancestry<'t>) -> bool {
    let mut current = ancestry.parent(node);
    while let Some(here) = current {
        if kind_in(here, &EXPORT_SCOPES) {
            return true;
        }
        if kind_in(here, &MODULE_SCOPES) {
            return false;
        }
        current = ancestry.parent(here);
    }
    false
}

// ------------------------------------------------------- the object literal

/// `_ingest_object_literal_methods`: a pair's function value, matched to
/// its key by the span of the pair that holds both. A method written in
/// the object is the function pass's, under its key.
fn object_literal_methods<'t>(file: &mut File<'_, 't>) {
    let captures = Captures::of(
        Pass::ObjectMethod,
        file.reader.grammar,
        file.root,
        file.reader.source,
    );
    let mut by_parent = HashMap::new();
    for function in captures.get(METHOD_FUNCTION) {
        if let Some(parent) = function.parent() {
            by_parent.insert(points(parent), *function);
        }
    }
    for name in captures.get(METHOD_NAME) {
        let Some(parent) = name.parent() else {
            continue;
        };
        let Some(function) = by_parent.get(&points(parent)).copied() else {
            continue;
        };
        object_method(file, *name, function);
    }
}

/// A node's start and end points, as Python keys a pair by them.
fn points(node: Node<'_>) -> (usize, usize, usize, usize) {
    let (start, end) = (node.start_position(), node.end_position());
    (start.row, start.column, end.row, end.column)
}

/// `_process_single_object_method`.
fn object_method<'t>(file: &mut File<'_, 't>, name: Node<'t>, function: Node<'t>) {
    let method_name = text_of(name, file);
    let ancestry = &file.reader.ancestry;
    if method_name.is_empty()
        || file.is_prototype_member(function)
        || (is_class_method(function, ancestry)
            && !is_inside_method_with_object_literals(function, ancestry))
    {
        return;
    }
    let natural = ancestor_qn(name.parent(), &OBJECT_SKIPS, file, &method_name);
    if claimed_for(file, function, &natural) {
        return;
    }
    register(
        file,
        function,
        (&method_name, &natural),
        false,
        Mark::ObjectMember,
        Within::Lexical,
    );
}

// ------------------------------------------------------------- the exports

/// `_ingest_export_function` with `ingest_exported_function`: an exported
/// function registered under the module's name, unless a pass named its
/// span so, it is written in a function or a namespace, or the name is
/// taken.
fn export_function<'t>(file: &mut File<'_, 't>, function: Node<'t>, name: &str) {
    let natural = format!("{}{DOT}{name}", file.module_qn);
    let ancestry = &file.reader.ancestry;
    if claimed_for(file, function, &natural)
        || is_export_inside_function(function, ancestry)
        || file.names.contains(&natural)
    {
        return;
    }
    let mut current = ancestry.parent(function);
    while let Some(here) = current {
        if here.kind() == sx::INTERNAL_MODULE || here.kind() == sx::MODULE {
            return;
        }
        current = ancestry.parent(here);
    }
    register(
        file,
        function,
        (name, &natural),
        false,
        Mark::Exported,
        Within::Module,
    );
}

/// `_ingest_commonjs_exports`: the direct exports first, held for the end
/// of the file, then `exports.f = ...` and `module.exports.f = ...`.
fn commonjs_exports<'t>(file: &mut File<'_, 't>) -> Vec<(Node<'t>, bool)> {
    let pending = direct_module_exports(file);
    for pass in [Pass::CommonjsExportsFunction, Pass::CommonjsModuleExports] {
        let captures = Captures::of(pass, file.reader.grammar, file.root, file.reader.source);
        for ((owner, name), function) in captures
            .get(EXPORTS_OBJ)
            .iter()
            .zip(captures.get(EXPORT_NAME))
            .zip(captures.get(EXPORT_FUNCTION))
        {
            let (owner, name) = (text_of(*owner, file), text_of(*name, file));
            if owner == EXPORTS && !name.is_empty() {
                export_function(file, *function, &name);
            }
        }
        for (((module, exports), name), function) in captures
            .get(MODULE_OBJ)
            .iter()
            .zip(captures.get(EXPORTS_PROP))
            .zip(captures.get(EXPORT_NAME))
            .zip(captures.get(EXPORT_FUNCTION))
        {
            let exports = text_of(*exports, file);
            let name = text_of(*name, file);
            if text_of(*module, file) == MODULE && exports == EXPORTS && !name.is_empty() {
                export_function(file, *function, &name);
            }
        }
    }
    pending
}

/// `_ingest_direct_module_export`: `module.exports = function ...` exports
/// the function, registered now under its own name or its position's;
/// `module.exports = function ... (...)` exports what the function returns
/// and calls it at load.
fn direct_module_exports<'t>(file: &mut File<'_, 't>) -> Vec<(Node<'t>, bool)> {
    let captures = Captures::of(
        Pass::CommonjsDirectExport,
        file.reader.grammar,
        file.root,
        file.reader.source,
    );
    let mut pending = Vec::new();
    for ((module, exports), function) in captures
        .get(MODULE_OBJ)
        .iter()
        .zip(captures.get(EXPORTS_PROP))
        .zip(captures.get(EXPORT_FUNCTION))
    {
        if text_of(*module, file) != MODULE
            || text_of(*exports, file) != EXPORTS
            || is_export_inside_function(*function, &file.reader.ancestry)
        {
            continue;
        }
        if function.kind() == sx::CALL_EXPRESSION {
            let mut callee = function.child_by_field_name(sx::FIELD_FUNCTION);
            while let Some(wrapped) =
                callee.filter(|callee| callee.kind() == sx::PARENTHESIZED_EXPRESSION)
            {
                callee = named_children(wrapped).into_iter().next();
            }
            if let Some(callee) = callee.filter(|callee| {
                callee.kind() == sx::FUNCTION_EXPRESSION || callee.kind() == sx::ARROW_FUNCTION
            }) {
                pending.push((callee, true));
            }
            continue;
        }
        let name = function
            .child_by_field_name(sx::FIELD_NAME)
            .map(|name| text_of(name, file))
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| {
                let start = function.start_position();
                format!("{ANONYMOUS}{}_{}", start.row, start.column)
            });
        export_function(file, *function, &name);
        pending.push((*function, false));
    }
    pending
}

/// `_ingest_es6_exports`: `export const f = ...` by its declarator's name,
/// then `export function f`, read by its own name only when the query
/// names none.
fn es6_exports<'t>(file: &mut File<'_, 't>) {
    for pass in [Pass::Es6ExportConst, Pass::Es6ExportFunction] {
        let captures = Captures::of(pass, file.reader.grammar, file.root, file.reader.source);
        let names = captures.get(EXPORT_NAME);
        let functions = captures.get(EXPORT_FUNCTION);
        for (name, function) in names.iter().zip(functions) {
            let name = text_of(*name, file);
            if !name.is_empty() {
                export_function(file, *function, &name);
            }
        }
        if !names.is_empty() {
            continue;
        }
        for function in functions {
            let name = function
                .child_by_field_name(sx::FIELD_NAME)
                .filter(|name| !name.byte_range().is_empty())
                .map(|name| text_of(name, file));
            if let Some(name) = name.filter(|name| !name.is_empty()) {
                export_function(file, *function, &name);
            }
        }
    }
}

// --------------------------------------------------- assigned functions

/// `_ingest_assignment_arrow_functions`: an object key's arrow, and the
/// arrows and functions assigned to a member.
fn assignment_functions<'t>(file: &mut File<'_, 't>) {
    for pass in [
        Pass::ObjectArrow,
        Pass::AssignmentArrow,
        Pass::AssignmentFunction,
    ] {
        let captures = Captures::of(pass, file.reader.grammar, file.root, file.reader.source);
        let arrows = captures.get(ARROW_FUNCTION);
        for (name, arrow) in captures.get(METHOD_NAME).iter().zip(arrows) {
            let function_name = text_of(*name, file);
            if function_name.is_empty() || file.is_prototype_member(*arrow) {
                continue;
            }
            let natural = ancestor_qn(name.parent(), &OBJECT_SKIPS, file, &function_name);
            assigned_function(file, *arrow, &function_name, &natural, Mark::ObjectMember);
        }
        let members = captures.get(MEMBER_EXPR);
        for functions in [arrows, captures.get(FUNCTION_EXPR)] {
            for (member, function) in members.iter().zip(functions) {
                member_function(file, *member, *function);
            }
        }
    }
}

/// `_process_member_expr_functions` for one pair: `a.b = () => ...` named
/// by its last part, under the functions and classes around the statement;
/// a prototype member is the prototype pass's, and `module.exports` itself
/// the direct exports'.
fn member_function<'t>(file: &mut File<'_, 't>, member: Node<'t>, function: Node<'t>) {
    let member_text = text_of(member, file);
    if !member_text.contains(DOT) || member_text.contains(PROTOTYPE) || member_text == WHOLE_MODULE
    {
        return;
    }
    let name = member_text
        .rsplit(DOT)
        .next()
        .unwrap_or_default()
        .to_owned();
    let mut start = file.reader.ancestry.parent(member);
    if let Some(assignment) = start.filter(|node| node.kind() == sx::ASSIGNMENT_EXPRESSION) {
        start = file.reader.ancestry.parent(assignment);
    }
    let natural = ancestor_qn(start, &ASSIGNMENT_SKIPS, file, &name);
    assigned_function(file, function, &name, &natural, Mark::None);
}

/// `_register_arrow_function`: it keeps the plain name beside a type of it.
fn assigned_function<'t>(
    file: &mut File<'_, 't>,
    function: Node<'t>,
    name: &str,
    natural: &str,
    mark: Mark,
) {
    if !claimed_for(file, function, natural) {
        register(file, function, (name, natural), true, mark, Within::Lexical);
    }
}

// ------------------------------------------------------------- prototypes

/// `_ingest_prototype_inheritance`: the links between two constructors
/// (`prototypes::prototype_link`), whose bases the fold names once the
/// module's imports are known, then `Ctor.prototype.m = function ...`
/// methods, named under the constructor.
fn prototypes<'t>(file: &mut File<'_, 't>, extras: &mut Extras) {
    let captures = Captures::of(
        Pass::PrototypeInheritance,
        file.reader.grammar,
        file.root,
        file.reader.source,
    );
    let links = captures
        .get(PROTOTYPE_LINK)
        .iter()
        .filter_map(|expression| prototype_link(*expression, file.reader.source));
    for link in links {
        let (child, written) = (text_of(link.child, file), text_of(link.base, file));
        if !child.is_empty() && !written.is_empty() {
            extras.prototype_links.push(PrototypeLink {
                child: format!("{}{DOT}{child}", file.module_qn),
                written,
                util: link.util,
            });
        }
    }
    let captures = Captures::of(
        Pass::PrototypeMethod,
        file.reader.grammar,
        file.root,
        file.reader.source,
    );
    for ((constructor, method), function) in captures
        .get(CONSTRUCTOR_NAME)
        .iter()
        .zip(captures.get(METHOD_NAME))
        .zip(captures.get(METHOD_FUNCTION))
    {
        let (constructor, method) = (text_of(*constructor, file), text_of(*method, file));
        if constructor.is_empty() || method.is_empty() {
            continue;
        }
        let constructor = format!("{}{DOT}{constructor}", file.module_qn);
        let natural = format!("{constructor}{DOT}{method}");
        if !claimed_for(file, *function, &natural) {
            register(
                file,
                *function,
                (&method, &natural),
                false,
                Mark::None,
                Within::Constructor(&constructor),
            );
        }
    }
}

// -------------------------------------------------------- the end of file

/// `_flush_deferred_js_anonymous`: each function with no name whose span no
/// pass claimed, registered as the function pass would have.
fn flush_anonymous<'t>(file: &mut File<'_, 't>) {
    for (node, identity) in std::mem::take(&mut file.deferred) {
        if !file.locations.contains_key(&span(node)) {
            register_function(file, node, &identity);
            if let Some(location) = file.locations.get_mut(&span(node)) {
                location.is_named = false;
            }
        }
    }
}

/// `_finalise_direct_module_exports`: each direct export by the name its
/// span landed under, when that is registered.
fn finalise_direct_exports<'t>(
    file: &mut File<'_, 't>,
    pending: &[(Node<'t>, bool)],
    extras: &mut Extras,
) {
    let mut exported = Vec::new();
    for (node, invoked) in pending {
        let Some(location) = file.locations.get(&span(*node)) else {
            continue;
        };
        if !file.names.contains(&location.qualified_name) {
            continue;
        }
        let landed = (location.kind.label(), location.qualified_name.clone());
        if *invoked {
            extras.load_calls.push(landed);
        } else {
            exported.push(landed);
        }
    }
    extras.registered_unexported = unexported(&file.rows, &exported);
    extras.unmarked = mark_exported(&mut file.rows, &exported);
    extras.direct_export = exported
        .last()
        .map(|(_, qualified_name)| qualified_name.clone());
    extras.exported = exported;
}

/// The qualified names of `exported` whose last row says it is not
/// exported, before `mark_exported` says it is.
fn unexported(rows: &[NodeRow], exported: &[(&'static str, String)]) -> HashSet<String> {
    let wanted: HashSet<(&str, &str)> = exported
        .iter()
        .map(|(label, qualified_name)| (*label, qualified_name.as_str()))
        .collect();
    let mut last = HashMap::new();
    for row in rows {
        let key = (row.label, row.qualified_name.as_str());
        if wanted.contains(&key) {
            last.insert(key, row);
        }
    }
    last.into_values()
        .filter(|row| {
            row.properties
                .iter()
                .any(|(key, value)| *key == IS_EXPORTED && *value == Value::Bool(false))
        })
        .map(|row| row.qualified_name.clone())
        .collect()
}

/// The last row of each `(label, qualified name)` of `exported` marked
/// exported, as the store merges the second write into the first: each row
/// marked, by its place, with what it held of the mark before, the first
/// time it is marked. The rows are indexed once: looking each up from the
/// end costs a file of many direct exports the square of their number.
pub(super) fn mark_exported(
    rows: &mut [NodeRow],
    exported: &[(&'static str, String)],
) -> Vec<(usize, Option<Value>)> {
    if exported.is_empty() {
        return Vec::new();
    }
    let mut last = HashMap::new();
    for (at, row) in rows.iter().enumerate() {
        last.insert((row.label, row.qualified_name.as_str()), at);
    }
    let places: Vec<usize> = exported
        .iter()
        .filter_map(|(label, qualified_name)| last.get(&(*label, qualified_name.as_str())).copied())
        .collect();
    let mut unmarked: Vec<(usize, Option<Value>)> = Vec::new();
    let mut seen = HashSet::new();
    for at in places {
        let row = &mut rows[at];
        let held = row
            .properties
            .iter_mut()
            .find(|(key, _)| *key == IS_EXPORTED);
        let was = held.as_ref().map(|(_, value)| value.clone());
        match held {
            Some((_, value)) => *value = Value::Bool(true),
            None => row.properties.push((IS_EXPORTED, Value::Bool(true))),
        }
        if seen.insert(at) {
            unmarked.push((at, was));
        }
    }
    unmarked
}

/// `_esm_default_export_target`: what the first top-level `export default`
/// or `export { x as default }` names, when it is registered.
fn esm_default_export<'t>(file: &File<'_, 't>) -> Option<String> {
    for statement in named_children(file.root) {
        if statement.kind() != sx::EXPORT_STATEMENT {
            continue;
        }
        if children(statement)
            .iter()
            .any(|child| child.kind() == sx::DEFAULT)
        {
            let exported = statement
                .child_by_field_name(sx::FIELD_DECLARATION)
                .or_else(|| statement.child_by_field_name(sx::FIELD_VALUE));
            if let Some(exported) = exported {
                return exported_qn(file, exported);
            }
            continue;
        }
        if statement.child_by_field_name(sx::FIELD_SOURCE).is_some() {
            continue;
        }
        if let Some(specifier) = default_alias_specifier(statement, file) {
            let name = specifier
                .child_by_field_name(sx::FIELD_NAME)
                .map(|name| text_of(name, file));
            return named_qn(file, name);
        }
    }
    None
}

/// `_default_alias_spec`: the `x as default` specifier of an export clause.
fn default_alias_specifier<'t>(statement: Node<'t>, file: &File<'_, 't>) -> Option<Node<'t>> {
    named_children(statement)
        .into_iter()
        .filter(|clause| clause.kind() == sx::EXPORT_CLAUSE)
        .flat_map(named_children)
        .find(|specifier| {
            specifier
                .child_by_field_name(sx::FIELD_ALIAS)
                .is_some_and(|alias| text_of(alias, file) == DEFAULT)
        })
}

/// `_exported_value`: the value under a default export's wrappers.
fn exported_value(node: Node<'_>) -> Node<'_> {
    let mut node = node;
    loop {
        let values: Vec<Node<'_>> = named_children(node)
            .into_iter()
            .filter(|child| child.kind() != sx::COMMENT)
            .collect();
        if kind_in(node, &VALUE_WRAPPERS) && !values.is_empty() {
            node = values[0];
        } else if node.kind() == sx::TYPE_ASSERTION && !values.is_empty() {
            node = values[values.len() - 1];
        } else {
            return node;
        }
    }
}

/// `_esm_exported_qn`: a name by the module's registration of it, another
/// value by the name its span landed under, else by its own name.
fn exported_qn<'t>(file: &File<'_, 't>, exported: Node<'t>) -> Option<String> {
    let exported = exported_value(exported);
    if exported.kind() == sx::IDENTIFIER {
        return named_qn(file, Some(text_of(exported, file)));
    }
    if let Some(location) = file.locations.get(&span(exported)) {
        if file.names.contains(&location.qualified_name) {
            return Some(location.qualified_name.clone());
        }
    }
    let name = exported
        .child_by_field_name(sx::FIELD_NAME)
        .map(|name| text_of(name, file));
    named_qn(file, name)
}

/// `_esm_named_qn`.
fn named_qn<'t>(file: &File<'_, 't>, name: Option<String>) -> Option<String> {
    let name = name.filter(|name| !name.is_empty())?;
    let qualified_name = format!("{}{DOT}{name}", file.module_qn);
    file.names
        .contains(&qualified_name)
        .then_some(qualified_name)
}
