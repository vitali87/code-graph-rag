//! Where in a file each declaration binds a bare name, for the names that
//! read differently from place to place (`_JsFileBindingCollector` and
//! `CallProcessor._js_bare_bindings`): two callbacks can hold helpers of one
//! name, an inner function can hide an import.
//!
//! What introduces a name without a function to call (destructuring, an
//! import alias, a write) is over-collected on purpose: each can only
//! suppress. A `with` block makes every name dynamic, so a file with one
//! has no bindings at all.

use std::collections::HashMap;

use tree_sitter::Node;

use super::nodes::{field_name, pattern_names, CALLABLES, CASTS, DOT, FUNCTION_VALUES, HOISTED};
use super::scopes::{callable_is_strict, scope_span, span_of, Span};
use super::types::Typer;
use crate::engine::go::extract::{named_children, text};
use crate::engine::js_ts::extract::{kind_in, qualified, same, scoped_name_parts, span};
use crate::engine::js_ts::imports::destructured_names;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// The declarations that bind a value to a name of their own
/// (`_JS_VALUE_TYPE_DECLARATIONS`).
const VALUE_TYPES: [&str; 5] = [
    sx::CLASS_DECLARATION,
    sx::CLASS,
    sx::ENUM_DECLARATION,
    sx::INTERNAL_MODULE,
    sx::MODULE,
];
const NAMESPACES: [&str; 2] = [sx::INTERNAL_MODULE, sx::MODULE];
/// What a declaration's block is one level above
/// (`_JS_TRANSPARENT_HOLDERS`).
const TRANSPARENT_HOLDERS: [&str; 3] = [sx::EXPORT_STATEMENT, sx::SWITCH_CASE, sx::SWITCH_DEFAULT];

/// The source range where a declaration binds a bare name
/// (`JsBareBinding`). A parameter shadows a function there without naming a
/// known target; a local `require` names what the module's import table
/// holds for it. In a file the grammar could not read whole, the range may
/// start too late or end too early.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BareBinding {
    pub start: usize,
    pub end: usize,
    pub target: Option<String>,
    pub is_imported: bool,
    pub may_be_cut_off: bool,
}

impl BareBinding {
    pub fn covers(&self, at: usize) -> bool {
        self.start <= at && at < self.end
    }
}

/// The bindings of each name, in the order the collector meets them.
pub type BareBindings = HashMap<String, Vec<BareBinding>>;

/// One introduction of a name: the function it names, if any, and what sees
/// it, None for the whole file.
#[derive(Clone, Copy)]
pub(super) struct Entry<'t> {
    pub function: Option<Node<'t>>,
    pub scope: Option<Node<'t>>,
}

impl Entry<'_> {
    /// Whether it is the name of a function expression, which only its own
    /// body knows.
    pub fn names_itself(&self) -> bool {
        match (self.function, self.scope) {
            (Some(function), Some(scope)) => same(function, scope),
            _ => false,
        }
    }
}

/// A node held by its container.
type HeldNode<'t> = (Node<'t>, Node<'t>);

/// The blocks of one namespace, which share the members they export: the
/// nearest container that is no namespace, and the dotted path below it.
type Group = (usize, String);

/// What a node is visited under: the callable, static block or namespace
/// around it, and the namespace group its own would extend.
#[derive(Clone)]
struct Frame<'t> {
    container: Node<'t>,
    anchor: usize,
    path: String,
}

/// The block that sees a `let`, `const` or `class` declaration
/// (`_js_block_holder`).
fn block_holder(declaration: Node<'_>) -> Option<Node<'_>> {
    let parent = declaration.parent()?;
    if kind_in(parent, &TRANSPARENT_HOLDERS) {
        parent.parent()
    } else {
        Some(parent)
    }
}

/// `_unwrap_ts_value`: the value under casts and parentheses.
pub fn unwrapped(value: Node<'_>) -> Node<'_> {
    let mut value = value;
    while kind_in(value, &CASTS) || value.kind() == sx::PARENTHESIZED_EXPRESSION {
        let Some(inner) = value.named_child(0) else {
            break;
        };
        value = inner;
    }
    value
}

/// The value and the key of it a declarator binds a name to
/// (`js_declared_value`): two that agree bind the same import.
fn declared_value(declarator: Node<'_>, name: &str, source: &[u8]) -> Option<(String, String)> {
    let target = declarator.child_by_field_name(sx::FIELD_NAME)?;
    let value = text(declarator.child_by_field_name(sx::FIELD_VALUE)?, source);
    if target.kind() != sx::OBJECT_PATTERN {
        return Some((value, String::new()));
    }
    let (_, key) = destructured_names(target, source)
        .into_iter()
        .rfind(|(local, _)| local == name)?;
    Some((value, key))
}

/// Every introduction of every name in one file.
pub(super) struct Collector<'t> {
    source: &'t [u8],
    entries: HashMap<String, Vec<Entry<'t>>>,
    /// Each variable declarator that binds a name, by its container.
    declarators: HashMap<String, Vec<HeldNode<'t>>>,
    /// Each class declared under a name, by the block that sees it.
    classes: HashMap<String, Vec<HeldNode<'t>>>,
    blocks: HashMap<Group, Vec<Node<'t>>>,
    groups: HashMap<usize, Group>,
    /// The names a namespace's block exports, with the block.
    exported: Vec<(String, Option<Node<'t>>, Node<'t>)>,
}

impl<'t> Collector<'t> {
    /// The introductions of the file; None for one with a `with` block.
    pub fn collect(root: Node<'t>, source: &'t [u8]) -> Option<Collector<'t>> {
        let mut found = Collector {
            source,
            entries: HashMap::new(),
            declarators: HashMap::new(),
            classes: HashMap::new(),
            blocks: HashMap::new(),
            groups: HashMap::new(),
            exported: Vec::new(),
        };
        let outermost = Frame {
            container: root,
            anchor: root.id(),
            path: String::new(),
        };
        let mut pending = vec![(root, outermost)];
        while let Some((node, frame)) = pending.pop() {
            if node.kind() == sx::WITH_STATEMENT {
                return None;
            }
            if let Some(inner) = found.visit(node, &frame) {
                let children = named_children(node).into_iter();
                pending.extend(children.map(|child| (child, inner.clone())));
            }
        }
        found.share_merged_members();
        Some(found)
    }

    /// `_js_bindings_at`: the introductions of a name seen from a byte.
    pub fn at<'s>(&'s self, name: &str, byte: usize) -> impl Iterator<Item = Entry<'t>> + 's {
        let entries = self.entries.get(name).into_iter().flatten().copied();
        entries.filter(move |entry| {
            entry
                .scope
                .is_none_or(|scope| scope.start_byte() <= byte && byte < scope.end_byte())
        })
    }

    /// What a node introduces, and the frame its children are visited in;
    /// None for a node that is read whole.
    fn visit(&mut self, node: Node<'t>, frame: &Frame<'t>) -> Option<Frame<'t>> {
        let kind = node.kind();
        if CALLABLES.contains(&kind) {
            self.visit_callable(node, frame.container);
            let body = node.child_by_field_name(sx::FIELD_BODY).unwrap_or(node);
            return Some(own_scope(body));
        }
        if VALUE_TYPES.contains(&kind) {
            return Some(self.visit_value_type(node, frame));
        }
        match kind {
            // A static block is its own `var` scope.
            sx::CLASS_STATIC_BLOCK => return Some(own_scope(node)),
            sx::VARIABLE_DECLARATOR => self.visit_declarator(node, frame.container),
            sx::FOR_IN_STATEMENT => self.visit_loop(node, frame.container),
            sx::CATCH_CLAUSE => {
                if let Some(parameter) = node.child_by_field_name(sx::FIELD_PARAMETER) {
                    self.add_pattern(parameter, Some(node));
                }
            }
            sx::IMPORT_ALIAS | sx::IMPORT_STATEMENT => {
                self.add_imported(node);
                return None;
            }
            sx::ASSIGNMENT_EXPRESSION | sx::AUGMENTED_ASSIGNMENT_EXPRESSION => {
                self.visit_assignment(node);
            }
            sx::FUNCTION_SIGNATURE => self.visit_signature(node, frame.container),
            _ => {}
        }
        Some(frame.clone())
    }

    /// A loop's own variable stops at the loop; a `var`, or a write to an
    /// earlier binding, may affect what is read later.
    fn visit_loop(&mut self, node: Node<'t>, container: Node<'t>) {
        let Some(left) = node.child_by_field_name(sx::FIELD_LEFT) else {
            return;
        };
        let is_lexical = node
            .child_by_field_name(sx::FIELD_KIND)
            .is_some_and(|kind| kind.kind() != sx::VAR);
        self.add_pattern(left, Some(if is_lexical { node } else { container }));
    }

    /// An ambient namespace's function is a name in every block of it; an
    /// overload beside its implementation is that one's.
    fn visit_signature(&mut self, node: Node<'t>, container: Node<'t>) {
        if !kind_in(container, &NAMESPACES) {
            return;
        }
        let Some(name) = self
            .named(node)
            .filter(|name| !self.is_implemented(node, name))
        else {
            return;
        };
        self.add(&name, None, Some(container));
        self.exported.push((name, None, container));
    }

    fn named(&self, node: Node<'t>) -> Option<String> {
        field_name(node, sx::FIELD_NAME, self.source)
    }

    /// `_sibling_implementation_exists`.
    fn is_implemented(&self, signature: Node<'t>, name: &str) -> bool {
        let mut block = signature.parent();
        if let Some(wrapper) = block.filter(|block| block.kind() == sx::EXPORT_STATEMENT) {
            block = wrapper.parent();
        }
        block
            .map(named_children)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|sibling| {
                if sibling.kind() == sx::EXPORT_STATEMENT {
                    sibling.named_child(0)
                } else {
                    Some(sibling)
                }
            })
            .any(|sibling| {
                kind_in(sibling, &HOISTED) && self.named(sibling).as_deref() == Some(name)
            })
    }

    fn visit_callable(&mut self, node: Node<'t>, container: Node<'t>) {
        let parameters = node
            .child_by_field_name(sx::FIELD_PARAMETERS)
            .or_else(|| node.child_by_field_name(sx::FIELD_PARAMETER));
        if let Some(parameters) = parameters {
            self.add_pattern(parameters, Some(node));
        }
        let Some(name) = self.named(node) else {
            return;
        };
        if kind_in(node, &[sx::FUNCTION_EXPRESSION, sx::GENERATOR_FUNCTION]) {
            // Only its own body knows a function expression's name.
            self.add(&name, Some(node), Some(node));
        } else if kind_in(node, &HOISTED) {
            // Sloppy code sees a block's function in the whole callable.
            self.add(&name, Some(node), Some(container));
            let is_exported = kind_in(container, &NAMESPACES)
                && node
                    .parent()
                    .is_some_and(|parent| parent.kind() == sx::EXPORT_STATEMENT);
            if is_exported {
                self.exported.push((name, Some(node), container));
            }
        }
    }

    fn visit_declarator(&mut self, node: Node<'t>, container: Node<'t>) {
        let target = node.child_by_field_name(sx::FIELD_NAME);
        let (Some(target), Some(declaration)) = (target, node.parent()) else {
            return;
        };
        let is_lexical =
            declaration.kind() == sx::LEXICAL_DECLARATION && declaration.parent().is_some();
        let holder = if is_lexical {
            block_holder(declaration)
        } else {
            Some(container)
        };
        if let Some(holder) = holder {
            for bound in pattern_names(target, self.source) {
                self.declarators
                    .entry(bound)
                    .or_default()
                    .push((holder, node));
            }
        }
        if target.kind() != sx::IDENTIFIER {
            self.add_pattern(target, holder);
            return;
        }
        let function = node
            .child_by_field_name(sx::FIELD_VALUE)
            .map(unwrapped)
            .filter(|value| kind_in(*value, &FUNCTION_VALUES));
        let name = text(target, self.source);
        self.add(&name, function, holder);
        let namespace = declaration
            .parent()
            .filter(|wrapper| wrapper.kind() == sx::EXPORT_STATEMENT)
            .and_then(|wrapper| wrapper.parent())
            .and_then(|body| body.parent())
            .filter(|namespace| kind_in(*namespace, &NAMESPACES));
        if let Some(namespace) = namespace.filter(|_| !name.is_empty()) {
            self.exported.push((name, function, namespace));
        }
    }

    /// Classes, enums and namespaces all bind a value; a namespace is a
    /// scope of its own besides.
    fn visit_value_type(&mut self, node: Node<'t>, frame: &Frame<'t>) -> Frame<'t> {
        let name = self.named(node);
        if let Some(name) = &name {
            self.add(name, None, None);
            let holder = block_holder(node).filter(|_| node.kind() == sx::CLASS_DECLARATION);
            if let Some(holder) = holder {
                self.classes
                    .entry(name.clone())
                    .or_default()
                    .push((holder, node));
            }
        }
        if !kind_in(node, &NAMESPACES) {
            return frame.clone();
        }
        let mut path = frame.path.clone();
        if let Some(name) = name {
            if !path.is_empty() {
                path.push(DOT);
            }
            path.push_str(&name);
            let group = (frame.anchor, path.clone());
            self.blocks.entry(group.clone()).or_default().push(node);
            self.groups.insert(node.id(), group);
        }
        Frame {
            container: node,
            anchor: frame.anchor,
            path,
        }
    }

    /// A write gives a name declared somewhere a value nothing here knows.
    fn visit_assignment(&mut self, node: Node<'t>) {
        let left = node.child_by_field_name(sx::FIELD_LEFT);
        let written = left.filter(|left| {
            kind_in(
                *left,
                &[sx::IDENTIFIER, sx::OBJECT_PATTERN, sx::ARRAY_PATTERN],
            )
        });
        if let Some(target) = written {
            self.add_pattern(target, None);
        }
    }

    fn add(&mut self, name: &str, function: Option<Node<'t>>, scope: Option<Node<'t>>) {
        if !name.is_empty() {
            self.entries
                .entry(name.to_owned())
                .or_default()
                .push(Entry { function, scope });
        }
    }

    fn add_pattern(&mut self, pattern: Node<'t>, scope: Option<Node<'t>>) {
        for name in pattern_names(pattern, self.source) {
            self.add(&name, None, scope);
        }
    }

    /// Either import form binds every identifier in it.
    fn add_imported(&mut self, node: Node<'t>) {
        let mut pending = vec![node];
        while let Some(part) = pending.pop() {
            if part.kind() == sx::IDENTIFIER {
                let name = text(part, self.source);
                self.add(&name, None, None);
            }
            pending.extend(named_children(part));
        }
    }

    /// `_replicate_merged_members`: what a namespace's block exports, its
    /// other blocks see.
    fn share_merged_members(&mut self) {
        for (name, function, block) in std::mem::take(&mut self.exported) {
            let siblings = self
                .groups
                .get(&block.id())
                .and_then(|group| self.blocks.get(group))
                .cloned()
                .unwrap_or_default();
            for sibling in siblings {
                if !same(sibling, block) {
                    self.add(&name, function, Some(sibling));
                }
            }
        }
    }
}

/// The frame inside a callable's body or a static block: a scope whose
/// namespaces are its own.
fn own_scope(body: Node<'_>) -> Frame<'_> {
    Frame {
        container: body,
        anchor: body.id(),
        path: String::new(),
    }
}

/// `_js_binding_varies`: whether a name reads differently from site to site:
/// some inner scope binds it, and an import, a function or a class stands
/// behind it somewhere.
fn varies<'t>(
    entries: &[Entry<'t>],
    classes: &[HeldNode<'t>],
    root: Node<'t>,
    is_imported: bool,
) -> bool {
    if !classes.is_empty() && entries.len() == 1 {
        return false;
    }
    let is_inner = |scope: Node<'t>| !same(scope, root);
    let has_inner = entries
        .iter()
        .any(|entry| entry.scope.is_some_and(is_inner) && !entry.names_itself())
        || classes.iter().any(|(holder, _)| is_inner(*holder));
    has_inner
        && (is_imported
            || !classes.is_empty()
            || entries
                .iter()
                .any(|entry| entry.function.is_some() && !entry.names_itself()))
}

impl<'t> Typer<'_, 't> {
    /// `_js_bare_bindings`: `aliases` are the top-level constants that name
    /// what the file imports, with the definition each stands for.
    pub(super) fn bare_bindings(
        self,
        collected: &Collector<'t>,
        aliases: &HashMap<String, String>,
    ) -> BareBindings {
        let root = self.file.root;
        let mut bindings = BareBindings::new();
        for (name, entries) in &collected.entries {
            let classes = collected.classes.get(name).map_or(&[][..], Vec::as_slice);
            let is_imported = self.view.imported(self.module_qn(), name).is_some();
            if !aliases.contains_key(name) && !varies(entries, classes, root, is_imported) {
                continue;
            }
            let bound = entries
                .iter()
                .filter_map(|entry| self.bare_binding(collected, aliases, name, *entry));
            let declared = classes.iter().filter_map(|(holder, class)| {
                Some(BareBinding {
                    start: holder.start_byte(),
                    end: holder.end_byte(),
                    target: Some(self.declared_class_at(*class, name)?),
                    is_imported: false,
                    may_be_cut_off: root.has_error(),
                })
            });
            let found: Vec<BareBinding> = bound.chain(declared).collect();
            if !found.is_empty() {
                bindings.insert(name.clone(), found);
            }
        }
        bindings
    }

    /// `_js_bare_binding`.
    fn bare_binding(
        self,
        collected: &Collector<'t>,
        aliases: &HashMap<String, String>,
        name: &str,
        entry: Entry<'t>,
    ) -> Option<BareBinding> {
        let root = self.file.root;
        let scope = entry.scope?;
        if let Some(function) = entry.function {
            if same(function, scope) {
                return None;
            }
            let landed = self.view.recorded(self.module_qn(), span(function))?;
            if !self.view.is_registered(&landed.qualified_name) {
                return None;
            }
            let (start, end) = self.function_binding_span(function, scope);
            return Some(BareBinding {
                start,
                end,
                target: Some(landed.qualified_name.clone()),
                is_imported: false,
                may_be_cut_off: root.has_error(),
            });
        }
        let is_imported = self.view.imported(self.module_qn(), name).is_some();
        let is_top_level = same(scope, root);
        if is_top_level && is_imported {
            return None;
        }
        Some(BareBinding {
            start: scope.start_byte(),
            end: scope.end_byte(),
            target: aliases.get(name).filter(|_| is_top_level).cloned(),
            is_imported: is_imported && self.declares_import(collected, name, scope),
            may_be_cut_off: false,
        })
    }

    /// `_js_declares_import`: whether a declaration of the scope takes from
    /// an import what the import table holds for the name.
    fn declares_import(self, collected: &Collector<'t>, name: &str, scope: Node<'t>) -> bool {
        let source = self.source();
        let site = self.view.import_start(self.module_qn(), name);
        let declared = collected
            .declarators
            .get(name)
            .map_or(&[][..], Vec::as_slice);
        let bound = declared
            .iter()
            .find(|(_, declarator)| {
                let statement = declarator.parent();
                statement.is_some_and(|statement| Some(span(statement)) == site)
            })
            .and_then(|(_, declarator)| declared_value(*declarator, name, source));
        bound.is_some()
            && declared.iter().any(|(holder, declarator)| {
                same(*holder, scope) && declared_value(*declarator, name, source) == bound
            })
    }

    /// `_js_class_qn`: the class registered for the declaration. The
    /// definitions of one name are told apart by their line; the first keeps
    /// the plain name.
    fn declared_class_at(self, class: Node<'t>, name: &str) -> Option<String> {
        let ancestry = self.file.ancestry();
        let parts = scoped_name_parts(ancestry.parent(class), self.source(), ancestry);
        let natural = qualified(self.module_qn(), &parts, name);
        let (line, column) = span(class);
        let registered = [
            format!("{natural}@{line}_{column}"),
            format!("{natural}@{line}"),
        ]
        .into_iter()
        .find(|variant| self.view.is_registered(variant))
        .unwrap_or(natural);
        (self.view.label(&registered) == Some(Label::Class)).then_some(registered)
    }

    /// `function_binding_span`: where a function whose name `scope` holds
    /// answers to that name: all of the scope, but for a declaration inside
    /// a block of strict code, which only that block sees.
    fn function_binding_span(self, function: Node<'t>, scope: Node<'t>) -> Span {
        let whole = span_of(scope);
        let mut holder = function.parent();
        if let Some(wrapper) = holder.filter(|holder| holder.kind() == sx::EXPORT_STATEMENT) {
            holder = wrapper.parent();
        }
        let body = if kind_in(scope, &NAMESPACES) {
            scope.child_by_field_name(sx::FIELD_BODY).unwrap_or(scope)
        } else {
            scope
        };
        let is_inside = whole.0 <= function.start_byte() && function.start_byte() < whole.1;
        let in_block = holder
            .filter(|holder| kind_in(function, &HOISTED) && !same(body, *holder) && is_inside);
        match in_block {
            Some(holder) if self.file.is_strict() || callable_is_strict(self.file, holder) => {
                scope_span(self.file, function, body)
            }
            _ => whole,
        }
    }
}
