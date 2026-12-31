//! The class a value is an instance of, read from its text alone
//! (`_js_value_type_class_qn` in `call_processor.py`): what a `new`
//! constructs, what a call to a factory of the project hands back, or what
//! the name of either was declared with. Each answer is a class the graph
//! holds, or a function some prototype member makes a constructor.
//!
//! The type inference (`types`) names more: it takes the text's word where
//! no definition answers. Here a doubt answers nothing, since the answer
//! can overrule what a call's name resolved to.

use std::collections::BTreeSet;

use tree_sitter::Node;

use super::intros::{introduced_by, introduction_at, Given};
use super::nodes::{
    constructor_name, enclosing_value, first_value, from_the_end, name_of, CALLABLES, CASTS, DOT,
};
use super::returns::analyzed;
use super::scopes::{bound_by_callable, span_of};
use super::types::{member_of, Typer};
use super::view::remembered;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// How many names and returned objects one value may be read through.
const MAX_STEPS: usize = 3;

/// `child_by_field_name(field)` when it is of the kind and has text: the
/// node and the text.
fn named_part<'t>(
    node: Node<'t>,
    field: &str,
    kind: Option<&str>,
    source: &[u8],
) -> Option<(Node<'t>, String)> {
    let part = node
        .child_by_field_name(field)
        .filter(|part| kind.is_none_or(|kind| part.kind() == kind))?;
    Some((part, name_of(part, source)?))
}

/// The nodes under a callable, in no order kept, what a callable nested in
/// it holds left out.
fn own_nodes<'t>(callable: Node<'t>) -> impl Iterator<Item = Node<'t>> {
    let mut pending = named_children(callable);
    std::iter::from_fn(move || loop {
        let node = pending.pop()?;
        if !kind_in(node, &CALLABLES) {
            pending.extend(named_children(node));
            return Some(node);
        }
    })
}

/// `_js_own_return_expressions`: what a callable's own returns hand back,
/// or the `new` that is all of an arrow's body.
fn returned_values<'t>(callable: Node<'t>) -> Vec<Node<'t>> {
    let body = callable
        .child_by_field_name(sx::FIELD_BODY)
        .filter(|body| body.kind() == sx::NEW_EXPRESSION);
    if let Some(constructed) = body {
        return vec![constructed];
    }
    own_nodes(callable)
        .filter(|node| node.kind() == sx::RETURN_STATEMENT)
        .flat_map(named_children)
        .collect()
}

/// What a callable's `new` expressions say of the class it returns
/// (`_js_direct_return_class`).
enum Direct {
    /// It returns none itself.
    Silent,
    /// The one class every return constructs, or None where they differ.
    Decided(Option<String>),
}

impl<'c, 't> Typer<'c, 't> {
    /// The class the value is an instance of, `steps` names or objects from
    /// where it was asked.
    pub fn instance_class(self, value: Node<'t>, steps: usize) -> Option<String> {
        if steps > MAX_STEPS {
            return None;
        }
        let mut value = value;
        while value.kind() == sx::PARENTHESIZED_EXPRESSION || kind_in(value, &CASTS) {
            value = first_value(value)?;
        }
        match value.kind() {
            sx::NEW_EXPRESSION => self.constructed(value),
            sx::IDENTIFIER => self.named_value_class(value, steps),
            sx::CALL_EXPRESSION => self.called_class(value),
            _ => None,
        }
    }

    /// `_js_identifier_class_qn`: by the innermost introduction of the name
    /// where it is read.
    pub(super) fn named_value_class(self, name_node: Node<'t>, steps: usize) -> Option<String> {
        let name = name_of(name_node, self.source())?;
        let (_, given) = introduction_at(self.file, name_node, &name)?;
        self.given_class(given, &name, steps)
    }

    /// `_js_introduction_class_qn`: the class of what an introduction gives
    /// the name; a parameter's is unknown.
    pub fn given_class(self, given: Given<'t>, name: &str, steps: usize) -> Option<String> {
        match given {
            Given::Value(value) => self.instance_class(value, steps + 1),
            Given::Part(value) => self.part_class(value, name, steps + 1),
            Given::Argument(_) | Given::Unknown => None,
        }
    }

    /// `_js_constructed_class_qn`: the class the compiler names, or the
    /// source does.
    fn constructed(self, new: Node<'t>) -> Option<String> {
        match self.compiler_call(new) {
            Some(None) => return None,
            Some(Some((Label::Class, class))) => return Some(class.clone()),
            _ => {}
        }
        let name = constructor_name(new, self.source())?;
        if bound_by_callable(self.file, new, &name, None) {
            return None;
        }
        self.registered_class(&name, true)
    }

    /// `_js_registered_class`: the class a bare name denotes in the file. A
    /// `new` may also construct from a function whose prototype has members;
    /// elsewhere a function of the name is a factory, no type.
    fn registered_class(self, name: &str, constructs: bool) -> Option<String> {
        let view = self.view;
        let imported = view.imported(self.module_qn(), name);
        let constructor = imported
            .filter(|_| constructs)
            .and_then(|imported| {
                self.whole_export(imported)
                    .or_else(|| self.reexported(imported, false))
            })
            .filter(|found| view.label(found) == Some(Label::Function));
        let of_import = imported.into_iter().flat_map(|imported| {
            let inner = (!is_named(imported, name)).then(|| member_of(imported, name));
            std::iter::once(imported.clone()).chain(inner)
        });
        constructor
            .into_iter()
            .chain(std::iter::once(name.to_owned()))
            .chain(of_import)
            .chain(std::iter::once(member_of(self.module_qn(), name)))
            .find(|candidate| match view.label(candidate) {
                Some(Label::Class) => true,
                Some(Label::Function) => constructs && self.is_constructor(candidate),
                _ => false,
            })
    }

    /// `_js_factory_is_shadowed`: whether a parameter, a local or a block's
    /// own declaration holds the name at the site, so the module's or the
    /// import's is not what is read.
    pub fn is_hidden(self, site: Node<'t>, name: &str) -> bool {
        let root = self.file.root;
        bound_by_callable(self.file, site, name, None)
            || enclosing_value(self.file, site, name).is_some()
            || introduced_by(self.file, root)
                .get(name)
                .into_iter()
                .flatten()
                .any(|found| found.span != span_of(root) && found.covers(site.start_byte()))
    }

    /// `_js_call_result_class_qn`: what a call hands back.
    fn called_class(self, call: Node<'t>) -> Option<String> {
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION)?;
        match callee.kind() {
            sx::IDENTIFIER => {
                let name = name_of(callee, self.source())?;
                if self.is_hidden(callee, &name) {
                    return None;
                }
                if let Some(imported) = self.view.imported(self.module_qn(), &name) {
                    let factory = self.followed(imported, false, false)?;
                    if self.view.label(&factory) == Some(Label::Function) {
                        return self.imported_factory_class(callee, &name, &factory);
                    }
                }
                self.factory_class(&self.symbol_named(&name)?)
            }
            sx::MEMBER_EXPRESSION => self.member_call_class(callee),
            _ => None,
        }
    }

    /// `_js_imported_factory_class`.
    fn imported_factory_class(self, site: Node<'t>, name: &str, factory: &str) -> Option<String> {
        if bound_by_callable(self.file, site, name, None) {
            return None;
        }
        self.result_class(factory, false, false)
            .or_else(|| self.factory_class(factory))
    }

    /// `_js_member_call_result_class`: of `ns.make()` or `Shop.make()`.
    fn member_call_class(self, callee: Node<'t>) -> Option<String> {
        let (source, view) = (self.source(), self.view);
        let (object, owner) = named_part(callee, sx::FIELD_OBJECT, Some(sx::IDENTIFIER), source)?;
        let (_, method) = named_part(callee, sx::FIELD_PROPERTY, None, source)?;
        let namespace = view
            .imported(self.module_qn(), &owner)
            .filter(|target| view.index.modules.contains_key(*target));
        if let Some(namespace) = namespace {
            let factory = self.followed(&member_of(namespace, &method), false, false)?;
            if view.label(&factory) == Some(Label::Function) {
                return self.imported_factory_class(object, &owner, &factory);
            }
        }
        self.method_return_type(&member_of(&owner, &method))
            .and_then(|returned| self.registered_class(&returned, false))
            .or_else(|| self.assigned_factory_class(&self.class_named(&owner)?, &method))
    }

    /// What `Shop.make = build` beside the class makes `Shop.make()` hand
    /// back: only an assignment the class's module writes counts, never a
    /// function that has the name alone.
    fn assigned_factory_class(self, class_qn: &str, method: &str) -> Option<String> {
        let (module_qn, class) = class_qn.rsplit_once(DOT)?;
        let there = self.in_module(module_qn)?;
        let assigned = there.assigned_static(class, method)?;
        if assigned.kind() == sx::IDENTIFIER {
            let name = name_of(assigned, there.source())?;
            return self.factory_class(&member_of(module_qn, &name));
        }
        if !kind_in(assigned, &CALLABLES) {
            return None;
        }
        there.function_class(assigned, &member_of(module_qn, method))
    }

    /// `_js_static_assigned_factory`: the value of `Shop.make = ..`, the one
    /// Python's walk meets first of several.
    fn assigned_static(self, class: &str, method: &str) -> Option<Node<'t>> {
        let source = self.source();
        from_the_end(self.file.root)
            .filter(|node| node.kind() == sx::ASSIGNMENT_EXPRESSION)
            .find(|node| {
                node.child_by_field_name(sx::FIELD_LEFT)
                    .filter(|left| left.kind() == sx::MEMBER_EXPRESSION)
                    .is_some_and(|left| {
                        named_part(left, sx::FIELD_OBJECT, Some(sx::IDENTIFIER), source)
                            .is_some_and(|(_, owner)| owner == class)
                            && named_part(left, sx::FIELD_PROPERTY, None, source)
                                .is_some_and(|(_, name)| name == method)
                    })
            })?
            .child_by_field_name(sx::FIELD_RIGHT)
    }

    /// `_js_symbol_name_qn`: the definition a bare name denotes in the file.
    pub(super) fn symbol_named(self, name: &str) -> Option<String> {
        let (view, module_qn) = (self.view, self.module_qn());
        let Some(imported) = view.imported(module_qn, name) else {
            return Some(member_of(module_qn, name));
        };
        if !view.binds_whole_module(module_qn, name) {
            return self.reexported(imported, false);
        }
        Some(if is_named(imported, name) {
            imported.clone()
        } else {
            member_of(imported, name)
        })
    }

    /// `_js_factory_return_class`: the class a call to a function of the
    /// project hands back, worked out once a run.
    fn factory_class(self, function_qn: &str) -> Option<String> {
        remembered(&self.view.factories, function_qn.to_owned(), || {
            let found = self
                .function_definition(function_qn)
                .and_then(|(there, node)| there.function_class(node, function_qn));
            (!self.is_giving_up()).then_some(found)
        })
        .flatten()
    }

    /// The function a registered name is, read in its own file.
    pub(super) fn function_definition(
        self,
        function_qn: &str,
    ) -> Option<(Typer<'c, 't>, Node<'t>)> {
        if !self.view.is_registered(function_qn) {
            return None;
        }
        let (module_qn, name) = function_qn.rsplit_once(DOT)?;
        let there = self.in_module(module_qn)?;
        Some((there, there.file.first_function_named(name)?))
    }

    /// `_js_function_return_class`.
    fn function_class(self, function: Node<'t>, function_qn: &str) -> Option<String> {
        let is_opaque = kind_in(
            function,
            &[sx::GENERATOR_FUNCTION, sx::GENERATOR_FUNCTION_DECLARATION],
        ) || children(function)
            .iter()
            .any(|child| child.kind() == sx::ASYNC);
        if is_opaque {
            return None;
        }
        match self.directly_returned(function) {
            Direct::Decided(class) => class,
            Direct::Silent => self.registered_class(&analyzed(self, function, function_qn)?, false),
        }
    }

    fn directly_returned(self, function: Node<'t>) -> Direct {
        let mut classes = BTreeSet::new();
        let mut returns_other = false;
        for value in returned_values(function) {
            match value.kind() {
                sx::NULL | sx::UNDEFINED => {}
                sx::NEW_EXPRESSION => match self.returned_construction(value) {
                    Some(class) => {
                        classes.insert(class);
                    }
                    None => return Direct::Decided(None),
                },
                _ => returns_other = true,
            }
        }
        if classes.is_empty() {
            return Direct::Silent;
        }
        let only = classes.pop_first().filter(|_| classes.is_empty());
        Direct::Decided(only.filter(|_| !returns_other))
    }

    /// `_js_new_expr_class`.
    fn returned_construction(self, new: Node<'t>) -> Option<String> {
        let name = constructor_name(new, self.source())?;
        let is_hidden = new
            .child_by_field_name(sx::FIELD_CONSTRUCTOR)
            .filter(|constructor| constructor.kind() == sx::IDENTIFIER)
            .is_some_and(|constructor| self.is_hidden(constructor, &name));
        if is_hidden {
            return None;
        }
        self.instance_class(new, 0)
    }

    /// `_js_destructured_return_class`: `const { store } = open()`: what the
    /// objects `open` returns hold as `store`, when they agree.
    fn part_class(self, value: Node<'t>, name: &str, steps: usize) -> Option<String> {
        if steps > MAX_STEPS || value.kind() != sx::CALL_EXPRESSION {
            return None;
        }
        let callee = sx::FIELD_FUNCTION;
        let (callee, function) = named_part(value, callee, Some(sx::IDENTIFIER), self.source())?;
        if self.is_hidden(callee, &function) {
            return None;
        }
        let (there, function) = self.function_definition(&self.symbol_named(&function)?)?;
        let mut classes: BTreeSet<String> = own_nodes(function)
            .filter(|node| node.kind() == sx::RETURN_STATEMENT)
            .flat_map(named_children)
            .filter(|returned| returned.kind() == sx::OBJECT)
            .filter_map(|object| there.member_class(object, name, steps))
            .collect();
        classes.pop_first().filter(|_| classes.is_empty())
    }

    /// `_js_returned_object_property_class`.
    fn member_class(self, object: Node<'t>, name: &str, steps: usize) -> Option<String> {
        let source = self.source();
        for member in named_children(object) {
            match member.kind() {
                sx::PAIR => {
                    let kind = Some(sx::PROPERTY_IDENTIFIER);
                    let key = named_part(member, sx::FIELD_KEY, kind, source);
                    if key.is_some_and(|(_, key)| key == name) {
                        let value = member.child_by_field_name(sx::FIELD_VALUE)?;
                        return self.instance_class(value, steps + 1);
                    }
                }
                sx::SHORTHAND_PROPERTY_IDENTIFIER if text(member, source) == name => {
                    return self.named_value_class(member, steps + 1);
                }
                _ => {}
            }
        }
        None
    }
}

/// Whether the last part of a qualified name is the name.
fn is_named(qualified_name: &str, name: &str) -> bool {
    qualified_name
        .strip_suffix(name)
        .is_some_and(|holder| holder.ends_with(DOT))
}
