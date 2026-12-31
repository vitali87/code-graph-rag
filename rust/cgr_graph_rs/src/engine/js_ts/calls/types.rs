//! The types a JS/TS caller's variables have (`JsTypeInferenceEngine` in
//! `codebase_rag/parsers/js_ts/type_inference.py`): what each declarator's
//! annotation or value names, what a call to a function or a method of the
//! project evaluates to, and which class a name read somewhere is.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use tree_sitter::Node;

use super::file::{Arena, File, Source};
use super::nodes::{
    self, annotated_parameters, class_qn_path, constructor_name, constructor_of, declaring_block,
    enclosing_type, enclosing_value, exported_declaration, field_name, field_text,
    is_static_member, method_call, name_of, preorder, single_member, unparenthesized, CALLABLES,
    DOT,
};
use super::returns;
use super::scopes::{bound_by_callable, bound_by_scope, span_of};
use super::view::{method_parts, remembered, CallPlace, View};
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::js_ts::extract::{class_identity, kind_in, same};
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::Label;

/// The types of a caller's variables, by name.
pub type Types = HashMap<String, String>;

/// The generics whose argument a `for .. of` loop yields
/// (`cs.TS_ARRAY_GENERIC_NAMES`).
const ARRAY_GENERICS: [&str; 5] = [
    "Array",
    "ReadonlyArray",
    "Set",
    "Iterable",
    "IterableIterator",
];
/// What a container's type is written as around its element
/// (`cs.JS_LIST_TYPE_PREFIX`).
pub(super) const LIST_OPEN: &str = "list[";
const LIST_CLOSE: char = ']';
const PROMISE: &str = "Promise";
/// Between a duplicate's name and its line (`cs.DUP_QN_MARKER`).
const DUP_MARKER: char = '@';
/// What a `return this` hands back before the receiver is known: an
/// instance of its class, or the class itself (`cs.JS_RECEIVER_INSTANCE`,
/// `cs.JS_RECEIVER_CLASS`).
pub const RECEIVER_INSTANCE: &str = "this";
pub const RECEIVER_CLASS: &str = "typeof this";
/// A callable whose call evaluates to something else than it returns
/// (`cs.TS_CHAIN_OPAQUE_CALLABLE_KEYWORDS`).
pub const OPAQUE_KEYWORDS: [&str; 4] = [sx::ASYNC, sx::STAR, sx::GET, sx::SET];

/// `_container_element`: the element of a container's type.
pub fn container_element(written: Option<&str>) -> Option<&str> {
    written?
        .strip_prefix(LIST_OPEN)?
        .strip_suffix(LIST_CLOSE)
        .filter(|element| !element.is_empty())
}

/// `_element_marker`: a container's type; a nested container has no scalar
/// element to iterate to.
fn element_marker(element: Option<String>) -> Option<String> {
    element
        .filter(|element| !element.starts_with(LIST_OPEN))
        .map(|element| format!("{LIST_OPEN}{element}{LIST_CLOSE}"))
}

pub fn member_of(holder: &str, name: &str) -> String {
    format!("{holder}{DOT}{name}")
}

/// The other files one file's callers had opened, by module.
pub struct Files<'c, 't> {
    pub view: &'c View<'c>,
    sources: &'t Arena<Arc<Source>>,
    opened: &'c Arena<File<'t>>,
    by_module: RefCell<HashMap<String, Option<&'c File<'t>>>>,
    /// Whether a re-export lookup gave up at its bound, which costs the
    /// caller its types (`WalkBudgetExceeded`).
    gave_up: Cell<bool>,
}

impl<'c, 't> Files<'c, 't> {
    pub fn new(
        view: &'c View<'c>,
        sources: &'t Arena<Arc<Source>>,
        opened: &'c Arena<File<'t>>,
    ) -> Files<'c, 't> {
        Files {
            view,
            sources,
            opened,
            by_module: RefCell::default(),
            gave_up: Cell::new(false),
        }
    }
}

/// The type inference reading one file.
#[derive(Clone, Copy)]
pub struct Typer<'c, 't> {
    pub view: &'c View<'c>,
    files: &'c Files<'c, 't>,
    pub file: &'c File<'t>,
}

impl<'c, 't> Typer<'c, 't> {
    pub fn new(files: &'c Files<'c, 't>, file: &'c File<'t>) -> Typer<'c, 't> {
        Typer {
            view: files.view,
            files,
            file,
        }
    }

    /// The type inference reading the file of another module; None when the
    /// module is no JS/TS file of the run that can be read.
    pub fn in_module(self, module_qn: &str) -> Option<Typer<'c, 't>> {
        if module_qn == self.file.module_qn {
            return Some(self);
        }
        if let Some(opened) = self.files.by_module.borrow().get(module_qn) {
            return opened.map(|file| Typer { file, ..self });
        }
        let opened = self
            .view
            .js_ts_file(module_qn)
            .and_then(|(name, path, grammar)| {
                let source = self
                    .files
                    .sources
                    .keep(self.view.store.read(path, grammar)?);
                let file = File::new(source, path, name, grammar, false);
                Some(self.files.opened.keep(file))
            });
        self.files
            .by_module
            .borrow_mut()
            .insert(module_qn.to_owned(), opened);
        opened.map(|file| Typer { file, ..self })
    }

    /// Whether a lookup gave up since this was last asked.
    pub fn gave_up(self) -> bool {
        self.files.gave_up.take()
    }

    pub fn source(&self) -> &'t [u8] {
        self.file.source
    }

    pub fn module_qn(&self) -> &'c str {
        &self.file.module_qn
    }

    /// `build_local_variable_type_map`: the types of the variables declared
    /// in a callable, the functions in it included.
    pub fn variable_types(self, caller: Node<'t>) -> Types {
        // Seeded first so a declarator that rebinds the name wins.
        let mut types = self.parameter_types(caller);
        for node in preorder(caller) {
            if node.kind() == sx::VARIABLE_DECLARATOR {
                self.record_declarator(node, &mut types);
            }
        }
        // After the declarators, so a loop over a typed variable reads the
        // container it holds.
        for node in preorder(caller) {
            if node.kind() == sx::FOR_IN_STATEMENT {
                self.seed_loop(node, &mut types);
            }
        }
        types
    }

    /// `_parameter_types`: the interface or the container each annotated
    /// parameter of a callable is.
    pub fn parameter_types(self, callable: Node<'t>) -> Types {
        let source = self.source();
        let Some(parameters) = callable.child_by_field_name(sx::FIELD_PARAMETERS) else {
            return Types::new();
        };
        let mut types: Types = annotated_parameters(parameters, source)
            .into_iter()
            .filter_map(|(name, written)| {
                Some((name, self.nearest_interface(parameters, &written)?))
            })
            .collect();
        for parameter in named_children(parameters) {
            let pattern = parameter
                .child_by_field_name(sx::FIELD_PATTERN)
                .filter(|pattern| pattern.kind() == sx::IDENTIFIER);
            let annotation = parameter.child_by_field_name(sx::FIELD_TYPE);
            let (Some(pattern), Some(annotation)) = (pattern, annotation) else {
                continue;
            };
            let container = self
                .annotation_type(annotation)
                .filter(|written| container_element(Some(written)).is_some());
            if let (Some(name), Some(container)) = (name_of(pattern, source), container) {
                types.insert(name, container);
            }
        }
        types
    }

    /// `_record_declarator`.
    pub fn record_declarator(self, declarator: Node<'t>, types: &mut Types) {
        let Some(name) = field_name(declarator, sx::FIELD_NAME, self.source()) else {
            return;
        };
        if let Some(found) = self.declarator_type(declarator) {
            types.insert(name, found);
        }
    }

    /// `_declarator_type`: a construction is what the variable holds; else
    /// the annotation is its word; else what the value tells.
    pub fn declarator_type(self, declarator: Node<'t>) -> Option<String> {
        let value = declarator.child_by_field_name(sx::FIELD_VALUE);
        let constructed = value
            .filter(|value| value.kind() == sx::NEW_EXPRESSION)
            .and_then(|value| self.value_type(value));
        constructed
            .or_else(|| {
                let annotation = declarator.child_by_field_name(sx::FIELD_TYPE)?;
                self.annotation_type(annotation)
            })
            .or_else(|| self.value_type(value?))
    }

    /// `_annotation_type`.
    pub fn annotation_type(self, annotation: Node<'t>) -> Option<String> {
        self.written_type(annotation.named_child(0)?)
    }

    /// `_type_from_type_node`: a class's name, or a container of one. A
    /// container of containers has no scalar element to iterate to.
    fn written_type(self, written: Node<'t>) -> Option<String> {
        let mut written = written;
        let mut is_element = false;
        let found = loop {
            match written.kind() {
                sx::UNION_TYPE => written = single_member(written, self.source())?,
                sx::ARRAY_TYPE | sx::GENERIC_TYPE if is_element => return None,
                sx::ARRAY_TYPE => {
                    is_element = true;
                    written = written.named_child(0)?;
                }
                sx::GENERIC_TYPE => {
                    is_element = true;
                    written = self.array_argument(written)?;
                }
                sx::TYPE_IDENTIFIER => {
                    let name = name_of(written, self.source())?;
                    break self.scoped_class(written, &name).unwrap_or(name);
                }
                sx::NESTED_TYPE_IDENTIFIER => break text(written, self.source()),
                _ => return None,
            }
        };
        if is_element {
            element_marker(Some(found))
        } else {
            Some(found)
        }
    }

    /// `_generic_type`: the element `Array<User>` and its like carry, but for
    /// a type of the name that the file declares or imports.
    fn array_argument(self, written: Node<'t>) -> Option<Node<'t>> {
        let name_node = written.child_by_field_name(sx::FIELD_NAME)?;
        let name = text(name_node, self.source());
        if !ARRAY_GENERICS.contains(&name.as_str())
            || self.view.imported(self.module_qn(), &name).is_some()
            || self.file.declares_type(&name)
        {
            return None;
        }
        let arguments = named_children(written)
            .into_iter()
            .find(|child| !same(*child, name_node))?;
        if arguments.named_child_count() != 1 {
            return None;
        }
        arguments.named_child(0)
    }

    /// `_seed_one_for_of`: the element a loop's variable holds. The map is
    /// the function's while the loop's variable is the loop's: a name typed
    /// otherwise outside the loop is typed neither way.
    fn seed_loop(self, node: Node<'t>, types: &mut Types) {
        let Some((name, right)) = self.loop_binding(node) else {
            return;
        };
        let element = self.element_type(right, types);
        if types
            .get(&name)
            .is_some_and(|held| Some(held) != element.as_ref())
        {
            types.remove(&name);
        } else if let Some(element) = element.filter(|element| !element.is_empty()) {
            types.insert(name, element);
        }
    }

    /// `_for_of_binding`: `for (x of xs)`'s variable, and what it walks.
    pub fn loop_binding(self, node: Node<'t>) -> Option<(String, Node<'t>)> {
        let operator = field_text(node, sx::FIELD_OPERATOR, self.source())?;
        let left = node.child_by_field_name(sx::FIELD_LEFT)?;
        let right = node.child_by_field_name(sx::FIELD_RIGHT)?;
        if operator != sx::OF || left.kind() != sx::IDENTIFIER {
            return None;
        }
        Some((name_of(left, self.source())?, right))
    }

    /// `_for_of_element_type`.
    pub fn element_type(self, right: Node<'t>, types: &Types) -> Option<String> {
        match right.kind() {
            sx::IDENTIFIER => {
                let held = types.get(&text(right, self.source()));
                container_element(held.map(String::as_str)).map(str::to_owned)
            }
            sx::CALL_EXPRESSION => {
                container_element(self.call_type(right).as_deref()).map(str::to_owned)
            }
            sx::ARRAY => self.literal_element(right),
            _ => None,
        }
    }

    /// `_array_literal_element_type`: the one class every element of an
    /// array literal constructs.
    fn literal_element(self, array: Node<'t>) -> Option<String> {
        let mut element: Option<String> = None;
        for child in named_children(array) {
            let class = constructor_name(child, self.source())?;
            if bound_by_scope(self.file, child, &class, None) {
                return None;
            }
            let found = self.class_named(&class).unwrap_or(class);
            if element.as_ref().is_some_and(|held| *held != found) {
                return None;
            }
            element = Some(found);
        }
        element
    }

    /// `_call_return_type`: what a call to a free function of the file or
    /// to a class's method returns.
    pub fn call_type(self, call: Node<'t>) -> Option<String> {
        let callee = call.child_by_field_name(sx::FIELD_FUNCTION)?;
        match callee.kind() {
            sx::IDENTIFIER => {
                let name = name_of(callee, self.source())?;
                let function = self.file.function_named(&name)?;
                self.returned_type(function, &member_of(self.module_qn(), &name))
            }
            sx::MEMBER_EXPRESSION => self.method_return_type(&method_call(callee, self.source())?),
            _ => None,
        }
    }

    /// A callable's declared return type, else the one class its returns
    /// tell.
    fn returned_type(self, callable: Node<'t>, qualified_name: &str) -> Option<String> {
        callable
            .child_by_field_name(sx::FIELD_RETURN_TYPE)
            .and_then(|annotation| self.annotation_type(annotation))
            .filter(|declared| !declared.is_empty())
            .or_else(|| returns::analyzed(self, callable, qualified_name))
    }

    /// `_infer_js_variable_type_from_value`.
    pub fn value_type(self, value: Node<'t>) -> Option<String> {
        if let Some(known) = self.compiler_type(value) {
            return Some(known);
        }
        match value.kind() {
            sx::ARRAY => element_marker(self.literal_element(value)),
            sx::NEW_EXPRESSION => {
                let Some(class) = constructor_name(value, self.source()) else {
                    return self.namespace_class(value);
                };
                if bound_by_callable(self.file, value, &class, None) {
                    return None;
                }
                Some(self.class_named(&class).unwrap_or(class))
            }
            sx::CALL_EXPRESSION => {
                let callee = value.child_by_field_name(sx::FIELD_FUNCTION)?;
                match callee.kind() {
                    sx::MEMBER_EXPRESSION => {
                        self.method_return_type(&method_call(callee, self.source())?)
                    }
                    // A bare factory's call is typed by its own name.
                    sx::IDENTIFIER => name_of(callee, self.source()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `TsBindings.expression_type`.
    fn compiler_type(self, value: Node<'t>) -> Option<String> {
        if self.view.facts.expression_types.is_empty() {
            return None;
        }
        let start = value.start_position();
        let place = (self.file.path.clone(), start.row + 1, start.column);
        self.view.facts.expression_types.get(&place).cloned()
    }

    /// `TsBindings.call`: the definition the compiler says a call reaches,
    /// None within for one outside the project; None where it says nothing.
    pub(super) fn compiler_call(self, call: Node<'t>) -> Option<&'c Option<(Label, String)>> {
        let calls = &self.view.facts.calls;
        (!calls.is_empty())
            .then(|| calls.get(&self.called_at(call)))
            .flatten()
    }

    /// `TsBindings.member_functions`: the functions the compiler saw the
    /// member a call reads hold.
    pub(super) fn compiler_members(self, call: Node<'t>) -> &'c [(Label, String)] {
        let members = &self.view.facts.members;
        let held = (!members.is_empty())
            .then(|| members.get(&self.called_at(call)))
            .flatten();
        held.map_or(&[], Vec::as_slice)
    }

    /// `_token`: where the name of what a call calls stands, and the name.
    fn called_at(self, call: Node<'t>) -> CallPlace {
        let field = match call.kind() {
            sx::NEW_EXPRESSION => sx::FIELD_CONSTRUCTOR,
            _ => sx::FIELD_FUNCTION,
        };
        let callee = call.child_by_field_name(field).unwrap_or(call);
        let callee = unparenthesized(Some(callee)).unwrap_or(callee);
        let named = match callee.kind() {
            sx::MEMBER_EXPRESSION => callee.child_by_field_name(sx::FIELD_PROPERTY),
            sx::SUBSCRIPT_EXPRESSION => callee.child_by_field_name(sx::FIELD_INDEX),
            _ => None,
        };
        let name = named.unwrap_or(callee);
        let start = name.start_position();
        (
            self.file.path.clone(),
            start.row + 1,
            start.column,
            text(name, self.source()),
        )
    }

    /// `_namespace_constructor_type`: `new ns.Box()`'s class, when `ns` is
    /// the whole of a module that exports `Box`.
    fn namespace_class(self, value: Node<'t>) -> Option<String> {
        let constructor =
            constructor_of(value).filter(|node| node.kind() == sx::MEMBER_EXPRESSION)?;
        let part = |field: &str, kind: &str| {
            constructor
                .child_by_field_name(field)
                .filter(|part| part.kind() == kind)
                .and_then(|part| name_of(part, self.source()))
        };
        let namespace = part(sx::FIELD_OBJECT, sx::IDENTIFIER)?;
        let name = part(sx::FIELD_PROPERTY, sx::PROPERTY_IDENTIFIER)?;
        let view = self.view;
        if !view.binds_whole_module(self.module_qn(), &namespace) {
            return None;
        }
        let target = view
            .imported(self.module_qn(), &namespace)
            .filter(|target| !target.is_empty())?;
        let import_start = view.import_start(self.module_qn(), &namespace);
        if bound_by_scope(self.file, value, &namespace, import_start) {
            return None;
        }
        let candidate = member_of(target, &name);
        let found = self.followed(&candidate, false, true)?;
        let exported = view.label(&found) == Some(Label::Class)
            && !view.is_private(&found)
            && (found != candidate || view.exports_as(target, &name, &found));
        exported.then_some(found)
    }

    /// `follow_js_reexports`; None when the lookup gave up, which costs the
    /// caller its types.
    pub fn followed(self, qualified_name: &str, member: bool, exported: bool) -> Option<String> {
        self.noted(self.view.followed(qualified_name, member, exported))
    }

    /// What a lookup found, None noted as one that gave up.
    pub fn noted<T>(self, found: Option<T>) -> Option<T> {
        if found.is_none() {
            self.files.gave_up.set(true);
        }
        found
    }

    /// Whether a lookup has given up since `gave_up` was last asked.
    pub fn is_giving_up(self) -> bool {
        self.files.gave_up.get()
    }

    /// `module_variable_types`: the types of a module's own variables.
    pub fn module_types(self, module_qn: &str) -> Arc<Types> {
        remembered(&self.view.module_types, module_qn.to_owned(), || {
            let types = self.in_module(module_qn).map(|there| {
                let root = there.file.root;
                there
                    .own_scopes(root)
                    .get(&span_of(root))
                    .into_iter()
                    .flatten()
                    .filter_map(|(name, held)| Some((name.clone(), held.clone()?)))
                    .collect()
            });
            (!self.is_giving_up()).then(|| Arc::new(types.unwrap_or_default()))
        })
        .unwrap_or_default()
    }

    /// `_find_method_ast_node`: a method's node, and the reading of the file
    /// that declares its class.
    pub fn method_node(self, method_qn: &str) -> Option<(Typer<'c, 't>, Node<'t>)> {
        let (module_qn, class, method) = method_parts(method_qn)?;
        let there = self.in_module(module_qn)?;
        let node = nodes::method_of_class(there.file.root, class, method, there.source())?;
        Some((there, node))
    }

    /// `_infer_js_method_return_type`: what `Class.method()` returns, read
    /// in the file that declares the class.
    pub fn method_return_type(self, called: &str) -> Option<String> {
        let (class, method) = called.split_once(DOT)?;
        if method.contains(DOT) {
            return None;
        }
        let class_qn = self.class_named(class).filter(|class| !class.is_empty())?;
        let method_qn = member_of(&class_qn, method);
        let found = self
            .view
            .method_return(&method_qn, || {
                let found = self
                    .method_node(&method_qn)
                    .and_then(|(there, node)| there.returned_type(node, &method_qn));
                (!self.files.gave_up.get()).then_some(found)
            })
            .filter(|found| !found.is_empty())?;
        let declaring = self.view.module_of(&class_qn).unwrap_or(self.module_qn());
        if declaring == self.module_qn() {
            return Some(found);
        }
        self.qualified_return(found, declaring)
    }

    /// `_qualify_cross_module_return`: a plain name another module returned
    /// is a definition of that module, or nothing here.
    fn qualified_return(self, found: String, declaring: &str) -> Option<String> {
        let element = container_element(Some(&found));
        let named = element.unwrap_or(&found);
        if named.contains(DOT) {
            return Some(found);
        }
        let candidate = member_of(declaring, named);
        if !self.view.is_registered(&candidate) {
            return None;
        }
        if element.is_some() {
            return element_marker(Some(candidate));
        }
        Some(candidate)
    }

    /// `_resolve_js_class_name`: the module's own class of the name, or what
    /// it imports as the name.
    pub fn class_named(self, name: &str) -> Option<String> {
        let (view, module_qn) = (self.view, self.module_qn());
        let is_class = |qualified_name: &str| view.label(qualified_name) == Some(Label::Class);
        if let Some(imported) = view.imported(module_qn, name) {
            let inner = member_of(imported, name);
            if is_class(&inner) {
                return Some(inner);
            }
            if view.binds_whole_module(module_qn, name) {
                return Some(imported.clone());
            }
            return self.followed(imported, view.is_member_import(module_qn, name), false);
        }
        Some(member_of(module_qn, name)).filter(|own| is_class(own))
    }

    /// `_first_party_interface_qn`: the interface or object type of the
    /// name the module imports, by its symbol or its module, or declares.
    fn interface_named(self, name: &str) -> Option<String> {
        let imported = self
            .view
            .imported(self.module_qn(), name)
            .filter(|imported| !imported.is_empty());
        let found = imported.and_then(|imported| {
            [imported.clone(), member_of(imported, name)]
                .into_iter()
                .find(|found| self.view.owns_signatures(found))
        });
        found.or_else(|| {
            Some(member_of(self.module_qn(), name)).filter(|own| self.view.owns_signatures(own))
        })
    }

    /// `_nearest_interface_qn`: the interface or object type a name read at
    /// `site` is, the one an enclosing function declares before the
    /// module's. A type parameter of the name is none.
    fn nearest_interface(self, site: Node<'t>, name: &str) -> Option<String> {
        let Some(declaration) = enclosing_type(self.file, site, name) else {
            return self.interface_named(name);
        };
        if !kind_in(
            declaration,
            &[sx::INTERFACE_DECLARATION, sx::TYPE_ALIAS_DECLARATION],
        ) {
            return None;
        }
        let natural = class_identity(
            declaration,
            self.source(),
            self.module_qn(),
            self.file.ancestry(),
        )?
        .qualified_name;
        // Two functions of a file can each declare a type of one name.
        let line = declaration.start_position().row + 1;
        let variant = format!("{natural}{DUP_MARKER}{line}");
        let held = if self.view.is_registered(&variant) {
            variant
        } else {
            natural
        };
        Some(held).filter(|held| self.view.owns_signatures(held))
    }

    /// `_scoped_class`: the class a name read as a type at `site` is,
    /// innermost scope first. A nearer binding that is no class answers
    /// nothing.
    pub fn scoped_class(self, site: Node<'t>, name: &str) -> Option<String> {
        match enclosing_type(self.file, site, name) {
            Some(declaration) => self.declared_class(declaration),
            None => self
                .interface_named(name)
                .or_else(|| self.class_named(name))
                .filter(|found| !found.is_empty()),
        }
    }

    /// `_declared_class_qn`.
    pub fn declared_class(self, declaration: Node<'t>) -> Option<String> {
        let path = class_qn_path(self.file, declaration).filter(|path| !path.is_empty())?;
        Some(member_of(self.module_qn(), &path.join(".")))
    }

    /// `_constructed_class`: what a `new` constructs.
    pub fn constructed_class(self, value: Node<'t>) -> Option<String> {
        let named = value
            .child_by_field_name(sx::FIELD_CONSTRUCTOR)
            .filter(|constructor| constructor.kind() == sx::IDENTIFIER)
            .and_then(|constructor| Some((constructor, name_of(constructor, self.source())?)));
        match named {
            Some((constructor, name)) => self.value_class(constructor, &name),
            None => self.value_type(value),
        }
    }

    /// `_value_class`: the class a name read as a value at `site` holds. A
    /// parameter, a hoisted `var`, a loop's or a catch's variable between
    /// the read and the nearest declaration is nearer still, and no class.
    pub fn value_class(self, site: Node<'t>, name: &str) -> Option<String> {
        let declaration = enclosing_value(self.file, site, name);
        let limit = declaration.and_then(|found| declaring_block(self.file, found));
        if bound_by_callable(self.file, site, name, limit) {
            return None;
        }
        match declaration {
            Some(declaration) => self.declared_class(declaration),
            None => self.class_named(name),
        }
    }

    /// `js_callable_return_type`: the class a call to a function or method
    /// of the project evaluates to, read in its own file. `is_static`: the
    /// call reaches the class's static member of the name.
    pub fn callable_result(
        self,
        qualified_name: &str,
        is_static: bool,
        awaited: bool,
    ) -> Option<String> {
        let label = self.view.label(qualified_name)?;
        if !matches!(label, Label::Method | Label::Function) {
            return None;
        }
        let asked = (qualified_name.to_owned(), is_static, awaited);
        self.view.result(asked, || {
            let found = self.read_result(qualified_name, label, is_static, awaited);
            (!self.files.gave_up.get()).then_some(found)
        })
    }

    fn read_result(
        self,
        qualified_name: &str,
        label: Label,
        is_static: bool,
        awaited: bool,
    ) -> Option<String> {
        let (module_qn, path) = self.view.path_below(qualified_name)?;
        // A method's path holds its class; a function is read at module level.
        if (label == Label::Function) != (path.len() == 1) {
            return None;
        }
        let there = self.in_module(module_qn)?;
        let (name, class) = path.split_last()?;
        let callable = if class.is_empty() {
            there.file.function_named(name)
        } else {
            nodes::class_body_at(there.file.root, class, there.source())
                .and_then(|body| nodes::method_in_body(body, name, is_static, there.source()))
        };
        there.chain_type(callable?, awaited)
    }

    /// `_chain_return_type`: the class a call to `callable` evaluates to: its
    /// overloads' one declared return, else its own, else the one class
    /// every return hands back.
    pub fn chain_type(self, callable: Node<'t>, awaited: bool) -> Option<String> {
        let opaque = children(callable).into_iter().any(|child| {
            kind_in(child, &OPAQUE_KEYWORDS) && !(awaited && child.kind() == sx::ASYNC)
        });
        if opaque {
            return None;
        }
        let this_value = self.this_value(callable);
        let declared = |signature: Node<'t>| -> Option<Node<'t>> {
            signature.child_by_field_name(sx::FIELD_RETURN_TYPE)
        };
        let signatures = self.overloads(callable);
        if !signatures.is_empty() {
            let answers: BTreeSet<Option<String>> = signatures
                .into_iter()
                .map(|signature| self.chain_annotation(declared(signature)?, this_value, awaited))
                .collect();
            return only(answers);
        }
        if let Some(annotation) = declared(callable) {
            return self.chain_annotation(annotation, this_value, awaited);
        }
        self.evident_class(callable, this_value)
    }

    /// `_this_value_of`: what `return this` hands back from a class's
    /// member; nothing from any other callable.
    fn this_value(self, callable: Node<'t>) -> Option<&'static str> {
        let in_class = callable.kind() == sx::METHOD_DEFINITION
            && self
                .file
                .parent(callable)
                .is_some_and(|parent| parent.kind() == sx::CLASS_BODY);
        in_class.then(|| {
            if is_static_member(callable) {
                RECEIVER_CLASS
            } else {
                RECEIVER_INSTANCE
            }
        })
    }

    /// `_overload_signatures`: the signatures written for an implementation
    /// beside it, of its staticness.
    fn overloads(self, callable: Node<'t>) -> Vec<Node<'t>> {
        let signature = match callable.kind() {
            sx::METHOD_DEFINITION => sx::METHOD_SIGNATURE,
            sx::FUNCTION_DECLARATION => sx::FUNCTION_SIGNATURE,
            _ => return Vec::new(),
        };
        let mut scope = self.file.parent(callable);
        if let Some(export) = scope.filter(|scope| scope.kind() == sx::EXPORT_STATEMENT) {
            scope = self.file.parent(export);
        }
        let name = field_name(callable, sx::FIELD_NAME, self.source());
        let (Some(name), Some(scope)) = (name, scope) else {
            return Vec::new();
        };
        let is_static = is_static_member(callable);
        named_children(scope)
            .into_iter()
            .map(exported_declaration)
            .filter(|member| {
                member.kind() == signature
                    && field_text(*member, sx::FIELD_NAME, self.source()).as_ref() == Some(&name)
                    && is_static_member(*member) == is_static
            })
            .collect()
    }

    /// `_declared_chain_type`.
    fn chain_annotation(
        self,
        annotation: Node<'t>,
        this_value: Option<&str>,
        awaited: bool,
    ) -> Option<String> {
        self.chain_written(annotation.named_child(0)?, this_value, awaited)
    }

    /// `_chain_type_of`: the one class a declared return names.
    fn chain_written(
        self,
        declared: Node<'t>,
        this_value: Option<&str>,
        awaited: bool,
    ) -> Option<String> {
        let mut declared = declared;
        loop {
            if declared.kind() == sx::THIS_TYPE {
                // The `this` type names an instance; no static has one.
                return this_value
                    .filter(|this| *this == RECEIVER_INSTANCE)
                    .map(str::to_owned);
            }
            if declared.kind() == sx::UNION_TYPE {
                declared = single_member(declared, self.source())?;
                continue;
            }
            let is_generic = declared.kind() == sx::GENERIC_TYPE;
            let name_node = if is_generic {
                declared.child_by_field_name(sx::FIELD_NAME)
            } else {
                Some(declared)
            };
            let Some(name_node) = name_node.filter(|name| name.kind() == sx::TYPE_IDENTIFIER)
            else {
                return self.written_type(declared);
            };
            let name = text(name_node, self.source());
            if awaited && is_generic && self.is_builtin_promise(name_node, &name) {
                let arguments = declared
                    .child_by_field_name(sx::FIELD_TYPE_ARGUMENTS)
                    .filter(|arguments| arguments.named_child_count() == 1)?;
                declared = arguments.named_child(0)?;
                continue;
            }
            if name.is_empty() || ARRAY_GENERICS.contains(&name.as_str()) {
                return None;
            }
            return self.scoped_class(name_node, &name);
        }
    }

    /// `_is_builtin_promise`.
    fn is_builtin_promise(self, name_node: Node<'t>, name: &str) -> bool {
        name == PROMISE
            && enclosing_type(self.file, name_node, name).is_none()
            && self.class_named(name).is_none_or(|found| found.is_empty())
    }

    /// `_evident_return_class`: `this`, or the one class every return
    /// constructs.
    fn evident_class(self, callable: Node<'t>, this_value: Option<&str>) -> Option<String> {
        let values: Vec<Node<'t>> = self
            .own_return_values(callable)
            .into_iter()
            .collect::<Option<_>>()?;
        if values.is_empty() {
            return None;
        }
        if values.iter().all(|value| value.kind() == sx::THIS) {
            return this_value.map(str::to_owned);
        }
        only(
            values
                .into_iter()
                .map(|value| {
                    (value.kind() == sx::NEW_EXPRESSION)
                        .then(|| self.constructed_class(value))
                        .flatten()
                })
                .collect(),
        )
    }

    /// `_own_return_values`: what each of the callable's own returns hands
    /// back, None for a bare `return;`.
    pub(super) fn own_return_values(self, callable: Node<'t>) -> Vec<Option<Node<'t>>> {
        let Some(body) = callable.child_by_field_name(sx::FIELD_BODY) else {
            return Vec::new();
        };
        if body.kind() != sx::STATEMENT_BLOCK {
            return vec![unparenthesized(Some(body))];
        }
        preorder(body)
            .filter(|node| node.kind() == sx::RETURN_STATEMENT)
            .filter(|node| {
                self.returns_from(*node)
                    .is_some_and(|owner| same(owner, callable))
            })
            .map(|node| unparenthesized(node.named_child(0)))
            .collect()
    }

    /// `_js_owning_callable`: the callable a return returns from.
    pub fn returns_from(self, node: Node<'t>) -> Option<Node<'t>> {
        let mut current = self.file.parent(node);
        while let Some(here) = current.filter(|here| !kind_in(*here, &CALLABLES)) {
            current = self.file.parent(here);
        }
        current
    }
}

/// The one answer all agree on, None among them.
fn only(answers: BTreeSet<Option<String>>) -> Option<String> {
    let mut answers = answers.into_iter();
    let first = answers.next()?;
    answers.next().is_none().then_some(first).flatten()
}
