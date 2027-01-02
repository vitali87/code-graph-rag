//! A Go call's name resolved to a definition, as `CallResolver` resolves
//! one for a Go caller (`resolve_function_call` and the stages it runs, the
//! Go functions it keeps, and the type inference engine's string helpers).
//! Only the branches a Go call reaches are ported; each keeps Python's
//! order, its per-module memo and its verdict (`last_resolution`).

use std::collections::{HashMap, HashSet, VecDeque};

use super::infer::{get, UNTYPED};
use super::view::{
    container_of_or_empty, file_stem, folder, is_identifier, last, natural, Named, View, DOT,
    TEST_SUFFIX,
};
use crate::engine::go::builds::{all_of, holds_wherever, possible, Expr};
use crate::engine::go::index::MethodSpec;
use crate::engine::go::interfaces::compatible;
use crate::engine::merge::Label;

/// A resolved callee: its label and qualified name.
pub type Callee = (Label, String);
/// A caller's local variable types, in Python's dict order.
pub type Locals = Vec<(String, String)>;

/// `cs.EdgeResolution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Exact,
    Heuristic(&'static str),
    ByName(usize),
    Overload,
}

pub const EXACT: &str = "exact";
pub const HEURISTIC: &str = "heuristic";
pub const OVERLOAD: &str = "overload";

impl Resolution {
    pub fn name(self) -> &'static str {
        match self {
            Resolution::Exact => EXACT,
            Resolution::Heuristic(_) | Resolution::ByName(_) => HEURISTIC,
            Resolution::Overload => OVERLOAD,
        }
    }
}

const IIFE_PREFIXES: [&str; 3] = ["iife_func_", "iife_arrow_", "iife_direct_"];
const SUPER: &str = "super";
const SELF: &str = "self";
const PROTOCOL: &str = "Protocol";
const PAREN_OPEN: char = '(';
const PAREN_CLOSE: char = ')';
const UNION: char = '|';
const NONE: &str = "None";
/// A type no definition of the project is.
pub(super) const EXTERNAL_RESULT: &str = "<external>";
const GLOB_ALL: &str = "*";
const BUILTIN_PREFIX: &str = "builtin";
const PROTOTYPE: &str = ".prototype.";
/// `cs.JS_BUILTIN_TYPES`: a receiver typed by one of these names binds the
/// builtin's method, whatever the language (`_try_resolve_via_local_type`).
const JS_BUILTIN_TYPES: [&str; 12] = [
    "Array", "Object", "String", "Number", "Date", "RegExp", "Function", "Map", "Set", "Promise",
    "Error", "Boolean",
];
const TYPE_LABELS: [Label; 3] = [Label::Class, Label::Type, Label::Interface];

/// Each (module, name) a nearest definition was chosen for, once per choice:
/// the test holding a file to one choice counts its own among the others'.
#[cfg(test)]
pub(super) static NAMES_CHOSEN: std::sync::Mutex<Vec<(String, String)>> =
    std::sync::Mutex::new(Vec::new());

pub struct Resolver<'v, 'a> {
    pub view: &'v View<'a>,
    pub last_resolution: Resolution,
    /// `_simple_resolution_cache` and its labels, for the file's module.
    cache: HashMap<String, (Option<Callee>, Resolution)>,
    /// The same memo for what the I/O group's flow walk asks (`for_flow`).
    flow_cache: HashMap<String, (Option<Callee>, Resolution)>,
    /// The nearest definition of each name a call asked for by name alone,
    /// selectors' apart from bare names' (`via_trie`): of the file's module,
    /// whatever the caller and its locals.
    nearest: [HashMap<String, Option<(&'a str, usize)>>; 2],
    /// `go_local_scopes`: each caller's local names and their spans.
    pub local_scopes: HashMap<String, HashMap<String, Vec<(usize, usize)>>>,
}

/// (package, name) -> (declaring file, first result) for every variant.
pub type FreeFunctions = HashMap<(String, String), Vec<(String, String)>>;

impl<'v, 'a> Resolver<'v, 'a> {
    pub fn new(view: &'v View<'a>) -> Resolver<'v, 'a> {
        Resolver {
            view,
            last_resolution: Resolution::Exact,
            cache: HashMap::new(),
            flow_cache: HashMap::new(),
            nearest: Default::default(),
            local_scopes: HashMap::new(),
        }
    }

    /// A new file starts with no memo: its key holds the module.
    pub fn start_file(&mut self) {
        self.cache.clear();
        self.flow_cache.clear();
        self.nearest.iter_mut().for_each(HashMap::clear);
    }

    /// `resolve` as the I/O group's flow walk asks it of a call
    /// (`FlowProcessor._resolve`), with its verdict, against a memo of its
    /// own: Python's flow resolves only the calls its taint reaches, so
    /// sharing the call pass's memo here would change what the call pass
    /// answers from it.
    pub fn for_flow(
        &mut self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        class_context: Option<&str>,
        caller_qn: Option<&str>,
    ) -> (Option<Callee>, Resolution) {
        let saved = self.last_resolution;
        std::mem::swap(&mut self.cache, &mut self.flow_cache);
        let found = self.resolve(call_name, module_qn, locals, class_context, caller_qn, None);
        std::mem::swap(&mut self.cache, &mut self.flow_cache);
        let verdict = std::mem::replace(&mut self.last_resolution, saved);
        (found, verdict)
    }

    fn registered(&self, qn: &str) -> Option<Callee> {
        self.view.label(qn).map(|label| (label, qn.to_owned()))
    }

    fn imports(&self, module_qn: &str) -> Option<&'a HashMap<String, String>> {
        self.view.imports.get(module_qn)
    }

    // `resolve_function_call`.

    pub fn resolve(
        &mut self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        class_context: Option<&str>,
        caller_qn: Option<&str>,
        call_point: Option<usize>,
    ) -> Option<Callee> {
        self.last_resolution = Resolution::Exact;
        let found = self.resolve_inner(
            call_name,
            module_qn,
            locals,
            class_context,
            caller_qn,
            call_point,
        );
        let found = self.redirect_protocol_method(found);
        self.reject_class_via_value_receiver(found, call_name, module_qn, class_context, locals)
    }

    fn resolve_inner(
        &mut self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        class_context: Option<&str>,
        caller_qn: Option<&str>,
        call_point: Option<usize>,
    ) -> Option<Callee> {
        // `_resolve_caller_scope`.
        if let Some(found) = self.enclosing_scope(call_name, caller_qn, module_qn) {
            return Some(found);
        }
        if self.local_in_scope(call_name, caller_qn, call_point)
            || self.calls_field(call_name, module_qn, locals)
        {
            return None;
        }
        let cacheable = locals.is_none_or(Vec::is_empty);
        if cacheable {
            if let Some((found, resolution)) = self.cache.get(call_name) {
                self.last_resolution = *resolution;
                return found.clone();
            }
        }
        // `_resolve_structural_call`.
        if let Some(found) = self.iife(call_name, module_qn) {
            return Some(found);
        }
        if is_super_call(call_name) {
            return None;
        }
        if call_name.contains(DOT) && is_method_chain(call_name) {
            return self.chained_call(
                call_name,
                module_qn,
                locals,
                class_context,
                caller_qn,
                call_point,
            );
        }
        // `_resolve_imported_or_module_member`.
        if let Some(found) = self.via_imports(call_name, module_qn, locals) {
            self.remember(cacheable, call_name, Some(found.clone()));
            return Some(found);
        }
        if let Some(found) = self.same_module(call_name, module_qn) {
            self.remember(cacheable, call_name, Some(found.clone()));
            return Some(found);
        }
        if !call_name.contains(DOT) {
            let found = self
                .go_same_package(call_name, module_qn)
                .or_else(|| self.go_dot_function(call_name, module_qn));
            if let Some(found) = found {
                self.remember(cacheable, call_name, Some(found.clone()));
                return Some(found);
            }
        }
        if let Some(class_qn) = class_context {
            if let Some(found) = self.self_sibling_method(call_name, class_qn) {
                return Some(found);
            }
        }
        if let Some(found) = self.package_var_call(call_name, module_qn) {
            self.remember(cacheable, call_name, Some(found.clone()));
            return Some(found);
        }
        // `_resolve_external_target`.
        if (!call_name.contains(DOT) && self.is_external_import(call_name, module_qn))
            || self.is_external_path_import(call_name, module_qn)
            || self.receiver_type_is_external(call_name, module_qn, locals)
        {
            self.remember(cacheable, call_name, None);
            return None;
        }
        let found = self.via_trie(call_name, module_qn, locals, false);
        self.remember(cacheable, call_name, found.clone());
        found
    }

    fn remember(&mut self, cacheable: bool, call_name: &str, found: Option<Callee>) {
        if cacheable {
            self.cache
                .insert(call_name.to_owned(), (found, self.last_resolution));
        }
    }

    /// `_redirect_protocol_method`.
    fn redirect_protocol_method(&mut self, found: Option<Callee>) -> Option<Callee> {
        let (label, qn) = found?;
        let Some(dot) = qn.rfind(DOT) else {
            return Some((label, qn));
        };
        let (class_qn, method_name) = (&qn[..dot], &qn[dot + 1..]);
        let Some(impl_qn) = self.view.protocol_impls().get(class_qn) else {
            return Some((label, qn));
        };
        let redirected = format!("{impl_qn}{DOT}{method_name}");
        match self.view.label(&redirected) {
            Some(redirected_label) => Some((redirected_label, redirected)),
            None => Some((label, qn)),
        }
    }

    /// `_reject_class_via_value_receiver`.
    fn reject_class_via_value_receiver(
        &self,
        found: Option<Callee>,
        call_name: &str,
        module_qn: &str,
        class_context: Option<&str>,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        let found = found?;
        if found.0 != Label::Class || !call_name.contains(DOT) {
            return Some(found);
        }
        let receiver = &call_name[..call_name.rfind(DOT).unwrap_or(0)];
        if receiver.contains("::") {
            return Some(found);
        }
        if self.receiver_names_a_type_or_module(
            receiver,
            module_qn,
            &found.1,
            class_context,
            locals,
        ) {
            return Some(found);
        }
        let member = last(call_name);
        self.nested_class_under_receiver(receiver, module_qn, member)
            .map(|redirected| (Label::Class, redirected))
    }

    fn mro(&self, class_qn: &str) -> Vec<String> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut order = Vec::new();
        let mut queue: VecDeque<String> = VecDeque::from([class_qn.to_owned()]);
        while let Some(current) = queue.pop_front() {
            if !seen.insert(current.clone()) {
                continue;
            }
            if let Some(parents) = self.view.parents(&current) {
                queue.extend(parents.iter().cloned());
            }
            order.push(current);
        }
        order
    }

    fn class_is_nested_in(&self, class_qn: &str, owner_qn: &str) -> bool {
        if class_qn.is_empty() || owner_qn.is_empty() {
            return false;
        }
        self.mro(owner_qn)
            .iter()
            .any(|ancestor| class_qn.starts_with(&format!("{ancestor}{DOT}")))
    }

    fn receiver_names_a_type_or_module(
        &self,
        receiver: &str,
        module_qn: &str,
        resolved_qn: &str,
        class_context: Option<&str>,
        locals: Option<&Locals>,
    ) -> bool {
        let (head, rest) = partition(receiver);
        if head.is_empty() || !is_identifier(head) {
            return false;
        }
        if rest.is_empty()
            && self.receiver_owns_nested_class(head, module_qn, resolved_qn, class_context, locals)
        {
            return true;
        }
        let Some(base) = self.receiver_base_qn(head, module_qn) else {
            return false;
        };
        let full = if rest.is_empty() {
            base
        } else {
            format!("{base}{DOT}{rest}")
        };
        if self.view.label(&full) == Some(Label::Class) {
            return self.class_is_nested_in(resolved_qn, &full);
        }
        self.import_target_is_a_namespace(&full)
    }

    fn receiver_owns_nested_class(
        &self,
        head: &str,
        module_qn: &str,
        resolved_qn: &str,
        class_context: Option<&str>,
        locals: Option<&Locals>,
    ) -> bool {
        if matches!(head, "self" | "this" | "cls") {
            if let Some(class_context) = class_context {
                if self.class_is_nested_in(resolved_qn, class_context) {
                    return true;
                }
            }
        }
        let Some(var_type) = locals
            .and_then(|locals| get(locals, head))
            .filter(|ty| !ty.is_empty())
        else {
            return false;
        };
        let Some(typed) = self.resolve_class_name(strip_optional(var_type), module_qn) else {
            return false;
        };
        self.view.label(&typed) == Some(Label::Class)
            && self.class_is_nested_in(resolved_qn, &typed)
    }

    fn receiver_base_qn(&self, head: &str, module_qn: &str) -> Option<String> {
        if let Some(class_qn) = self.resolve_class_name(head, module_qn) {
            if self.view.label(&class_qn) == Some(Label::Class) {
                return Some(class_qn);
            }
        }
        if let Some(imported) = self.imports(module_qn).and_then(|map| map.get(head)) {
            if self.view.label(imported) == Some(Label::Class)
                || self.import_target_is_a_namespace(imported)
            {
                return Some(imported.clone());
            }
        }
        None
    }

    fn nested_class_under_receiver(
        &self,
        receiver: &str,
        module_qn: &str,
        member: &str,
    ) -> Option<String> {
        let (head, rest) = partition(receiver);
        if head.is_empty() || !is_identifier(head) {
            return None;
        }
        let base = self.receiver_base_qn(head, module_qn)?;
        let owner = if rest.is_empty() {
            base
        } else {
            format!("{base}{DOT}{rest}")
        };
        if self.view.label(&owner) != Some(Label::Class) {
            return None;
        }
        self.mro(&owner)
            .into_iter()
            .map(|ancestor| format!("{ancestor}{DOT}{member}"))
            .find(|candidate| self.view.label(candidate) == Some(Label::Class))
    }

    fn import_target_is_a_namespace(&self, target: &str) -> bool {
        match self.view.label(target) {
            Some(label) => label == Label::Class,
            None => self.view.has_prefix(target),
        }
    }

    // Caller-scoped stages.

    /// `_resolve_enclosing_scope`, with Go's rule that a bare name never
    /// reaches a method (#3783).
    fn enclosing_scope(
        &self,
        call_name: &str,
        caller_qn: Option<&str>,
        module_qn: &str,
    ) -> Option<Callee> {
        let caller_qn = caller_qn?;
        if call_name.contains(DOT) {
            return None;
        }
        let mut scope = caller_qn.to_owned();
        loop {
            if let Some(found) = self.scope_candidate(&scope, call_name) {
                return Some(found);
            }
            let natural_scope = natural(&scope);
            if natural_scope != scope {
                if let Some(found) = self.scope_candidate(natural_scope, call_name) {
                    return Some(found);
                }
            }
            if !scope.contains(DOT) {
                return None;
            }
            let parent = container_of_or_empty(&scope).to_owned();
            if parent == module_qn || !self.view.contains(&parent) {
                return None;
            }
            scope = parent;
        }
    }

    fn scope_candidate(&self, scope: &str, call_name: &str) -> Option<Callee> {
        let candidate = format!("{scope}{DOT}{call_name}");
        let label = self.view.label(&candidate)?;
        (label != Label::Method).then_some((label, candidate))
    }

    pub fn local_in_scope(
        &self,
        call_name: &str,
        caller_qn: Option<&str>,
        call_point: Option<usize>,
    ) -> bool {
        let Some(caller_qn) = caller_qn else {
            return false;
        };
        if call_name.contains(DOT) {
            return false;
        }
        let Some(spans) = self
            .local_scopes
            .get(caller_qn)
            .and_then(|names| names.get(call_name))
        else {
            return false;
        };
        if spans.is_empty() {
            return false;
        }
        match call_point {
            None => true,
            Some(point) => spans
                .iter()
                .any(|(start, end)| *start <= point && point < *end),
        }
    }

    // Structural calls.

    fn iife(&self, call_name: &str, module_qn: &str) -> Option<Callee> {
        if !IIFE_PREFIXES
            .iter()
            .any(|prefix| call_name.starts_with(prefix))
        {
            return None;
        }
        self.registered(&format!("{module_qn}{DOT}{call_name}"))
    }

    /// `_resolve_chained_call`, without Python's own expression inference,
    /// which no Go chain the call pass hands it reaches.
    fn chained_call(
        &mut self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        class_context: Option<&str>,
        caller_qn: Option<&str>,
        call_point: Option<usize>,
    ) -> Option<Callee> {
        let at = chained_method_start(call_name)?;
        let final_method = &call_name[at + 1..];
        let object_expr = &call_name[..at];
        let object_type = self
            .python_object_type(object_expr, module_qn, locals)
            .or_else(|| {
                self.chained_object_type(
                    object_expr,
                    module_qn,
                    locals,
                    class_context,
                    caller_qn,
                    call_point,
                )
            })?;
        let full = self.qualify_chained_object_type(&object_type, module_qn);
        let method_qn = format!("{full}{DOT}{final_method}");
        if let Some(found) = self.registered(&method_qn) {
            return Some(found);
        }
        self.inherited_method(&full, final_method)
    }

    /// `_infer_expression_return_type`'s first step: a receiver without a
    /// call, typed by the locals.
    fn python_object_type(
        &self,
        expression: &str,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<String> {
        if expression.contains(PAREN_OPEN) {
            return None;
        }
        let var_type = locals
            .and_then(|locals| get(locals, expression))
            .filter(|ty| !ty.is_empty())?;
        if let Some(resolved) = self.imports(module_qn).and_then(|map| map.get(var_type)) {
            return Some(resolved.clone());
        }
        self.ti_resolve_class_name(var_type, module_qn)
    }

    /// `_infer_chained_object_type`.
    fn chained_object_type(
        &mut self,
        object_expr: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        class_context: Option<&str>,
        caller_qn: Option<&str>,
        call_point: Option<usize>,
    ) -> Option<String> {
        let parts = split_receiver_chain(object_expr)?;
        let base = parts.first()?.clone();
        if base.is_empty() {
            return None;
        }
        let mut parts = parts;
        let mut current_type: Option<String> = if base.contains(PAREN_OPEN) {
            self.call_base_type(
                &base,
                module_qn,
                locals,
                class_context,
                caller_qn,
                call_point,
            )
        } else if let Some((folded, rest)) = self.fold_import_prefix_hop(&parts, module_qn, locals)
        {
            parts = rest;
            Some(folded)
        } else {
            let locals = locals.filter(|locals| !locals.is_empty())?;
            get(locals, &base).map(str::to_owned)
        };
        for part in &parts[1..] {
            let current = current_type.as_deref().filter(|ty| !ty.is_empty())?;
            if !part.contains(PAREN_OPEN) {
                return None;
            }
            let method = &part[..part.find(PAREN_OPEN).unwrap_or(part.len())];
            let class_qn = self.chain_class_qn(current, module_qn);
            current_type = self
                .view
                .chain_return(&format!("{class_qn}{DOT}{method}"))
                .map(str::to_owned);
        }
        current_type
    }

    /// `_fold_import_prefix_hop`: `pkg.F().m` typed by what `pkg.F` is or
    /// returns.
    fn fold_import_prefix_hop(
        &self,
        parts: &[String],
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<(String, Vec<String>)> {
        if parts.len() < 2 {
            return None;
        }
        let (prefix, hop) = (&parts[0], &parts[1]);
        if prefix.contains(PAREN_OPEN) || !hop.contains(PAREN_OPEN) {
            return None;
        }
        if locals.is_some_and(|locals| !locals.is_empty() && get(locals, prefix).is_some()) {
            return None;
        }
        let name = &hop[..hop.find(PAREN_OPEN).unwrap_or(hop.len())];
        if name.is_empty() {
            return None;
        }
        let target = self
            .imports(module_qn)?
            .get(prefix)
            .filter(|target| !target.is_empty())?;
        let member = if name.contains(DOT) {
            let head = &name[..name.find(DOT).unwrap_or(name.len())];
            if !self.view.contains(&format!("{target}.{name}"))
                && self.view.contains(&format!("{target}.{head}"))
            {
                head
            } else {
                name
            }
        } else {
            name
        };
        let qn = format!("{target}.{member}");
        let kind = self.view.label(&qn)?;
        let rest = parts[1..].to_vec();
        if matches!(kind, Label::Class | Label::Type | Label::Interface) {
            return Some((qn, rest));
        }
        let returned = self.view.chain_return(&qn).filter(|ty| !ty.is_empty())?;
        Some((self.chain_class_qn(returned, target), rest))
    }

    /// `_infer_call_base_type`.
    fn call_base_type(
        &mut self,
        base: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        class_context: Option<&str>,
        caller_qn: Option<&str>,
        call_point: Option<usize>,
    ) -> Option<String> {
        let cut = ['<', PAREN_OPEN]
            .iter()
            .filter_map(|bracket| base.find(*bracket))
            .min()
            .unwrap_or(base.len());
        let callee = &base[..cut];
        if callee.is_empty() || callee.contains("::") {
            return None;
        }
        // The nested call's verdict stands, as Python's does.
        let (_, qn) = self.resolve(
            callee,
            module_qn,
            locals,
            class_context,
            caller_qn,
            call_point,
        )?;
        let return_type = self
            .view
            .chain_return(&qn)
            .filter(|ty| !ty.is_empty())?
            .to_owned();
        self.type_to_class_qn(&return_type, module_qn)
    }

    /// `_resolve_type_to_class_qn`.
    fn type_to_class_qn(&self, type_path: &str, module_qn: &str) -> Option<String> {
        let candidate = self.chain_class_qn(type_path, module_qn);
        if !candidate.is_empty() && self.view.label(&candidate) == Some(Label::Class) {
            return Some(candidate);
        }
        let classes = |name: &str| -> Vec<String> {
            self.view
                .ending_with(name)
                .into_iter()
                .filter(|qn| self.view.label(qn) == Some(Label::Class))
                .collect()
        };
        let mut matches = classes(type_path);
        if matches.is_empty() && type_path.contains(DOT) {
            matches = classes(last(type_path));
        }
        matches.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
        matches.into_iter().next()
    }

    /// `_chain_class_qn`.
    fn chain_class_qn(&self, type_name: &str, module_qn: &str) -> String {
        let import_map = self.imports(module_qn);
        let resolved = self.class_qn_from_type(type_name, import_map, module_qn);
        if resolved.is_empty() {
            type_name.to_owned()
        } else {
            resolved
        }
    }

    /// `_qualify_chained_object_type`.
    fn qualify_chained_object_type(&self, object_type: &str, module_qn: &str) -> String {
        if object_type.contains(DOT) {
            return object_type.to_owned();
        }
        let resolved = self.chain_class_qn(object_type, module_qn);
        if resolved.is_empty() {
            object_type.to_owned()
        } else {
            resolved
        }
    }

    // Imports and the module.

    /// `_try_resolve_via_imports`.
    fn via_imports(
        &mut self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        let empty = HashMap::new();
        let import_map = match self.imports(module_qn) {
            Some(map) => map,
            None if locals.is_none_or(Vec::is_empty) => return None,
            None => &empty,
        };
        if let Some(found) = self.direct_import(call_name, import_map) {
            return Some(found);
        }
        if let Some(found) = self.qualified_call(call_name, import_map, module_qn, locals) {
            return Some(found);
        }
        // `_try_resolve_wildcard_imports`: Go binds no `*` key.
        if import_map.keys().any(|key| key.starts_with(GLOB_ALL)) {
            return None;
        }
        None
    }

    fn direct_import(
        &self,
        call_name: &str,
        import_map: &HashMap<String, String>,
    ) -> Option<Callee> {
        self.registered(import_map.get(call_name)?)
    }

    /// `_try_resolve_qualified_call`.
    fn qualified_call(
        &mut self,
        call_name: &str,
        import_map: &HashMap<String, String>,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        let separator = if call_name.contains("::") {
            "::"
        } else if call_name.contains(':') {
            ":"
        } else if call_name.contains(DOT) {
            "."
        } else {
            return None;
        };
        let parts: Vec<&str> = call_name.split(separator).collect();
        if parts.len() == 2 {
            if let Some(found) =
                self.two_part_call(&parts, separator, import_map, module_qn, locals)
            {
                return Some(found);
            }
        }
        if parts.len() >= 3 && parts[0] == SELF {
            return None;
        }
        self.multi_part_call(&parts, import_map, module_qn, locals)
    }

    /// `_resolve_two_part_call`.
    fn two_part_call(
        &mut self,
        parts: &[&str],
        separator: &str,
        import_map: &HashMap<String, String>,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        let (object_name, method_name) = (parts[0], parts[1]);
        if let Some(found) = self.via_local_type(
            object_name,
            method_name,
            separator,
            import_map,
            module_qn,
            locals,
        ) {
            return Some(found);
        }
        if locals.and_then(|types| get(types, object_name)).is_some() {
            return None;
        }
        self.via_import(object_name, method_name, separator, import_map)
    }

    /// `_try_resolve_via_local_type`.
    fn via_local_type(
        &self,
        object_name: &str,
        method_name: &str,
        separator: &str,
        import_map: &HashMap<String, String>,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        let var_type = locals.and_then(|locals| get(locals, object_name))?;
        let class_qn = self.class_qn_from_type(var_type, Some(import_map), module_qn);
        if !class_qn.is_empty() {
            let method_qn = format!("{class_qn}{separator}{method_name}");
            if let Some(found) = self.registered(&method_qn) {
                return Some(found);
            }
            if let Some(found) = self.inherited_method(&class_qn, method_name) {
                return Some(found);
            }
            if let Some(found) = self.build_copy_method(&class_qn, method_name, module_qn) {
                return Some(found);
            }
        }
        if JS_BUILTIN_TYPES.contains(&var_type) {
            return Some((
                Label::Function,
                format!("{BUILTIN_PREFIX}{DOT}{var_type}{PROTOTYPE}{method_name}"),
            ));
        }
        None
    }

    /// `_try_resolve_via_import`.
    fn via_import(
        &mut self,
        object_name: &str,
        method_name: &str,
        separator: &str,
        import_map: &HashMap<String, String>,
    ) -> Option<Callee> {
        let target = import_map.get(object_name)?;
        let potential = format!("{target}.{object_name}");
        let class_qn = if self
            .view
            .contains(&format!("{potential}{separator}{method_name}"))
        {
            potential
        } else {
            target.clone()
        };
        let registry_separator = if separator == ":" { ":" } else { "." };
        if let Some(found) =
            self.registered(&format!("{class_qn}{registry_separator}{method_name}"))
        {
            return Some(found);
        }
        self.package_member(&class_qn, method_name)
    }

    /// `_try_resolve_package_member`.
    fn package_member(&mut self, package_qn: &str, member_name: &str) -> Option<Callee> {
        let project = self.view.project;
        if package_qn != project && !package_qn.starts_with(&format!("{project}{DOT}")) {
            return None;
        }
        let (member_qn, holders) = self.view.package_member(package_qn, member_name)?;
        if holders > 1 {
            self.last_resolution = Resolution::ByName(holders);
        }
        self.registered(member_qn)
    }

    /// `_resolve_multi_part_call`.
    fn multi_part_call(
        &self,
        parts: &[&str],
        import_map: &HashMap<String, String>,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        let class_name = parts[0];
        let method_name = parts[1..].join(".");
        if let Some(class_qn) = import_map.get(class_name) {
            if let Some(found) = self.registered(&format!("{class_qn}.{method_name}")) {
                return Some(found);
            }
            for cut in (2..parts.len()).rev() {
                let tail = parts[..cut].join(".");
                if *class_qn != tail && !class_qn.ends_with(&format!(".{tail}")) {
                    continue;
                }
                if let Some(found) =
                    self.registered(&format!("{class_qn}.{}", parts[cut..].join(".")))
                {
                    return Some(found);
                }
            }
        }
        if let Some(var_type) = locals.and_then(|locals| get(locals, class_name)) {
            let class_qn = self.class_qn_from_type(var_type, Some(import_map), module_qn);
            if !class_qn.is_empty() {
                if let Some(found) = self.registered(&format!("{class_qn}.{method_name}")) {
                    return Some(found);
                }
                if let Some(found) = self.inherited_method(&class_qn, &method_name) {
                    return Some(found);
                }
            }
        }
        self.field_hop_method(parts, import_map, module_qn, locals)
    }

    /// `_resolve_field_hop_method`.
    fn field_hop_method(
        &self,
        parts: &[&str],
        import_map: &HashMap<String, String>,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<Callee> {
        if parts.len() < 3 {
            return None;
        }
        let class_qn = self.field_receiver(parts, Some(import_map), module_qn, locals)?;
        let method_name = parts[parts.len() - 1];
        self.try_resolve_method(&class_qn, method_name)
    }

    fn calls_field(&self, name: &str, module: &str, locals: Option<&Locals>) -> bool {
        let Some((_, field)) = name.rsplit_once(DOT) else {
            return false;
        };
        let parts: Vec<_> = name.split(DOT).collect();
        self.field_receiver(&parts, self.imports(module), module, locals)
            .and_then(|qn| self.view.field_types(&qn))
            .is_some_and(|fields| fields.contains_key(field))
    }

    fn field_receiver(
        &self,
        parts: &[&str],
        import_map: Option<&HashMap<String, String>>,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> Option<String> {
        let current_type = locals
            .filter(|locals| !locals.is_empty())
            .and_then(|locals| get(locals, parts[0]))
            .filter(|ty| !ty.is_empty())?;
        let mut class_qn = self.class_qn_from_type(current_type, import_map, module_qn);
        for field_name in &parts[1..parts.len() - 1] {
            if class_qn.is_empty() {
                return None;
            }
            let field_type = self
                .view
                .field_types(&class_qn)
                .and_then(|fields| fields.get(*field_name))
                .filter(|ty| !ty.is_empty())?
                .clone();
            class_qn = self.field_type_class_qn(&field_type, &class_qn, module_qn);
        }
        if class_qn.is_empty() {
            return None;
        }
        Some(class_qn)
    }

    /// `_field_type_class_qn`: through the owner's module, else the caller's.
    fn field_type_class_qn(
        &self,
        field_type: &str,
        owner_qn: &str,
        caller_module_qn: &str,
    ) -> String {
        if self
            .view
            .struct_embeds(owner_qn)
            .is_some_and(|types| types.iter().any(|ty| ty == field_type))
        {
            return self
                .go_embedded_type(owner_qn, field_type)
                .unwrap_or_default();
        }
        let owner_module = self.module_of_entity(owner_qn);
        let module = owner_module.as_deref().unwrap_or(caller_module_qn);
        self.chain_class_qn(field_type, module)
    }

    /// `module_qn_for_entity`: the longest module above a definition.
    fn module_of_entity(&self, qn: &str) -> Option<String> {
        self.view.module_of(qn).map(str::to_owned)
    }

    /// `_try_resolve_same_module`.
    fn same_module(&self, call_name: &str, module_qn: &str) -> Option<Callee> {
        self.registered(&format!("{module_qn}.{call_name}"))
    }

    /// `_resolve_self_sibling_method`: `self.m()` with a class context.
    fn self_sibling_method(&self, call_name: &str, class_context: &str) -> Option<Callee> {
        let parts: Vec<&str> = call_name.split(DOT).collect();
        if parts.len() != 2 || parts[0] != SELF {
            return None;
        }
        let method_name = parts[1];
        let mut candidates: Vec<String> = Vec::new();
        for subclass in self.concrete_subclasses(class_context) {
            for qn in self.mro_method_qns(&subclass, method_name) {
                if !candidates.contains(&qn) {
                    candidates.push(qn);
                }
            }
        }
        if candidates.len() != 1 {
            return None;
        }
        self.registered(&candidates[0])
    }

    /// `_concrete_subclasses`: the class and each class whose ancestry holds it.
    fn concrete_subclasses(&self, class_qn: &str) -> Vec<String> {
        let mut found = vec![class_qn.to_owned()];
        for (qn, _) in self.view.all_parents() {
            if qn != class_qn && self.mro(qn).iter().any(|ancestor| ancestor == class_qn) {
                found.push(qn.clone());
            }
        }
        found
    }

    /// `_mro_method_qns`: the first declaration of `method_name` along a
    /// class's ancestry.
    fn mro_method_qns(&self, class_qn: &str, method_name: &str) -> Vec<String> {
        for ancestor in self.mro(class_qn) {
            let qn = format!("{ancestor}{DOT}{method_name}");
            if self.view.contains(&qn) {
                return vec![qn];
            }
        }
        Vec::new()
    }

    // External targets.

    /// `_is_external_import`.
    fn is_external_import(&self, call_name: &str, module_qn: &str) -> bool {
        let Some(target) = self.imports(module_qn).and_then(|map| map.get(call_name)) else {
            return false;
        };
        if target.is_empty() || target.contains("::") || !target.contains(DOT) {
            return false;
        }
        let project_root = module_qn.split(DOT).next().unwrap_or_default();
        if target.split(DOT).next() == Some(project_root) {
            return false;
        }
        !self.view.contains(&format!("{project_root}{DOT}{target}"))
    }

    /// `_is_external_path_import`.
    fn is_external_path_import(&self, call_name: &str, module_qn: &str) -> bool {
        if !call_name.contains(DOT) {
            return false;
        }
        let object_name = call_name.split(DOT).next().unwrap_or_default();
        let Some(map) = self.imports(module_qn).filter(|map| !map.is_empty()) else {
            return false;
        };
        map.get(object_name)
            .is_some_and(|target| !target.is_empty() && target.contains('/'))
    }

    /// `_receiver_type_is_external`.
    fn receiver_type_is_external(
        &self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
    ) -> bool {
        let Some(var_type) = two_part_receiver_type(call_name, locals) else {
            return false;
        };
        let class_qn = self.class_qn_from_type(var_type, self.imports(module_qn), module_qn);
        if class_qn.is_empty() {
            return true;
        }
        let project_root = module_qn.split(DOT).next().unwrap_or_default();
        if class_qn.split(DOT).next() == Some(project_root) {
            return false;
        }
        !self.view.contains(&class_qn)
            && !self
                .view
                .contains(&format!("{project_root}{DOT}{class_qn}"))
    }

    // The trie.

    /// `_try_resolve_via_trie`.
    pub fn via_trie(
        &mut self,
        call_name: &str,
        module_qn: &str,
        locals: Option<&Locals>,
        receiverless: bool,
    ) -> Option<Callee> {
        let search_name = trie_search_name(call_name);
        if call_name.contains(DOT) {
            let parts: Vec<_> = call_name.split(DOT).collect();
            // A known receiver's method set has already answered, an
            // ambiguous promotion included: no namesake answers instead.
            if self
                .field_receiver(&parts, self.imports(module_qn), module_qn, locals)
                .as_deref()
                .and_then(|owner| self.view.label(owner))
                == Some(Label::Class)
            {
                return None;
            }
        }
        // A bare Go name names no method (`BARE_CALL_NO_METHOD_LANGUAGES`).
        let bare = receiverless || search_name == call_name;
        let (nearest, eligible) = match self.nearest[usize::from(bare)].get(search_name) {
            Some(nearest) => *nearest,
            None => {
                let nearest = self.nearest_named(search_name, module_qn, bare);
                self.nearest[usize::from(bare)].insert(search_name.to_owned(), nearest);
                nearest
            }
        }?;
        self.last_resolution = Resolution::ByName(eligible);
        self.registered(nearest)
    }

    fn nearest_named(&self, name: &str, module_qn: &str, bare: bool) -> Option<(&'a str, usize)> {
        #[cfg(test)]
        NAMES_CHOSEN
            .lock()
            .unwrap()
            .push((module_qn.to_owned(), name.to_owned()));
        let caller_go = self.view.module_is_go(module_qn);
        let listed = self.view.definitions_named(name);
        // `_nameable_candidates`: of the caller's language, and none a
        // function holds while there is another.
        let same_language =
            |named: &&Named<'a>| caller_go.is_none() || named.go.is_none() || caller_go == named.go;
        let reachable = || listed.get().into_iter().flatten().filter(same_language);
        let any_unscoped = reachable().any(|named| !named.nested);
        // A selector calls a method, and only a package the file is in or
        // imports can supply one.
        let local = self.go_file_package(module_qn);
        let imports = self.imports(module_qn);
        let visible = |package: &str| {
            package == local
                || imports.is_some_and(|map| map.values().any(|imported| imported == package))
        };
        let callable = |named: &&Named<'a>| match bare {
            true => !named.method,
            false => named.method && named.package.as_deref().is_some_and(visible),
        };
        nearest(
            reachable()
                .filter(|named| !(any_unscoped && named.nested))
                .filter(callable)
                .map(|named| named.qualified_name),
            module_qn,
        )
    }

    // Inherited methods (`_resolve_inherited_method` and Go's variants).

    /// `_try_resolve_method`.
    pub fn try_resolve_method(&self, class_qn: &str, method_name: &str) -> Option<Callee> {
        if let Some(found) = self.registered(&format!("{class_qn}{DOT}{method_name}")) {
            return Some(found);
        }
        self.inherited_method(class_qn, method_name)
    }

    pub fn inherited_method(&self, class_qn: &str, method_name: &str) -> Option<Callee> {
        if let Some(found) = self.variant_method(class_qn, method_name) {
            return Some(found);
        }
        if self.view.struct_embeds(class_qn).is_some() {
            return self
                .promoted_method(class_qn, method_name)
                .map(|qn| (Label::Method, qn));
        }
        self.view.parents(class_qn)?;
        self.inherited_breadth_first(class_qn, method_name)
    }

    /// `go_embedded_type`: the type a struct embeds, whatever alias it is
    /// written by.
    fn go_embedded_type(&self, owner: &str, written: &str) -> Option<String> {
        let mut type_qn = self.go_type_named(container_of_or_empty(owner), written)?;
        let mut seen = HashSet::new();
        while let Some(aliased) = self.view.aliased(&type_qn) {
            if !seen.insert(type_qn.clone()) {
                break;
            }
            type_qn = self.go_type_named(container_of_or_empty(&type_qn), aliased)?;
        }
        Some(type_qn)
    }

    /// `_go_declared_method`: a type's method, or the one an interface takes
    /// from another it embeds.
    fn declared_method(&self, type_qn: &str, name: &str) -> Option<String> {
        let mut pending = vec![type_qn.to_owned()];
        let mut seen = HashSet::from([type_qn.to_owned()]);
        let mut at = 0;
        while let Some(current) = pending.get(at).cloned() {
            at += 1;
            let method = format!("{current}{DOT}{name}");
            if self.view.label(&method) == Some(Label::Method) {
                return Some(method);
            }
            if self.view.label(&current) != Some(Label::Interface) {
                continue;
            }
            for parent in self.view.parents(&current).into_iter().flatten() {
                if seen.insert(parent.clone()) {
                    pending.push(parent.clone());
                }
            }
        }
        None
    }

    /// A unique shallowest selector. Count paths up to two so that a
    /// diamond is ambiguous even if both paths reach the same method.
    fn promoted_method(&self, owner: &str, name: &str) -> Option<String> {
        let hides = |qn: &str| {
            self.view
                .field_types(qn)
                .is_some_and(|fields| fields.contains_key(name))
        };
        if hides(owner) {
            return None;
        }
        let mut layer = HashMap::from([(owner.to_owned(), 1u8)]);
        let mut seen = HashSet::from([owner.to_owned()]);
        while !layer.is_empty() {
            let mut following = HashMap::<String, u8>::new();
            for (current, paths) in layer {
                for written in self.view.struct_embeds(&current).into_iter().flatten() {
                    let Some(target) = self.go_embedded_type(&current, written) else {
                        continue;
                    };
                    if !seen.contains(&target) {
                        let count = following.entry(target).or_default();
                        *count = (*count + paths).min(2);
                    }
                }
            }
            let mut found = None;
            for (target, paths) in &following {
                if hides(target) {
                    return None;
                }
                let Some(method) = self.declared_method(target, name) else {
                    continue;
                };
                if found.is_some() || *paths > 1 {
                    return None;
                }
                found = Some(method);
            }
            if found.is_some() {
                return found;
            }
            seen.extend(following.keys().cloned());
            layer = following;
        }
        None
    }

    fn variant_method(&self, class_qn: &str, method_name: &str) -> Option<Callee> {
        for variant in self
            .view
            .declaration_variants
            .get(class_qn)
            .into_iter()
            .flatten()
        {
            if variant == class_qn {
                continue;
            }
            if let Some(found) = self.registered(&format!("{variant}{DOT}{method_name}")) {
                return Some(found);
            }
            if let Some(found) = self.inherited_breadth_first(variant, method_name) {
                return Some(found);
            }
        }
        None
    }

    fn with_go_variants(&self, bases: &[String]) -> Vec<String> {
        let mut found = Vec::new();
        for base in bases {
            found.push(base.clone());
            for variant in self
                .view
                .declaration_variants
                .get(base)
                .into_iter()
                .flatten()
            {
                if variant != base {
                    found.push(variant.clone());
                }
            }
        }
        found
    }

    fn inherited_breadth_first(&self, class_qn: &str, method_name: &str) -> Option<Callee> {
        let start = self.with_go_variants(self.view.parents(class_qn).map_or(&[], Vec::as_slice));
        let mut visited: HashSet<String> = start.iter().cloned().collect();
        let mut queue: VecDeque<String> = start.into();
        while let Some(parent) = queue.pop_front() {
            let parent = self.follow_reexports(&parent);
            if let Some(found) = self.registered(&format!("{parent}.{method_name}")) {
                return Some(found);
            }
            if let Some(grandparents) = self.view.parents(&parent) {
                for grandparent in self.with_go_variants(grandparents) {
                    if visited.insert(grandparent.clone()) {
                        queue.push_back(grandparent);
                    }
                }
            }
        }
        None
    }

    /// `_go_build_copy_method`.
    fn build_copy_method(
        &self,
        type_qn: &str,
        method_name: &str,
        module_qn: &str,
    ) -> Option<Callee> {
        if self.view.declaration_variants.contains_key(type_qn) {
            return None;
        }
        let caller = self.view.caller_rel(module_qn);
        for copy_qn in self.build_copies(type_qn) {
            let method_qn = format!("{copy_qn}{DOT}{method_name}");
            let found = self
                .registered(&method_qn)
                .or_else(|| self.inherited_breadth_first(&copy_qn, method_name));
            if let Some(found) = found {
                let copy_file = self.view.declaring_rel(&copy_qn);
                let found_file = self.view.declaring_rel(&found.1);
                if self.view.together(&[&caller, &copy_file, &found_file]) {
                    return Some(found);
                }
            }
        }
        None
    }

    fn build_copies(&self, type_qn: &str) -> Vec<String> {
        if !self
            .view
            .label(type_qn)
            .is_some_and(|label| TYPE_LABELS.contains(&label))
        {
            return Vec::new();
        }
        let module_qn = container_of_or_empty(type_qn);
        let name = last(type_qn);
        let Some(package_dir) = self.view.declaring_path(type_qn).map(folder) else {
            return Vec::new();
        };
        if !self.view.defined_in_go(module_qn) {
            return Vec::new();
        }
        let own_file = self.view.declaring_rel(type_qn);
        self.package_level(name, &TYPE_LABELS, |qn| {
            qn != type_qn && self.view.declaring_path(qn).map(folder) == Some(package_dir)
        })
        .into_iter()
        .filter(|qn| {
            self.view.defined_in_go(container_of_or_empty(qn))
                && self.view.declaration_visible(qn, module_qn)
                && self.view.apart(&[&own_file, &self.view.declaring_rel(qn)])
        })
        .collect()
    }

    /// `package_level_definitions`.
    fn package_level(
        &self,
        name: &str,
        labels: &[Label],
        in_package: impl Fn(&str) -> bool,
    ) -> Vec<String> {
        self.view
            .ending_with(name)
            .into_iter()
            .filter(|qn| {
                self.view
                    .label(qn)
                    .is_some_and(|label| labels.contains(&label))
                    && in_package(qn)
            })
            .collect()
    }

    // Class names.

    /// `_resolve_class_qn_from_type`.
    pub fn class_qn_from_type(
        &self,
        var_type: &str,
        import_map: Option<&HashMap<String, String>>,
        module_qn: &str,
    ) -> String {
        let var_type = strip_optional(var_type);
        if var_type.contains("::") {
            return String::new();
        }
        if var_type.contains(DOT) {
            return self.follow_reexports(var_type);
        }
        if let Some(target) = import_map.and_then(|map| map.get(var_type)) {
            return self.follow_reexports(target);
        }
        self.resolve_class_name(var_type, module_qn)
            .unwrap_or_default()
    }

    /// `_follow_reexports` through the run's import maps.
    pub fn follow_reexports(&self, qn: &str) -> String {
        let mut current = qn.to_owned();
        let mut path: HashSet<String> = HashSet::new();
        while !current.is_empty() && !self.view.contains(&current) && current.contains(DOT) {
            if !path.insert(current.clone()) {
                break;
            }
            let module_qn = container_of_or_empty(&current);
            let name = last(&current);
            match self
                .view
                .imports
                .get(module_qn)
                .and_then(|map| map.get(name))
            {
                Some(following) if !following.is_empty() && *following != current => {
                    current = following.clone()
                }
                _ => break,
            }
        }
        current
    }

    /// `CallResolver._resolve_class_name`: the package's type first, then
    /// `resolve_class_name` with the import registered.
    pub fn resolve_class_name(&self, class_name: &str, module_qn: &str) -> Option<String> {
        self.go_package_type(class_name, module_qn)
            .or_else(|| self.go_dot_type(class_name, module_qn))
            .or_else(|| resolve_class_name(self.view, class_name, module_qn, true))
    }

    /// `TypeInferenceEngine._resolve_class_name`.
    pub fn ti_resolve_class_name(&self, class_name: &str, module_qn: &str) -> Option<String> {
        self.go_dot_type(class_name, module_qn)
            .or_else(|| resolve_class_name(self.view, class_name, module_qn, false))
    }

    // Go's package scope.

    fn go_package_scope(&self, name: &str, module_qn: &str, labels: &[Label]) -> Vec<String> {
        if self.view.package(module_qn).is_none() {
            return Vec::new();
        }
        let Some(requester) = self.view.module_path(module_qn) else {
            return Vec::new();
        };
        let package_dir = folder(requester);
        let prefix = self.go_package_prefix(module_qn, package_dir);
        self.package_level(name, labels, |qn| {
            qn.starts_with(&prefix) && self.view.declaring_path(qn).map(folder) == Some(package_dir)
        })
        .into_iter()
        .filter(|qn| {
            self.view.defined_in_go(container_of_or_empty(qn))
                && self.view.declaration_visible(qn, module_qn)
        })
        .collect()
    }

    fn go_package_prefix(&self, module_qn: &str, package_dir: &str) -> String {
        let mut prefix = self.view.project.to_owned();
        for part in package_dir.split('/').filter(|part| !part.is_empty()) {
            prefix.push(DOT);
            prefix.push_str(part);
        }
        prefix.push(DOT);
        if module_qn.starts_with(&prefix) {
            prefix
        } else {
            String::new()
        }
    }

    /// Follow unambiguous package variables to their originating function.
    pub fn package_var_call(&self, call_name: &str, module_qn: &str) -> Option<Callee> {
        let bindings = &self.view.index.go.package_bindings;
        if bindings.is_empty() {
            return None;
        }
        let mut name = call_name;
        let mut module = module_qn;
        let mut seen = HashSet::new();
        loop {
            let (package, member) = match name.split_once(DOT) {
                Some((prefix, member)) if !member.contains(DOT) => {
                    (self.imports(module)?.get(prefix)?.clone(), member)
                }
                Some(_) => return None,
                None => (file_package(self.view, module), name),
            };
            let key = format!("{package}{DOT}{member}");
            let (owner, rhs) = bindings.get(&key)?.as_ref()?;
            if !seen.insert(key) {
                return None;
            }
            if let Some((prefix, function)) = rhs.split_once(DOT) {
                let imported = self.imports(owner)?.get(prefix)?;
                if let Some(found) = self
                    .view
                    .with_prefix(imported)
                    .filter(|qn| {
                        last(qn) == function
                            && file_package(self.view, container_of_or_empty(qn)) == *imported
                    })
                    .find_map(|qn| {
                        self.registered(qn)
                            .filter(|(label, _)| *label == Label::Function)
                    })
                {
                    return Some(found);
                }
            } else if let Some(found) = self
                .same_module(rhs, owner)
                .or_else(|| self.go_same_package(rhs, owner))
            {
                return (found.0 == Label::Function).then_some(found);
            }
            name = rhs;
            module = owner;
        }
    }

    /// `_try_resolve_go_same_package`.
    fn go_same_package(&self, call_name: &str, module_qn: &str) -> Option<Callee> {
        let candidates = self.go_package_scope(call_name, module_qn, &[Label::Function]);
        let candidates = self.build_variant_candidates(candidates, module_qn);
        self.registered(candidates.first()?)
    }

    /// The packages a file dot-imports. A name two of them declare, or one of
    /// them and the file's own package, does not compile, so their order
    /// decides nothing.
    fn go_dot_packages(&self, module_qn: &str) -> Vec<&'a String> {
        let mut packages: Vec<&String> = self
            .imports(module_qn)
            .into_iter()
            .flatten()
            .filter(|(key, target)| key.starts_with(DOT) && !target.is_empty())
            .map(|(_, target)| target)
            .collect();
        packages.sort();
        packages
    }

    /// The function a bare name is in a package the file dot-imports, which
    /// brings in its exported names only.
    fn go_dot_function(&self, name: &str, module_qn: &str) -> Option<Callee> {
        if !exported(name) {
            return None;
        }
        self.go_dot_packages(module_qn)
            .into_iter()
            .find_map(|package_qn| {
                let candidates = self.package_level(name, &[Label::Function], |qn| {
                    let declaring = container_of_or_empty(qn);
                    self.view.defined_in_go(declaring)
                        && self.go_file_package(declaring) == *package_qn
                        && self.go_dot_reaches(declaring, package_qn, module_qn)
                });
                let candidates = self.build_variant_candidates(candidates, module_qn);
                self.registered(candidates.first()?)
            })
    }

    /// Whether a dot import of `package_qn` in `module_qn` reaches what the
    /// package's file `declaring` holds: not a test file's names, but for the
    /// package's own external test, which is built with its test files.
    fn go_dot_reaches(&self, declaring: &str, package_qn: &str, module_qn: &str) -> bool {
        !self.go_external_test(declaring)
            && (!declaring.ends_with(TEST_SUFFIX) || self.go_tests_package(module_qn, package_qn))
    }

    /// Whether `module_qn` is an external test file of `package_qn`.
    fn go_tests_package(&self, module_qn: &str, package_qn: &str) -> bool {
        self.go_external_test(module_qn) && self.go_file_package(module_qn) == package_qn
    }

    /// The type a bare name is in a package the file dot-imports, which
    /// brings in its exported names only. A type the file's own package
    /// declares is that one: the other is a test's, which no import reaches.
    fn go_dot_type(&self, name: &str, module_qn: &str) -> Option<String> {
        if name.contains(DOT)
            || !exported(name)
            || !self
                .go_package_scope(name, module_qn, &TYPE_LABELS)
                .is_empty()
        {
            return None;
        }
        self.go_dot_packages(module_qn)
            .into_iter()
            .find_map(|package_qn| {
                let tests = self.go_tests_package(module_qn, package_qn);
                let key = format!("{package_qn}\n{name}\n{DOT}{tests}");
                self.view
                    .one_type(&key, package_qn, name, &TYPE_LABELS, |declaring| {
                        self.go_dot_reaches(declaring, package_qn, module_qn)
                    })
            })
    }

    fn build_variant_candidates(&self, candidates: Vec<String>, module_qn: &str) -> Vec<String> {
        if candidates.len() <= 1 {
            return candidates;
        }
        let caller = self.view.caller_rel(module_qn);
        let files: HashMap<&String, String> = candidates
            .iter()
            .map(|qn| (qn, self.view.declaring_rel(qn)))
            .collect();
        let mut reachable: Vec<String> = candidates
            .iter()
            .filter(|qn| !self.view.apart(&[&caller, &files[qn]]))
            .cloned()
            .collect();
        reachable.sort();
        let files: HashMap<String, String> = reachable
            .iter()
            .map(|qn| (qn.clone(), self.view.declaring_rel(qn)))
            .collect();
        let apart = reachable.iter().enumerate().all(|(index, first)| {
            reachable[index + 1..]
                .iter()
                .all(|second| self.view.apart(&[&files[first], &files[second]]))
        });
        if apart {
            reachable
        } else {
            Vec::new()
        }
    }

    /// `_go_package_type`.
    fn go_package_type(&self, name: &str, module_qn: &str) -> Option<String> {
        if name.contains(DOT) {
            return None;
        }
        let mut candidates = self.go_package_scope(name, module_qn, &TYPE_LABELS);
        if candidates.len() > 1 {
            let own: Vec<String> = candidates
                .iter()
                .filter(|qn| container_of_or_empty(qn) == module_qn)
                .cloned()
                .collect();
            if !own.is_empty() {
                candidates = own;
            }
        }
        let found = one_declaration(&candidates, &self.view.declaration_variants)?;
        if self.imports_declare_type(name, module_qn) {
            return None;
        }
        Some(found)
    }

    /// Whether a package the file imports declares a type of this name that
    /// the import reaches: an exported one, outside its test files.
    fn imports_declare_type(&self, name: &str, module_qn: &str) -> bool {
        if !exported(name) {
            return false;
        }
        let imported: HashSet<&str> = self
            .imports(module_qn)
            .map(|map| map.values().map(String::as_str).collect())
            .unwrap_or_default();
        self.view.ending_with(name).iter().any(|qn| {
            let declaring = container_of_or_empty(qn);
            self.view
                .label(qn)
                .is_some_and(|label| TYPE_LABELS.contains(&label))
                && !declaring.ends_with(TEST_SUFFIX)
                && imported.contains(container_of_or_empty(declaring))
        })
    }

    // The type inference engine's Go helpers.

    /// `_go_written_type`.
    pub fn go_written_type(&self, type_name: &str, module_qn: &str) -> Option<String> {
        let Some(at) = type_name.rfind(DOT) else {
            return Some(type_name.to_owned());
        };
        let (qualifier, name) = (&type_name[..at], &type_name[at + 1..]);
        if qualifier.is_empty() {
            return Some(type_name.to_owned());
        }
        let package_qn = self.go_imported_package(qualifier, module_qn)?;
        self.go_type_in_package(package_qn, name)
    }

    fn go_imported_package(&self, qualifier: &str, module_qn: &str) -> Option<&'a String> {
        self.imports(module_qn)?
            .get(qualifier)
            .filter(|target| !target.is_empty())
    }

    /// `_go_type_named`: the type a Go file names by `written`.
    fn go_type_named(&self, module_qn: &str, written: &str) -> Option<String> {
        if written.contains(DOT) {
            self.go_written_type(written, module_qn)
        } else {
            self.go_type_in_scope(module_qn, written)
        }
    }

    /// `_go_type_in_scope`: the one type a bare name is in a Go file, its own
    /// package's, which for an external test file is `p_test`.
    fn go_type_in_scope(&self, module_qn: &str, name: &str) -> Option<String> {
        let package_qn = self.go_file_package(module_qn);
        self.go_one_type(&package_qn, name, self.view.package(module_qn))
            .or_else(|| self.go_dot_type(name, module_qn))
    }

    fn go_type_in_package(&self, package_qn: &str, name: &str) -> Option<String> {
        self.go_one_type(package_qn, name, None)
    }

    /// `_go_one_type`: the one type `name` a folder's files under `clause`
    /// declare, or with none, its files an import reaches.
    fn go_one_type(&self, package_qn: &str, name: &str, clause: Option<&str>) -> Option<String> {
        let key = format!("{package_qn}\n{name}\n{}", clause.unwrap_or("\n"));
        self.view.one_type(
            &key,
            package_qn,
            name,
            &TYPE_LABELS,
            |module_qn| match clause {
                None => !self.go_external_test(module_qn),
                Some(clause) => self
                    .view
                    .package(module_qn)
                    .is_none_or(|other| other == clause),
            },
        )
    }

    /// `_go_file_package` (`file_package_qn`).
    pub fn go_file_package(&self, module_qn: &str) -> String {
        file_package(self.view, module_qn)
    }

    fn go_external_test(&self, module_qn: &str) -> bool {
        external_test(self.view, module_qn)
    }

    /// `_go_span_type`.
    pub fn go_span_type(&self, type_name: &str, module_qn: &str) -> String {
        if type_name.is_empty() {
            return UNTYPED.to_owned();
        }
        if self.view.contains(type_name) {
            return type_name.to_owned();
        }
        self.go_written_type(type_name, module_qn)
            .unwrap_or_else(|| UNTYPED.to_owned())
    }

    /// `_infer_go_call_return_type`.
    pub fn go_call_return_type(
        &self,
        segments: &[String],
        module_qn: &str,
        var_types: &Locals,
    ) -> Option<String> {
        if segments.len() == 1 {
            return self.go_free_fn_return_type(&segments[0], module_qn);
        }
        if segments.len() < 2 {
            return None;
        }
        let Some(base_type) = get(var_types, &segments[0]).filter(|ty| !ty.is_empty()) else {
            if segments.len() == 2 {
                return self.go_package_call_return_type(&segments[0], &segments[1], module_qn);
            }
            return None;
        };
        let local = if base_type.contains(DOT) {
            None
        } else {
            self.go_type_in_scope(module_qn, base_type)
        };
        let mut class_qn = local
            .or_else(|| self.ti_resolve_class_name(base_type, module_qn))
            .unwrap_or_else(|| base_type.to_owned());
        for field_name in &segments[1..segments.len() - 1] {
            let field_type = self
                .view
                .field_types(&class_qn)
                .and_then(|fields| fields.get(field_name))
                .filter(|ty| !ty.is_empty())?
                .clone();
            class_qn = if self
                .view
                .struct_embeds(&class_qn)
                .is_some_and(|types| types.contains(&field_type))
            {
                self.go_embedded_type(&class_qn, &field_type)?
            } else {
                // The struct's file says what the type is, not the caller's.
                let owner = self.module_of_entity(&class_qn);
                let owner = owner.as_deref().unwrap_or(module_qn);
                let local = if field_type.contains(DOT) {
                    None
                } else {
                    self.go_type_in_scope(owner, &field_type)
                };
                local
                    .or_else(|| self.ti_resolve_class_name(&field_type, owner))
                    .unwrap_or(field_type)
            };
        }
        let name = segments.last()?;
        let method_qn = format!("{class_qn}{DOT}{name}");
        if self.view.struct_embeds(&class_qn).is_some() && self.view.label(&method_qn).is_none() {
            return self.go_method_result(&self.promoted_method(&class_qn, name)?);
        }
        self.go_method_result(&method_qn)
    }

    /// `_go_method_result`: what a method returns, read where it is
    /// declared, each build variant's result with its own file's imports;
    /// none where the builds disagree.
    fn go_method_result(&self, method_qn: &str) -> Option<String> {
        let written = self.view.chain_return(method_qn)?;
        let owner_module = container_of_or_empty(container_of_or_empty(method_qn));
        let module_of = |spec: &MethodSpec| {
            self.view
                .path_to_module
                .get(&spec.file)
                .map_or(owner_module, String::as_str)
                .to_owned()
        };
        let variants = self.view.variants(method_qn);
        let builds: Vec<&MethodSpec> = variants
            .iter()
            .filter_map(|qn| self.view.method_spec(qn))
            .collect();
        if builds.len() < 2 {
            let declaring = builds
                .first()
                .map_or_else(|| owner_module.to_owned(), |spec| module_of(spec));
            return self.go_result_type(written, &declaring);
        }
        let mut result = None;
        for spec in builds {
            let name = single_result_name(&spec.signature.results)?;
            let ty = self.go_result_type(name, &module_of(spec))?;
            if result.as_ref().is_some_and(|other| *other != ty) {
                return None;
            }
            result = Some(ty);
        }
        result
    }

    /// `_go_result_type`: a bare name is its own package's type, which the
    /// caller's file can hold another of.
    fn go_result_type(&self, written: &str, declaring: &str) -> Option<String> {
        if written.contains(DOT) {
            return self.go_declared_result(written, declaring);
        }
        self.go_type_in_scope(declaring, written)
            .or_else(|| Some(written.to_owned()))
    }

    fn go_external_package(&self, package_qn: &str) -> bool {
        package_qn != self.view.project
            && (package_qn.contains('/')
                || !package_qn.starts_with(&format!("{}{DOT}", self.view.project)))
    }

    fn go_declared_result(&self, written: &str, declaring: &str) -> Option<String> {
        let Some((qualifier, name)) = written.rsplit_once(DOT) else {
            return Some(written.to_owned());
        };
        let package_qn = self.go_imported_package(qualifier, declaring)?;
        if self.go_external_package(package_qn) {
            return Some(EXTERNAL_RESULT.to_owned());
        }
        self.go_type_in_package(package_qn, name)
    }

    fn go_free_fn_return_type(&self, name: &str, module_qn: &str) -> Option<String> {
        if let Some(hit) = self
            .view
            .first_result(&format!("{module_qn}{DOT}{name}"))
            .filter(|ty| !ty.is_empty())
        {
            return self.go_declared_result(hit, module_qn);
        }
        if !module_qn.contains(DOT) {
            return None;
        }
        let clause = self.view.package(module_qn).map(str::to_owned);
        let package = self.go_file_package(module_qn);
        self.go_package_fn_return_type(&package, name, |other, _external| match (&clause, other) {
            (Some(clause), Some(other)) => clause == other,
            _ => true,
        })
    }

    fn go_package_fn_return_type(
        &self,
        package_qn: &str,
        name: &str,
        admits: impl Fn(Option<&str>, bool) -> bool,
    ) -> Option<String> {
        let index = self.view.free_functions();
        let mut result = None;
        for (declaring, written) in index.get(&(package_qn.to_owned(), name.to_owned()))? {
            if !admits(
                self.view.package(declaring),
                self.go_external_test(declaring),
            ) {
                continue;
            }
            let ty = self.go_declared_result(written, declaring)?;
            if result.as_ref().is_some_and(|other| *other != ty) {
                return None;
            }
            result = Some(ty);
        }
        result
    }

    fn go_package_call_return_type(
        &self,
        qualifier: &str,
        name: &str,
        module_qn: &str,
    ) -> Option<String> {
        let package_qn = self.go_imported_package(qualifier, module_qn)?;
        if self.go_external_package(package_qn) {
            return Some(EXTERNAL_RESULT.to_owned());
        }
        let return_type =
            self.go_package_fn_return_type(package_qn, name, |_clause, external| !external)?;
        if return_type == EXTERNAL_RESULT || return_type.contains(DOT) {
            return Some(return_type);
        }
        self.go_type_in_package(package_qn, &return_type)
    }

    /// `_collect_field_types`: the class's fields over its bases'.
    pub fn collect_field_types(&self, class_qn: &str) -> Locals {
        let mut fields: Locals = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        // Depth first, bases before the class, as Python's recursion.
        let mut stack: Vec<(String, bool)> = vec![(class_qn.to_owned(), false)];
        while let Some((qn, expanded)) = stack.pop() {
            if expanded {
                if let Some(own) = self.view.field_types(&qn) {
                    for (name, ty) in own {
                        super::infer::set(&mut fields, name.clone(), ty.clone());
                    }
                }
                continue;
            }
            if !seen.insert(qn.clone()) {
                continue;
            }
            stack.push((qn.clone(), true));
            if let Some(parents) = self.view.parents(&qn) {
                for base in parents.iter().rev() {
                    stack.push((base.clone(), false));
                }
            }
        }
        fields
    }

    // Go's dispatch helpers.

    /// `go_package_sibling_targets`.
    pub fn package_sibling_targets(&self, callee_qn: &str) -> Vec<Callee> {
        let Some(at) = callee_qn.rfind(DOT) else {
            return Vec::new();
        };
        let (file_module, name) = (&callee_qn[..at], &callee_qn[at + 1..]);
        let Some(dir_at) = file_module.rfind(DOT) else {
            return Vec::new();
        };
        let package_dir = &file_module[..dir_at];
        let clause = self.view.package(file_module);
        let mut targets: Vec<Callee> = Vec::new();
        for qn in self.view.ending_with(name) {
            let label = self.view.label(&qn);
            if qn == callee_qn || label != Some(Label::Function) {
                continue;
            }
            let Some(other_at) = qn.rfind(DOT) else {
                continue;
            };
            let (other_module, other_name) = (&qn[..other_at], &qn[other_at + 1..]);
            if other_name != name || other_module == file_module {
                continue;
            }
            let Some(other_dir_at) = other_module.rfind(DOT) else {
                continue;
            };
            let (other_pkg, other_file) = (
                &other_module[..other_dir_at],
                &other_module[other_dir_at + 1..],
            );
            let other_clause = self.view.package(other_module);
            let clause_ok = match clause {
                None => true,
                Some(clause) => other_clause.is_none_or(|other| other == clause),
            };
            if other_pkg == package_dir
                && !other_file.ends_with(TEST_SUFFIX)
                && clause_ok
                && self.view.defined_in_go(other_module)
            {
                let target = (Label::Function, qn.clone());
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
        }
        targets.sort();
        targets
    }

    /// `go_variant_callees`.
    pub fn variant_callees(&self, callee_qn: &str, module_qn: &str) -> Option<Vec<(String, bool)>> {
        let at = callee_qn.rfind(DOT)?;
        let (owner, name) = (&callee_qn[..at], &callee_qn[at + 1..]);
        let group = self
            .view
            .declaration_variants
            .get(owner)
            .filter(|group| !group.is_empty())?;
        let caller = self.view.caller_rel(module_qn);
        let mut reached: Vec<(String, String)> = Vec::new();
        for variant in group {
            let method_qn = format!("{variant}{DOT}{name}");
            if !self.view.contains(&method_qn) {
                continue;
            }
            let file = self.view.declaring_rel(variant);
            if self.view.together(&[&caller, &file]) {
                reached.push((method_qn, file));
            }
        }
        let exact = reached.len() == 1 && self.view.covered(&caller, &[&reached[0].1]);
        Some(reached.into_iter().map(|(qn, _)| (qn, exact)).collect())
    }

    /// `go_reaches_everywhere`.
    pub fn reaches_everywhere(&self, module_qn: &str, declarations: &[&str]) -> bool {
        let needed: Vec<String> = declarations
            .iter()
            .map(|qn| self.view.declaring_rel(qn))
            .collect();
        let needed: Vec<&str> = needed.iter().map(String::as_str).collect();
        self.view
            .everywhere(&self.view.caller_rel(module_qn), &needed)
    }

    /// `go_apart_from_caller`.
    pub fn apart_from_caller(&self, module_qn: &str, declaration: &str) -> bool {
        self.view.apart(&[
            &self.view.caller_rel(module_qn),
            &self.view.declaring_rel(declaration),
        ])
    }

    /// `interface_dispatch_targets`: each target, with the implementers
    /// that reach it and whether each pair was guessed, sorted.
    pub fn interface_dispatch_targets(
        &self,
        callee_qn: &str,
    ) -> Vec<(Callee, Vec<(String, bool)>)> {
        let Some(at) = callee_qn.rfind(DOT) else {
            return Vec::new();
        };
        let (class_qn, method_name) = (&callee_qn[..at], &callee_qn[at + 1..]);
        if self.view.label(class_qn) != Some(Label::Interface) {
            return Vec::new();
        }
        let mut targets: Vec<(Callee, Vec<(String, bool)>)> = Vec::new();
        for implementer in self.view.implementers.get(class_qn).into_iter().flatten() {
            let guessed = self
                .view
                .guessed
                .contains(&(class_qn.to_owned(), implementer.clone()));
            let mut found: Vec<Callee> = self
                .view
                .variant_methods
                .get(implementer)
                .and_then(|methods| methods.get(method_name))
                .into_iter()
                .flatten()
                .map(|qn| (Label::Method, qn.clone()))
                .collect();
            if let Some(result) = self.try_resolve_method(implementer, method_name) {
                found.push(result);
            }
            for target in found {
                match targets.iter_mut().find(|(held, _)| *held == target) {
                    Some((_, implementers)) => match implementers
                        .iter_mut()
                        .find(|(held, _)| held == implementer)
                    {
                        Some(entry) => entry.1 = guessed,
                        None => implementers.push((implementer.clone(), guessed)),
                    },
                    None => targets.push((target, vec![(implementer.clone(), guessed)])),
                }
            }
        }
        targets.sort_by(|a, b| a.0.cmp(&b.0));
        targets
    }

    /// `go_dispatch_builds`.
    pub fn dispatch_builds(
        &self,
        module_qn: &str,
        interface_qn: &str,
        implementer: &str,
        declaration: &str,
    ) -> (bool, bool) {
        let caller = self.view.constraint(&self.view.caller_rel(module_qn));
        let pair = self
            .view
            .pair_builds
            .get(&(interface_qn.to_owned(), implementer.to_owned()))
            .cloned()
            .unwrap_or_else(Expr::always);
        let runs = all_of([
            pair,
            self.view.constraint(&self.view.declaring_rel(declaration)),
        ]);
        (
            possible([caller.clone(), runs.clone()]),
            holds_wherever(caller, runs),
        )
    }

    /// `go_declaration_read`.
    pub fn declaration_read(&self, method_qn: &str) -> bool {
        self.view
            .method_spec(method_qn)
            .is_none_or(|spec| self.view.checked_files.contains(&spec.file))
    }

    /// `go_declaration_satisfies`.
    pub fn declaration_satisfies(&self, method_qn: &str, interface_method_qn: &str) -> bool {
        match (
            self.view.link_signature(method_qn),
            self.view.link_signature(interface_method_qn),
        ) {
            (Some(have), Some(want)) => compatible(&have, &want),
            _ => true,
        }
    }

    /// `go_declaration_is_visible`.
    pub fn declaration_visible(&self, qn: &str, module_qn: &str) -> bool {
        self.view.declaration_visible(qn, module_qn)
    }
}

/// `resolve_class_name` (`parsers/py/utils.py`), over the engine's registry.
pub fn resolve_class_name(
    view: &View<'_>,
    class_name: &str,
    module_qn: &str,
    require_registered: bool,
) -> Option<String> {
    if let Some(mapped) = view
        .imports
        .get(module_qn)
        .and_then(|map| map.get(class_name))
    {
        if !require_registered || view.contains(mapped) {
            return Some(mapped.clone());
        }
    }
    let same_module = format!("{module_qn}.{class_name}");
    if view.contains(&same_module) {
        return Some(same_module);
    }
    let parts: Vec<&str> = module_qn.split(DOT).collect();
    for i in (1..parts.len()).rev() {
        let candidate = format!("{}.{class_name}", parts[..i].join("."));
        if view.contains(&candidate) {
            return Some(candidate);
        }
    }
    let matches = view.ending_with(class_name);
    let wanted: Vec<&str> = class_name.split(DOT).collect();
    let module_prefix = format!("{module_qn}.");
    let same: Vec<&String> = matches
        .iter()
        .filter(|qn| qn.starts_with(&module_prefix) && ends_with_segments(qn, &wanted))
        .collect();
    if let Some(shortest) = same.iter().map(|qn| qn.len()).min() {
        return same.into_iter().find(|qn| qn.len() == shortest).cloned();
    }
    matches
        .into_iter()
        .find(|qn| ends_with_segments(qn, &wanted))
}

fn ends_with_segments(qn: &str, wanted: &[&str]) -> bool {
    let parts: Vec<&str> = qn.split(DOT).collect();
    parts.len() >= wanted.len() && parts[parts.len() - wanted.len()..] == *wanted
}

/// `single_result_name`: `chain_return` of a method its signature alone is
/// held of.
fn single_result_name(results: &[String]) -> Option<&str> {
    let [written] = results else { return None };
    let written = written.trim_start_matches('*');
    let (name, arguments) = written.split_at(written.find('[').unwrap_or(written.len()));
    let parts: Vec<&str> = name.split(DOT).collect();
    let named = parts.len() <= 2
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_alphanumeric() || c == '_'))
        && !matches!(name, "map" | "chan" | "func" | "struct" | "interface");
    (named && (arguments.is_empty() || arguments.ends_with(']'))).then_some(name)
}

/// `one_declaration`.
pub fn one_declaration(
    declared: &[String],
    variants: &HashMap<String, Vec<String>>,
) -> Option<String> {
    if declared.len() == 1 {
        return Some(declared[0].clone());
    }
    let first = declared.first()?;
    let group = variants.get(first)?;
    declared
        .iter()
        .all(|qn| group.contains(qn))
        .then(|| declared.iter().min().cloned())
        .flatten()
}

/// `_go_file_package` (`file_package_qn`): the package a module's file is
/// in, by its folder.
pub(super) fn file_package(view: &View<'_>, module_qn: &str) -> String {
    match view.module_path(module_qn) {
        Some(path) => {
            let mut package = view.project.to_owned();
            for part in folder(path).split('/').filter(|part| !part.is_empty()) {
                package.push(DOT);
                package.push_str(part);
            }
            package
        }
        None => container_of_or_empty(module_qn).to_owned(),
    }
}

/// Whether other packages see a Go name: it starts with an upper case letter.
fn exported(name: &str) -> bool {
    name.chars().next().is_some_and(char::is_uppercase)
}

/// Whether a module is a test file of an external test package.
fn external_test(view: &View<'_>, module_qn: &str) -> bool {
    let stem = match view.module_path(module_qn) {
        Some(path) => file_stem(path).to_owned(),
        None => last(module_qn).to_owned(),
    };
    stem.ends_with(TEST_SUFFIX)
        && view
            .package(module_qn)
            .is_some_and(|clause| clause.ends_with(TEST_SUFFIX))
}

/// `_go_free_fn_index`: every free function's first result by package and
/// name, read off the whole index, so built once per run (`View`).
pub(super) fn free_functions(view: &View<'_>) -> FreeFunctions {
    let mut index: FreeFunctions = HashMap::new();
    for (qn, return_type) in &view.index.go.return_types {
        let Some(at) = qn.rfind(DOT) else { continue };
        let (module_qn, fn_name) = (&qn[..at], &qn[at + 1..]);
        let package = file_package(view, module_qn);
        if package.is_empty() {
            continue;
        }
        index
            .entry((package, fn_name.to_owned()))
            .or_default()
            .push((module_qn.to_owned(), return_type.clone()));
    }
    index
}

/// The protocol a class implements by name (`_protocol_impl_map`), read
/// off the whole index, so built once per run (`View`).
pub(super) fn protocol_impls(view: &View<'_>) -> HashMap<String, String> {
    let mut protocols: HashSet<&String> = HashSet::new();
    let mut by_simple: HashMap<&str, Vec<&String>> = HashMap::new();
    for (qn, bases) in view.all_parents() {
        by_simple.entry(last(qn)).or_default().push(qn);
        if bases.iter().any(|base| last(base) == PROTOCOL) {
            protocols.insert(qn);
        }
    }
    let mut impls = HashMap::new();
    for protocol in protocols.iter() {
        let simple = last(protocol);
        if simple == PROTOCOL || !simple.ends_with(PROTOCOL) {
            continue;
        }
        let base_name = &simple[..simple.len() - PROTOCOL.len()];
        let candidates: Vec<&&String> = by_simple
            .get(base_name)
            .into_iter()
            .flatten()
            .filter(|qn| !protocols.contains(**qn))
            .collect();
        if candidates.len() == 1 {
            impls.insert((*protocol).clone(), (**candidates[0]).clone());
        }
    }
    impls
}

fn partition(text: &str) -> (&str, &str) {
    match text.find(DOT) {
        Some(at) => (&text[..at], &text[at + 1..]),
        None => (text, ""),
    }
}

fn strip_optional(var_type: &str) -> &str {
    if !var_type.contains(UNION) {
        return var_type;
    }
    let members: Vec<&str> = var_type
        .split(UNION)
        .map(str::trim)
        .filter(|member| !member.is_empty() && *member != NONE)
        .collect();
    if members.len() == 1 {
        members[0]
    } else {
        var_type
    }
}

fn two_part_receiver_type<'l>(call_name: &str, locals: Option<&'l Locals>) -> Option<&'l str> {
    let locals = locals.filter(|locals| !locals.is_empty())?;
    let parts: Vec<&str> = call_name.split(DOT).collect();
    if parts.len() != 2 {
        return None;
    }
    get(locals, parts[0])
}

/// `_trie_search_name`: the part after the last `.`, `:` or `::`.
fn trie_search_name(call_name: &str) -> &str {
    call_name
        .rfind(['.', ':'])
        .map_or(call_name, |at| &call_name[at + 1..])
}

fn is_super_call(call_name: &str) -> bool {
    call_name == SUPER || call_name.starts_with("super.") || call_name.starts_with("super()")
}

/// `_is_method_chain`.
fn is_method_chain(call_name: &str) -> bool {
    if !call_name.contains(PAREN_OPEN) || !call_name.contains(PAREN_CLOSE) {
        return false;
    }
    let parts: Vec<&str> = call_name.split(DOT).collect();
    let calls = parts
        .iter()
        .filter(|part| part.contains(PAREN_OPEN) && part.contains(PAREN_CLOSE))
        .count();
    calls >= 1 && parts.len() >= 2
}

/// `_CHAINED_METHOD_PATTERN`: `\.([^.()]+)$`.
fn chained_method_start(call_name: &str) -> Option<usize> {
    let at = call_name.rfind(DOT)?;
    let tail = &call_name[at + 1..];
    (!tail.is_empty() && !tail.contains([PAREN_OPEN, PAREN_CLOSE])).then_some(at)
}

/// `_split_receiver_chain`: top-level dot-separated parts, at most the hop
/// cap.
fn split_receiver_chain(expr: &str) -> Option<Vec<String>> {
    let mut parts: Vec<String> = Vec::new();
    let mut depth: usize = 0;
    let mut current = String::new();
    for ch in expr.chars() {
        if "([{".contains(ch) {
            depth += 1;
        } else if ")]}".contains(ch) {
            depth = depth.saturating_sub(1);
        }
        if ch == DOT && depth == 0 {
            parts.push(std::mem::take(&mut current));
            if parts.len() >= super::walk::MAX_RECEIVER_CHAIN_HOPS {
                return None;
            }
        } else {
            current.push(ch);
        }
    }
    parts.push(current);
    Some(parts)
}

/// `_best_trie_candidate`: the nearest by import distance, then by name, and
/// how many there were to choose from.
fn nearest<'n>(names: impl Iterator<Item = &'n str>, module_qn: &str) -> Option<(&'n str, usize)> {
    let caller_parts: Vec<&str> = module_qn.split(DOT).collect();
    let caller_parent = &module_qn[..module_qn.rfind(DOT).map_or(0, |at| at + 1)];
    let mut eligible = 0;
    names
        .inspect(|_| eligible += 1)
        .min_by_key(|name| (import_distance(name, &caller_parts, caller_parent), *name))
        .map(|name| (name, eligible))
}

fn import_distance(candidate: &str, caller_parts: &[&str], caller_parent_prefix: &str) -> i64 {
    let parts = candidate.matches(DOT).count() + 1;
    let common = caller_parts
        .iter()
        .zip(candidate.split(DOT))
        .take_while(|(a, b)| *a == b)
        .count();
    let mut distance = caller_parts.len().max(parts) as i64 - common as i64;
    if !caller_parent_prefix.is_empty() && candidate.starts_with(caller_parent_prefix) {
        distance -= 1;
    }
    distance
}
