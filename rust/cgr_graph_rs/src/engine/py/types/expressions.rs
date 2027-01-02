//! The type of the value an expression gives
//! (`codebase_rag/parsers/py/expression_analyzer.py`): an enum's member, a
//! class by its constructor, what the function or method called returns.

use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use super::annotations::is_identifier;
use super::answers::Answered;
use super::infer::{Infer, Work};
use super::lookups::{head_of, parted};
use super::returns::{is_capitalised, SELF};
use super::syntax_node::Syn;
use super::Types;
use crate::engine::ignore::python_str::{rstrip, strip};
use crate::engine::merge::Label;
use crate::engine::py::facts::declared_members;
use crate::engine::py::syntax as py;

const DOT: char = '.';
const OPEN: char = '(';
const CLOSE: char = ')';
const UNDERSCORE: char = '_';
/// Between a call and what is asked of its result.
const HOP: &str = ").";
/// How many calls a chain may take (`cs.MAX_RECEIVER_CHAIN_HOPS`).
const MAX_HOPS: usize = 64;
/// Before the line of a name several definitions share, and between the line
/// and the column.
const LINE_MARKER: char = '@';
const COLUMN_MARKER: char = '_';

/// `_is_method_chain`: whether the text ends in a member of a call's result
/// that is not called itself (`a().b`).
fn is_method_chain(text: &str) -> bool {
    text.contains(OPEN)
        && text.rmatch_indices(HOP).next().is_some_and(|(at, hop)| {
            // `\)\.[^)]*$`
            !text[at + hop.len()..].contains(CLOSE)
        })
}

/// `_called_callee`: the callee of a call written as text (`a().b(x)` ->
/// `a().b`); None when the text does not end in its argument list.
fn called_callee(text: &str) -> Option<&str> {
    let text = rstrip(text);
    if !text.ends_with(CLOSE) {
        return None;
    }
    let mut depth = 0_usize;
    for (at, character) in text.char_indices().rev() {
        match character {
            CLOSE => depth += 1,
            OPEN => {
                depth -= 1;
                if depth == 0 {
                    let callee = rstrip(&text[..at]);
                    return (!callee.is_empty()).then_some(callee);
                }
            }
            _ => {}
        }
    }
    None
}

/// `marker_position`: the line a name that several definitions share is marked
/// with, and the column after that (`Box@12`, `Box@12_5`), 0 for none.
pub fn marked_place(name: &str) -> Option<(usize, usize)> {
    let (_, marker) = name.rsplit_once(LINE_MARKER)?;
    let (line, column) = match marker.split_once(COLUMN_MARKER) {
        Some((line, column)) => (line, Some(column)),
        None => (marker, None),
    };
    let number = |text: &str| -> Option<usize> {
        let is_one = text.bytes().all(|byte| byte.is_ascii_digit());
        is_one.then(|| text.parse().ok()).flatten()
    };
    let column = column.map_or(Some(0), |column| number(column).map(|column| column + 1));
    Some((number(line)?, column?))
}

/// `marker_line`.
fn marked_line(name: &str) -> Option<usize> {
    marked_place(name).map(|(line, _)| line)
}

/// `str.capitalize`: the first letter in title case, the rest small.
fn capitalised(word: &str) -> String {
    let mut characters = word.chars();
    let first = characters.next();
    let first = first.map(|first| first.to_uppercase().collect::<String>());
    first.unwrap_or_default() + &characters.as_str().to_lowercase()
}

impl<'f> Infer<'f> {
    /// `enum_class`: the enum `owner` names in the module.
    pub fn enum_class(&self, owner: Syn<'f>, module_qn: &str) -> Option<String> {
        let name = owner.text();
        let class = if name.contains(DOT) {
            self.dotted_class(&name, module_qn, false)?
        } else {
            let is_known = self.view.target(module_qn, &name).is_some()
                || self.view.is_class(&format!("{module_qn}{DOT}{name}"));
            if name.is_empty() || !is_known {
                return None;
            }
            self.view.class_named(&name, module_qn)?
        };
        let is_enum = !class.is_empty() && self.view.is_enum(&class);
        (is_enum && !self.is_shadowed_at(owner, head_of(&name), module_qn)).then_some(class)
    }

    /// The members an enum declares.
    fn members_of_enum(&self, class_qn: &str) -> Option<Rc<HashSet<String>>> {
        if let Some(known) = self.enum_members.borrow().get(class_qn) {
            return Some(Rc::clone(known));
        }
        let class = self.class_node(class_qn)?;
        let origin = self.view.module_of(class_qn);
        let origin = origin.unwrap_or(parted(class_qn).0);
        let imports = self.view.linked.tables.imports(origin).iter();
        let imports = imports
            .map(|(name, target)| (name.as_str(), target.as_str()))
            .collect();
        let declared = declared_members(class.node, class.file.source, &imports);
        let names = declared.into_iter().map(|member| member.name).collect();
        let members = Rc::new(names);
        let mut known = self.enum_members.borrow_mut();
        known.insert(class_qn.to_owned(), Rc::clone(&members));
        Some(members)
    }

    /// `enum_member`: the enum `node` names a member of, and whether it has
    /// that one.
    pub fn enum_member(&self, node: Syn<'f>, module_qn: &str) -> Option<(String, bool)> {
        let owner = match node.kind() {
            py::ATTRIBUTE => node.field(py::FIELD_OBJECT),
            py::SUBSCRIPT => node.field(py::FIELD_VALUE),
            _ => None,
        }?;
        if !owner.one_of(&[py::IDENTIFIER, py::ATTRIBUTE]) {
            return None;
        }
        let class = self.enum_class(owner, module_qn)?;
        let holds = node.is(py::SUBSCRIPT)
            || node.field(py::FIELD_ATTRIBUTE).is_some_and(|member| {
                let members = self.members_of_enum(&class);
                members.is_some_and(|members| members.contains(member.text().as_ref()))
            });
        Some((class, holds))
    }

    /// `_infer_type_from_expression`, for a value read at `scope`, whose defs
    /// decide which names are locals.
    pub fn value_type(
        &self,
        node: Syn<'f>,
        module_qn: &str,
        scope: Option<Syn<'f>>,
    ) -> Answered<Option<String>> {
        let mut node = node;
        loop {
            if let Some((class, holds)) = self.enum_member(node, module_qn) {
                return Ok(holds.then_some(class));
            }
            match node.kind() {
                py::CALL => return self.call_value_type(node, module_qn, scope),
                py::CONDITIONAL_EXPRESSION => {
                    // Only the two values give the field a type.
                    let children = node.named().into_iter();
                    let parts: Vec<_> = children.filter(|child| !child.is(py::COMMENT)).collect();
                    let [one, _, other] = parts[..] else {
                        return Ok(None);
                    };
                    if !one.is(py::CALL) || !other.is(py::CALL) {
                        return Ok(None);
                    }
                    let first = self.call_value_type(one, module_qn, scope)?;
                    if first.is_none() {
                        return Ok(None);
                    }
                    let second = self.call_value_type(other, module_qn, scope)?;
                    return Ok(first.filter(|first| second.as_ref() == Some(first)));
                }
                py::LIST_COMPREHENSION => match node.field(py::FIELD_BODY) {
                    Some(body) => node = body,
                    None => return Ok(None),
                },
                _ => return Ok(None),
            }
        }
    }

    /// `_infer_call_expression_type`.
    fn call_value_type(
        &self,
        call: Syn<'f>,
        module_qn: &str,
        scope: Option<Syn<'f>>,
    ) -> Answered<Option<String>> {
        let Some(callee) = call.field(py::FIELD_FUNCTION) else {
            return Ok(None);
        };
        let text = callee.text();
        if text.is_empty() {
            return Ok(None);
        }
        if callee.is(py::IDENTIFIER) {
            if scope.is_some_and(|scope| self.is_local_at(scope, &text, module_qn)) {
                return Ok(None);
            }
            if self.names_a_lone_class(&text, module_qn) {
                return Ok(Some(text.into_owned()));
            }
            return self.free_function_type(&text, module_qn);
        }
        if !callee.is(py::ATTRIBUTE) {
            return Ok(None);
        }
        let read_at = scope.or(Some(call));
        let returned = self.method_call_type(&text, module_qn, None, read_at)?;
        Ok(returned.or_else(|| self.constructed_by_attribute(&text, module_qn, None, scope)))
    }

    /// `_attribute_constructor_type`: `pd.DataFrame(...)` makes a
    /// `pd.DataFrame`, one of the project's by its qualified name.
    fn constructed_by_attribute(
        &self,
        call: &str,
        module_qn: &str,
        types: Option<&Types>,
        scope: Option<Syn<'f>>,
    ) -> Option<String> {
        let simple = call.rsplit(DOT).next().unwrap_or(call);
        if !is_capitalised(simple) {
            return None;
        }
        let as_written = || Some(call.to_owned());
        let head = head_of(call);
        if types.is_some_and(|types| types.contains_key(head)) {
            return as_written();
        }
        let is_own = self.rebinds_import(module_qn, head, scope);
        let Some(class) = self.dotted_class(call, module_qn, is_own) else {
            return as_written();
        };
        // A local the map has no type for is no import either.
        if scope.is_some_and(|scope| self.shadows_import(scope, head, module_qn)) {
            return as_written();
        }
        Some(class)
    }

    /// `_infer_type_from_expression_simple`.
    pub fn simple_type(&self, node: Syn<'f>, module_qn: &str) -> Option<String> {
        let mut node = node;
        loop {
            if let Some((class, holds)) = self.enum_member(node, module_qn) {
                return holds.then_some(class);
            }
            match node.kind() {
                py::CALL => {
                    let callee = node.field(py::FIELD_FUNCTION)?;
                    let name = callee.is(py::IDENTIFIER).then(|| callee.text())?;
                    let is_class = self.names_a_lone_class(&name, module_qn);
                    return is_class.then(|| name.into_owned());
                }
                py::LIST_COMPREHENSION => node = node.field(py::FIELD_BODY)?,
                _ => return None,
            }
        }
    }

    /// `_infer_type_from_expression_complex`.
    pub fn complex_type(
        &self,
        node: Syn<'f>,
        module_qn: &str,
        types: &Types,
    ) -> Answered<Option<String>> {
        let callee = node.is(py::CALL).then(|| node.field(py::FIELD_FUNCTION));
        let Some(callee) = callee.flatten() else {
            return Ok(None);
        };
        let text = callee.text();
        if text.is_empty() {
            return Ok(None);
        }
        if callee.is(py::ATTRIBUTE) {
            let types = Some(types);
            let returned = self.method_call_type(&text, module_qn, types, Some(node))?;
            return Ok(returned
                .or_else(|| self.constructed_by_attribute(&text, module_qn, types, Some(node))));
        }
        if !callee.is(py::IDENTIFIER) {
            return Ok(None);
        }
        if types.contains_key(text.as_ref()) {
            let handed = self.parameter_call_type(node, &text, module_qn);
            if handed.is_some() {
                return Ok(handed);
            }
        }
        self.free_function_type(&text, module_qn)
    }

    /// What `simple_type` says of the value, else `complex_type`, else the
    /// type a bare name has in `types`.
    pub fn read_type(
        &self,
        node: Syn<'f>,
        module_qn: &str,
        types: &Types,
    ) -> Answered<Option<String>> {
        if let Some(found) = self.simple_type(node, module_qn) {
            return Ok(Some(found));
        }
        let found = self.complex_type(node, module_qn, types)?;
        Ok(found.or_else(|| super::walks::identifier_type(node, types)))
    }

    /// `_infer_method_call_return_type`: what the call written `call`, without
    /// its last argument list, gives where `scope` stands.
    pub fn method_call_type(
        &self,
        call: &str,
        module_qn: &str,
        types: Option<&Types>,
        scope: Option<Syn<'f>>,
    ) -> Answered<Option<String>> {
        // `x = x.next()` types `x` from a text that asks for `x` again.
        self.questions.reading(format!("{module_qn}:{call}"), || {
            self.called_type(call, module_qn, types, scope)
        })
    }

    /// `_called_return_type`.
    fn called_type(
        &self,
        call: &str,
        module_qn: &str,
        types: Option<&Types>,
        scope: Option<Syn<'f>>,
    ) -> Answered<Option<String>> {
        if is_method_chain(call) {
            return self.chained_type(call, module_qn, types);
        }
        // `new_box().with_(1)`: the last hop is called too.
        if let Some(hop) = self.called_hop(call, module_qn) {
            return self.chained_type(hop, module_qn, types);
        }
        let Some((head, member)) = call.split_once(DOT) else {
            let Some((callee, _)) = call.split_once(OPEN) else {
                return self.method_type(call, module_qn, types);
            };
            // A bare call as receiver is a factory's or a constructor's.
            let callee = strip(callee);
            if !is_identifier(callee, self.view.interpreter) {
                return Ok(None);
            }
            return self.free_function_type(callee, module_qn);
        };
        if !types.is_some_and(|types| types.contains_key(head)) {
            if let Some(function) = self.function_of_module(head, member, module_qn, scope) {
                return self.function_return(&function, None);
            }
        }
        self.method_type(call, module_qn, types)
    }

    /// `_imported_module_function`: the function `member` of the module that
    /// `head` imports.
    fn function_of_module(
        &self,
        head: &str,
        member: &str,
        module_qn: &str,
        scope: Option<Syn<'f>>,
    ) -> Option<String> {
        let owner = self.view.imported(module_qn, head)?;
        if !is_identifier(member, self.view.interpreter)
            || !self.view.has_module(owner)
            || self.rebinds_import(module_qn, head, scope)
            || scope.is_some_and(|scope| self.shadows_import(scope, head, module_qn))
        {
            return None;
        }
        let function = self.view.follow(&format!("{owner}{DOT}{member}"));
        self.view.is(&function, Label::Function).then_some(function)
    }

    /// `_infer_free_function_return_type`: what calling a bare name gives: an
    /// instance of a class, or what a function returns; the module's own of
    /// the name first, then the one it imports.
    pub fn free_function_type(&self, callee: &str, module_qn: &str) -> Answered<Option<String>> {
        let own = format!("{module_qn}{DOT}{callee}");
        let imported = self.view.imported(module_qn, callee);
        let imported = imported.map(|imported| self.view.follow(imported));
        for found in [Some(own), imported].into_iter().flatten() {
            if let Some(twins) = self.class_and_def_twins(&found) {
                return self.live_binding_type(&found, &twins);
            }
            if self.view.is_class(&found) {
                return Ok(Some(found));
            }
            if self.view.is(&found, Label::Function) {
                return self.function_return(&found, None);
            }
        }
        Ok(None)
    }

    /// `_names_a_lone_class`: a capitalised callee is a class, unless a def of
    /// the same name may be what runs.
    fn names_a_lone_class(&self, callee: &str, module_qn: &str) -> bool {
        is_capitalised(callee)
            && self
                .class_and_def_twins(&format!("{module_qn}{DOT}{callee}"))
                .is_none()
    }

    /// `_class_and_def_twins`: the definitions of one name when a class and a
    /// def share it.
    pub fn class_and_def_twins(&self, qualified_name: &str) -> Option<Vec<&'f str>> {
        let variants = self.view.variants(qualified_name);
        let has = |label| variants.iter().any(|variant| self.view.is(variant, label));
        (has(Label::Class) && has(Label::Function)).then_some(variants)
    }

    /// `_live_binding_type`: the one type `name()` has under every binding a
    /// caller may see: the last that is made on every way through the module,
    /// and those after it.
    pub fn live_binding_type(
        &self,
        qualified_name: &str,
        twins: &[&str],
    ) -> Answered<Option<String>> {
        let (module_qn, name) = parted(qualified_name);
        let definitions = self.module_definitions(module_qn, name);
        let certain = definitions
            .iter()
            .rposition(|(_, conditional)| !conditional);
        let mut found: HashSet<String> = HashSet::new();
        for (node, _) in &definitions[certain.unwrap_or(0)..] {
            let Some(variant) = variant_at(*node, twins) else {
                continue;
            };
            if self.view.is_class(variant) {
                found.insert(variant.to_owned());
            } else if self.view.is(variant, Label::Function) {
                found.extend(self.function_return(variant, Some(*node))?);
            }
        }
        let only = found.len() == 1;
        Ok(found.into_iter().next().filter(|_| only))
    }

    /// `_module_level_definitions`: what defines `name` in the module's own
    /// statements, each with whether a branch, loop, `try` or `with` holds it.
    fn module_definitions(&self, module_qn: &str, name: &str) -> Vec<(Syn<'f>, bool)> {
        let Some(file) = self.file(module_qn) else {
            return Vec::new();
        };
        let under = |node: Syn<'f>, conditional| {
            let children = node.children().into_iter().rev();
            children.map(move |child| (child, conditional))
        };
        let mut found = Vec::new();
        let mut pending: Vec<_> = under(file.root(), false).collect();
        while let Some((node, conditional)) = pending.pop() {
            let definition = if node.is(py::DECORATED_DEFINITION) {
                node.field(py::FIELD_DEFINITION)
            } else {
                Some(node)
            };
            let kinds = [py::CLASS_DEFINITION, py::FUNCTION_DEFINITION];
            match definition.filter(|definition| definition.one_of(&kinds)) {
                Some(definition) => {
                    let own = definition.field(py::FIELD_NAME);
                    if own.is_some_and(|own| own.spells(name)) {
                        found.push((definition, conditional));
                    }
                }
                None => pending.extend(under(node, true)),
            }
        }
        found
    }

    /// `_called_chain_hop`: `a().b(x)` -> `a().b`, when the method called
    /// hangs off a call.
    fn called_hop<'t>(&self, call: &'t str, module_qn: &str) -> Option<&'t str> {
        // Each hop is typed from the one before it: a generated chain past the
        // cap stays untyped, as the call processor leaves it.
        if call.matches(HOP).count() >= MAX_HOPS {
            return None;
        }
        let callee = called_callee(call).filter(|callee| is_method_chain(callee))?;
        self.view.is_python(module_qn).then_some(callee)
    }

    /// `_infer_chained_call_return_type_fixed`.
    fn chained_type(
        &self,
        call: &str,
        module_qn: &str,
        types: Option<&Types>,
    ) -> Answered<Option<String>> {
        // `\.([^.()]+)$`
        let Some((object, method)) = call.rsplit_once(DOT) else {
            return Ok(None);
        };
        if method.is_empty() || method.contains([OPEN, CLOSE]) {
            return Ok(None);
        }
        // `_infer_object_type_for_chained_call`.
        let known = types.filter(|_| !object.contains(OPEN));
        let known = known.and_then(|types| types.get(object).cloned());
        let class = match known {
            Some(known) => Some(known),
            None if object.contains(OPEN) && object.contains(CLOSE) => {
                self.method_call_type(object, module_qn, types, None)?
            }
            None => None,
        };
        let Some(class) = class.filter(|class| !class.is_empty()) else {
            return Ok(None);
        };
        let named = (!class.contains(DOT)).then(|| self.view.class_named(&class, module_qn));
        let named = named.flatten().filter(|named| !named.is_empty());
        let class = named.unwrap_or(class);
        self.method_return(&format!("{class}{DOT}{method}"))
    }

    /// `_infer_method_return_type`.
    fn method_type(
        &self,
        call: &str,
        module_qn: &str,
        types: Option<&Types>,
    ) -> Answered<Option<String>> {
        let (object, method) = parted(call);
        if is_identifier(object, self.view.interpreter) {
            // A known receiver is kept even when its base declares the method,
            // so that subclasses beside each other stay apart.
            let receiver = types.and_then(|types| types.get(object));
            let receiver = receiver.map_or(object, String::as_str);
            let owner = self.class_called(receiver, module_qn);
            if self.view.is_class(&owner) {
                let method = method.split(OPEN).next().unwrap_or(method);
                return self.method_return(&format!("{owner}{DOT}{method}"));
            }
        }
        match self.method_named(call, module_qn, types)? {
            Some(method_qn) => self.method_return(&method_qn),
            None => Ok(None),
        }
    }

    /// `_class_called`: the class `name` is in the module, whose own `class
    /// Query(Query)` replaces the `Query` it imported.
    fn class_called(&self, name: &str, module_qn: &str) -> String {
        if name.contains(DOT) {
            return name.to_owned();
        }
        let own = format!("{module_qn}{DOT}{name}");
        if self.view.is_class(&own) {
            return own;
        }
        let imported = self.view.target(module_qn, name);
        imported.map_or(own, str::to_owned)
    }

    /// `_resolve_method_qualified_name`.
    pub fn method_named(
        &self,
        call: &str,
        module_qn: &str,
        types: Option<&Types>,
    ) -> Answered<Option<String>> {
        let parts: Vec<&str> = call.split(DOT).collect();
        Ok(match parts[..] {
            [] | [_] => None,
            [object, method] => {
                let method = method.split(OPEN).next().unwrap_or(method);
                let known = types.and_then(|types| types.get(object));
                let known = known.filter(|known| !known.is_empty());
                let class = known.map_or(object, String::as_str);
                self.method_of_class(class, method, module_qn)
            }
            [head, attribute, .., method] => {
                if head == SELF {
                    if let Some(class) = self.attribute_type(attribute, module_qn)? {
                        return Ok(self.method_of_class(&class, method, module_qn));
                    }
                }
                let class = parts[parts.len() - 2];
                self.method_of_class(class, method, module_qn)
            }
        })
    }

    /// `_resolve_class_method`.
    pub fn method_of_class(&self, class: &str, method: &str, module_qn: &str) -> Option<String> {
        let held = class.contains('[').then(|| {
            self.factory_result(class, module_qn, true)
                .filter(|held| !held.is_empty())
        });
        let held = held.flatten();
        let class = held.as_deref().unwrap_or(class);
        let method_in = |class_qn: &str| {
            let method_qn = format!("{class_qn}{DOT}{method}");
            let is_method = self.view.is_class(class_qn) && self.view.is(&method_qn, Label::Method);
            is_method.then_some(method_qn)
        };
        // A full name, as a seeded `self` has, is looked up as it is.
        let whole = class.contains(DOT).then(|| method_in(class)).flatten();
        whole
            .or_else(|| method_in(&format!("{module_qn}{DOT}{class}")))
            .or_else(|| method_in(self.view.imported(module_qn, class)?))
            .or_else(|| {
                let named = self.view.classes_by_name(class).into_iter();
                named.into_iter().find_map(method_in)
            })
    }

    /// `_infer_attribute_type`: what `self.<name>` is by the module's writes
    /// to it, else a class named like it.
    fn attribute_type(&self, name: &str, module_qn: &str) -> Answered<Option<String>> {
        if let Some(file) = self.file(module_qn) {
            let assigned = self.assigned_types(file.root(), module_qn)?;
            let assigned = assigned.get(&format!("{SELF}{DOT}{name}"));
            if let Some(found) = assigned.filter(|found| !found.is_empty()) {
                return Ok(Some(found.clone()));
            }
        }
        let class: String = name.split(UNDERSCORE).map(capitalised).collect();
        Ok(self.is_class_in_scope(&class, module_qn).then_some(class))
    }

    /// The types of what `scope`, a class or a module, assigns to `self`.
    pub fn assigned_types(&self, scope: Syn<'f>, module_qn: &str) -> Answered<Arc<Types>> {
        self.types_of(Work::Assigned {
            scope,
            module_qn: module_qn.to_owned(),
        })
    }
}

/// `_variant_at`: which of `twins` the definition `node` is: the one marked
/// with its line, else the one that is not marked.
fn variant_at<'t>(node: Syn<'_>, twins: &[&'t str]) -> Option<&'t str> {
    let line = node.node.start_position().row + 1;
    let marked = |wanted: Option<usize>| move |twin: &&&str| marked_line(twin) == wanted;
    let found = twins.iter().find(marked(Some(line)));
    found.or_else(|| twins.iter().rfind(marked(None))).copied()
}
