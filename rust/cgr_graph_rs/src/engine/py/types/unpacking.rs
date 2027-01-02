//! What annotations and unpackings give the names they bind
//! (`_process_assignment_annotation` and `_process_assignment_unpacking` in
//! `codebase_rag/parsers/py/ast_analyzer.py`): `q: T`, and `a, b = pair()` by
//! the `tuple[A, B]` the callee returns.

use std::cell::OnceCell;
use std::collections::{BTreeSet, HashSet};

use super::annotations::{annotation_text, unquoted};
use super::answers::Answered;
use super::infer::Infer;
use super::literals::literal_type;
use super::pairs::{
    is_value_of, last_places, paired, value_bound_to, without_comments, Bindings, TARGETS,
};
use super::returns::Element;
use super::syntax_node::Syn;
use super::traversal::{bound_name, Own};
use super::walks::{
    belongs_to, binds_only_its_own_class, defining_call, nonlocal_names, supersedes_annotation,
    Decisions,
};
use super::Types;
use crate::engine::ignore::python_str::strip;
use crate::engine::py::syntax as py;

const DOT: char = '.';
/// How many names a value is followed through (`p = q`, `a, b = p, z`).
const LONGEST_CHAIN: usize = 8;

/// What the unpackings of one caller read besides the types
/// (`_UnpackingScope`).
struct Caller<'f, 'c> {
    own: &'c Own<'f, 'c>,
    /// Every name it reads as a local.
    bound: HashSet<String>,
    bindings: OnceCell<Bindings<'f>>,
}

impl<'f> Caller<'f, '_> {
    fn bindings(&self) -> &Bindings<'f> {
        self.bindings
            .get_or_init(|| Bindings::of(self.own.function))
    }
}

impl<'f> Infer<'f> {
    /// `_process_assignment_annotation`: an annotation types a name its value
    /// gave no type for; of several the last.
    pub fn type_annotated(&self, function: Syn<'f>, assignments: &[Syn<'f>], types: &mut Types) {
        let mut written: BTreeSet<String> = BTreeSet::new();
        let mut assignments = assignments.to_vec();
        assignments.sort_by_key(|assignment| assignment.start());
        for assignment in assignments {
            let annotation = assignment.field(py::FIELD_TYPE);
            let target = assignment.field(py::FIELD_LEFT);
            let Some((annotation, target)) = annotation.zip(target) else {
                continue;
            };
            if assignment.scope() != Some(function) {
                continue;
            }
            let Some(name) = bound_name(target) else {
                continue;
            };
            if types.contains_key(&name) && !written.contains(&name) {
                continue;
            }
            let text = annotation_text(annotation).unwrap_or_default();
            if let Some(found) = self.annotated_name_type(&text) {
                types.insert(name.clone(), found);
                written.insert(name);
            }
        }
    }

    /// `_type_of_annotated_name`: a `tuple[...]` alone keeps its text, which
    /// an unpacking splits.
    pub fn annotated_name_type(&self, text: &str) -> Option<String> {
        let text = unquoted(strip(text));
        if !self.tuple_elements(text, "").is_empty() {
            return Some(text.to_owned());
        }
        self.annotated(text, "")
    }

    /// `_process_assignment_unpacking`.
    pub fn type_unpacked(
        &self,
        own: &Own<'f, '_>,
        types: &mut Types,
        decisions: &Decisions,
    ) -> Answered<()> {
        let is_unpacking = |assignment: &Syn<'f>| {
            let target = assignment.field(py::FIELD_LEFT);
            target.is_some_and(|target| target.one_of(&TARGETS))
                && belongs_to(*assignment, own.function)
        };
        let assignments = own.assignments.iter().copied();
        let unpackings: Vec<Syn<'f>> = assignments.filter(is_unpacking).collect();
        if unpackings.is_empty() {
            return Ok(());
        }
        let caller = Caller {
            own,
            bound: self.bound_names(own.function, own.module_qn),
            bindings: OnceCell::new(),
        };
        for unpacking in unpackings {
            let reads = decisions.reads_at(types, unpacking.start());
            self.bind_unpacked(unpacking, &caller, &reads, types)?;
        }
        Ok(())
    }

    /// `_bind_unpacked_targets`: each name takes the type at the place of the
    /// last target that binds it.
    fn bind_unpacked(
        &self,
        unpacking: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
        types: &mut Types,
    ) -> Answered<()> {
        let target = unpacking.field(py::FIELD_LEFT);
        let Some((target, right)) = target.zip(unpacking.field(py::FIELD_RIGHT)) else {
            return Ok(());
        };
        let targets = without_comments(target);
        // One taken only for a `nonlocal` target binds the declared names
        // here; the others are the nested def's own.
        let function = caller.own.function;
        let is_nested = unpacking.scope() != Some(function);
        let declared = is_nested.then(|| nonlocal_names(unpacking, function));
        let values = paired(&targets, right);
        let mut found = self.annotated_places(targets.len(), right, caller, reads)?;
        if found.is_empty() {
            found = self.value_types(&values, caller, reads, is_nested)?;
        }
        for (name, place) in last_places(&targets) {
            let is_bound = |declared: &BTreeSet<String>| declared.contains(&name);
            let Some(place) = place.filter(|_| declared.as_ref().is_none_or(is_bound)) else {
                continue;
            };
            let element = found[place].take();
            if let Some(element) = element.filter(|element| !element.is_empty()) {
                types.entry(name).or_insert(element);
                continue;
            }
            let value = values[place].filter(|_| !is_nested);
            if let Some(literal) = value.and_then(|value| self.literal_at(&name, value, caller)) {
                types.insert(name, literal);
            }
        }
        Ok(())
    }

    /// `_annotated_target_types`: what the `tuple[...]` annotation behind an
    /// unpacking of `count` targets gives each; empty when nothing annotates
    /// the value.
    fn annotated_places(
        &self,
        count: usize,
        right: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
    ) -> Answered<Vec<Option<String>>> {
        let elements = self.unpacked_elements(right, caller, reads)?;
        if let [(element, true)] = elements.as_slice() {
            return Ok(vec![Some(element.clone()); count]);
        }
        if !elements.is_empty() && elements.len() != count {
            return Ok(vec![None; count]);
        }
        let elements = elements.into_iter();
        Ok(elements.map(|(element, _)| Some(element)).collect())
    }

    /// `_value_types`: the type of each value that is paired with a target.
    /// The names of a nested def's body may mean something else than the
    /// caller's.
    fn value_types(
        &self,
        values: &[Option<Syn<'f>>],
        caller: &Caller<'f, '_>,
        reads: &Types,
        is_nested: bool,
    ) -> Answered<Vec<Option<String>>> {
        let found = |value: &Option<Syn<'f>>| match value {
            None => Ok(None),
            Some(value) if is_nested => Ok(self.type_in_nested(*value, caller.own.module_qn)),
            Some(value) => self.unpacked_value(*value, caller, reads, 0),
        };
        values.iter().map(found).collect()
    }

    /// `_unpacked_literal_type`: `head, tail = "", ""` types both names as
    /// plain assignments would: where every binding of the name is a literal,
    /// by the last one. One with an annotation is left to it.
    fn literal_at(&self, name: &str, value: Syn<'f>, caller: &Caller<'f, '_>) -> Option<String> {
        if caller.own.rebound.contains(name) {
            return None;
        }
        literal_type(value)?;
        let last = caller.bindings().last(name);
        let last = last.filter(|last| !is_value_of(value, *last));
        if last.is_some_and(|last| last.field(py::FIELD_TYPE).is_some()) {
            return None;
        }
        let value = last
            .and_then(|last| value_bound_to(last, name))
            .unwrap_or(value);
        self.literal_value_type(value, caller.own.module_qn)
    }

    /// `_unpacked_value_type`: a callee the function binds itself is not the
    /// module's of that name, unless it is a class the function defines.
    fn unpacked_value(
        &self,
        value: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
        depth: usize,
    ) -> Answered<Option<String>> {
        let module_qn = caller.own.module_qn;
        if value.is(py::IDENTIFIER) {
            return self.held_where_read(value, caller, reads, depth);
        }
        let callee = value.is(py::CALL).then(|| value.field(py::FIELD_FUNCTION));
        if let Some(name) = callee.flatten().and_then(bound_name) {
            let function = caller.own.function;
            if caller.bound.contains(&name) && !binds_only_its_own_class(function, &name) {
                return Ok(self.parameter_call_type(value, &name, module_qn));
            }
        }
        self.read_type(value, module_qn, reads)
    }

    /// `_identifier_type_at`: the type a bare name holds where an unpacking
    /// reads it. `reads` holds one type for each name of the whole function,
    /// which a binding after the read may have set, so the nearest binding
    /// before it decides.
    fn held_where_read(
        &self,
        read: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
        depth: usize,
    ) -> Answered<Option<String>> {
        let Some(name) = bound_name(read).filter(|_| depth <= LONGEST_CHAIN) else {
            return Ok(None);
        };
        let own = caller.own;
        let held = caller.bindings().read_by(&name, read);
        let Some((binder, described_by)) = held.binder else {
            if !held.is_bound_later {
                return Ok(reads.get(&name).cloned());
            }
            let mut parameters = self.parameter_types(own.function, own.module_qn);
            return Ok(parameters.remove(&name));
        };
        let declared = self.declared_by(described_by);
        if let Some(value) = value_bound_to(binder, &name) {
            return self.given_by(value, caller, reads, depth, declared);
        }
        let right = binder
            .is(py::ASSIGNMENT)
            .then(|| binder.field(py::FIELD_RIGHT));
        if let Some(right) = right.flatten() {
            let found = self.type_at_place(&name, binder, right, caller, reads)?;
            return Ok(found.or(declared));
        }
        // What a loop, a `with`, an import or a `case` binds only the map
        // knows the type of, and only that of the last binding.
        let last = || {
            (!held.is_bound_later)
                .then(|| reads.get(&name).cloned())
                .flatten()
        };
        Ok(declared.or_else(last))
    }

    /// `_position_type`: what the `tuple[...]` annotation behind an unpacking
    /// gives `name`.
    fn type_at_place(
        &self,
        name: &str,
        unpacking: Syn<'f>,
        right: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
    ) -> Answered<Option<String>> {
        let left = unpacking.field(py::FIELD_LEFT);
        let targets = left.map_or_else(Vec::new, without_comments);
        let found = self.annotated_places(targets.len(), right, caller, reads)?;
        let place = last_places(&targets).remove(name).flatten();
        let element = place.and_then(|place| found.into_iter().nth(place));
        Ok(element.flatten().filter(|element| !element.is_empty()))
    }

    /// `_bound_value_type`: the type a binding's value gives its name, else
    /// the one it is `declared` with, which says more than a bare literal.
    fn given_by(
        &self,
        value: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
        depth: usize,
        declared: Option<String>,
    ) -> Answered<Option<String>> {
        if literal_type(value).is_some() {
            let literal = || self.literal_value_type(value, caller.own.module_qn);
            return Ok(declared.or_else(literal));
        }
        let found = self.unpacked_value(value, caller, reads, depth + 1)?;
        Ok(found.filter(|found| !found.is_empty()).or(declared))
    }

    /// `_annotation_type_of`: the type that a binding is annotated with.
    fn declared_by(&self, binding: Syn<'f>) -> Option<String> {
        let annotation = binding.field(py::FIELD_TYPE)?;
        let text = annotation_text(annotation).unwrap_or_default();
        let found = self.annotated_name_type(&text);
        found.filter(|found| !found.is_empty())
    }

    /// `_unpacked_elements`: the positions of the tuple a value carries: by
    /// what its call returns, else by the `tuple[...]` the name is annotated
    /// with, unless the name was bound again since.
    fn unpacked_elements(
        &self,
        value: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
    ) -> Answered<Vec<Element>> {
        if let Some(call) = defining_call(value, caller.own.function) {
            let elements = self.returned_elements(call, caller, reads)?;
            if !elements.is_empty() {
                return Ok(elements);
            }
        }
        if !value.is(py::IDENTIFIER) {
            return Ok(Vec::new());
        }
        let name = value.text();
        let Some(stored) = reads.get(name.as_ref()) else {
            return Ok(Vec::new());
        };
        if supersedes_annotation(&name, value.start(), caller.own.function) {
            return Ok(Vec::new());
        }
        Ok(self.tuple_elements(stored, ""))
    }

    /// `_tuple_return_elements`: the positions of the `tuple[...]` the callee
    /// is annotated to return.
    fn returned_elements(
        &self,
        call: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
    ) -> Answered<Vec<Element>> {
        let Some((definition, qualified_name)) = self.callee_definition(call, caller, reads)?
        else {
            return Ok(Vec::new());
        };
        let annotation = definition.field(py::FIELD_RETURN_TYPE);
        let text = annotation.and_then(annotation_text);
        Ok(text.map_or_else(Vec::new, |text| self.tuple_elements(&text, &qualified_name)))
    }

    /// `_callee_definition`: what a call invokes and its qualified name; none
    /// for a name bound in the caller's own scope.
    fn callee_definition(
        &self,
        call: Syn<'f>,
        caller: &Caller<'f, '_>,
        reads: &Types,
    ) -> Answered<Option<(Syn<'f>, String)>> {
        let Some(callee) = call.field(py::FIELD_FUNCTION) else {
            return Ok(None);
        };
        let (text, module_qn) = (callee.text(), caller.own.module_qn);
        if text.is_empty() {
            return Ok(None);
        }
        let function = |function_qn: String| {
            let definition = self.function_node(&function_qn)?;
            Some((definition, function_qn))
        };
        if callee.is(py::IDENTIFIER) {
            if caller.bound.contains(text.as_ref()) {
                return Ok(None);
            }
            let imported = self.view.imported(module_qn, &text).map(str::to_owned);
            let found = imported.and_then(function);
            return Ok(found.or_else(|| function(format!("{module_qn}{DOT}{text}"))));
        }
        if !callee.is(py::ATTRIBUTE) {
            return Ok(None);
        }
        // `helpers.make_pair()`, through the package's re-exports.
        if let Some((head, rest)) = text.split_once(DOT).filter(|(_, rest)| !rest.is_empty()) {
            let is_free = !caller.bound.contains(head);
            let module = is_free
                .then(|| self.view.imported(module_qn, head))
                .flatten();
            let found = module.map(|module| self.view.follow(&format!("{module}{DOT}{rest}")));
            if let Some(found) = found.and_then(function) {
                return Ok(Some(found));
            }
        }
        let method_qn = self.method_named(&text, module_qn, Some(reads))?;
        Ok(method_qn.and_then(|method_qn| Some((self.method_node(&method_qn)?, method_qn))))
    }
}
