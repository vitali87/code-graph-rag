//! What a class's own methods assign to its attributes, the same wherever in
//! the class it is read: one type for each attribute, "" for one they give
//! several types or none that is known (`_read_assigned_member_types` and what
//! it asks in `codebase_rag/parsers/py/variable_analyzer.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::answers::Answered;
use super::attributes::{
    attribute_writes, bound_to_non_literals, written_attribute, Given, Writes,
};
use super::infer::Infer;
use super::lookups::head_of;
use super::pairs::{without_comments, TARGETS};
use super::receivers::{receiver, receiver_is_the_class};
use super::returns::{CLS, SELF_PREFIX};
use super::scopes::NESTED_SCOPES;
use super::syntax_node::Syn;
use super::walks::of_kind;
use super::Types;
use crate::engine::py::syntax as py;
use crate::trees::Preorder;

const DOT: char = '.';
/// An attribute whose type is not known, or not one
/// (`_UNKNOWN_MEMBER_TYPE`): neither another method nor a base fills it in.
const UNKNOWN: &str = "";
const LOOPS: [&str; 2] = [py::FOR_STATEMENT, py::WHILE_STATEMENT];
/// What ends a method, or hands over while it runs (`_EXIT_STATEMENT_TYPES`).
const EXITS: [&str; 3] = [py::RETURN_STATEMENT, py::RAISE_STATEMENT, py::YIELD];
/// Targets gone into for the names they bind (`_TARGET_WRAPPERS`).
const WRAPPERS: [&str; 5] = [
    py::PATTERN_LIST,
    py::TUPLE_PATTERN,
    py::LIST_PATTERN,
    py::LIST_SPLAT_PATTERN,
    py::AS_PATTERN_TARGET,
];

/// Where each parameter is bound again: the byte, and the loops around it.
type Rebinds = HashMap<String, Vec<(usize, Vec<usize>)>>;

/// What one method's assignments are read by (`_MethodWriteContext`).
struct Method<'f, 'm> {
    module_qn: &'m str,
    body: Syn<'f>,
    /// The function around the class.
    around: Option<Syn<'f>>,
    parameters: Types,
    rebinds: Rebinds,
    /// The names the method, and those the function around it, bind.
    shadowed: HashSet<String>,
    shadowed_around: HashSet<String>,
    writes: Writes<'m>,
}

/// Where the type of an attribute was read from, which says what its names
/// stand for (`_TypeOrigin`).
enum Origin {
    Method,
    Around,
    Elsewhere,
}

/// `_writes_a_self_attribute`.
fn writes_an_attribute(target: Syn<'_>) -> bool {
    let is_written = |target: Syn<'_>| written_attribute(target, "").is_some();
    target.is(py::ATTRIBUTE)
        || target.one_of(&TARGETS) && without_comments(target).into_iter().any(is_written)
}

/// `_direct_method_of_class`: the method of `class`'s own body an assignment
/// to an attribute stands in, in no other definition.
fn own_method<'f>(assignment: Syn<'f>, class: Syn<'f>) -> Option<Syn<'f>> {
    assignment
        .field(py::FIELD_LEFT)
        .filter(|left| writes_an_attribute(*left))?;
    let mut around = assignment.around();
    let method = around.find(|node| node.one_of(&[py::FUNCTION_DEFINITION, py::CLASS_DEFINITION]));
    let method = method.filter(|method| method.is(py::FUNCTION_DEFINITION))?;
    let parent = method.parent()?;
    let block = if parent.is(py::DECORATED_DEFINITION) {
        parent.parent()?
    } else {
        parent
    };
    (block.parent() == Some(class)).then_some(method)
}

/// `_statement_may_exit`.
fn may_exit(statement: Syn<'_>) -> bool {
    let mut nodes = Preorder::new(statement.node);
    while let Some(node) = nodes.next() {
        if EXITS.contains(&node.kind()) {
            return true;
        }
        if NESTED_SCOPES.contains(&node.kind()) {
            nodes.skip_children();
        }
    }
    false
}

/// `_binding_target_nodes`.
fn targets(node: Syn<'_>) -> Vec<Syn<'_>> {
    let target = match node.kind() {
        py::ASSIGNMENT | py::AUGMENTED_ASSIGNMENT | py::FOR_STATEMENT => node.field(py::FIELD_LEFT),
        py::FUNCTION_DEFINITION | py::CLASS_DEFINITION | py::NAMED_EXPRESSION => {
            node.field(py::FIELD_NAME)
        }
        py::AS_PATTERN => node.field(py::FIELD_ALIAS),
        py::DELETE_STATEMENT => return node.named(),
        _ => None,
    };
    target.into_iter().collect()
}

/// `_bound_target_names`.
fn names_of(target: Syn<'_>) -> Vec<String> {
    let mut names = Vec::new();
    let mut pending = vec![target];
    while let Some(node) = pending.pop() {
        if node.is(py::IDENTIFIER) {
            names.push(node.text().into_owned());
        } else if node.one_of(&WRAPPERS) {
            pending.extend(node.named());
        }
    }
    names
}

/// `_collect_parameter_rebinds`.
fn rebinds_of(body: Syn<'_>, parameters: &Types) -> Rebinds {
    let mut rebinds = Rebinds::new();
    if parameters.is_empty() {
        return rebinds;
    }
    let mut pending = vec![(body, Vec::new())];
    while let Some((node, loops)) = pending.pop() {
        for target in targets(node) {
            for name in names_of(target) {
                if parameters.contains_key(&name) {
                    let held = rebinds.entry(name).or_default();
                    held.push((target.start(), loops.clone()));
                }
            }
        }
        if node.one_of(&NESTED_SCOPES) {
            continue;
        }
        let mut inside = loops;
        if node.one_of(&LOOPS) {
            inside.push(node.id());
        }
        let children = node.named().into_iter();
        pending.extend(children.map(|child| (child, inside.clone())));
    }
    rebinds
}

/// The call a value is, or that each element of a list comprehension is.
fn called(value: Option<Syn<'_>>) -> Option<Syn<'_>> {
    let mut value = value;
    while let Some(listed) = value.filter(|value| value.is(py::LIST_COMPREHENSION)) {
        value = listed.field(py::FIELD_BODY);
    }
    value.filter(|value| value.is(py::CALL))
}

impl<'f> Method<'f, '_> {
    /// `_live_parameters`: the parameters that still hold what the method was
    /// handed where the assignment runs.
    fn live_parameters(&self, assignment: Syn<'f>) -> Types {
        let mut parameters = self.parameters.clone();
        if self.rebinds.is_empty() {
            return parameters;
        }
        let around = assignment.around().take_while(|node| *node != self.body);
        let loops: HashSet<usize> = around
            .filter(|node| node.one_of(&LOOPS))
            .map(Syn::id)
            .collect();
        parameters.retain(|name, _| {
            let mut rebinds = self.rebinds.get(name).into_iter().flatten();
            !rebinds.any(|(start, held)| {
                *start < assignment.start() || held.iter().any(|held| loops.contains(held))
            })
        });
        parameters
    }

    /// `_callee_is_shadowed`: whether a value without an annotation calls what
    /// the method binds itself.
    fn calls_a_local(&self, assignment: Syn<'f>, value: Option<Syn<'f>>) -> bool {
        if assignment.field(py::FIELD_TYPE).is_some() {
            return false;
        }
        let value = value.or_else(|| assignment.field(py::FIELD_RIGHT));
        let callee = called(value).and_then(|call| call.field(py::FIELD_FUNCTION));
        let Some(callee) = callee.filter(|callee| callee.one_of(&[py::IDENTIFIER, py::ATTRIBUTE]))
        else {
            return false;
        };
        let text = callee.text();
        if callee.is(py::IDENTIFIER) {
            return self.shadowed.contains(text.as_ref());
        }
        let head = head_of(&text);
        head != self.writes.prefix.trim_end_matches(DOT) && self.shadowed.contains(head)
    }

    /// `_member_type_origin`.
    fn origin(&self, assignment: Syn<'f>, found: &str, value: Option<Syn<'f>>) -> Origin {
        if assignment.field(py::FIELD_TYPE).is_some() {
            return Origin::Around;
        }
        let value = value.or_else(|| assignment.field(py::FIELD_RIGHT));
        if value.is_some_and(|value| value.is(py::IDENTIFIER)) {
            return Origin::Around;
        }
        let callee = called(value).and_then(|call| call.field(py::FIELD_FUNCTION));
        if callee.is_some_and(|callee| callee.spells(found)) {
            return Origin::Method;
        }
        Origin::Elsewhere
    }
}

/// What each attribute may hold, and those whose earlier types stay: the
/// method may have ended, or handed over, before a later write.
#[derive(Default)]
struct Members {
    types: BTreeMap<String, BTreeSet<String>>,
    pinned: HashSet<String>,
}

impl<'f> Infer<'f> {
    /// `_read_assigned_member_types`.
    pub(super) fn read_assigned_members(&self, class: Syn<'f>, module_qn: &str) -> Answered<Types> {
        // Only the writes of the class's own methods: an inner function or
        // class can bind a `self` of its own.
        let mut methods: Vec<(Syn<'f>, Vec<Syn<'f>>)> = Vec::new();
        for assignment in of_kind(class, py::ASSIGNMENT) {
            let Some(method) = own_method(assignment, class) else {
                continue;
            };
            match methods.last_mut().filter(|(last, _)| *last == method) {
                Some((_, assignments)) => assignments.push(assignment),
                None => methods.push((method, vec![assignment])),
            }
        }
        let mut types: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (method, assignments) in methods {
            for (member, found) in self.written_by(method, &assignments, module_qn)? {
                types.entry(member).or_default().extend(found);
            }
        }
        // The order of the methods says nothing of the order they run in.
        let only = |mut found: BTreeSet<String>| match found.len() {
            1 => found.pop_first().unwrap_or_default(),
            _ => UNKNOWN.to_owned(),
        };
        let types = types.into_iter();
        Ok(types.map(|(member, found)| (member, only(found))).collect())
    }

    /// `_method_member_types`.
    fn written_by(
        &self,
        method: Syn<'f>,
        assignments: &[Syn<'f>],
        module_qn: &str,
    ) -> Answered<BTreeMap<String, BTreeSet<String>>> {
        let mut members = Members::default();
        let Some(name) = receiver(method) else {
            return Ok(members.types);
        };
        if name == CLS && !receiver_is_the_class(method) {
            return Ok(members.types);
        }
        let Some(body) = method.field(py::FIELD_BODY) else {
            return Ok(members.types);
        };
        let parameters = self.annotated_parameters(method);
        let around = method
            .around()
            .find(|node| node.is(py::FUNCTION_DEFINITION));
        let shadowed_around = around.map(|around| self.bound_names(around, module_qn));
        let context = Method {
            module_qn,
            body,
            around,
            rebinds: rebinds_of(body, &parameters),
            parameters,
            shadowed: self.bound_names(method, module_qn),
            shadowed_around: shadowed_around.unwrap_or_default(),
            writes: Writes {
                prefix: &format!("{name}{DOT}"),
                rebound: &bound_to_non_literals(assignments),
            },
        };
        let mut pending = assignments.iter().copied().peekable();
        for statement in body.named() {
            while let Some(assignment) = pending.next_if(|next| next.start() < statement.end()) {
                // One the grammar could not place in a statement is in none.
                if statement.start() <= assignment.start() {
                    self.record_writes(assignment, statement, &context, &mut members)?;
                }
            }
            if !members.types.is_empty() && may_exit(statement) {
                members.pinned.extend(members.types.keys().cloned());
            }
        }
        Ok(members.types)
    }

    /// `_record_method_assignment`.
    fn record_writes(
        &self,
        assignment: Syn<'f>,
        statement: Syn<'f>,
        method: &Method<'f, '_>,
        members: &mut Members,
    ) -> Answered<()> {
        let always_runs = assignment.parent() == Some(statement);
        for (member, found) in self.member_types(assignment, method)? {
            let held = members.types.entry(member.clone()).or_default();
            if always_runs && !members.pinned.contains(&member) {
                held.clear();
            }
            held.insert(found);
        }
        Ok(())
    }

    /// `_assignment_member_types`.
    fn member_types(
        &self,
        assignment: Syn<'f>,
        method: &Method<'f, '_>,
    ) -> Answered<Vec<(String, String)>> {
        let mut found = Vec::new();
        let mut local = method.live_parameters(assignment);
        let (module_qn, writes) = (method.module_qn, &method.writes);
        self.type_self_assignment(assignment, &mut local, module_qn, writes)?;
        for (name, given) in attribute_writes(assignment, method.writes.prefix) {
            let value = given.value();
            let member = format!("{SELF_PREFIX}{}", &name[method.writes.prefix.len()..]);
            if value.is_some() && method.calls_a_local(assignment, value) {
                found.push((member, UNKNOWN.to_owned()));
                continue;
            }
            if let Some(read) = local.get(&name) {
                let read = self.member_type(read, assignment, &local, value, method);
                found.push((member, read));
                continue;
            }
            // `self.x = None` says nothing of what the attribute will hold.
            let holds_nothing = match given {
                Given::Value(value) => value.is(py::NONE),
                Given::Unknown => false,
                Given::Nothing => true,
            };
            if !holds_nothing || assignment.field(py::FIELD_TYPE).is_some() {
                found.push((member, UNKNOWN.to_owned()));
            }
        }
        Ok(found)
    }

    /// `_normalize_member_type`: one spelling for each class, so that writes
    /// that name it in different ways agree.
    fn member_type(
        &self,
        found: &str,
        assignment: Syn<'f>,
        local: &Types,
        value: Option<Syn<'f>>,
        method: &Method<'f, '_>,
    ) -> String {
        if found.is_empty() || self.view.contains(found) {
            return found.to_owned();
        }
        let head = head_of(found);
        let is_dotted = found.contains(DOT);
        let (is_shadowed, scope) = match method.origin(assignment, found, value) {
            Origin::Method => (
                method.shadowed.contains(head) || is_dotted && local.contains_key(head),
                Some(assignment),
            ),
            Origin::Around => (method.shadowed_around.contains(head), method.around),
            Origin::Elsewhere => (false, None),
        };
        if is_shadowed {
            return UNKNOWN.to_owned();
        }
        if !is_dotted {
            let class = self.view.class_named(found, method.module_qn);
            let class = class.filter(|class| !class.is_empty());
            return class.unwrap_or_else(|| found.to_owned());
        }
        // `_normalize_dotted_member_type`.
        let rebinds = self.rebinds_import(method.module_qn, head, scope);
        let class = self.dotted_class(found, method.module_qn, rebinds);
        class.unwrap_or_else(|| {
            let kept = if rebinds { UNKNOWN } else { found };
            kept.to_owned()
        })
    }
}
