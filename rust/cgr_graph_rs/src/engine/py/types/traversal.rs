//! The pass over a function's own statements that types what its assignments,
//! walruses, `with` targets, `case` patterns and loops bind
//! (`_traverse_single_pass` in `codebase_rag/parsers/py/ast_analyzer.py`).
//!
//! Only what the function's own body binds goes into its map: a nested def's
//! or class's names are its own, unless it declares one `nonlocal`.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::answers::Answered;
use super::infer::Infer;
use super::literals::literal_type;
use super::scopes::{parameter_names, COMPREHENSIONS};
use super::syntax_node::Syn;
use super::walks::{
    belongs_to, comprehension_last_bindings, comprehension_names, identifier_type,
    match_binding_positions, match_last_bindings, names_bound_by_others, references_any,
    walrus_belongs_to, walrus_parts, walrus_scope, walrus_target_start, walruses_under,
    with_targets, Decisions, WithTarget,
};
use super::Types;
use crate::engine::py::syntax as py;
use crate::trees::Preorder;

/// The nodes under a function that bind names, nested defs' too, each kind in
/// source order (`_collect_traverse_nodes`).
#[derive(Default)]
struct Binders<'f> {
    assignments: Vec<Syn<'f>>,
    comprehensions: Vec<Syn<'f>>,
    loops: Vec<Syn<'f>>,
    withs: Vec<Syn<'f>>,
    walruses: Vec<Syn<'f>>,
    clauses: Vec<Syn<'f>>,
}

impl<'f> Binders<'f> {
    fn under(function: Syn<'f>) -> Self {
        let mut found = Binders::default();
        for node in Preorder::new(function.node) {
            let kind = match node.kind() {
                py::ASSIGNMENT => &mut found.assignments,
                py::FOR_STATEMENT => &mut found.loops,
                py::WITH_STATEMENT => &mut found.withs,
                py::NAMED_EXPRESSION => &mut found.walruses,
                py::CASE_CLAUSE => &mut found.clauses,
                kind if COMPREHENSIONS.contains(&kind) => &mut found.comprehensions,
                _ => continue,
            };
            kind.push(function.file.at(node));
        }
        // Of two that start together the shorter one comes first.
        for kind in [
            &mut found.assignments,
            &mut found.comprehensions,
            &mut found.loops,
            &mut found.withs,
            &mut found.walruses,
            &mut found.clauses,
        ] {
            kind.sort_by_key(|node| (node.start(), node.end()));
        }
        found
    }
}

/// What the passes after the single one read of it.
pub struct Traversed<'f> {
    pub comprehensions: Vec<Syn<'f>>,
    pub loops: Vec<Syn<'f>>,
    pub decisions: Decisions,
}

/// `_extract_assignment_variable_name`: the one plain name a target binds.
pub fn bound_name(target: Syn<'_>) -> Option<String> {
    let name = target.is(py::IDENTIFIER).then(|| target.text())?;
    (!name.is_empty()).then(|| name.into_owned())
}

/// The name and the value of an assignment to one plain name.
fn assigned(assignment: Syn<'_>) -> Option<(String, Syn<'_>)> {
    let target = assignment.field(py::FIELD_LEFT)?;
    let value = assignment.field(py::FIELD_RIGHT)?;
    Some((bound_name(target)?, value))
}

/// The name and the value of a walrus.
fn walrus(node: Syn<'_>) -> Option<(String, Syn<'_>)> {
    let (name, value) = walrus_parts(node);
    Some((name.filter(|name| !name.is_empty())?, value?))
}

/// `_binder_name_and_value`: those of a plain assignment or a walrus.
fn binder_parts(binder: Syn<'_>) -> Option<(String, Syn<'_>)> {
    if binder.is(py::ASSIGNMENT) {
        assigned(binder)
    } else {
        walrus(binder)
    }
}

/// `_names_bound_to_non_literals`: the names some binding gives a value other
/// than a literal, which a literal does not type: the map holds one type per
/// name, and `x = {}` must not decide the calls made while `x` was a `Bag`.
fn bound_to_others(scope: Syn<'_>, binders: &[Syn<'_>]) -> HashSet<String> {
    let mut names = HashSet::new();
    let (mut literals, mut literal_names) = (HashSet::new(), HashSet::new());
    for binder in binders {
        let Some((name, value)) = binder_parts(*binder) else {
            continue;
        };
        if literal_type(value).is_none() {
            names.insert(name);
        } else {
            literals.insert(binder.id());
            literal_names.insert(name);
        }
    }
    if !literal_names.is_subset(&names) {
        names.extend(names_bound_by_others(scope, &literals, &literal_names));
    }
    if scope.is(py::FUNCTION_DEFINITION) {
        names.extend(parameter_names(scope));
    }
    names
}

/// `call_head`: the identifier a call's callee starts with: `pkg` for
/// `pkg.make()`.
pub fn call_head(node: Syn<'_>) -> Option<Syn<'_>> {
    let mut head = node
        .is(py::CALL)
        .then(|| node.field(py::FIELD_FUNCTION))??;
    while head.is(py::ATTRIBUTE) {
        head = head.field(py::FIELD_OBJECT)?;
    }
    head.is(py::IDENTIFIER).then_some(head)
}

impl<'f> Infer<'f> {
    /// `_traverse_single_pass`.
    pub fn traverse(
        &self,
        function: Syn<'f>,
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<Traversed<'f>> {
        let Binders {
            mut assignments,
            mut comprehensions,
            mut loops,
            withs,
            mut walruses,
            mut clauses,
        } = Binders::under(function);
        let is_own = |node: &Syn<'f>| node.scope() == Some(function);
        assignments.retain(|assignment| belongs_to(*assignment, function));
        walruses.retain(|walrus| walrus_belongs_to(*walrus, function));
        // One that a nested def rebinds through `nonlocal` reads its value in
        // that def's scope, never in this map.
        let is_nested = |walrus: &Syn<'f>| walrus_scope(*walrus) != Some(function.id());
        let nested: HashSet<usize> = walruses
            .iter()
            .filter(|walrus| is_nested(walrus))
            .map(|walrus| walrus.id())
            .collect();
        clauses.retain(is_own);
        loops.retain(|statement| belongs_to(*statement, function));
        comprehensions.retain(is_own);

        // In source order: a later binding of either form describes the value
        // from there on.
        let mut binders = [assignments.as_slice(), walruses.as_slice()].concat();
        binders.sort_by_key(|binder| binder.start());
        let rebound = bound_to_others(function, &binders);
        for binder in &binders {
            if binder.is(py::ASSIGNMENT) {
                self.type_assignment(*binder, types, module_qn, &rebound);
            } else if nested.contains(&binder.id()) {
                self.type_nonlocal_walrus(*binder, types, module_qn);
            } else {
                self.type_walrus(*binder, types, module_qn, &rebound);
            }
        }

        // Between the two passes over the assignments: a `with` target types
        // from its manager, which the first may have typed, and the second
        // types `r = conn.send()` from the target.
        let targets = with_targets(function, &withs, &clauses);
        let mut dropped: HashSet<String> = HashSet::new();
        let pending = self.type_with_targets(targets, types, module_qn, &mut dropped)?;
        for binder in &binders {
            if !nested.contains(&binder.id()) {
                self.type_by_call(*binder, types, module_qn)?;
            }
        }
        walruses.retain(|walrus| !nested.contains(&walrus.id()));
        let plain = [assignments.as_slice(), walruses.as_slice()].concat();
        self.retry_with_targets(pending, &plain, types, module_qn, &mut dropped)?;

        let decisions =
            self.decide_case_bindings(function, &clauses, &assignments, dropped, types, module_qn)?;
        // Over whatever the passes above wrote, and again after the loops,
        // which write the map without the rule of the last binding.
        decisions.apply(types);
        self.type_comprehensions(function, &comprehensions, types, module_qn)?;
        for statement in &loops {
            self.type_loop(*statement, types, module_qn)?;
        }
        decisions.apply(types);
        self.type_self_attributes(&assignments, types, module_qn)?;
        Ok(Traversed {
            comprehensions,
            loops,
            decisions,
        })
    }

    /// `_process_assignment_simple`.
    fn type_assignment(
        &self,
        assignment: Syn<'f>,
        types: &mut Types,
        module_qn: &str,
        rebound: &HashSet<String>,
    ) {
        let Some((name, value)) = assigned(assignment) else {
            return;
        };
        let found = self.simple_type(value, module_qn).or_else(|| {
            // An annotation says more than the literal does.
            let is_annotated = assignment.field(py::FIELD_TYPE).is_some();
            let is_plain = !rebound.contains(&name) && !is_annotated;
            is_plain.then(|| self.literal_value_type(value, module_qn))?
        });
        if let Some(found) = found {
            types.insert(name, found);
        }
    }

    /// `_process_walrus_simple`: as an assignment of the same value, but that
    /// a bare name's type is read from the map so far.
    fn type_walrus(
        &self,
        node: Syn<'f>,
        types: &mut Types,
        module_qn: &str,
        rebound: &HashSet<String>,
    ) {
        let Some((name, value)) = walrus(node) else {
            return;
        };
        let found = self
            .simple_type(value, module_qn)
            .or_else(|| identifier_type(value, types).filter(|known| !known.is_empty()))
            .or_else(|| {
                let is_plain = !rebound.contains(&name);
                is_plain.then(|| self.literal_value_type(value, module_qn))?
            });
        if let Some(found) = found {
            types.insert(name, found);
        }
    }

    /// `_process_nonlocal_walrus`: its value is read in the nested def's
    /// scope, so only one read without any local types the name.
    fn type_nonlocal_walrus(&self, node: Syn<'f>, types: &mut Types, module_qn: &str) {
        let Some((name, value)) = walrus(node) else {
            return;
        };
        let is_local = node
            .scope()
            .zip(call_head(value))
            .is_some_and(|(own, head)| {
                self.local_names(own, module_qn)
                    .contains(head.text().as_ref())
            });
        let found = (!is_local).then(|| self.simple_type(value, module_qn));
        match found.flatten() {
            Some(found) => types.insert(name, found),
            None => types.remove(&name),
        };
    }

    /// `_process_assignment_complex`, `_process_walrus_complex`: a name still
    /// untyped, by what the call it is bound to returns.
    fn type_by_call(&self, binder: Syn<'f>, types: &mut Types, module_qn: &str) -> Answered<()> {
        let Some((name, value)) = binder_parts(binder) else {
            return Ok(());
        };
        if types.contains_key(&name) {
            return Ok(());
        }
        let found = self.complex_type(value, module_qn, types)?.or_else(|| {
            let is_walrus = !binder.is(py::ASSIGNMENT);
            is_walrus.then(|| identifier_type(value, types))?
        });
        if let Some(found) = found.filter(|found| !found.is_empty()) {
            types.insert(name, found);
        }
        Ok(())
    }

    /// `_retry_with_targets`: type the `with` targets whose managers only the
    /// second pass typed, and then the names bound to what those give. Each
    /// round types one more manager at least, so the loop ends.
    fn retry_with_targets(
        &self,
        mut pending: Vec<WithTarget<'f>>,
        binders: &[Syn<'f>],
        types: &mut Types,
        module_qn: &str,
        dropped: &mut HashSet<String>,
    ) -> Answered<()> {
        while !pending.is_empty() {
            let retried = self.type_with_targets(pending.clone(), types, module_qn, dropped)?;
            if retried.len() == pending.len() {
                return Ok(());
            }
            let is_waiting = |target: &WithTarget<'f>| retried.iter().any(|other| other == target);
            let typed: Vec<WithTarget<'f>> = pending
                .into_iter()
                .filter(|target| !is_waiting(target))
                .collect();
            pending = retried;
            for binder in binders {
                // Without the targets bound only after it: an assignment
                // before `with pool as session` read the earlier `session`.
                let mut later = Vec::new();
                for target in &typed {
                    if target.binds_at > binder.start() {
                        later.extend(types.remove_entry(&target.name));
                    }
                }
                let typed = self.type_by_call(*binder, types, module_qn);
                types.extend(later);
                typed?;
            }
        }
        Ok(())
    }

    /// `_decide_case_bindings`: what the match passes decide, with the passes
    /// over annotations and unpackings that run between them.
    fn decide_case_bindings(
        &self,
        function: Syn<'f>,
        clauses: &[Syn<'f>],
        assignments: &[Syn<'f>],
        dropped: HashSet<String>,
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<Decisions> {
        let last = match_last_bindings(function, clauses);
        let positions = match_binding_positions(clauses).into_iter();
        let mut since: HashMap<String, usize> = positions
            .filter_map(|(name, positions)| Some((name, *positions.first()?)))
            .collect();
        for name in &dropped {
            since.insert(name.clone(), last.get(name).copied().unwrap_or(0));
        }
        let mut decisions = Decisions {
            last,
            since,
            types: dropped.into_iter().map(|name| (name, None)).collect(),
        };
        let aliases = self.match_aliases(function, clauses, &decisions.last, module_qn);
        decisions.types.extend(aliases);
        self.type_annotated(function, assignments, types);
        // On both sides of the unpackings: a capture whose subject only an
        // unpacking types is typed after it, and then what its body unpacks.
        let captured = self.match_captures(clauses, &decisions, types, module_qn)?;
        decisions.types.extend(captured.clone());
        self.type_unpacked(function, assignments, types, module_qn, &decisions)?;
        let again: BTreeMap<String, Option<String>> =
            self.match_captures(clauses, &decisions, types, module_qn)?;
        if again != captured {
            decisions.types.extend(again);
            self.type_unpacked(function, assignments, types, module_qn, &decisions)?;
        }
        Ok(decisions)
    }

    /// `analyze_scoped_comprehensions`: type the variables of `function`'s
    /// comprehensions, but for a name it binds itself: that is another object.
    pub fn type_comprehensions(
        &self,
        function: Syn<'f>,
        comprehensions: &[Syn<'f>],
        types: &mut Types,
        module_qn: &str,
    ) -> Answered<()> {
        if comprehensions.is_empty() {
            return Ok(());
        }
        let own = function.facts();
        let last = comprehension_last_bindings(function);
        for comprehension in comprehensions {
            let mut scratch = types.clone();
            self.type_comprehension(*comprehension, &mut scratch, module_qn)?;
            self.type_comprehension_walruses(*comprehension, &scratch, types, module_qn, &last)?;
            for name in comprehension_names(*comprehension) {
                if own.binds(&name) || own.takes(&name) {
                    continue;
                }
                if let Some(found) = scratch.remove(&name) {
                    types.insert(name, found);
                }
            }
        }
        Ok(())
    }

    /// `_type_comprehension_walrus`: a walrus in a comprehension binds a name
    /// of the function around it, typed here from `scratch`, which holds the
    /// comprehension's own variables. A name the function has a type for keeps
    /// it, unless the value reads one of those variables.
    fn type_comprehension_walruses(
        &self,
        comprehension: Syn<'f>,
        scratch: &Types,
        types: &mut Types,
        module_qn: &str,
        last: &HashMap<String, usize>,
    ) -> Answered<()> {
        let walruses = walruses_under(comprehension);
        if walruses.is_empty() {
            return Ok(());
        }
        let loop_names = comprehension_names(comprehension);
        let mut reads = scratch.clone();
        for node in walruses {
            let Some((name, value)) = walrus(node) else {
                continue;
            };
            let found = self.read_type(value, module_qn, &reads)?;
            let Some(found) = found.filter(|found| !found.is_empty()) else {
                continue;
            };
            reads.insert(name.clone(), found.clone());
            // A later binding of the name, typed or not, decides instead.
            let is_last = last
                .get(&name)
                .is_none_or(|last| *last <= walrus_target_start(node));
            if is_last && (!types.contains_key(&name) || references_any(value, &loop_names)) {
                types.insert(name, found);
            }
        }
        Ok(())
    }
}
