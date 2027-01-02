//! Which value each target of an unpacking takes: those of a literal sequence
//! by their places (`pair_unpacking_targets` in
//! `codebase_rag/parsers/py/utils.py`, and what reads it in `ast_analyzer.py`).

use std::collections::HashMap;

use super::scopes::{bindings_in, pattern_names};
use super::syntax_node::Syn;
use super::walks::{annotates, walrus_parts};
use crate::engine::py::syntax as py;

/// `cs.PY_UNPACKING_TARGET_TYPES`.
pub const TARGETS: [&str; 3] = [py::PATTERN_LIST, py::TUPLE_PATTERN, py::LIST_PATTERN];
/// `cs.PY_UNPACKING_VALUE_TYPES`.
const VALUES: [&str; 3] = [py::EXPRESSION_LIST, py::LIST, py::TUPLE];
const SPLATS: [&str; 2] = [py::LIST_SPLAT, py::DICTIONARY_SPLAT];
/// What gives its targets a value that it reads first.
const GIVERS: [&str; 3] = [
    py::ASSIGNMENT,
    py::AUGMENTED_ASSIGNMENT,
    py::NAMED_EXPRESSION,
];

/// `sequence_items`: the targets or the values that one side lists.
pub fn without_comments(node: Syn<'_>) -> Vec<Syn<'_>> {
    let children = node.named().into_iter();
    children.filter(|child| !child.is(py::COMMENT)).collect()
}

/// `_is_starred_target`: `*rest`, or `*self.rest`, whose star the grammar
/// puts on the object.
fn is_starred(target: &Syn<'_>) -> bool {
    if target.is(py::ATTRIBUTE) {
        let object = target.field(py::FIELD_OBJECT);
        return object.is_some_and(|object| object.is(py::LIST_SPLAT));
    }
    target.one_of(&[py::LIST_SPLAT, py::LIST_SPLAT_PATTERN])
}

/// `pair_unpacking_targets`: the value each target takes from a literal
/// sequence. None where no one value is known: the counts differ, a splat
/// among the values shifts them, or the target takes a list. The targets on
/// either side of one star keep the first and the last values.
pub fn paired<'f>(targets: &[Syn<'f>], right: Syn<'f>) -> Vec<Option<Syn<'f>>> {
    let unpaired = vec![None; targets.len()];
    if !right.one_of(&VALUES) {
        return unpaired;
    }
    let values = without_comments(right);
    let is_splat = |node: &Syn<'f>| node.one_of(&SPLATS);
    let holds_splat = |value: &Syn<'f>| is_splat(value) || value.named().iter().any(is_splat);
    let mut stars = (0..targets.len()).filter(|place| is_starred(&targets[*place]));
    let (star, others) = (stars.next(), stars.next());
    if others.is_some() || values.iter().any(holds_splat) {
        return unpaired;
    }
    let values: Vec<Option<Syn<'f>>> = values.into_iter().map(Some).collect();
    let Some(star) = star else {
        return if values.len() == targets.len() {
            values
        } else {
            unpaired
        };
    };
    if targets.len() > values.len() + 1 {
        return unpaired;
    }
    let after = targets.len() - star - 1;
    let last = values[values.len() - after..].iter().copied();
    let first = values[..star].iter().copied();
    first.chain([None]).chain(last).collect()
}

/// `_last_positions`: which of an unpacking's targets each name it binds gets
/// its value from: the last, as they are bound from left to right. None when
/// that one is starred or a pattern, which takes no one value.
pub fn last_places(targets: &[Syn<'_>]) -> HashMap<String, Option<usize>> {
    let mut places = HashMap::new();
    for (place, target) in targets.iter().enumerate() {
        let place = target.is(py::IDENTIFIER).then_some(place);
        for name in pattern_names(*target) {
            let name = name.text();
            if !name.is_empty() {
                places.insert(name.into_owned(), place);
            }
        }
    }
    places
}

/// `_unpacked_names`: the value, or None, that each name an unpacking binds
/// ends up with.
pub fn unpacked_names<'f>(left: Syn<'f>, right: Syn<'f>) -> HashMap<String, Option<Syn<'f>>> {
    let targets = without_comments(left);
    let values = paired(&targets, right);
    let places = last_places(&targets).into_iter();
    places
        .map(|(name, place)| (name, place.and_then(|place| values[place])))
        .collect()
}

/// `_value_bound_to`: the one value that a plain assignment, a walrus or a
/// place of an unpacking gives `name`; None for any other binding.
pub fn value_bound_to<'f>(binder: Syn<'f>, name: &str) -> Option<Syn<'f>> {
    if binder.is(py::NAMED_EXPRESSION) {
        return walrus_parts(binder).1;
    }
    let left = binder
        .is(py::ASSIGNMENT)
        .then(|| binder.field(py::FIELD_LEFT));
    let (left, right) = left.flatten().zip(binder.field(py::FIELD_RIGHT))?;
    if !left.one_of(&TARGETS) {
        return Some(right);
    }
    unpacked_names(left, right).remove(name).flatten()
}

/// `_is_value_of`: whether `read` stands in the value that `binder` gives its
/// targets.
pub fn is_value_of(read: Syn<'_>, binder: Syn<'_>) -> bool {
    binder.one_of(&GIVERS) && binder.start() <= read.start() && read.start() < binder.end()
}

/// `_ReadBinding`: what a name holds where it is read.
pub struct Held<'f> {
    /// The nearest binding before, and the statement whose annotation would
    /// describe it.
    pub binder: Option<(Syn<'f>, Syn<'f>)>,
    /// Whether the name is bound again after the read.
    pub is_bound_later: bool,
}

/// Every binding of each name of a scope's own body by where its identifier
/// ends, read once for all its unpackings (`_bindings_by_name`).
pub struct Bindings<'f>(HashMap<String, Vec<(usize, Syn<'f>)>>);

impl<'f> Bindings<'f> {
    pub fn of(scope: Syn<'f>) -> Self {
        let mut found: HashMap<String, Vec<(usize, Syn<'f>)>> = HashMap::new();
        for (binder, name) in bindings_in(scope) {
            let places = found.entry(name.text().into_owned()).or_default();
            places.push((name.end(), binder));
        }
        for places in found.values_mut() {
            places.sort_by_key(|(end, _)| *end);
        }
        Bindings(found)
    }

    fn named(&self, name: &str) -> &[(usize, Syn<'f>)] {
        self.0.get(name).map_or(&[], Vec::as_slice)
    }

    /// `last_binding`.
    pub fn last(&self, name: &str) -> Option<Syn<'f>> {
        self.named(name).last().map(|(_, binder)| *binder)
    }

    /// `binding_read_by`: what `read` finds `name` bound to. A statement's own
    /// targets are bound after its value is read: `r, p = p, Other()` reads
    /// the `p` from before. A bare `p: T` describes the first binding after it
    /// alone.
    pub fn read_by(&self, name: &str, read: Syn<'f>) -> Held<'f> {
        let places = self.named(name);
        let mut before = places.partition_point(|(end, _)| *end <= read.start());
        while before > 0 && is_value_of(read, places[before - 1].1) {
            before -= 1;
        }
        let is_bound_later = before < places.len();
        let Some(binder) = before.checked_sub(1).map(|last| places[last].1) else {
            return Held {
                binder: None,
                is_bound_later,
            };
        };
        let declared = before.checked_sub(2).map(|last| places[last].1);
        let declared = declared.filter(|declared| only_declares(*declared));
        let described_by = declared.filter(|_| !annotates(binder)).unwrap_or(binder);
        Held {
            binder: Some((binder, described_by)),
            is_bound_later,
        }
    }
}

/// `_only_declares`: whether a statement is a bare `name: T`, which gives no
/// value.
fn only_declares(binder: Syn<'_>) -> bool {
    annotates(binder) && binder.field(py::FIELD_RIGHT).is_none()
}

/// `_bound_names_and_values`, for an unpacking: the names it binds in the body
/// of `scope` itself, each with its one value or None.
pub fn names_unpacked_in<'f>(binder: Syn<'f>, scope: Syn<'f>) -> HashMap<String, Option<Syn<'f>>> {
    let left = binder.field(py::FIELD_LEFT);
    let left = left.filter(|left| left.one_of(&TARGETS) && binder.scope() == Some(scope));
    let sides = left.zip(binder.field(py::FIELD_RIGHT));
    sides.map_or_else(HashMap::new, |(left, right)| unpacked_names(left, right))
}
