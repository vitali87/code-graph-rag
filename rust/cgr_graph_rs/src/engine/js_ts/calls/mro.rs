//! The order a class's member is looked up in when the call runs on an
//! instance that may be of any class below (`_c3_mro` in
//! `call_resolver.py`): the C3 linearisation of the class and what it
//! extends, `D, B, C, A` for `D(B, C)` with both on `A`. A class has one
//! base; an interface merged onto it, or a mixin, gives it more.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, PoisonError};

use super::types::{member_of, Typer};

/// What one linearisation may copy or compare before it gives up
/// (`_MAX_C3_STEPS`).
const MAX_STEPS: usize = 200_000;
/// How long an order may be, and how many are kept (`_MAX_KEPT_MRO_LENGTH`,
/// `_MAX_KEPT_MROS`): a generated chain gives each of its classes an order as
/// long as itself.
const MAX_KEPT_LENGTH: usize = 256;
const MAX_KEPT: usize = 4096;

/// A class with its only base, that one's only base and so on, up to a class
/// with several bases, with none, or already linearised.
struct Chain {
    names: Vec<String>,
    bases: Vec<String>,
}

enum Visit {
    /// The class, and its chain once each base of it has its order.
    Open(String),
    Close(String, Chain),
}

/// `c3_linearize`: the class and those above it; None on a cycle, on bases
/// that contradict each other, or when it costs more than any real one.
pub fn linearized(class_qn: &str, bases_of: impl Fn(&str) -> Vec<String>) -> Option<Vec<String>> {
    let mut orders: HashMap<String, Vec<String>> = HashMap::new();
    let mut active: HashSet<String> = HashSet::new();
    let mut steps_left = MAX_STEPS;
    let mut pending = vec![Visit::Open(class_qn.to_owned())];
    while let Some(visit) = pending.pop() {
        match visit {
            Visit::Open(class) => {
                if orders.contains_key(&class) {
                    continue;
                }
                let chain = chain_from(&class, &orders, &mut active, &bases_of)?;
                let bases = chain.bases.clone();
                pending.push(Visit::Close(class, chain));
                pending.extend(bases.into_iter().rev().map(Visit::Open));
            }
            Visit::Close(class, chain) => {
                for name in &chain.names {
                    active.remove(name);
                }
                let parents: Vec<&Vec<String>> = chain
                    .bases
                    .iter()
                    .map(|base| orders.get(base))
                    .collect::<Option<_>>()?;
                let length =
                    chain.names.len() + parents.iter().map(|order| order.len()).sum::<usize>();
                steps_left = steps_left.checked_sub(length * parents.len().max(1))?;
                let above = match parents.as_slice() {
                    [only] => (*only).clone(),
                    _ => merged(&parents, &chain.bases)?,
                };
                let last = chain.names.last()?.clone();
                let order = |names: &[String]| [names, &above].concat();
                orders.insert(last.clone(), order(std::slice::from_ref(&last)));
                orders.insert(class, order(&chain.names));
            }
        }
    }
    orders.remove(class_qn)
}

/// The single-base chain from `class`; None on a cycle.
fn chain_from(
    class: &str,
    orders: &HashMap<String, Vec<String>>,
    active: &mut HashSet<String>,
    bases_of: &impl Fn(&str) -> Vec<String>,
) -> Option<Chain> {
    let mut names = Vec::new();
    let mut class = class.to_owned();
    while !orders.contains_key(&class) {
        if !active.insert(class.clone()) {
            return None;
        }
        let mut bases = bases_of(&class);
        names.push(class);
        if bases.len() != 1 {
            return Some(Chain { names, bases });
        }
        class = bases.remove(0);
    }
    Some(Chain {
        names,
        bases: vec![class],
    })
}

/// `_c3_merge`: the bases' orders joined, each class before those its own
/// order holds behind it.
fn merged(parents: &[&Vec<String>], bases: &Vec<String>) -> Option<Vec<String>> {
    let mut rows: Vec<VecDeque<&str>> = parents
        .iter()
        .copied()
        .chain([bases])
        .map(|row| row.iter().map(String::as_str).collect())
        .filter(|row: &VecDeque<&str>| !row.is_empty())
        .collect();
    // How many rows still hold a class behind their head.
    let mut waiting: HashMap<&str, usize> = HashMap::new();
    for name in rows.iter().flat_map(|row| row.iter().skip(1)) {
        *waiting.entry(name).or_default() += 1;
    }
    let mut order = Vec::new();
    while !rows.is_empty() {
        let head = rows
            .iter()
            .filter_map(|row| row.front().copied())
            .find(|head| waiting.get(head).is_none_or(|count| *count == 0))?;
        order.push(head.to_owned());
        for row in &mut rows {
            if row.front() == Some(&head) {
                row.pop_front();
                if let Some(count) = row.front().and_then(|next| waiting.get_mut(next)) {
                    *count -= 1;
                }
            }
        }
        rows.retain(|row| !row.is_empty());
    }
    Some(order)
}

impl<'c> Typer<'c, '_> {
    /// `_c3_mro`: the class and those above it, each by where it is defined,
    /// in the order its members are looked up in; as they are met when they
    /// have no such order.
    fn order(self, class_qn: &str) -> Arc<Vec<String>> {
        let kept = || {
            self.view
                .orders
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        if let Some(known) = kept().get(class_qn) {
            return Arc::clone(known);
        }
        let defined = |name: &str| self.reexported(name, false).unwrap_or_default();
        let bases_of = |class: &str| -> Vec<String> {
            let bases = self.view.parents(class).iter();
            bases.map(|base| defined(base)).collect()
        };
        let order = linearized(class_qn, bases_of).unwrap_or_else(|| {
            let lineage = self.view.lineage(class_qn).into_iter();
            lineage.map(defined).collect()
        });
        let order = Arc::new(order);
        let mut orders = kept();
        let is_kept = order.len() <= MAX_KEPT_LENGTH && orders.len() < MAX_KEPT;
        if is_kept && !self.is_giving_up() {
            orders.insert(class_qn.to_owned(), Arc::clone(&order));
        }
        order
    }

    /// `_method_by_mro`: the class's member of the name, else the first one
    /// along its order.
    pub fn member_by_order(self, class_qn: &str, member: &str) -> Option<String> {
        let own = member_of(class_qn, member);
        if self.view.is_registered(&own) {
            return Some(own);
        }
        self.order(class_qn)
            .iter()
            .skip(1)
            .map(|class| member_of(class, member))
            .find(|found| self.view.is_registered(found))
    }

    /// `_concrete_subclasses`: every class below the class; None when a
    /// lookup gave up.
    pub fn classes_below(self, class_qn: &str) -> Option<HashSet<&'c str>> {
        let named = self.noted(self.view.subclasses())?;
        let below = |class: &str| named.get(class).into_iter().flatten().map(String::as_str);
        let mut found: HashSet<&str> = HashSet::new();
        let mut waiting: Vec<&str> = below(class_qn).collect();
        while let Some(class) = waiting.pop() {
            if found.insert(class) {
                waiting.extend(below(class));
            }
        }
        Some(found)
    }
}
