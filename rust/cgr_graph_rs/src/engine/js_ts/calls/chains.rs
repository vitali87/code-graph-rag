//! What a chain of calls reaches, `make().rows[0].save()`: the chain is
//! typed hop by hop from what its first name is
//! (`CallResolver._resolve_chained_call` and `_infer_chained_object_type`),
//! and the last name is a member of that type. A hop bound by a guess types
//! nothing after it.

use super::nodes::{name_of, DOT};
use super::resolver::{Receiver, Resolver, Site, Verdict};
use super::scopes::bound_by_callable;
use super::types::{member_of, RECEIVER_CLASS, RECEIVER_INSTANCE};
use crate::engine::js_ts::extras::natural_qn;
use crate::engine::js_ts::syntax as sx;
use crate::engine::merge::registry::last_part;
use crate::engine::merge::Label;

/// The type of a class itself, not of its instances
/// (`cs.JS_CLASS_VALUE_PREFIX`).
const CLASS_VALUE: &str = "typeof ";
const NEW: &str = "new";
const PATH: &str = "::";
const OPEN: char = '(';
/// How many hops a chain may have (`cs.MAX_RECEIVER_CHAIN_HOPS`).
const MAX_HOPS: usize = 64;

/// `_split_receiver_chain`: the parts between the dots outside any bracket;
/// None for a chain too long to type.
fn hops(chain: &str) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let mut depth = 0_usize;
    let mut start = 0;
    for (at, char) in chain.char_indices() {
        match char {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            DOT if depth == 0 => {
                parts.push(&chain[start..at]);
                if parts.len() >= MAX_HOPS {
                    return None;
                }
                start = at + DOT.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&chain[start..]);
    Some(parts)
}

/// The name a call in a chain is written by: what stands before its
/// arguments.
fn called(hop: &str) -> Option<&str> {
    hop.split_once(OPEN).map(|(name, _)| name)
}

/// `_bind_receiver`: a method that returns `this` gives what it is called
/// on, the instance or the class.
fn bound_to(returned: String, receiver: Option<&str>) -> Option<String> {
    match returned.as_str() {
        RECEIVER_INSTANCE => receiver.map(str::to_owned),
        RECEIVER_CLASS => receiver.map(|receiver| format!("{CLASS_VALUE}{receiver}")),
        _ => Some(returned),
    }
}

/// How many of a chain's parts its base's type covers, with the type.
type Base = (Option<String>, usize);

impl<'t> Resolver<'_, 't> {
    /// `_resolve_chained_call`.
    pub(super) fn chained(&self, site: Site<'_, 't>) -> Option<String> {
        let (receiver, member) = site.name.rsplit_once(DOT)?;
        if member.is_empty() || member.contains([OPEN, ')']) {
            return None;
        }
        let held = self
            .chain_type(receiver, site)
            .filter(|held| !held.is_empty())?;
        if let Some(class) = held.strip_prefix(CLASS_VALUE) {
            return self.typer.static_member_target(class, member);
        }
        let class = if held.contains(DOT) {
            held
        } else {
            self.class_of(&held)
        };
        let found = self.typer.member(&class, member)?;
        self.typer.chained_instance_target(&class, found)
    }

    /// `_chain_class_qn`: the class a type's text names, else the text.
    fn class_of(&self, held: &str) -> String {
        self.typer
            .type_named(held)
            .unwrap_or_else(|| held.to_owned())
    }

    /// `_infer_chained_object_type`.
    fn chain_type(&self, chain: &str, site: Site<'_, 't>) -> Option<String> {
        let mut parts = hops(chain)?;
        let constructed: String;
        if is_split_construction(&parts) {
            // `new ns.Store()`: the namespace is part of the class's name.
            constructed = format!("{}{DOT}{}", parts[0], parts[1]);
            parts.splice(..2, [constructed.as_str()]);
        }
        if parts[0].is_empty() {
            return None;
        }
        let (mut held, covered) = self.base_type(&parts, site)?;
        for hop in &parts[covered..] {
            let receiver = held.filter(|held| !held.is_empty())?;
            held = self.hop_type(&receiver, called(hop)?);
        }
        held
    }

    /// `_chain_base_type`.
    fn base_type(&self, parts: &[&str], site: Site<'_, 't>) -> Option<Base> {
        let base = parts[0];
        if base.contains(OPEN) {
            return Some((self.call_type(base, site), 1));
        }
        if let Some(hop) = parts.get(1).and_then(|hop| called(hop)) {
            if !site.types.contains_key(base) {
                let folded = self
                    .imported_construction(base, hop)
                    .or_else(|| self.first_hop_type(base, hop, site));
                if folded.is_some() {
                    return Some((folded, 2));
                }
            }
        }
        Some((site.types.get(base).cloned(), 1))
    }

    /// `_fold_import_prefix_hop`: `ns.Store()` where the namespace defines
    /// the class.
    fn imported_construction(&self, prefix: &str, name: &str) -> Option<String> {
        let view = self.typer.view;
        let target = view
            .imported(self.typer.module_qn(), prefix)
            .filter(|target| !target.is_empty() && !name.is_empty())?;
        let named = member_of(target, name);
        self.is_type(&named).then_some(named)
    }

    /// `_member_hop_type`: what a method of the type hands back.
    fn hop_type(&self, held: &str, method: &str) -> Option<String> {
        if let Some(class) = held.strip_prefix(CLASS_VALUE) {
            let (found, _) = self.typer.static_member(class, method)?;
            return self.returned(&found, true, Some(class));
        }
        let class = self.class_of(held);
        self.returned(&member_of(&class, method), false, Some(&class))
    }

    /// `_hop_return_type`: what a call of the callable on `receiver` gives.
    fn returned(&self, callable: &str, is_static: bool, receiver: Option<&str>) -> Option<String> {
        let is_missing = !is_static && !self.typer.view.is_registered(callable);
        let inherited = receiver
            .filter(|receiver| is_missing && !receiver.is_empty())
            .and_then(|receiver| self.typer.inherited_member(receiver, last_part(callable)));
        let callable = inherited.as_deref().unwrap_or(callable);
        let returned = self.returned_class(callable, is_static)?;
        bound_to(returned, receiver.filter(|receiver| !receiver.is_empty()))
    }

    /// `_js_return_class` and `js_returned_class`: the registered class a
    /// callable hands back, or the marker of the receiver.
    fn returned_class(&self, callable: &str, is_static: bool) -> Option<String> {
        let returned = self.typer.callable_result(callable, is_static, false)?;
        if [RECEIVER_INSTANCE, RECEIVER_CLASS].contains(&returned.as_str()) {
            return Some(returned);
        }
        if !returned.contains(DOT) {
            return None;
        }
        self.typer
            .reexported(&returned, false)
            .filter(|class| self.typer.view.label(class) == Some(Label::Class))
    }

    /// `_infer_call_base_type`: what `make()` or `new Store()` gives.
    fn call_type(&self, base: &str, site: Site<'_, 't>) -> Option<String> {
        let constructed = site
            .point
            .and_then(|point| self.typer.construction_at(point, base))
            .and_then(|construction| self.typer.value_type(construction))
            .filter(|class| !class.is_empty())
            .and_then(|class| self.typer.type_named(&class));
        if constructed.is_some() {
            return constructed;
        }
        let callee = base
            .split(['<', OPEN])
            .next()
            .filter(|callee| !callee.is_empty() && !callee.contains(PATH))?;
        let found = self.target(Site {
            name: callee,
            ..site
        })?;
        if *self.verdict.borrow() != Verdict::Exact {
            return None;
        }
        self.returned(&found, false, None)
    }

    /// `_fold_js_call_hop`: what the chain's first call gives, made on a
    /// name that is no typed variable.
    fn first_hop_type(&self, base: &str, method: &str, site: Site<'_, 't>) -> Option<String> {
        let is_own = base == sx::THIS || base == sx::SUPER;
        let mut is_static = false;
        let mut named = None;
        if is_own {
            is_static = self.typer.this_names_class(site.point?)?;
        } else {
            named = self.class_written(base, site.point);
            is_static |= named.is_some();
        }
        let callee = match &named {
            Some(class) => self.typer.static_member(class, method)?.0,
            None => self.exact_first_hop(base, method, site)?,
        };
        let receiver = if is_own {
            site.class_context
        } else {
            named.as_deref()
        };
        self.returned(natural_qn(&callee), is_static, receiver)
            .filter(|returned| !returned.is_empty())
    }

    /// `_named_class`: the class a name written where the call starts is,
    /// no parameter or local around it holding the name.
    fn class_written(&self, name: &str, point: Option<usize>) -> Option<String> {
        let (typer, file) = (self.typer, self.typer.file);
        let point = point?;
        file.root
            .named_descendant_for_byte_range(point, point)
            .filter(|here| name_of(*here, file.source).as_deref() == Some(name))
            .filter(|here| !bound_by_callable(file, *here, name, None))?;
        let class = typer.reexported(&typer.class_named(name)?, false)?;
        (typer.view.label(&class) == Some(Label::Class)).then_some(class)
    }

    /// `_exact_first_hop`: the callee of the chain's first call, bound
    /// exactly or not at all. Its verdict goes no further than here.
    fn exact_first_hop(&self, base: &str, method: &str, site: Site<'_, 't>) -> Option<String> {
        let outer = self.verdict.borrow().clone();
        let name = member_of(base, method);
        let found = self.target(Site {
            name: &name,
            receiver: Receiver::Other,
            ..site
        });
        let is_exact = self.verdict.replace(outer) == Verdict::Exact;
        if found.is_some() {
            return found.filter(|_| is_exact);
        }
        // `this.m()` in an arrow: the names climb from the arrow to its
        // method, not to the class.
        let class = site.class_context.filter(|_| base == sx::THIS)?;
        self.typer.member(class, method)
    }
}

/// `_join_js_new_namespace_part`: whether the chain opens with `new ns` and
/// the call that constructs from it.
fn is_split_construction(parts: &[&str]) -> bool {
    let [first, second, ..] = parts else {
        return false;
    };
    first.split_whitespace().next() == Some(NEW) && !first.contains(OPEN) && second.contains(OPEN)
}
