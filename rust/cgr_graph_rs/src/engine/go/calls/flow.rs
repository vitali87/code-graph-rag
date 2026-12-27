//! The callable flow's finalize for Go (`finalize_callable_param_flow`):
//! once every file's calls are walked, the callables handed to a callable
//! parameter are followed along the calls that pass them on, and each lands
//! as a CALLS edge where the parameter is invoked.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::resolve::Resolution;
use super::view::View;
use super::walk::{FileFlow, SiteProperties, CALLS, INSTANTIATES, MODULE};
use super::{Property, Row};
use crate::engine::merge::Label;

const KEY_RESOLUTION: &str = "resolution";

type Slot = (String, String);

/// The finalize's rows, over the files' flows in walk order.
pub fn finalize(view: &View<'_>, flows: &[&FileFlow]) -> Vec<Row> {
    let mut rows = Vec::new();
    // `_flow_param_names`: one dict over the pass, the last write winning,
    // kept in the order of each function's first write. Every Go function
    // writes, so it is keyed as Python's dict is.
    let mut param_names: Vec<(&String, &Vec<String>)> = Vec::new();
    let mut param_at: HashMap<&str, usize> = HashMap::new();
    for flow in flows {
        for (qn, names) in &flow.param_names {
            match param_at.get(qn.as_str()) {
                Some(&at) => param_names[at].1 = names,
                None => {
                    param_at.insert(qn, param_names.len());
                    param_names.push((qn, names));
                }
            }
        }
    }
    let names_of =
        |qn: &str| -> Option<&Vec<String>> { param_at.get(qn).map(|&at| param_names[at].1) };
    // `_merged_returned_callables`: Go records no returned calls.
    let mut returned: HashMap<&str, BTreeSet<&String>> = HashMap::new();
    for flow in flows {
        for (producer, callables) in &flow.returned_callables {
            returned
                .entry(producer.as_str())
                .or_default()
                .extend(callables.iter());
        }
    }
    // `_callable_flow_slots`.
    let mut seeds: HashMap<Slot, BTreeSet<String>> = HashMap::new();
    let mut edges: Vec<(Slot, Vec<Slot>)> = Vec::new();
    let mut edge_at: HashMap<Slot, usize> = HashMap::new();
    let mut linked: HashSet<(Slot, Slot)> = HashSet::new();
    for arg in flows.iter().flat_map(|flow| &flow.args) {
        let Some(param) = names_of(&arg.callee_qn).and_then(|names| names.get(arg.position)) else {
            continue;
        };
        let slot = (arg.callee_qn.clone(), param.clone());
        if !arg.source_concrete.is_empty() {
            seeds
                .entry(slot)
                .or_default()
                .insert(arg.source_concrete.clone());
        } else {
            let source = (arg.source_caller.clone(), arg.source_param.clone());
            if !linked.insert((slot.clone(), source.clone())) {
                continue;
            }
            match edge_at.get(&slot) {
                Some(&at) => edges[at].1.push(source),
                None => {
                    edge_at.insert(slot.clone(), edges.len());
                    edges.push((slot, vec![source]));
                }
            }
        }
    }
    // `_emit_factory_closure_calls`.
    for call in flows.iter().flat_map(|flow| &flow.factory_calls) {
        let closures = returned
            .get(call.factory_qn.as_str())
            .cloned()
            .unwrap_or_default();
        for closure_qn in closures {
            let Some(closure_label) = view.label(closure_qn) else {
                continue;
            };
            let scope_label = call.scope_label.map_or(MODULE, Label::name);
            rows.push(row(
                scope_label,
                &call.scope_qn,
                closure_label,
                closure_qn,
                Vec::new(),
                Resolution::Exact,
            ));
            let closure_params = names_of(closure_qn);
            for (index, callback) in call.positional.iter().enumerate() {
                if let Some(param) = closure_params.and_then(|params| params.get(index)) {
                    if !callback.is_empty() {
                        seeds
                            .entry((closure_qn.clone(), param.clone()))
                            .or_default()
                            .insert(callback.clone());
                    }
                }
            }
        }
    }
    // `_propagate_flow_bindings`.
    let mut bindings: HashMap<Slot, BTreeSet<String>> = seeds;
    for (slot, _) in &edges {
        bindings.entry(slot.clone()).or_default();
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (slot, sources) in &edges {
            for source in sources {
                let Some(reachable) = bindings
                    .get(source)
                    .filter(|found| !found.is_empty())
                    .cloned()
                else {
                    continue;
                };
                let held = bindings.entry(slot.clone()).or_default();
                if !reachable.is_subset(held) {
                    held.extend(reachable);
                    changed = true;
                }
            }
        }
    }
    // `_merged_param_invocations`.
    let mut invocations: HashMap<Slot, &Vec<SiteProperties>> = HashMap::new();
    for flow in flows {
        for (slot, sites) in &flow.invocations {
            invocations.insert(slot.clone(), sites);
        }
    }
    let empty_site: Vec<SiteProperties> = vec![Vec::new()];
    let sites_of = |func_qn: &str, param: &str| -> &Vec<SiteProperties> {
        invocations
            .get(&(func_qn.to_owned(), param.to_owned()))
            .copied()
            .filter(|sites| !sites.is_empty())
            .unwrap_or(&empty_site)
    };
    // `_emit_callable_param_calls`.
    for &(func_qn, _) in &param_names {
        let Some(invoked) = view.index.go.callable_params.get(func_qn) else {
            continue;
        };
        let Some(func_label) = view.label(func_qn) else {
            continue;
        };
        for (param, _) in invoked {
            let Some(targets) = bindings.get(&(func_qn.clone(), param.clone())) else {
                continue;
            };
            for target in targets {
                let Some(target_label) = view.label(target) else {
                    continue;
                };
                for variant in view.variants(target) {
                    for site in sites_of(func_qn, param) {
                        rows.push(row(
                            func_label.name(),
                            func_qn,
                            target_label,
                            &variant,
                            site.clone(),
                            Resolution::Exact,
                        ));
                    }
                }
            }
        }
    }
    // `_emit_passed_callbacks`. Only into a receiver this pass walked: the
    // index knows every Go function's callable parameters, but where one
    // invokes them only its file's walk tells. A receiver whose file the run
    // left alone keeps the edges its own last walk wrote, at their sites, as
    // with Go on Python, whose registry holds the callable parameters of the
    // files it parsed alone; a siteless edge would stand beside them.
    for passed in flows.iter().flat_map(|flow| &flow.passed) {
        if !param_at.contains_key(passed.source.1.as_str()) {
            continue;
        }
        let Some(invoked) = view.index.go.callable_params.get(&passed.source.1) else {
            continue;
        };
        if !invoked.iter().any(|(name, _)| *name == passed.param_name)
            || !view.contains(&passed.target.1)
        {
            continue;
        }
        for site in sites_of(&passed.source.1, &passed.param_name) {
            let mut emitted = row(
                passed.source.0.name(),
                &passed.source.1,
                passed.target.0,
                &passed.target.1,
                site.clone(),
                passed.resolution,
            );
            if passed.rel_type == CALLS && passed.target.0 == Label::Class {
                emitted.rel_type = INSTANTIATES;
            }
            rows.push(emitted);
        }
    }
    rows
}

fn row(
    start_label: &'static str,
    start: &str,
    end_label: Label,
    end: &str,
    mut properties: Vec<(&'static str, Property)>,
    resolution: Resolution,
) -> Row {
    properties.reserve_exact(1);
    properties.push((KEY_RESOLUTION, Property::Text(resolution.name().to_owned())));
    let rel_type = if end_label == Label::Class {
        INSTANTIATES
    } else {
        CALLS
    };
    Row {
        start: (start_label, start.to_owned()),
        rel_type,
        end: (end_label.name(), end.to_owned()),
        properties,
    }
}
