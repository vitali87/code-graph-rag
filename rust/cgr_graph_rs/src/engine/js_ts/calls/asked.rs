//! One part of the call pass asked on its own, for the tests of the parts:
//! a caller's types, the accessors it runs, what a name resolves to and the
//! edges a call writes. The engine itself is asked for whole files
//! (`Engine::js_ts_file_edges`).

use std::collections::HashMap;
use std::rc::Rc;

use tree_sitter::Node;

use super::accessors::{accessor_uses, candidates, AccessorUse, Caller};
use super::edges::CallEdges;
use super::locals::FileScopes;
use super::names::Names;
use super::receivers::Scene;
use super::resolver::{Receiver, Resolved, Resolver, Site};
use super::types::{Typer, Types};
use super::view::{Facts, Linked, View};
use super::{in_file, nodes, CallerTypes};
use crate::engine::Engine;

/// A caller by where its node starts and ends and the node's kind.
pub type CallerNode = (usize, usize, String);

/// A caller whose accesses are asked for: its node, its qualified name, the
/// class it is a member of, whether the node is read itself (a field's
/// value) and whether its variables' types count.
#[derive(Debug, Clone)]
pub struct AccessorCaller {
    pub node: CallerNode,
    pub qualified_name: String,
    pub class_context: Option<String>,
    pub include_root: bool,
    pub is_typed: bool,
}

/// A call whose name is asked for: the name, what is known of it, and its
/// caller (`resolver::Site`).
#[derive(Debug, Clone, Default)]
pub struct NameQuery {
    pub name: String,
    pub types: Types,
    pub class_context: Option<String>,
    pub caller: Option<String>,
    pub node: Option<CallerNode>,
    pub point: Option<usize>,
    pub receiver: Receiver,
    pub binds_bare: bool,
    pub is_tag: bool,
}

/// A caller whose calls are asked for: its node, its qualified name, the
/// class it is a member of, and each call's node.
#[derive(Debug, Clone)]
pub struct CallsQuery {
    pub node: CallerNode,
    pub qualified_name: String,
    pub class_context: Option<String>,
    pub calls: Vec<CallerNode>,
}

/// What each call of a caller writes, None for one whose lookup gave up.
pub type Written = Vec<Option<CallEdges>>;

impl Engine {
    /// The types of the variables of the callers asked for, by module, in
    /// the order asked: None for a module that is no JS/TS file of the run
    /// that can be read, or a node its tree does not hold.
    pub fn js_ts_local_types(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<CallerNode>)],
    ) -> Vec<Vec<Option<CallerTypes>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, callers)| {
            local_types(&view, module_qn, callers).unwrap_or_else(|| vec![None; callers.len()])
        })
    }

    /// The getters and setters the callers asked for run, by module, in the
    /// order asked and each caller's in the order it writes them: None as in
    /// `js_ts_local_types`.
    pub fn js_ts_accessor_uses(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<AccessorCaller>)],
    ) -> Vec<Vec<Option<Vec<AccessorUse>>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, callers)| {
            caller_accessors(&view, module_qn, callers).unwrap_or_else(|| vec![None; callers.len()])
        })
    }

    /// What the names asked for resolve to, by module, in the order asked,
    /// which is the order the module's calls are resolved in: None for one
    /// whose lookup gave up, or as in `js_ts_local_types`.
    pub fn js_ts_resolved_names(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<NameQuery>)],
    ) -> Vec<Vec<Option<Resolved>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, queries)| {
            resolved_names(&view, module_qn, queries).unwrap_or_else(|| vec![None; queries.len()])
        })
    }

    /// The edges the calls of the callers asked for write, by module, in the
    /// order asked, which is the order the module's calls are resolved in: None
    /// as in `js_ts_local_types`.
    pub fn js_ts_call_edges(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<CallsQuery>)],
    ) -> Vec<Vec<Option<Written>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, callers)| {
            of_calls(&view, module_qn, callers, |of, scene, call| {
                of.call_edges(scene, call)
            })
            .unwrap_or_else(|| vec![None; callers.len()])
        })
    }
}

/// A file's nodes by where they start and end and their kind.
struct Nodes<'t>(HashMap<CallerNode, Node<'t>>);

impl<'t> Nodes<'t> {
    fn of(typer: Typer<'_, 't>) -> Nodes<'t> {
        let at = |node: Node<'t>| (node.start_byte(), node.end_byte(), node.kind().to_owned());
        let nodes = nodes::preorder(typer.file.root);
        Nodes(nodes.map(|node| (at(node), node)).collect())
    }

    fn at(&self, caller: &CallerNode) -> Option<Node<'t>> {
        self.0.get(caller).copied()
    }
}

/// The types of the callers of one file.
fn local_types(
    view: &View<'_>,
    module_qn: &str,
    callers: &[CallerNode],
) -> Option<Vec<Option<CallerTypes>>> {
    in_file(view, module_qn, |typer| {
        let nodes = Nodes::of(typer);
        callers
            .iter()
            .map(|caller| Some(typer.types_or_none(nodes.at(caller)?)))
            .collect()
    })
}

/// The accessors the callers of one file run.
fn caller_accessors(
    view: &View<'_>,
    module_qn: &str,
    callers: &[AccessorCaller],
) -> Option<Vec<Option<Vec<AccessorUse>>>> {
    in_file(view, module_qn, |typer| {
        let nodes = Nodes::of(typer);
        let scopes = FileScopes::new(typer, Rc::new(Names::new()));
        let candidates = candidates(&scopes);
        callers
            .iter()
            .map(|caller| {
                let node = nodes.at(&caller.node)?;
                let types = caller.is_typed.then(|| typer.types_or_none(node).types);
                let found = accessor_uses(
                    &scopes,
                    &candidates,
                    &Caller {
                        node,
                        qualified_name: &caller.qualified_name,
                        class_context: caller.class_context.as_deref(),
                        include_root: caller.include_root,
                        local_types: types.as_ref(),
                    },
                );
                // A lookup that gave up costs the caller its accesses.
                Some(if typer.gave_up() {
                    Vec::new()
                } else {
                    found.into_iter().map(AccessorUse::from).collect()
                })
            })
            .collect()
    })
}

/// What the names of one file's calls resolve to.
fn resolved_names(
    view: &View<'_>,
    module_qn: &str,
    queries: &[NameQuery],
) -> Option<Vec<Option<Resolved>>> {
    in_file(view, module_qn, |typer| {
        let nodes = Nodes::of(typer);
        let resolver = Resolver::new(typer);
        queries
            .iter()
            .map(|query| {
                let node = match &query.node {
                    Some(node) => Some(nodes.at(node)?),
                    None => None,
                };
                resolver.resolve(Site {
                    name: &query.name,
                    types: &query.types,
                    class_context: query.class_context.as_deref(),
                    caller: query.caller.as_deref(),
                    node,
                    point: query.point,
                    receiver: query.receiver,
                    binds_bare: query.binds_bare,
                    is_tag: query.is_tag,
                })
            })
            .collect()
    })
}

/// What `read` makes of each call of one file's callers, in order; None for
/// a caller, or a call of one, that the file does not hold.
fn of_calls<T: Clone>(
    view: &View<'_>,
    module_qn: &str,
    callers: &[CallsQuery],
    read: impl for<'c, 't> Fn(&Resolver<'c, 't>, &Scene<'_, 't>, Node<'t>) -> Option<T>,
) -> Option<Vec<Option<Vec<Option<T>>>>> {
    in_file(view, module_qn, |typer| {
        let nodes = Nodes::of(typer);
        let resolver = Resolver::new(typer);
        callers
            .iter()
            .map(|caller| {
                let node = nodes.at(&caller.node)?;
                let calls: Vec<Node<'_>> = caller
                    .calls
                    .iter()
                    .map(|call| nodes.at(call))
                    .collect::<Option<_>>()?;
                let types = typer.types_or_none(node);
                let class = caller.class_context.as_deref();
                let scene = Scene::new(node, &caller.qualified_name, class, &types);
                Some(
                    calls
                        .into_iter()
                        .map(|call| read(&resolver, &scene, call))
                        .collect(),
                )
            })
            .collect()
    })
}
