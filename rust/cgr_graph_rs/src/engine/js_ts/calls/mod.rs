//! Stage 7 for JS/TS: what each caller calls (docs/reports/PHASE4_JSTS.md,
//! section 3, "Stage 7: calls"), a port of what `call_processor.py`,
//! `call_resolver.py` and `parsers/js_ts/type_inference.py` do for the
//! family once stage 6 has run. It is written in parts, each held to
//! Python's answers on every JS/TS source the tests write:
//!
//! 1. The types of a caller's variables (`types`, `closures`, `spans`),
//!    which say what class a receiver is. `scopes` knows what each name is
//!    bound to where it is read, `returns` what a callable hands back,
//!    `reach` how far a write or a test holds. `view` is the registries they
//!    ask, `file` the trees. `codebase_rag/tests/test_js_ts_engine_types.py`
//!    compares them with `CallProcessor._caller_local_types`.
//! 2. The getters and setters a caller's member accesses run (`accessors`),
//!    by what each variable holds where it is read: `locals` says what a
//!    declaration gives a variable, `loops` what a loop does, `writes` what
//!    is written under a node, `captured` what holds around a caller, and
//!    `classes` which class a type names and which member it has.
//!    `codebase_rag/tests/test_js_ts_engine_accessors.py` compares them with
//!    `CallProcessor._ingest_js_ts_getter_reads`.
//! 3. What the name a call is written by resolves to (`resolver`, and
//!    `chains` for a chain of calls): `bare` says which declaration a bare
//!    name is bound to where it is called, `intros` which parameter or local
//!    value hides a name, `sides` which members a class has on itself, on
//!    its instances and by its prototype.
//!    `codebase_rag/tests/test_js_ts_engine_names.py` compares them with
//!    `CallResolver.resolve_function_call`.
//! 4. What the call then calls (`judge`): `call_names` says what name a call
//!    is written by, and `receivers` what the receiver of one is declared as
//!    where it stands, by the types written for it (`annotations`), the
//!    fields and parameters around it (`fields`) or the value it holds
//!    (`values`), which proves what the name resolved to or names another
//!    definition. `codebase_rag/tests/test_js_ts_engine_callees.py` compares
//!    them with `CallProcessor._resolve_call_callee`.
//!
//! 5. The edges the call writes (`edges`): to each definition of the name it
//!    can reach, and to what runs besides, in the order `mro` gives a class
//!    and those above it. Some calls are read by their own shape first:
//!    `sites` knows a function called where it is written or through its
//!    `call`, `dynamic` a member of a module loaded by `import()`, `symbols`
//!    one kept under a Symbol, `factories` the function a factory built; and
//!    `elements` and `generics` know the class of an array's element and of
//!    what a generic's method hands back, by the names `bindings` finds
//!    bound around the call. `codebase_rag/tests/test_js_ts_engine_call_edges.py`
//!    compares them with `CallProcessor._ingest_call_node`.
//! 6. All a file writes, in Python's order (`walk`): which callers it has and
//!    which calls each owns, and besides the edges above what a caller refers
//!    to without calling it (`passed`), a function it passes on, stores,
//!    returns or puts in a table, or a component its JSX renders.
//!    `codebase_rag/tests/test_js_ts_engine_files.py` compares whole files
//!    with `CallProcessor.process_calls_in_file`.
//!
//! 7. The functions a file hands on (`flow`): what each caller returns, and
//!    what its calls hand to parameters. Once every file is walked,
//!    `engine::callable_flow` follows them to where they are called, as
//!    `CallProcessor.finalize_callable_param_flow` does.
//! 8. What Python's I/O access and flow walks take of each caller until they
//!    are ported (`io`): its node, and what each call under it reaches.

pub mod accessors;
pub mod annotations;
pub mod bare;
pub mod bindings;
pub mod call_names;
pub mod captured;
pub mod chains;
pub mod classes;
pub mod closures;
pub mod dynamic;
pub mod edges;
pub mod elements;
pub mod factories;
pub mod fields;
pub mod file;
pub mod flow;
pub mod generics;
pub mod intros;
pub mod io;
pub mod judge;
pub mod locals;
pub mod loops;
pub mod mro;
pub mod names;
pub mod nodes;
pub mod passed;
pub mod reach;
pub mod receivers;
pub mod resolver;
pub mod returns;
pub mod scopes;
pub mod sides;
pub mod sites;
pub mod spans;
pub mod symbols;
pub mod types;
pub mod values;
pub mod view;
pub mod walk;
pub mod writes;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::mem::take;
use std::rc::Rc;
use std::sync::Arc;

use tree_sitter::Node;

use self::accessors::{accessor_uses, candidates, AccessorUse, Caller};
use self::edges::CallEdges;
use self::file::{Arena, File, Source};
use self::flow::{Flows, Walked};
use self::judge::Callee;
use self::locals::FileScopes;
use self::names::Names;
use self::receivers::Scene;
use self::resolver::{Receiver, Resolved, Resolver, Site};
use self::spans::SpanBinding;
use self::types::{Files, Typer, Types};
use self::view::{Facts, Linked, View};
use self::walk::{file_edges, FileEdges};
use crate::engine::callable_flow::finalize;
use crate::engine::go::calls::Row;
use crate::engine::Engine;

/// A caller by where its node starts and ends and the node's kind.
pub type CallerNode = (usize, usize, String);

/// What `CallProcessor._caller_local_types` answers for a caller: its
/// variables' types, and where they differ.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallerTypes {
    pub types: Types,
    pub spans: Vec<SpanBinding>,
}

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

/// What each call of a caller calls, None for one whose lookup gave up.
pub type Callees = Vec<Option<Callee>>;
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

    /// What the calls of the callers asked for call, by module, in the order
    /// asked, which is the order the module's calls are resolved in: None as
    /// in `js_ts_local_types`.
    pub fn js_ts_callees(
        &self,
        linked: &Linked,
        facts: &Facts,
        asked: &[(String, Vec<CallsQuery>)],
    ) -> Vec<Vec<Option<Callees>>> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        self.map_ordered(asked, |(module_qn, callers)| {
            of_calls(&view, module_qn, callers, |of, scene, call| {
                of.callee(scene, call)
            })
            .unwrap_or_else(|| vec![None; callers.len()])
        })
    }

    /// The edges the calls of the callers asked for write, as in
    /// `js_ts_callees`.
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

    /// What each file writes of its calls and of what it refers to, in the
    /// order Python writes it, given to `written` file by file while the next
    /// ones are read: all of them would take gigabytes on a large repository.
    /// Then the edges that take all of them, to the functions handed on from
    /// one to another (`callable_flow`). Those take what `before` holds of the
    /// run's other files too, as the walks of earlier runs left it. Returns
    /// them and what the next run then starts from. With `io`, each file lists
    /// its callers for the I/O group's walks (`io`). An error of `written`
    /// ends the walk.
    pub fn js_ts_file_edges<E>(
        &self,
        linked: &Linked,
        facts: &Facts,
        modules: &[String],
        before: &Flows,
        io: bool,
        mut written: impl FnMut(&str, FileEdges) -> Result<(), E>,
    ) -> Result<(Vec<Row>, Flows), E> {
        let members = linked.member_names();
        let view = View::new(linked, &members, facts);
        let mut walked = Vec::with_capacity(modules.len());
        self.each_ordered(
            modules,
            |module_qn| whole_file(&view, module_qn, io),
            |module_qn, mut file| {
                if let Some((_, path, _)) = view.js_ts_file(module_qn) {
                    walked.push((path.to_owned(), Arc::new(take(&mut file.flow))));
                }
                written(module_qn, file)
            },
        )?;
        let held: HashSet<&str> = (linked.index.modules.values())
            .map(|module| module.path.as_str())
            .collect();
        let flows = before.with(walked, |path| held.contains(path));
        let followed = finalize(&Walked::new(&view, &flows), &flows.files());
        Ok((followed, flows))
    }
}

/// What one file writes; nothing for a module that is no JS/TS file of the
/// run that can be read.
fn whole_file(view: &View<'_>, module_qn: &str, io: bool) -> FileEdges {
    in_file(view, module_qn, |typer, _| file_edges(typer, io)).unwrap_or_default()
}

/// What `read` makes of a file, given the type inference reading it and its
/// nodes by where they start and end and their kind; None for a module that
/// is no JS/TS file of the run that can be read.
fn in_file<T>(
    view: &View<'_>,
    module_qn: &str,
    read: impl for<'c, 't> FnOnce(Typer<'c, 't>, &dyn Fn(&CallerNode) -> Option<Node<'t>>) -> T,
) -> Option<T> {
    let (module_qn, path, grammar) = view.js_ts_file(module_qn)?;
    let own = view.store.read(path, grammar)?;
    let sources: Arena<Arc<Source>> = Arena::default();
    let file = File::new(&own, path, module_qn, grammar, true);
    let opened: Arena<File<'_>> = Arena::default();
    let files = Files::new(view, &sources, &opened);
    let nodes: HashMap<(usize, usize, &str), Node<'_>> = nodes::preorder(file.root)
        .map(|node| ((node.start_byte(), node.end_byte(), node.kind()), node))
        .collect();
    Some(read(
        Typer::new(&files, &file),
        &|(start, end, kind): &CallerNode| nodes.get(&(*start, *end, kind.as_str())).copied(),
    ))
}

/// The types of the callers of one file.
fn local_types(
    view: &View<'_>,
    module_qn: &str,
    callers: &[CallerNode],
) -> Option<Vec<Option<CallerTypes>>> {
    in_file(view, module_qn, |typer, node_of| {
        callers
            .iter()
            .map(|caller| Some(typer.types_or_none(node_of(caller)?)))
            .collect()
    })
}

/// The accessors the callers of one file run.
fn caller_accessors(
    view: &View<'_>,
    module_qn: &str,
    callers: &[AccessorCaller],
) -> Option<Vec<Option<Vec<AccessorUse>>>> {
    in_file(view, module_qn, |typer, node_of| {
        let scopes = FileScopes::new(typer, Rc::new(Names::new()));
        let candidates = candidates(&scopes);
        callers
            .iter()
            .map(|caller| {
                let node = node_of(&caller.node)?;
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
    in_file(view, module_qn, |typer, node_of| {
        let resolver = Resolver::new(typer);
        queries
            .iter()
            .map(|query| {
                let node = match &query.node {
                    Some(node) => Some(node_of(node)?),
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
    in_file(view, module_qn, |typer, node_of| {
        let resolver = Resolver::new(typer);
        callers
            .iter()
            .map(|caller| {
                let node = node_of(&caller.node)?;
                let calls: Vec<Node<'_>> =
                    caller.calls.iter().map(node_of).collect::<Option<_>>()?;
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

impl<'t> Typer<'_, 't> {
    /// `caller_types`, or none when a lookup gave up, which costs the caller
    /// its types.
    fn types_or_none(self, caller: Node<'t>) -> CallerTypes {
        let types = self.caller_types(caller);
        if self.gave_up() {
            CallerTypes::default()
        } else {
            types
        }
    }

    /// `_caller_local_types`: a caller's own variables over those it reads
    /// from the functions around it, and where they hold another type.
    pub fn caller_types(self, caller: Node<'t>) -> CallerTypes {
        let own = self.variable_types(caller);
        let mut types = self.captured_types(caller);
        types.extend(own);
        let spans = self.span_bindings(caller, &types);
        CallerTypes { types, spans }
    }
}
