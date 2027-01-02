//! What each Python call leads to, which definitions it can reach, and the
//! edges its caller writes (docs/reports/PHASE4_PYTHON.md, section 3; step 7):
//! `CallResolver.resolve_function_call` in
//! `codebase_rag/parsers/call_resolver.py` for a Python caller, rule for rule,
//! with what `call_processor.py` records of the caller before, and that file's
//! `_ingest_named_call`.
//!
//! What a name leads to goes from what is sure to what is a guess
//! (`resolver`): what the caller itself binds (`callers`, `receivers`), a
//! member of what a call gives (`chains`), a member of a typed variable and
//! what an import binds (`imported`), what a variable of a module holds
//! (`module_names`), and last any definition of that name (`names`). Each asks
//! the classes for their members (`classes`), and what a receiver is
//! (`values`).
//!
//! Which definitions a call can reach (`reached`) is read of the trees first:
//! the type its receiver has where the call stands (`typed`), and what the
//! values that reach it hold (`flow`), an instance of a generic class
//! (`generics`) and a second name for a function (`aliases`) among them. What
//! a name leads to comes after, for an element of a container with a look at
//! what the container holds (`elements`).
//!
//! A caller writes an edge to each of them (`edges`), to what runs for them in
//! the classes below and behind a `Protocol` (`dispatch`), and to what it runs
//! without a call: its operators (`operators`), its properties (`properties`)
//! and the methods of a `with` statement's manager (`managers`). What it hands
//! on without calling it is only referred to (`references`), and run where a
//! function of any file calls what it was given (`callbacks`).
//!
//! With the `io` group on, Python's walks still read each caller, until phase
//! 5 moves them: it lists what the calls under it lead to (`io`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

mod aliases;
mod body;
mod callbacks;
mod callers;
mod chains;
mod classes;
pub(super) mod dispatch;
mod edges;
mod elements;
mod file;
mod flow;
mod generics;
mod imported;
mod io;
mod managers;
mod module_names;
mod names;
mod operators;
pub mod properties;
mod reached;
mod rebinding;
mod receivers;
mod references;
mod resolver;
#[cfg(test)]
mod tests;
mod text;
mod typed;
mod values;

use super::syntax as py;
use super::types::infer::{Infer, Opened};
use super::types::syntax_node::Syn;
use super::types::view::View;
use super::types::Types;
use super::visible::Imports;
use crate::engine::callable_flow;
use crate::engine::go::calls::Row;
use crate::engine::js_ts::calls::nodes::preorder;
use crate::engine::string_calls::StringCalls;
use crate::engine::Engine;
pub use aliases::Factory;
use body::Body;
use callbacks::{followed, Handed};
use classes::Classes;
pub use classes::ForeignBases;
use dispatch::Conformers;
pub use edges::{Edge, Properties};
pub use file::{Answers as FileAnswers, FileCalls, Written};
use names::Names;
pub use reached::{Callee, Missed, Reached, Told};
use resolver::{Held, Resolver, Site};

/// Who a call is made on, as the call pass sees it (`cs.CallReceiver`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Receiver {
    /// Nobody: the name stands alone in the body.
    Nobody,
    /// The instance or the class around it.
    Own,
    Other,
}

impl Receiver {
    /// By the name the call pass gives it (`cs.CallReceiver`).
    pub fn named(name: &str) -> Self {
        match name {
            "none" => Receiver::Nobody,
            "self" => Receiver::Own,
            _ => Receiver::Other,
        }
    }
}

/// A call by its name as it is written, where it stands, and what the call
/// pass asks of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Call {
    pub name: String,
    pub point: Option<usize>,
    /// Whether it makes an instance, so only a class is meant.
    pub constructs: bool,
    pub receiver: Receiver,
    /// Whether nothing but what its receiver is bound to counts.
    pub bound_only: bool,
}

/// A call by where it stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    pub start: usize,
    pub end: usize,
    /// What a type checker says of it.
    pub told: Option<Told>,
}

/// The calls of a def, a class or a module, in the order the call pass makes
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Calls<C = Call> {
    pub caller: Option<String>,
    pub class: Option<String>,
    /// The caller's node by where it starts and ends and its kind; None where
    /// the call pass reads nothing of it, and what it read of the caller of
    /// that name before holds.
    pub node: Option<(usize, usize, String)>,
    /// The types of the caller's variables.
    pub types: Types,
    pub calls: Vec<C>,
}

/// How sure an answer is (`CallVerdict`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Exact,
    /// Only a parameter's name says what its receiver is.
    ReceiverName,
    /// A star import may have brought it.
    StarImport,
    /// It is the nearest of so many definitions of the name.
    NameMatch {
        nearest: String,
        count: usize,
    },
    /// It is one of several that the call may reach.
    Overload,
    /// Another class keeps something under that name (`HeuristicKind.DISPATCH`).
    Dispatch,
    /// A guess by another rule.
    Guess,
}

impl Verdict {
    /// The word for it (`cs.EdgeResolution` and `cs.HeuristicKind`).
    pub fn label(&self) -> &'static str {
        match self {
            Verdict::Exact => "exact",
            Verdict::ReceiverName => "receiver_name",
            Verdict::StarImport => "wildcard_import",
            Verdict::NameMatch { .. } | Verdict::Guess => "heuristic",
            Verdict::Overload => "overload",
            Verdict::Dispatch => "dispatch",
        }
    }

    /// Whether it says the definition was guessed (`resolution_label`).
    pub fn is_guess(&self) -> bool {
        !matches!(self, Verdict::Exact | Verdict::Overload)
    }
}

/// What a call's name leads to: a definition by its label and its qualified
/// name, and how sure that is.
pub type Answer = (Option<(String, String)>, Verdict);

/// What a call is read as, and the definitions it can reach; None for one
/// that its file does not hold, or that calls no name.
pub type Reach = Option<(String, Reached)>;

/// The answers to the calls of each caller of a module, None for a caller that
/// the module's file does not hold.
type Answers<A> = Vec<Option<Vec<A>>>;

/// What the callers of each file hand from one to another, for the run and
/// for the next one, which reads some files alone.
pub type Flows = callable_flow::Flows<Handed>;

/// A project as its calls see it.
pub struct Callees<'a> {
    pub imports: &'a Imports<'a>,
    pub names: &'a Names<'a>,
    pub conformers: &'a Conformers<'a>,
    /// The dispatchers that `.cgr.toml` declares.
    pub strings: &'a StringCalls,
    held: Held,
}

/// What the run knows of its calls beside the files.
#[derive(Default)]
pub struct Around {
    /// What the classes of other languages extend.
    pub foreign_bases: ForeignBases,
    pub strings: StringCalls,
}

impl Engine {
    /// What the name of each call leads to, by module and caller in the order
    /// asked; None for a caller that its module's file does not hold, and for
    /// every one of a module that cannot be read any more. `foreign_bases`:
    /// what the classes of other languages extend.
    pub fn python_callees(
        &self,
        view: &View<'_>,
        foreign_bases: &ForeignBases,
        asked: &[(String, Vec<Calls>)],
    ) -> Vec<Answers<Answer>> {
        self.each_caller(view, foreign_bases, asked, |callees, module_qn, callers| {
            answers(callees, module_qn, callers, |resolver, _, asked| {
                let class = asked.class.as_deref().filter(|class| !class.is_empty());
                let calls = asked.calls.iter();
                let answers = calls.map(|call| {
                    let site = Site {
                        name: &call.name,
                        module_qn,
                        types: &asked.types,
                        class,
                        caller: named(asked),
                        point: call.point,
                        constructs: call.constructs,
                        receiver: call.receiver,
                    };
                    let hit = resolver.resolve(&site, call.bound_only);
                    let hit = hit.map(|hit| (hit.label.to_owned(), hit.qualified_name));
                    (hit, resolver.verdict())
                });
                Some(answers.collect())
            })
        })
    }

    /// Which definitions each call can reach, asked and answered as above; a
    /// caller without a node is not answered.
    pub fn python_reached(
        &self,
        view: &View<'_>,
        foreign_bases: &ForeignBases,
        asked: &[(String, Vec<Calls<Placed>>)],
    ) -> Vec<Answers<Reach>> {
        self.each_caller(view, foreign_bases, asked, |callees, module_qn, callers| {
            answers(callees, module_qn, callers, |resolver, nodes, asked| {
                let class = asked.class.as_deref().filter(|class| !class.is_empty());
                let node = nodes.at(asked.node.as_ref()?)?;
                let types = &asked.types;
                let body = Body::new(resolver, node, module_qn, named(asked), class, types);
                let reached = |call: &Placed| {
                    let place = (call.start, call.end, py::CALL);
                    let node = *nodes.0.get(&place)?;
                    let name = body.name_of(node)?;
                    let reached = body.reached(node, &name, call.told.as_ref());
                    Some((name, reached))
                };
                Some(asked.calls.iter().map(reached).collect())
            })
        })
    }

    /// The edges that each caller writes: those of its properties and its
    /// operators, of what it hands on, of its calls and of its `with`
    /// statements, asked and answered as above.
    pub fn python_edges(
        &self,
        view: &View<'_>,
        foreign_bases: &ForeignBases,
        asked: &[(String, Vec<Calls<Placed>>)],
    ) -> Vec<Answers<Edge>> {
        self.each_caller(view, foreign_bases, asked, |callees, module_qn, callers| {
            answers(callees, module_qn, callers, |resolver, nodes, asked| {
                let class = asked.class.as_deref().filter(|class| !class.is_empty());
                let node = nodes.at(asked.node.as_ref()?)?;
                let types = &asked.types;
                let body = Body::new(resolver, node, module_qn, named(asked), class, types);
                let mut edges = body.properties();
                edges.extend(body.operators());
                edges.extend(body.references());
                for call in &asked.calls {
                    if let Some(node) = nodes.0.get(&(call.start, call.end, py::CALL)) {
                        edges.extend(body.call(*node, call.told.as_ref()));
                    }
                }
                edges.extend(body.managers());
                Some(edges)
            })
        })
    }

    /// What each caller of each module writes, with what a type checker says
    /// of its calls, given to `written` module by module while the next ones
    /// are read; None for one that cannot be read any more. Then the edges
    /// that take all of them, to the functions handed on from one to another
    /// (`callbacks`), and what the next run starts from: `before` is that of
    /// the last one, for the files `asked` leaves out. With `io`, each file
    /// lists its callers for the I/O group's walks (`io_callers`). An error of
    /// `written` ends the walk.
    pub fn python_file_edges<E>(
        &self,
        view: &View<'_>,
        around: &Around,
        asked: &[(String, FileAnswers)],
        before: &Flows,
        io: bool,
        mut written: impl FnMut(&str, Option<FileCalls>) -> Result<(), E>,
    ) -> Result<(Vec<Row>, Flows), E> {
        let claims = view.linked.claims.iter();
        let paths = claims.map(|claim| (claim.module_qn.as_str(), claim.path.as_str()));
        let paths: HashMap<&str, &str> = paths.collect();
        let mut walked = Vec::with_capacity(asked.len());
        with_callees(view, around, |callees| {
            self.each_ordered(
                asked,
                |(module_qn, told)| file::written(callees, module_qn, told, io),
                |(module_qn, _), found| {
                    let found = found.map(|(calls, handed)| {
                        let path = paths.get(module_qn.as_str());
                        walked.extend(path.map(|path| ((*path).to_owned(), Arc::new(handed))));
                        calls
                    });
                    written(module_qn, found)
                },
            )?;
            let held: HashSet<&str> = paths.values().copied().collect();
            let flows = before.with(walked, |path| held.contains(path));
            let rows = followed(callees.names.classes, &flows);
            Ok((rows, flows))
        })
    }

    /// `answer` for the callers of each module, in the order asked.
    fn each_caller<C: Sync, A: Send>(
        &self,
        view: &View<'_>,
        foreign_bases: &ForeignBases,
        asked: &[(String, Vec<Calls<C>>)],
        answer: impl Fn(&Callees<'_>, &str, &[Calls<C>]) -> Answers<A> + Sync,
    ) -> Vec<Answers<A>> {
        let around = Around {
            foreign_bases: foreign_bases.clone(),
            strings: StringCalls::default(),
        };
        with_callees(view, &around, |callees| {
            self.map_ordered(asked, |(module_qn, callers)| {
                answer(callees, module_qn, callers)
            })
        })
    }
}

/// What `read` makes of the project that `view` is of.
fn with_callees<R>(view: &View<'_>, around: &Around, read: impl FnOnce(&Callees<'_>) -> R) -> R {
    let imports = Imports::new(view);
    let classes = Classes::new(view, &around.foreign_bases);
    let names = Names::new(&classes);
    let conformers = Conformers::new(&names);
    read(&Callees {
        imports: &imports,
        names: &names,
        conformers: &conformers,
        strings: &around.strings,
        held: Held::default(),
    })
}

/// A caller's qualified name, if it has one.
fn named<C>(asked: &Calls<C>) -> Option<&str> {
    asked.caller.as_deref().filter(|name| !name.is_empty())
}

/// The nodes of a file by where they start and end and their kinds.
struct Nodes<'f>(HashMap<(usize, usize, &'f str), Syn<'f>>);

impl<'f> Nodes<'f> {
    fn at(&self, (start, end, kind): &(usize, usize, String)) -> Option<Syn<'f>> {
        self.0.get(&(*start, *end, kind.as_str())).copied()
    }
}

/// The answers to the calls of one file: `answer` is given each caller once
/// what its node binds was read.
fn answers<C, A>(
    callees: &Callees<'_>,
    module_qn: &str,
    asked: &[Calls<C>],
    answer: impl for<'f> Fn(&Resolver<'f>, &Nodes<'f>, &Calls<C>) -> Option<Vec<A>>,
) -> Answers<A> {
    let opened = Opened::default();
    let infer = Infer::new(callees.names.classes.view, &opened);
    let Some(file) = infer.file(module_qn) else {
        return asked.iter().map(|_| None).collect();
    };
    let nodes = preorder(file.root().node).map(|node| {
        let key = (node.start_byte(), node.end_byte(), node.kind());
        (key, file.at(node))
    });
    let nodes = Nodes(nodes.collect());
    let mut resolver = Resolver::new(callees, &infer, module_qn);
    let answer = |asked: &Calls<C>| {
        if let Some(spot) = &asked.node {
            let node = nodes.at(spot)?;
            resolver.enter(named(asked).unwrap_or(module_qn), node);
        }
        answer(&resolver, &nodes, asked)
    };
    asked.iter().map(answer).collect()
}
