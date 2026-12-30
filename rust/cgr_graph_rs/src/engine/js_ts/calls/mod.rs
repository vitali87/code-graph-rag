//! Stage 7 for JS/TS: what each caller calls (docs/reports/PHASE4_JSTS.md,
//! section 3, "Stage 7: calls"), a port of what `call_processor.py`,
//! `call_resolver.py` and `parsers/js_ts/type_inference.py` do for the
//! family once stage 6 had run. It is written in parts, all held to the
//! answers recorded from them (`codebase_rag/tests/fixtures/js_ts_answers`,
//! which `test_js_ts_engine_recorded.py` compares):
//!
//! 1. The types of a caller's variables (`types`, `closures`, `spans`),
//!    which say what class a receiver is. `scopes` knows what each name is
//!    bound to where it is read, `returns` what a callable hands back,
//!    `reach` how far a write or a test holds. `view` is the registries they
//!    ask, `file` the trees.
//! 2. The getters and setters a caller's member accesses run (`accessors`),
//!    by what each variable holds where it is read: `locals` says what a
//!    declaration gives a variable, `loops` what a loop does, `writes` what
//!    is written under a node, `captured` what holds around a caller, and
//!    `classes` which class a type names and which member it has.
//! 3. What the name a call is written by resolves to (`resolver`, and
//!    `chains` for a chain of calls): `bare` says which declaration a bare
//!    name is bound to where it is called, `intros` which parameter or local
//!    value hides a name, `sides` which members a class has on itself, on
//!    its instances and by its prototype.
//! 4. What the call then calls (`judge`): `call_names` says what name a call
//!    is written by, and `receivers` what the receiver of one is declared as
//!    where it stands, by the types written for it (`annotations`), the
//!    fields and parameters around it (`fields`) or the value it holds
//!    (`values`), which proves what the name resolved to or names another
//!    definition.
//! 5. The edges the call writes (`edges`): to each definition of the name it
//!    can reach, and to what runs besides, in the order `mro` gives a class
//!    and those above it. Some calls are read by their own shape first:
//!    `sites` knows a function called where it is written or through its
//!    `call`, `dynamic` a member of a module loaded by `import()`, `symbols`
//!    one kept under a Symbol, `factories` the function a factory built; and
//!    `elements` and `generics` know the class of an array's element and of
//!    what a generic's method hands back, by the names `bindings` finds
//!    bound around the call.
//! 6. All a file writes, in Python's order (`walk`): which callers it has and
//!    which calls each owns, and besides the edges above what a caller refers
//!    to without calling it (`passed`), a function it passes on, stores,
//!    returns or puts in a table, or a component its JSX renders.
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
mod asked;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::mem::take;
use std::sync::Arc;

use tree_sitter::Node;

use self::file::{Arena, File, Source};
use self::flow::{Flows, Walked};
use self::spans::SpanBinding;
use self::types::{Files, Typer, Types};
use self::view::{Facts, Linked, View};
use self::walk::{file_edges, FileEdges};
use crate::engine::callable_flow::finalize;
use crate::engine::go::calls::Row;
use crate::engine::Engine;

/// What `CallProcessor._caller_local_types` answers for a caller: its
/// variables' types, and where they differ.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallerTypes {
    pub types: Types,
    pub spans: Vec<SpanBinding>,
}

impl Engine {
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
    in_file(view, module_qn, |typer| file_edges(typer, io)).unwrap_or_default()
}

/// What `read` makes of a file, given the type inference reading it; None for
/// a module that is no JS/TS file of the run that can be read.
fn in_file<T>(
    view: &View<'_>,
    module_qn: &str,
    read: impl for<'c, 't> FnOnce(Typer<'c, 't>) -> T,
) -> Option<T> {
    let (module_qn, path, grammar) = view.js_ts_file(module_qn)?;
    let own = view.store.read(path, grammar)?;
    let sources: Arena<Arc<Source>> = Arena::default();
    let file = File::new(&own, path, module_qn, grammar, true);
    let opened: Arena<File<'_>> = Arena::default();
    let files = Files::new(view, &sources, &opened);
    Some(read(Typer::new(&files, &file)))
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
