//! The Rust engine's Python (docs/reports/PHASE4_PYTHON.md, section 3).
//!
//! Phase 4 builds it in steps that nothing a user runs reaches until Python
//! joins the Rust engine's languages; until then only a preview naming it
//! (`--engine-preview python`) runs it. This first slice of step 4a is the
//! read and the extraction: every Python file of a run read once on the
//! engine's pool, with the md5 of the bytes read, decoded as Python decodes
//! it (`engine::read`), parsed by a parser of its worker's own (`syntax`
//! holds the node kinds and field names the engine reads, each checked
//! against the grammar compiled into the crate), and summarised as pass 2
//! registers it (`extract`): the Module, its functions and its classes with
//! their methods, each with the properties pass 2 writes on its node
//! (`props`, with the export rule `exports` applies and the second names
//! `aliases` finds), less the overload stubs `overloads` folds. The run's
//! files are folded into one index (`fold`), which names their modules and
//! registers their definitions as pass 2 does, and points their imports at
//! the modules Python loads, from where a name is followed through those that
//! re-export it (`reexports`) and the classes' bases are named (`bases`).
//! Beside the rows stand the names the module's `__all__` lists (`dunder_all`)
//! and its import statements as written, each with whether it runs when the
//! module is imported (`imports`, by the `TYPE_CHECKING` tests `guards`
//! reads), and what those bind: each name's target, as the written name and
//! the project's folders say it (`resolve`), and the IMPORTS edges
//! (`bindings`). Last, what the module's names hold once it has run
//! (`runtime`).
//!
//! A run under the preview reads its files here ahead of pass 2, which
//! registers them from that read and parses none, folds them at stage 6 and
//! writes the rows (`codebase_rag/python_engine.py`;
//! `codebase_rag/tests/test_python_engine_reads.py` holds its graph to
//! Python's). `codebase_rag/tests/test_python_engine_definition_props.py`
//! holds each file to what Python's pass 2 wrote, `test_python_engine_fold.py`
//! the names to its registry, `test_python_engine_reexports.py` where each
//! name leads to what Python's passes follow it to,
//! `test_python_engine_bases.py` the classes' bases to what stage 6 names
//! them, and `test_python_engine_methods.py` which methods are properties and
//! which override the standard library's (`methods`, by the table `stdlib`
//! reads).
//!
//! A notebook is read as the module its code cells make (`notebook`).
//!
//! Step 7 moves the calls. So far the engine types a caller's variables
//! (`types`), and says what a name means where it stands (`visible`), by the
//! statements that bind it (`statements`); nothing but the tests asks yet.
//!
//! Three answers only the interpreter running cgr has, which the read asks it
//! for (`Interpreter`): the text of a file in an encoding the engine has no
//! table of, the character a string literal names by its Unicode name, and
//! whether text that is not ASCII is a word, a digit or a name (`Test`).

pub mod aliases;
pub mod bases;
pub mod bindings;
pub mod calls;
pub mod constructors;
pub mod dunder_all;
pub mod exports;
pub mod extract;
pub mod facts;
pub mod flow_scan;
pub mod fold;
pub mod guards;
pub mod imports;
#[cfg(feature = "python")]
pub mod interpreter;
pub mod linked;
pub mod literal;
pub mod methods;
pub mod notebook;
pub mod overloads;
pub mod props;
pub mod reexports;
pub mod resolve;
pub mod rows;
pub mod runtime;
pub mod scopes;
pub mod statements;
pub mod stdlib;
pub mod syntax;
#[cfg(test)]
mod tests;
pub mod types;
pub mod visible;

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::LazyLock;

use tree_sitter::{Language, Node, Parser};

use super::checkout_read::read_checkout_head;
use super::go::props::NodeRow;
use super::js_ts::facts::{Groups, Member, Pending};
use super::merge::Registry;
use super::read::{joined, python_source, PythonSource, Sources};
use super::{md5_bytes, Engine};
use crate::grammars;
use crate::trees::interface::{interface_fingerprint, InterfaceRules, Invoked};
use crate::trees::scopes::ScopeRules;
use crate::trees::Rules;
use constructors::{constructors, Constructor};
use fold::{Reads, Unnamed};
use resolve::Project;
use stdlib::Library;

/// The name cgr's `SupportedLanguage` gives Python, by which the crate's
/// grammars and the interface walk's rules know it too.
pub const PYTHON_LANGUAGE: &str = "python";

/// The grammar compiled into the crate, at the release `uv.lock` holds for
/// its Python package (`grammars`).
pub fn language() -> Option<Language> {
    Some(grammars::grammar(PYTHON_LANGUAGE)?.language())
}

/// The name of each of its node kinds, by the kind's id.
static KINDS: LazyLock<Vec<String>> = LazyLock::new(|| {
    let Some(language) = language() else {
        return Vec::new();
    };
    let ids = (0..language.node_kind_count()).filter_map(|id| u16::try_from(id).ok());
    let name = |id| language.node_kind_for_id(id).unwrap_or_default().to_owned();
    ids.map(name).collect()
});

/// `Node::kind` of a node of this grammar, which measures the grammar's C
/// string and checks that it is UTF-8 each time it is asked: a sixth of the
/// call pass on django.
pub fn kind_of<'t>(node: Node<'t>) -> &'t str {
    let known = KINDS.get(usize::from(node.kind_id()));
    known.map_or_else(|| node.kind(), String::as_str)
}

/// A parser for it; None if the runtime refuses the grammar, which its tests
/// rule out for the one compiled in.
pub fn python_parser() -> Option<Parser> {
    let mut parser = Parser::new();
    parser.set_language(&language()?).ok()?;
    Some(parser)
}

/// What the interpreter that runs cgr is asked while the engine reads.
pub trait Interpreter: literal::Names + Sync {
    /// The UTF-8 text of the file at `path` from the root, whose bytes are
    /// `source`, as Python's own reader decodes it.
    fn decoded(&self, path: &str, source: &[u8]) -> Option<Vec<u8>>;

    /// What `test` says of `text`.
    fn holds(&self, test: Test, text: &str) -> bool;

    /// Whether `\w` matches `character`, which is not ASCII, in a Python str.
    fn is_word(&self, character: char) -> bool {
        self.holds(Test::Alphanumeric, character.encode_utf8(&mut [0; 4]))
    }
}

/// A test Python has of a str, by the Unicode version of the interpreter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Test {
    /// `str.isalnum`, which for one character that is not ASCII is `\w`.
    Alphanumeric,
    /// `str.isdecimal`, which for one character is `\d`.
    Decimal,
    /// `str.isidentifier`.
    Identifier,
}

/// A Python file a run reads: its path from the root, the module name the run
/// gave it, and whether it is a notebook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    pub path: String,
    pub module_qn: String,
    pub notebook: bool,
}

/// The tree walks' rules the extraction reads: the fingerprints' and anchor
/// hash's, and, for the Module's interface fingerprint, the interface walk's
/// and its scope rules'. Without the last two the Module carries none. Then
/// the standard library's classes, by which a method overrides one of theirs,
/// and whether the run leaves out the methods of the classes a function
/// declares (`CAPTURE_FUNCTION_LOCAL_DEFINITIONS` off). Last, the capture
/// groups the run asks for definitions' members by.
pub struct WalkRules<'r> {
    pub trees: &'r Rules,
    pub interface: Option<(&'r InterfaceRules, &'r ScopeRules)>,
    pub library: Library<'r>,
    pub no_local_methods: bool,
    pub groups: Groups,
}

/// What the engine reads of one Python file: its path from the root, its
/// module's name, the md5 of the bytes read, its rows in pass 2's order, the
/// Module's first, then each definition's (`extract`), the names its
/// `__all__` lists (`dunder_all`; None where it sets none or does not spell it
/// out), its import statements (`imports`), what they bind (`bindings`) and
/// what its names hold once it has run (`runtime`; None for a module whose
/// statements nest too deep); what contains each definition (`rows`), in the
/// order of the rows after the Module's; the members its definitions declare,
/// with what pass 2 queues of them for after stage 6 (`facts`), which for its
/// imports is the edges among what they bind; and what the call pass asks:
/// where the `@overload` stubs left out start (`overloads`), the parameters
/// that the body of each definition calls, by the definition's place among
/// them, and what the classes' constructors keep (`constructors`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonFile {
    pub path: String,
    pub module_qn: String,
    pub digest: String,
    pub rows: Vec<NodeRow>,
    pub exported: Option<BTreeSet<String>>,
    pub imports: Vec<imports::ImportStatement>,
    pub bindings: bindings::ImportTables,
    pub runtime: Option<runtime::RuntimeExports>,
    pub parents: Vec<rows::Parent>,
    pub members: Vec<Member>,
    pub pending: Pending,
    pub folded: Vec<usize>,
    pub invoked: Vec<(usize, Vec<Invoked>)>,
    pub constructors: Vec<(String, Constructor)>,
}

/// What the grammar reads of a file's bytes (`grammar_bytes`): a notebook's
/// code cells, None for one that has no Python (`notebook::read`). A file with
/// a UTF-16 or UTF-32 mark is read as it is, as Python itself refuses one.
fn grammar_source<'s>(
    Claim { path, notebook, .. }: &Claim,
    read: &'s [u8],
    interpreter: &dyn Interpreter,
) -> Option<Cow<'s, [u8]>> {
    if *notebook {
        let cells = notebook::read(read, &|character| interpreter.is_word(character));
        return cells.ok().map(Cow::Owned);
    }
    match python_source(read) {
        PythonSource::AsItIs => Some(Cow::Borrowed(read)),
        PythonSource::Decoded(text) => Some(Cow::Owned(text)),
        PythonSource::AskPython => interpreter.decoded(path, read).map(Cow::Owned),
    }
}

impl Engine {
    /// Each file of `claims` under the project's root, read whole once on the
    /// pool and summarised, in the order of `claims`, its definitions named
    /// among its own alone: None for a file that cannot be read or a parse
    /// that did not finish, as pass 2 registers nothing of it.
    pub fn python_read(
        &self,
        project: &Project<'_>,
        claims: &[Claim],
        rules: &WalkRules<'_>,
        interpreter: &dyn Interpreter,
    ) -> Vec<Option<PythonFile>> {
        let named = |file: Unnamed| {
            let (file, _) = file.named(&mut Registry::default(), &rules.library, false);
            file
        };
        let reads = Reads {
            project,
            sources: &Sources::new(),
            rules,
            interpreter,
        };
        self.python_unnamed(claims, &reads)
            .into_iter()
            .map(|file| file.map(named))
            .collect()
    }

    /// What `read` makes of the root and the text of each file of `sources`,
    /// its path from the root and its bytes, in their order and read on the
    /// pool; None for a parse that did not finish.
    fn python_parsed<T: Send>(
        &self,
        sources: &[(String, Vec<u8>)],
        interpreter: &dyn Interpreter,
        read: impl Fn(Node<'_>, &[u8]) -> T + Sync,
    ) -> Vec<Option<T>> {
        self.map_init_ordered(sources, python_parser, |parser, (path, bytes)| {
            let claim = Claim {
                path: path.clone(),
                module_qn: String::new(),
                notebook: false,
            };
            let source = grammar_source(&claim, bytes, interpreter)?;
            let tree = parser.as_mut()?.parse(&source, None)?;
            Some(read(tree.root_node(), &source))
        })
    }

    /// The fingerprint of what each file of `sources` shows to others
    /// (`trees::interface`), as its module's row carries it, for a run that
    /// has to know before it reads the files for their rows whether an edit
    /// concerns their callers.
    pub fn python_interfaces(
        &self,
        sources: &[(String, Vec<u8>)],
        (interface, scopes): (&InterfaceRules, &ScopeRules),
        interpreter: &dyn Interpreter,
    ) -> Vec<Option<String>> {
        let Some(language) = interface.languages.get(PYTHON_LANGUAGE) else {
            return vec![None; sources.len()];
        };
        self.python_parsed(sources, interpreter, |root, source| {
            interface_fingerprint(root, source, language, interface, scopes)
        })
    }

    /// `python_read`, before any definition is named, a file from the run's
    /// own bytes where it holds them.
    fn python_unnamed(&self, claims: &[Claim], reads: &Reads<'_>) -> Vec<Option<Unnamed>> {
        let Reads {
            project,
            sources,
            rules,
            interpreter,
        } = *reads;
        self.map_init_ordered(claims, python_parser, |parser, claim| {
            let held = sources.get(&claim.path).map(|held| (**held).as_ref());
            let read: Cow<'_, [u8]> = match held {
                Some(held) => Cow::Borrowed(held),
                None => {
                    let root = project.files.root();
                    let path = joined(root, &claim.path);
                    Cow::Owned(read_checkout_head(root, &path, true, usize::MAX)?)
                }
            };
            let digest = md5_bytes(&read);
            let source = grammar_source(claim, &read, interpreter)?;
            let tree = parser.as_mut()?.parse(&source, None)?;
            let root = tree.root_node();
            let (imports, mut guards) = imports::imports(root, &source);
            let (bindings, bound) = bindings::bind(&imports, &claim.module_qn, project);
            let reading = extract::Reading {
                path: &claim.path,
                rules,
                interpreter,
                mapping: &bindings.mapping,
            };
            Some(Unnamed {
                extracted: extract::extract(root, &source, &reading),
                file: PythonFile {
                    path: claim.path.clone(),
                    module_qn: claim.module_qn.clone(),
                    digest,
                    rows: Vec::new(),
                    parents: Vec::new(),
                    members: Vec::new(),
                    pending: Pending::default(),
                    folded: Vec::new(),
                    invoked: Vec::new(),
                    constructors: constructors(root, &source),
                    exported: dunder_all::listed(root, &source),
                    runtime: runtime::exports(root, &source, &bound, &mut guards),
                    bindings,
                    imports,
                },
            })
        })
    }
}
