//! The Rust engine's JavaScript, TypeScript and TSX
//! (docs/reports/PHASE4_JSTS.md, section 3).
//!
//! Phase 4 builds it in steps that nothing a user runs reaches until the
//! family joins the Rust engine's languages (step 10); until then only a
//! preview naming the family (`--engine-preview javascript,typescript,tsx`)
//! runs it. A run's JS/TS files are read once, before Python's pass 2, which
//! parses none of them (steps 4d and 8c): `js_ts_prepare` reads those the run
//! re-parses from the bytes it holds of them (`Sources`), and every later
//! pass here reads the same. Step 4a is the read and the extraction: every
//! JS/TS file of a run read on the engine's pool, with the md5 of the bytes
//! read, parsed by a parser of its worker's own for its grammar (`syntax` holds
//! the node kinds and field names the engine reads, each checked against
//! the three grammars compiled into the crate), and summarised as pass 2
//! registers it (`extract`): the Module, every function the function pass
//! names, every class, interface, enum, type alias and namespace with its
//! members and its parents as written (`parents`), then what the module
//! extras register after them (`extras`, running pass 2's own queries,
//! `queries`): the object literals' methods, the CommonJS and ES exports,
//! the assigned arrows and functions, the prototype methods and links, the
//! functions with no name no pass claimed, the direct `module.exports`
//! export and the ESM default export; and its imports pass (`imports`,
//! with the `require` loaders `loader` tells apart), whose specifiers the
//! engine's own module resolution resolves (`resolve`, reading the
//! project's workspace packages and tsconfigs on every run). Each
//! definition carries the
//! properties pass 2 writes on its node (`props`, with the documentation
//! `docs` reads and the export rule `exports` applies), under the names
//! pass 2's registry gives them in that file.
//!
//! The fold (`fold`) then registers every file's definitions in the
//! project's registry in walk order, under the module names the frame's
//! claims give them, beside the names other languages hold, resolves each
//! class's bases against that registry as pass 2's class pass saw it, and
//! fills JS/TS's own tables (`tables`); `index_lines` writes them as the
//! lines the project index hand-off has for them.
//!
//! Step 4b writes the definitions' rows from it (`rows`): each JS/TS file
//! pass 2 re-parses gets its Module, its definitions and what contains
//! each, the module extras' prototype links and load-time calls, as pass 2
//! and stage 6 write them, and the run writes those at stage 6 in place of
//! Python's (`codebase_rag/js_ts_engine.py`). Step 4c adds what pass 2
//! hands on besides (`facts`): each definition's parameters, fields and
//! enum variants where the capture groups ask for them, and what the file's
//! pass 2 queues for after stage 6, its type facts, its members' types and
//! its IMPORTS entries; step 4d the constants a module declares.
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` holds each row,
//! name, table, fact and member to what Python's pass 2 writes, and
//! `codebase_rag/tests/test_js_ts_engine_definition_rows.py` and
//! `test_js_ts_engine_definition_facts.py` the rows, the run's lists and
//! the graph.
//!
//! The tables Python's later passes read are filled from the fold
//! (`codebase_rag/js_ts_hand_back.py`,
//! `codebase_rag/tests/test_js_ts_engine_hand_back.py`): each module's
//! imports, its exported names (`tables`, with what a CommonJS module
//! publishes, `commonjs`), its ESM default export and its direct
//! `module.exports` export (`extras`), and the definitions with their marks
//! (`calls::view`).
//!
//! Steps 7 and 8 move the call pass (`calls`), a sync's and a re-ingest's
//! too, and the scan of what each function hands on that decides which files
//! a sync reads again (`flow_scan`).
//!
//! The reading is Go's (`go::read_head`, `go::wide_source`), called rather
//! than moved: step 3 moves the shared parts out of Go's engine.

pub mod ancestry;
pub mod bases;
pub mod bindings;
pub mod callables;
pub mod calls;
pub mod commonjs;
pub mod component;
pub mod docs;
pub mod exports;
pub mod extract;
pub mod extras;
pub mod facts;
pub mod flow_scan;
pub mod fold;
pub mod imports;
pub mod index_lines;
pub mod loader;
pub mod own_language;
pub mod parents;
pub mod props;
pub mod prototypes;
pub mod queries;
pub mod questions;
pub mod reexports;
pub mod resolve;
pub mod rows;
pub mod syntax;
pub mod tables;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tree_sitter::{Language, Parser, Tree};

use super::checkout_read::{open_checkout_file, read_checkout_head};
use super::go::props::NodeRow;
use super::go::{joined, wide_source};
use super::ignore::PatternError;
use super::merge::{FileSummary, NamingInputs, ProjectIndex};
use super::{md5_bytes, Engine};
use crate::trees::interface::{InterfaceRules, LanguageRules};
use crate::trees::scopes::ScopeRules;
use crate::trees::Rules;

/// One of the family's three grammars, by the name cgr's
/// `SupportedLanguage` gives the language it parses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Grammar {
    JavaScript,
    TypeScript,
    Tsx,
}

impl Grammar {
    /// The three, in the order a worker keeps its parsers.
    pub const ALL: [Grammar; 3] = [Grammar::JavaScript, Grammar::TypeScript, Grammar::Tsx];

    /// The grammar a language's files are parsed with; None for a language
    /// outside the family.
    pub fn of(language: &str) -> Option<Grammar> {
        Grammar::ALL
            .into_iter()
            .find(|grammar| grammar.name() == language)
    }

    /// The language's name (`cs.SupportedLanguage`'s value).
    pub fn name(self) -> &'static str {
        match self {
            Grammar::JavaScript => "javascript",
            Grammar::TypeScript => "typescript",
            Grammar::Tsx => "tsx",
        }
    }

    /// The grammar compiled into the crate, at the release `uv.lock` holds
    /// for its Python package (`grammars`).
    pub fn language(self) -> Language {
        Language::new(match self {
            Grammar::JavaScript => tree_sitter_javascript::LANGUAGE,
            Grammar::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
            Grammar::Tsx => tree_sitter_typescript::LANGUAGE_TSX,
        })
    }

    /// TypeScript's and TSX's specs, which fold overloads and capture
    /// bodiless members (`_TS_FUNCTION_QUERY`, `_TS_CLASS_NODE_TYPES`).
    pub fn is_typescript(self) -> bool {
        self != Grammar::JavaScript
    }

    fn slot(self) -> usize {
        match self {
            Grammar::JavaScript => 0,
            Grammar::TypeScript => 1,
            Grammar::Tsx => 2,
        }
    }
}

/// A worker's parsers, one per grammar, each made the first time the worker
/// meets a file of its grammar.
#[derive(Default)]
pub struct Parsers([Option<Parser>; 3]);

impl Parsers {
    /// The worker's parser for `grammar`; None if the runtime refuses the
    /// grammar, which its tests rule out for the ones compiled in.
    pub fn of(&mut self, grammar: Grammar) -> Option<&mut Parser> {
        let slot = &mut self.0[grammar.slot()];
        if slot.is_none() {
            let mut parser = Parser::new();
            parser.set_language(&grammar.language()).ok()?;
            *slot = Some(parser);
        }
        slot.as_mut()
    }
}

/// A JS/TS file a run reads: its path from the root, the language it is
/// read as and the module name the run gave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    pub path: String,
    pub language: String,
    pub module_qn: String,
}

/// The tree walks' rules the extraction reads: the fingerprints' and anchor
/// hash's, and, for the Module's interface fingerprint, the interface walk's
/// and its scope rules'. Without the last two the Module carries none. With
/// them, the capture groups the run asks for definitions' members by
/// (`facts`).
pub struct WalkRules<'r> {
    pub trees: &'r Rules,
    pub interface: Option<(&'r InterfaceRules, &'r ScopeRules)>,
    pub groups: facts::Groups,
}

impl WalkRules<'_> {
    /// The interface walk's rules for `grammar`'s language, when they are
    /// given and name it.
    fn interface(
        &self,
        grammar: Grammar,
    ) -> Option<(&LanguageRules, &InterfaceRules, &ScopeRules)> {
        let (interface, scopes) = self.interface?;
        let language = interface.languages.get(grammar.name())?;
        Some((language, interface, scopes))
    }
}

/// What the engine reads of one JS/TS file: its path from the root, the md5
/// of the bytes read, and its rows in pass 2's order: the Module's first,
/// then each definition's under the name the file's registrations gave it
/// (`extract`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsTsFile {
    pub path: String,
    pub digest: String,
    pub rows: Vec<NodeRow>,
    /// The tables the module extras fill (`extras`).
    pub extras: extras::Extras,
    /// Each class's parents as written (`parents`).
    pub classes: Vec<parents::ClassParents>,
    /// The imports pass's steps, unresolved (`imports`).
    pub imports: Vec<imports::Step>,
}

impl Engine {
    /// Each file of `claims` under `root`, read whole once on the pool and
    /// summarised (`extract::extract`), in the order of `claims`: None for a
    /// file that cannot be read, a language outside the family, or a parse
    /// that did not finish, as pass 2 registers nothing of it.
    pub fn js_ts_read(
        &self,
        root: &Path,
        claims: &[Claim],
        rules: &WalkRules<'_>,
    ) -> Vec<Option<JsTsFile>> {
        self.map_init_ordered(claims, Parsers::default, |parsers, claim| {
            let grammar = Grammar::of(&claim.language)?;
            let read = read_checkout_head(root, &joined(root, &claim.path), true, usize::MAX)?;
            let digest = md5_bytes(&read);
            let source = wide_source(&read).unwrap_or(read);
            let tree = parsers.of(grammar)?.parse(&source, None)?;
            let steps = imports::read(tree.root_node(), grammar, &source);
            let extracted = extract::extract(
                tree.root_node(),
                &source,
                grammar,
                &claim.path,
                &claim.module_qn,
                rules,
                extract::Names::default(),
            );
            Some(JsTsFile {
                path: claim.path.clone(),
                digest,
                rows: extracted.rows,
                extras: extracted.extras,
                classes: extracted.classes,
                imports: steps,
            })
        })
    }
}

/// How much of something a run holds at once, and the most it held.
#[derive(Default)]
struct Gauge {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Gauge {
    fn add(&self, amount: usize) {
        let live = self.live.fetch_add(amount, Ordering::SeqCst) + amount;
        self.peak.fetch_max(live, Ordering::SeqCst);
    }

    fn sub(&self, amount: usize) {
        self.live.fetch_sub(amount, Ordering::SeqCst);
    }

    /// The most that was held at once.
    #[cfg(test)]
    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    /// How much is held now.
    #[cfg(test)]
    fn live(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }
}

/// What a run's files hold while they are read: their parsed trees and
/// their source bytes, each counted while it lives. A tree is many times
/// its source, so a run keeps a file's tree only while it reads the file,
/// and at most one per worker is alive: every file's tree held until the
/// fold is the whole project's at once, which Python bounds its AST cache
/// to avoid (an OOM at 11.5 GB on microsoft/vscode, issue #2926). The
/// bytes go with the tree: a sync hands the whole walk, so every file's
/// bytes held until the fold would be the project's source at once, and
/// the fold reads again from the disk the few files it parses twice.
#[derive(Default)]
struct Live {
    trees: Gauge,
    bytes: Gauge,
    /// How many times a file's bytes were read.
    reads: AtomicUsize,
}

impl Live {
    /// `source` parsed, counted while the tree lives.
    fn parse<'c>(&'c self, parser: &mut Parser, source: &[u8]) -> Option<Counted<'c>> {
        let tree = parser.parse(source, None)?;
        self.trees.add(1);
        Some(Counted { tree, count: self })
    }

    /// `source`, counted while it is held.
    fn hold(&self, source: Vec<u8>) -> Held<'_> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.bytes.add(source.len());
        Held {
            source,
            count: self,
        }
    }
}

#[cfg(test)]
impl Live {
    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }
}

/// A tree `Live` counts until it is dropped.
struct Counted<'c> {
    tree: Tree,
    count: &'c Live,
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.count.trees.sub(1);
    }
}

/// A file's source bytes `Live` counts until they are dropped.
struct Held<'c> {
    source: Vec<u8>,
    count: &'c Live,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.count.bytes.sub(self.source.len());
    }
}

/// The bytes a run itself read of the files it re-parses, by their path from
/// the root: the engine reads these in the disk's place, so what it finds in
/// a file is what the run hashed, however soon the file is edited again.
pub type Sources = HashMap<String, HeldBytes>;

/// Bytes another owner holds, Python's own among them.
pub type HeldBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// A file's bytes, the run's own (`sources`) or else the disk's, with their
/// md5, decoded as pass 2 decodes them, a component's markup and styles
/// blanked (`grammar_bytes`); None when it cannot be read.
fn read_source(root: &Path, path: &str, sources: &Sources) -> Option<(Vec<u8>, String)> {
    let read = match sources.get(path) {
        Some(held) => held.as_ref().as_ref().to_vec(),
        None => read_checkout_head(root, &joined(root, path), true, usize::MAX)?,
    };
    let digest = md5_bytes(&read);
    let source = wide_source(&read).unwrap_or(read);
    Some((component::viewed(source, path), digest))
}

/// A JS/TS file a run claims: its place in the walk, its path from the
/// root and its language's grammar.
struct Claimed<'c> {
    walk_index: usize,
    path: &'c str,
    language: &'c str,
    grammar: Grammar,
}

/// Where a run's files are read from: its root, but for the bytes the run
/// read itself.
#[derive(Clone, Copy)]
pub struct Disk<'d> {
    pub root: &'d Path,
    pub sources: &'d Sources,
}

/// A file read, parsed and read for the fold under its module's name; None
/// for a file that cannot be read or a parse that did not finish.
fn read_parts(
    parsers: &mut Parsers,
    disk: Disk<'_>,
    file: &Claimed<'_>,
    module_qn: &str,
    rules: &WalkRules<'_>,
    live: &Live,
) -> Option<fold::Read> {
    let (source, digest) = read_source(disk.root, file.path, disk.sources)?;
    let held = live.hold(source);
    let source = held.source.as_slice();
    let parsed = live.parse(parsers.of(file.grammar)?, source)?;
    let root = parsed.tree.root_node();
    let steps = imports::read(root, file.grammar, source);
    let (exports, symbols) = tables::read(root, source);
    let commonjs = commonjs::published(root, source);
    let extracted = extract::extract(
        root,
        source,
        file.grammar,
        file.path,
        module_qn,
        rules,
        extract::Names::default(),
    );
    Some(fold::Read {
        walk_index: file.walk_index,
        path: file.path.to_owned(),
        language: file.language.to_owned(),
        grammar: file.grammar,
        module_qn: module_qn.to_owned(),
        digest,
        steps,
        exports,
        commonjs,
        symbols,
        extracted,
    })
}

/// A run's files read for the fold: the modules every claim names, each
/// JS/TS file read and extracted under its module's name, in walk order,
/// and the JS/TS files that could not be read.
#[derive(Default)]
pub struct Prepared {
    pub index: ProjectIndex,
    pub files: Vec<fold::Read>,
    pub unreadable: Vec<String>,
}

impl Engine {
    /// Stage 4 for a run's JS/TS files, up to the fold: each of `claims`,
    /// `(walk index, path from the root, language)` for every file the run
    /// parses, named as the frame names modules (`merge`), each JS/TS one
    /// read whole on the pool, from `sources` where the run read it itself,
    /// parsed and extracted under its module's name, its tree and its bytes
    /// dropped once it is read. A JS/TS file that cannot be read or parsed
    /// claims no module, as pass 2 registers nothing of it.
    ///
    /// With `ahead`, what the same files read before pass 2 (`Prepared`),
    /// a file is read again only where the claims now give its module
    /// another name, as a notebook that pass 2 read as Python takes one; and
    /// a file that could not be read then is not read now, as pass 2 met
    /// nothing of it. An error where Python raises on a pattern pathspec
    /// refuses.
    pub fn js_ts_prepare(
        &self,
        claims: Vec<(usize, String, String)>,
        inputs: &NamingInputs<'_>,
        rules: &WalkRules<'_>,
        sources: &Sources,
        ahead: Option<Prepared>,
    ) -> Result<Prepared, PatternError> {
        self.js_ts_prepare_counted(claims, inputs, rules, sources, ahead, &Live::default())
    }

    fn js_ts_prepare_counted(
        &self,
        claims: Vec<(usize, String, String)>,
        inputs: &NamingInputs<'_>,
        rules: &WalkRules<'_>,
        sources: &Sources,
        ahead: Option<Prepared>,
        live: &Live,
    ) -> Result<Prepared, PatternError> {
        let disk = Disk {
            root: inputs.root,
            sources,
        };
        let family: Vec<Claimed<'_>> = claims
            .iter()
            .filter_map(|(walk_index, path, language)| {
                Some(Claimed {
                    walk_index: *walk_index,
                    path,
                    language,
                    grammar: Grammar::of(language)?,
                })
            })
            .collect();
        let (files, unread) = ahead.map_or_else(Default::default, |ahead| {
            (ahead.files, ahead.unreadable.into_iter().collect())
        });
        let unread: HashSet<String> = unread;
        let mut read: HashMap<String, fold::Read> = files
            .into_iter()
            .map(|file| (file.path.clone(), file))
            .collect();
        // A file that cannot be opened claims no module from the first
        // naming on. Found out only once named, each would be named again
        // with every other file read again, once per name such files share.
        let opens: Vec<bool> = self.map_ordered(&family, |file| {
            read.contains_key(file.path)
                || !unread.contains(file.path)
                    && (sources.contains_key(file.path)
                        || open_checkout_file(disk.root, &joined(disk.root, file.path), true)
                            .is_ok())
        });
        let mut failed: HashSet<&str> = family
            .iter()
            .zip(opens)
            .filter(|(_, opens)| !opens)
            .map(|(file, _)| file.path)
            .collect();
        loop {
            let summaries = claims
                .iter()
                .filter(|(_, path, language)| {
                    Grammar::of(language).is_none() || !failed.contains(path.as_str())
                })
                .map(|(walk_index, path, language)| {
                    FileSummary::new(*walk_index, path.clone(), language.clone())
                })
                .collect();
            let index = self.merge(summaries, inputs)?;
            let module_of: HashMap<&str, &str> = index
                .modules
                .iter()
                .map(|(qn, module)| (module.path.as_str(), qn.as_str()))
                .collect();
            let named: Vec<(&Claimed<'_>, &str)> = family
                .iter()
                .filter_map(|file| Some((file, *module_of.get(file.path)?)))
                .collect();
            let wanted: Vec<(&Claimed<'_>, &str)> = named
                .iter()
                .copied()
                .filter(|(file, module_qn)| {
                    read.get(file.path)
                        .is_none_or(|held| held.module_qn != *module_qn)
                })
                .collect();
            let found: Vec<Option<fold::Read>> =
                self.map_init_ordered(&wanted, Parsers::default, |parsers, (file, module_qn)| {
                    read_parts(parsers, disk, file, module_qn, rules, live)
                });
            let before = failed.len();
            for ((file, _), found) in wanted.iter().zip(found) {
                match found {
                    Some(found) => {
                        read.insert(file.path.to_owned(), found);
                    }
                    None => {
                        failed.insert(file.path);
                    }
                }
            }
            if failed.len() == before {
                let files = named
                    .iter()
                    .filter_map(|(file, _)| {
                        let mut held = read.remove(file.path)?;
                        held.walk_index = file.walk_index;
                        Some(held)
                    })
                    .collect();
                let unreadable = family
                    .iter()
                    .filter(|file| failed.contains(file.path) || !module_of.contains_key(file.path))
                    .map(|file| file.path.to_owned())
                    .collect();
                return Ok(Prepared {
                    index,
                    files,
                    unreadable,
                });
            }
            // A file whose read failed after it opened, or whose parse did
            // not finish, claims no module: the modules are named again
            // without it, and each file whose name that moves is read again.
        }
    }
}
