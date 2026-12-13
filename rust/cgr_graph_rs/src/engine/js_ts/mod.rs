//! The Rust engine's JavaScript, TypeScript and TSX
//! (docs/reports/PHASE4_JSTS.md, section 3).
//!
//! Phase 4 builds it in steps that nothing a user runs reaches until the
//! family joins the Rust engine's languages (step 10); until then only a
//! preview naming the family (`--engine-preview javascript,typescript,tsx`)
//! runs it. Step 4a is the read and the extraction: every JS/TS file of a
//! run read once on the engine's pool, with the md5 of the bytes read,
//! parsed by a parser of its worker's own for its grammar (`syntax` holds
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
//! import processor resolves through a bridge until module resolution
//! moves. Each definition carries the
//! properties pass 2 writes on its node (`props`, with the documentation
//! `docs` reads and the export rule `exports` applies), under the names
//! pass 2's registry gives them in that file.
//!
//! The fold (`fold`) then registers every file's definitions in the
//! project's registry in walk order, under the module names the frame's
//! claims give them, beside the names other languages hold, resolves each
//! class's bases against that registry as pass 2's class pass saw it, and
//! fills JS/TS's own tables (`tables`); `index_lines` writes them as the
//! project index hand-off's JS/TS sections.
//!
//! Step 4b writes the definitions' rows from it (`rows`): each JS/TS file
//! pass 2 re-parses gets its Module, its definitions and what contains
//! each, the module extras' prototype links and load-time calls, as pass 2
//! and stage 6 write them, and the run writes those at stage 6 in place of
//! Python's (`codebase_rag/js_ts_engine.py`). Step 4c adds what pass 2
//! hands on besides (`facts`): each definition's parameters, fields and
//! enum variants where the capture groups ask for them, and what the file's
//! pass 2 queues for after stage 6, its type facts, its members' types and
//! its IMPORTS entries. Pass 2 still reads every JS/TS file for the tables
//! Python keeps; `codebase_rag/tests/test_js_ts_engine_definition_props.py`
//! holds each row, name, table, fact and member to what it wrote, and
//! `codebase_rag/tests/test_js_ts_engine_definition_rows.py` and
//! `test_js_ts_engine_definition_facts.py` the rows, the run's lists and
//! the graph.
//!
//! The reading is Go's (`go::read_head`, `go::wide_source`), called rather
//! than moved: step 3 moves the shared parts out of Go's engine.

pub mod bases;
pub mod commonjs;
pub mod docs;
pub mod exports;
pub mod extract;
pub mod extras;
pub mod facts;
pub mod fold;
pub mod imports;
pub mod index_lines;
pub mod loader;
pub mod parents;
pub mod props;
pub mod queries;
pub mod reexports;
pub mod rows;
pub mod syntax;
pub mod tables;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use tree_sitter::{Language, Parser, Tree};

use super::go::props::NodeRow;
use super::go::{joined, read_head, wide_source};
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
            let read = read_head(&joined(root, &claim.path), usize::MAX)?;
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

/// One JS/TS file's bytes as read on the pool, before its module is named:
/// the snapshot every parse of it reads, so a tree can be dropped once the
/// file is read and made again from the same bytes.
struct Source {
    walk_index: usize,
    path: String,
    language: String,
    grammar: Grammar,
    digest: String,
    source: Vec<u8>,
}

/// How many parsed trees are alive at once while a run's files are read,
/// and the most there were. A tree is many times its source, so a run
/// keeps a file's tree only while it reads the file, and at most one per
/// worker is alive: every file's tree held until the fold is the whole
/// project's at once, which Python bounds its AST cache to avoid (an OOM
/// at 11.5 GB on microsoft/vscode, issue #2926).
#[derive(Default)]
struct LiveTrees {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl LiveTrees {
    /// `source` parsed, counted while the tree lives.
    fn parse<'c>(&'c self, parser: &mut Parser, source: &[u8]) -> Option<Counted<'c>> {
        let tree = parser.parse(source, None)?;
        let live = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(live, Ordering::SeqCst);
        Some(Counted { tree, count: self })
    }

    /// The most trees that were alive at once.
    #[cfg(test)]
    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    /// How many trees are alive now.
    #[cfg(test)]
    fn live(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }
}

/// A tree `LiveTrees` counts until it is dropped.
struct Counted<'c> {
    tree: Tree,
    count: &'c LiveTrees,
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.count.live.fetch_sub(1, Ordering::SeqCst);
    }
}

/// What the fold reads of one file besides its bytes, made from its tree,
/// which is dropped once these are made.
struct ReadParts {
    steps: Vec<imports::Step>,
    exports: Vec<tables::ExportStatement>,
    commonjs: Option<Vec<tables::Published>>,
    symbols: Vec<String>,
    extracted: extract::Extracted,
}

/// A file parsed and read for the fold under its module's name; None for a
/// parse that did not finish.
fn read_parts(
    parsers: &mut Parsers,
    file: &Source,
    module_qn: &str,
    rules: &WalkRules<'_>,
    live: &LiveTrees,
) -> Option<ReadParts> {
    let parsed = live.parse(parsers.of(file.grammar)?, &file.source)?;
    let root = parsed.tree.root_node();
    let steps = imports::read(root, file.grammar, &file.source);
    let (exports, symbols) = tables::read(root, &file.source);
    let commonjs = commonjs::published(root, &file.source);
    let extracted = extract::extract(
        root,
        &file.source,
        file.grammar,
        &file.path,
        module_qn,
        rules,
        extract::Names::default(),
    );
    Some(ReadParts {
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
pub struct Prepared {
    pub index: ProjectIndex,
    pub files: Vec<fold::Read>,
    pub unreadable: Vec<String>,
}

impl Engine {
    /// Stage 4 for a run's JS/TS files, up to the fold: each of `claims`,
    /// `(walk index, path from the root, language)` for every file the run
    /// parses, named as the frame names modules (`merge`), each JS/TS one
    /// read whole once on the pool, then parsed and extracted under its
    /// module's name, its tree dropped once it is read. A JS/TS file that
    /// cannot be read or parsed claims no module, as pass 2 registers
    /// nothing of it. An error where Python raises on a pattern pathspec
    /// refuses.
    pub fn js_ts_prepare(
        &self,
        claims: Vec<(usize, String, String)>,
        inputs: &NamingInputs<'_>,
        rules: &WalkRules<'_>,
    ) -> Result<Prepared, PatternError> {
        self.js_ts_prepare_counted(claims, inputs, rules, &LiveTrees::default())
    }

    fn js_ts_prepare_counted(
        &self,
        claims: Vec<(usize, String, String)>,
        inputs: &NamingInputs<'_>,
        rules: &WalkRules<'_>,
        live: &LiveTrees,
    ) -> Result<Prepared, PatternError> {
        let root = inputs.root;
        let family: Vec<&(usize, String, String)> = claims
            .iter()
            .filter(|(_, _, language)| Grammar::of(language).is_some())
            .collect();
        let read: Vec<Option<Source>> = self.map_ordered(&family, |claim| {
            let (walk_index, path, language) = claim;
            let grammar = Grammar::of(language)?;
            let read = read_head(&joined(root, path), usize::MAX)?;
            let digest = md5_bytes(&read);
            let source = wide_source(&read).unwrap_or(read);
            Some(Source {
                walk_index: *walk_index,
                path: path.clone(),
                language: language.clone(),
                grammar,
                digest,
                source,
            })
        });
        let mut failed: HashSet<String> = family
            .iter()
            .zip(&read)
            .filter(|(_, file)| file.is_none())
            .map(|(claim, _)| claim.1.clone())
            .collect();
        let mut sources: Vec<Source> = read.into_iter().flatten().collect();
        loop {
            let summaries = claims
                .iter()
                .filter(|(_, path, language)| {
                    Grammar::of(language).is_none() || !failed.contains(path)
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
            let named: Vec<(&Source, &str)> = sources
                .iter()
                .filter_map(|file| Some((file, *module_of.get(file.path.as_str())?)))
                .collect();
            let parts: Vec<Option<ReadParts>> =
                self.map_init_ordered(&named, Parsers::default, |parsers, (file, module_qn)| {
                    read_parts(parsers, file, module_qn, rules, live)
                });
            let unparsed: Vec<String> = named
                .iter()
                .zip(&parts)
                .filter(|(_, parts)| parts.is_none())
                .map(|((file, _), _)| file.path.clone())
                .collect();
            if unparsed.is_empty() {
                let named: HashMap<usize, String> = named
                    .iter()
                    .map(|(file, module_qn)| (file.walk_index, (*module_qn).to_owned()))
                    .collect();
                let files = assembled(sources, &named, parts);
                let unreadable = family
                    .iter()
                    .filter(|claim| failed.contains(&claim.1))
                    .map(|claim| claim.1.clone())
                    .collect();
                return Ok(Prepared {
                    index,
                    files,
                    unreadable,
                });
            }
            // A parse that did not finish claims no module: the modules are
            // named again without its file, as if it could not be read.
            failed.extend(unparsed);
            sources.retain(|file| !failed.contains(&file.path));
        }
    }
}

/// Each named file's bytes with what was read of it, in walk order.
fn assembled(
    sources: Vec<Source>,
    named: &HashMap<usize, String>,
    parts: Vec<Option<ReadParts>>,
) -> Vec<fold::Read> {
    let mut parts = parts.into_iter().flatten();
    sources
        .into_iter()
        .filter_map(|file| {
            let module_qn = named.get(&file.walk_index)?.clone();
            let ReadParts {
                steps,
                exports,
                commonjs,
                symbols,
                extracted,
            } = parts.next()?;
            Some(fold::Read {
                walk_index: file.walk_index,
                path: file.path,
                language: file.language,
                grammar: file.grammar,
                module_qn,
                digest: file.digest,
                source: file.source,
                steps,
                exports,
                commonjs,
                symbols,
                extracted,
            })
        })
        .collect()
}
