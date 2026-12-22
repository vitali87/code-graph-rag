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
//! Nothing is written from it yet: a run under the preview reads the
//! summaries beside pass 2 (`codebase_rag/js_ts_engine.py`), and
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` holds each to
//! what Python's pass 2 wrote. The fold and the rows are the next slices'.
//!
//! The reading is Go's (`go::read_head`, `go::wide_source`), called rather
//! than moved: step 3 moves the shared parts out of Go's engine.

pub mod bindings;
pub mod docs;
pub mod exports;
pub mod extract;
pub mod extras;
pub mod imports;
pub mod loader;
pub mod parents;
pub mod props;
pub mod queries;
pub mod syntax;
#[cfg(test)]
mod tests;

use std::path::Path;

use tree_sitter::{Language, Parser};

use super::go::props::NodeRow;
use super::go::{joined, read_head, wide_source};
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
/// and its scope rules'. Without the last two the Module carries none.
pub struct WalkRules<'r> {
    pub trees: &'r Rules,
    pub interface: Option<(&'r InterfaceRules, &'r ScopeRules)>,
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
