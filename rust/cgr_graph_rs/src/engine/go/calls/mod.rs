//! Stage 7 for Go (docs/reports/PHASE3_GO.md, section 3): every Go file of
//! a run parsed again on the pool and its calls walked as
//! `process_calls_in_file` walks a Go file, against the read-only index the
//! engine built and the link's tables (`view`): the caller's local types
//! (`infer`), each call's name resolved as `CallResolver` resolves it
//! (`resolve`), and the CALLS, INSTANTIATES and REFERENCES rows in the order
//! Python emits them (`walk`), with the names each module's calls left
//! unresolved. With the I/O group on, each file's callers too, as the I/O
//! group's walks read them in Python (`io`).

pub mod flow;
pub mod infer;
pub mod io;
#[cfg(test)]
mod io_tests;
pub mod resolve;
#[cfg(test)]
mod tests;
pub mod view;
pub mod walk;

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use super::link::{Link, Others};
use super::{md5_bytes, Engine};
use crate::engine::callable_flow;
use crate::engine::checkout_read::read_checkout_head;
use crate::engine::merge::ProjectIndex;
use crate::engine::read::{joined, wide_source};
use crate::engine::string_calls::StringCalls;
use view::{SiteFacts, View};

/// The graph's names and the constants the call pass's rows and readings
/// carry, each as `(name in codebase_rag/constants, value)`.
pub const NAMES: &[(&str, &str)] = &[
    ("CALLS", walk::CALLS),
    ("REFERENCES", walk::REFERENCES),
    ("INSTANTIATES", walk::INSTANTIATES),
    ("MODULE", walk::MODULE),
    ("FUNCTION", "Function"),
    ("METHOD", "Method"),
    ("CLASS", "Class"),
    ("INTERFACE", "Interface"),
    ("TYPE", "Type"),
    ("KEY_LINE", walk::KEY_LINE),
    ("KEY_COL", walk::KEY_COL),
    ("KEY_END_LINE", walk::KEY_END_LINE),
    ("KEY_END_COL", walk::KEY_END_COL),
    ("KEY_ARG_COUNT", walk::KEY_ARG_COUNT),
    ("KEY_KWARG_NAMES", walk::KEY_KWARG_NAMES),
    ("KEY_SPREAD_ARGS", walk::KEY_SPREAD_ARGS),
    ("KEY_RESOLUTION", walk::KEY_RESOLUTION),
    ("KEY_CANDIDATES", walk::KEY_CANDIDATES),
    ("KEY_HEURISTIC_KIND", walk::KEY_HEURISTIC_KIND),
    ("UNIQUE_NAME", walk::UNIQUE_NAME),
    ("RANKED", walk::RANKED),
    ("BUILD_VARIANT", walk::BUILD_VARIANT),
    ("DISPATCH", walk::DISPATCH),
    ("REDIRECTED", walk::REDIRECTED),
    ("KEY_VIA_PARAM", walk::KEY_VIA_PARAM),
    ("EXACT", resolve::EXACT),
    ("HEURISTIC", resolve::HEURISTIC),
    ("OVERLOAD", resolve::OVERLOAD),
    ("UNTYPED_SPAN_BINDING", infer::UNTYPED),
    ("GO_TEST_FILE_SUFFIX", view::TEST_SUFFIX),
    ("DUP_QN_MARKER", view::DUP_MARKER_TEXT),
];

/// The limits the call pass shares with Python's, each as `(name in
/// codebase_rag/constants, value)`.
pub const LIMITS: &[(&str, usize)] = &[("MAX_RECEIVER_CHAIN_HOPS", walk::MAX_RECEIVER_CHAIN_HOPS)];

/// A row's property value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Property {
    Number(usize),
    Text(String),
    Bool(bool),
    List(Vec<String>),
}

/// A relationship row: its ends as `(label, qualified name)` and its
/// properties, in the order Python sets them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub start: (&'static str, String),
    pub rel_type: &'static str,
    pub end: (&'static str, String),
    pub properties: Vec<(&'static str, Property)>,
}

/// One file's stage 7: its path, its module, its rows and its unresolved
/// names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRows {
    pub path: String,
    pub module_qn: String,
    pub rows: Vec<Row>,
    pub unresolved: BTreeSet<String>,
    pub flow: walk::GoFlow,
    /// Its callers, as the I/O group's walks read them, when they run.
    pub callers: Vec<io::IoCaller>,
    /// The md5 of the bytes this walk read, as lowercase hex: what the run
    /// holds against the bytes its index and its rows were read from.
    pub digest: Option<String>,
}

/// Stage 7's answer: each file's walk, the rows the callable flow's
/// finalize writes after every file, and the files that could not be read
/// again, in the order of the paths asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Calls {
    pub files: Vec<FileRows>,
    pub flow_rows: Vec<Row>,
    /// Read when the run hashed them, gone or out of reach by stage 7: their
    /// calls are missing, so the run marks them to be read again, or an
    /// unchanged hash would keep them missing.
    pub unreadable: Vec<String>,
    /// Read again here as other bytes than the index read them from, edited
    /// in between: their calls are no edges of the graph's, so neither
    /// their rows nor what they pass the callable flow is kept, and the run
    /// marks them to be read again.
    pub apart: Vec<String>,
}

/// What the call pass reads beside the index.
pub struct CallInputs<'a> {
    pub index: &'a ProjectIndex,
    pub link: &'a Link,
    pub root: &'a Path,
    pub project: &'a str,
    pub imports: &'a HashMap<String, HashMap<String, String>>,
    /// What other languages hold under the Go modules' names, as the link
    /// read it.
    pub others: &'a Others,
    pub facts: &'a SiteFacts,
    pub checked_files: &'a BTreeSet<String>,
    /// The dispatchers the repository declares, whose strings name what
    /// they call.
    pub strings: &'a StringCalls,
    /// Whether the I/O group's walks run on the files, so each file's
    /// callers are listed for them.
    pub io: bool,
}

impl Engine {
    /// Stage 7 over `paths`, the run's Go files from the root in walk
    /// order: each read and parsed on the pool and its calls walked; the
    /// results keep the order of `paths`. A file that cannot be parsed, or
    /// that names no module of the index, yields nothing; one that cannot be
    /// read is named in `unreadable`, and one read as other bytes than the
    /// index was read from is named in `apart` and yields nothing either,
    /// to the callable flow's finalize included.
    pub fn go_calls(&self, inputs: &CallInputs<'_>, paths: &[String]) -> Calls {
        let view = View::new(inputs);
        let found: Vec<Walked> = self.map_init_weighted(
            paths,
            |path| view.call_weight(path),
            super::go_parser,
            |parser, path| {
                let Some(module_qn) = view.path_to_module.get(path) else {
                    return Walked::Skipped;
                };
                let Some(read) =
                    read_checkout_head(inputs.root, &joined(inputs.root, path), true, usize::MAX)
                else {
                    return Walked::Unreadable;
                };
                let digest = md5_bytes(&read);
                if inputs.index.go.read_digests.get(path) != Some(&digest) {
                    return Walked::Apart;
                }
                let source = wide_source(&read).unwrap_or(read);
                let Some(tree) = parser
                    .as_mut()
                    .and_then(|parser| parser.parse(&source, None))
                else {
                    return Walked::Skipped;
                };
                let mut rows =
                    file_rows(&view, path, module_qn, &source, tree.root_node(), inputs.io);
                rows.digest = Some(digest);
                Walked::Rows(Box::new(rows))
            },
        );
        let mut files: Vec<FileRows> = Vec::new();
        let mut unreadable: Vec<String> = Vec::new();
        let mut apart: Vec<String> = Vec::new();
        for (path, walked) in paths.iter().zip(found) {
            match walked {
                Walked::Rows(rows) => files.push(*rows),
                Walked::Unreadable => unreadable.push(path.clone()),
                Walked::Apart => apart.push(path.clone()),
                Walked::Skipped => {}
            }
        }
        let flows: Vec<&walk::GoFlow> = files.iter().map(|file| &file.flow).collect();
        let flow_rows = callable_flow::finalize(&view, &flows);
        Calls {
            files,
            flow_rows,
            unreadable,
            apart,
        }
    }
}

/// What stage 7 made of one path.
enum Walked {
    Rows(Box<FileRows>),
    Unreadable,
    Apart,
    Skipped,
}

/// One file's calls walked (`process_calls_in_file`), listing its callers
/// for the I/O group's walks when `io`.
pub fn file_rows(
    view: &View<'_>,
    path: &str,
    module_qn: &str,
    source: &[u8],
    root: tree_sitter::Node<'_>,
    io: bool,
) -> FileRows {
    let mut resolver = resolve::Resolver::new(view);
    let mut walked = walk::Walk::new(&mut resolver, source, module_qn)
        .with_io(io)
        .file(root);
    walked.rows.shrink_to_fit();
    FileRows {
        path: path.to_owned(),
        module_qn: module_qn.to_owned(),
        rows: walked.rows,
        unresolved: walked.unresolved,
        flow: walked.flow,
        callers: walked.callers,
        digest: None,
    }
}
