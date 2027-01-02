//! The Rust engine's Go (docs/reports/PHASE3_GO.md, section 3).
//!
//! Phase 3 builds it in steps that nothing a user runs reaches until Go
//! joins the Rust engine's languages (step 10). This first one is its
//! skeleton: Go files parsed on the engine's pool, one parser per worker,
//! with the grammar compiled into the crate (`syntax` holds the node kinds
//! and field names the later steps read, each checked against it); the build
//! constraints (`builds`, a port of `parsers/go/builds.py`); and the package
//! clause (`package`), the two things `editing/rename.py` asks of a Go file
//! without parsing it. Each answers exactly as the Python it ports, on any
//! number of threads.
//!
//! Step 4 adds the definitions (`extract`, section 3's stage 4): each Go
//! file of a run read and summarised on the pool, its imports mapped to the
//! modules they bind (`imports`), the summaries folded in walk order by the
//! merge, and the receiver methods placed at stage 6 (`index`). What it
//! builds is Python's registries for Go, which a run under the preview
//! takes in place of its own (`codebase_rag/go_engine.py`). Step 5 adds the
//! type checker's driver (`gotypes`), which builds, runs and reads the Go
//! helper as `frontend.py` does.
//!
//! Step 5 adds the type checker's driver (`gotypes`), which builds, runs and
//! reads the Go helper as `frontend.py` does.
//!
//! Step 6 adds the interfaces (stages 5 and 6): the type checker's proven
//! pairs joined by the positions the extraction records, and the interface
//! link over the index (`link`, on the method sets of `interfaces`), whose
//! rows and tables a run under the preview takes in place of Python's join
//! and link.
//!
//! Step 8 adds Go's part of change detection (`changes`): the same-folder
//! rule, which names the files a sync re-parses beside each Go file it
//! re-parses or deletes: a changed file's whole folder, and an unchanged
//! one's method owners, from pairs Python reads in the graph.
//!
//! The definitions' rows come next: read with the tree walks' rules
//! (`Engine::go_index_with`), the index also holds, for each Go file, the
//! properties pass 2 writes on its Module node and on each definition's
//! (`props`, with the documentation `docs` reads), keyed by the qualified
//! names the fold gave them, and what contains each of them, from which
//! the relationship rows are built once the run hands in its structure map
//! and the other languages' names (`rows`). The run writes those rows in
//! place of the ones Python's pass 2 and stage 6 write for Go's files;
//! pass 2 still runs for Go, for the rest of what it records.
//!
//! Then the rest of what pass 2 hands on for Go's files (`facts`): each
//! function's and method's type facts, each import's site, and, where the
//! capture groups ask for them (`Engine::go_index_members`), each callable's
//! parameters and each struct's fields, as rows and as the types the shared
//! pass after stage 6 resolves.
//!
//! Then pass 2 stops reading Go: the run's Go files are read and extracted
//! before it (`Engine::go_read`), each file's place in pass 2 registers its
//! definitions from that read (`GoRead::definitions`), and the fold at stage
//! 6 takes the same read (`Engine::go_index_read`), so a run reads each Go
//! file once.

pub mod builds;
pub mod calls;
pub mod changes;
pub mod docs;
pub mod extract;
pub mod facts;
pub mod flow_scan;
pub mod gotypes;
pub mod imports;
pub mod index;
pub mod interfaces;
pub mod link;
pub mod package;
pub mod props;
pub mod rows;
pub mod syntax;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

use tree_sitter::{Language, Parser, Tree};

use super::checkout_read::read_checkout_head;
use super::ignore::PatternError;
use super::merge::{Definition, FileSummary, Held, Import, NamingInputs, ProjectIndex};
use super::{md5_bytes, Engine};
use crate::trees::Rules;
use builds::Expr;
use extract::Extracted;
use facts::Groups;
use imports::ModulePath;

/// The language a claim names Go by (`cs.SupportedLanguage.GO`).
pub const GO_LANGUAGE: &str = "go";

/// A file a run parses into the module map: its place in the plan, its path
/// from the root and the language it is read as (`ModuleClaim`).
pub type Claim = (usize, String, String);

/// The Go grammar compiled into the crate, the release `uv.lock` holds for
/// the Python package (`grammars`).
pub fn language() -> Language {
    Language::new(tree_sitter_go::LANGUAGE)
}

/// `path` as pathlib spells it: its `.` parts, doubled separators and a
/// trailing separator dropped, so `x.go/` names the file `x.go`, as
/// `Path("x.go/")` does.
pub(crate) fn normalized(path: &Path) -> PathBuf {
    path.components().collect()
}

/// `root / rel_path` as pathlib joins them (`normalized`).
pub(crate) fn joined(root: &Path, rel_path: &str) -> PathBuf {
    root.join(normalized(Path::new(rel_path)))
}

/// A Go file read whole and parsed.
pub struct ParsedFile {
    pub source: Vec<u8>,
    pub tree: Tree,
}

/// A parser for the Go grammar; None if the runtime refuses it, which the
/// grammar's tests rule out for the one compiled in.
pub(crate) fn go_parser() -> Option<Parser> {
    let mut parser = Parser::new();
    parser.set_language(&language()).ok()?;
    Some(parser)
}

/// `path` opened for reading, never blocking: a pipe with no writer opens at
/// once on Unix, and so is told apart from a file instead of waiting.
fn open_without_blocking(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    options.open(path)
}

/// The first `limit` bytes of the regular file at `path` (a link followed),
/// as Python's `open(path, "rb").read(limit)` gives them; None where that
/// raises OSError, and for a folder, which Python cannot open either. A
/// pipe, socket or device reads as None too, where Python's read would wait
/// for a writer or read the device: the walk never yields one as a file,
/// so no index depends on the difference.
pub(crate) fn read_head(path: &Path, limit: usize) -> Option<Vec<u8>> {
    let file = open_as_file(path)?;
    // `read_to_end` reads again where a read was interrupted, as Python's
    // buffered read does.
    let mut head = Vec::new();
    file.take(limit as u64).read_to_end(&mut head).ok()?;
    Some(head)
}

/// `path` opened as `read_head` opens it, None where it would read None
/// before reading a byte.
pub(crate) fn open_as_file(path: &Path) -> Option<File> {
    let file = open_without_blocking(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

/// The byte-order marks of the wide encodings, longest first (the UTF-32
/// LE mark begins with the UTF-16 LE one), each with its byte order and
/// code unit size (`_WIDE_BOMS`).
const WIDE_MARKS: [(&[u8], bool, usize); 4] = [
    (b"\xff\xfe\x00\x00", true, 4),
    (b"\x00\x00\xfe\xff", false, 4),
    (b"\xff\xfe", true, 2),
    (b"\xfe\xff", false, 2),
];

/// A UTF-16 or UTF-32 source marked by its BOM, as the UTF-8 the grammar
/// reads (`grammar_bytes`, #3153); None for any other source, or one that
/// does not decode, which is parsed as it is.
fn wide_source(source: &[u8]) -> Option<Vec<u8>> {
    let &(mark, little, size) = WIDE_MARKS
        .iter()
        .find(|(mark, ..)| source.starts_with(mark))?;
    let units = &source[mark.len()..];
    if !units.len().is_multiple_of(size) {
        return None;
    }
    let unit = |bytes: &[u8]| -> u32 {
        let fold = |value: u32, byte: &u8| (value << 8) | u32::from(*byte);
        if little {
            bytes.iter().rev().fold(0, fold)
        } else {
            bytes.iter().fold(0, fold)
        }
    };
    let text: String = if size == 2 {
        let code_units = units.chunks(2).map(|pair| unit(pair) as u16);
        char::decode_utf16(code_units)
            .collect::<Result<_, _>>()
            .ok()?
    } else {
        units
            .chunks(4)
            .map(|quad| char::from_u32(unit(quad)))
            .collect::<Option<_>>()?
    };
    Some(text.into_bytes())
}

/// Whether `source` holds no text (`is_binary_source`): a NUL byte in bytes
/// that are neither UTF-8 nor marked as UTF-16 or UTF-32.
fn is_binary(source: &[u8]) -> bool {
    source.contains(&0)
        && !WIDE_MARKS.iter().any(|(mark, ..)| source.starts_with(mark))
        && std::str::from_utf8(source).is_err()
}

/// What the grammar reads of a file's bytes (`grammar_bytes`): a wide source
/// as UTF-8, and nothing of a binary file, in which a grammar tries to
/// recover from one error after another (#4293).
pub(crate) fn source_text(read: Vec<u8>) -> Vec<u8> {
    if is_binary(&read) {
        return Vec::new();
    }
    wide_source(&read).unwrap_or(read)
}

/// The whole regular file at `path`, as `read_head` reads a head.
fn read_whole(path: &Path) -> Option<Vec<u8>> {
    read_head(path, usize::MAX)
}

/// A Go file as `Engine::go_read` read it: None when it could not be read,
/// else its extraction (None for a parse that did not finish) and the md5
/// of the bytes read.
type ReadFile = Option<(Option<Extracted>, Option<String>)>;

/// A run's Go files read and extracted before the fold (`Engine::go_read`),
/// each by its path from the root. Python's pass 2 does not read Go's files
/// while the engine's index is the run's: what each registers is known from
/// here at its place in the walk, and the fold at stage 6 takes the same
/// reads, so the run reads each file once. A read is of one root, with the
/// rules, rows and members it was asked for (`covers`).
#[derive(Debug, Clone, Default)]
pub struct GoRead {
    /// The root as an absolute path (`anchored`); None for one that could
    /// not be made one, which no fold takes.
    root: Option<PathBuf>,
    /// None read for no rows; else the rules they were read with and the
    /// files read for them, None for every one.
    rows: Option<(Rules, Option<BTreeSet<String>>)>,
    groups: Groups,
    files: HashMap<String, ReadFile>,
}

/// `root` as an absolute path, against the working folder of the moment:
/// a relative root names another checkout once the process moves, so a read
/// is held by the folder it read, not by how the root was spelled. None
/// where there is no working folder to resolve a relative one against.
fn anchored(root: &Path) -> Option<PathBuf> {
    std::path::absolute(root).ok()
}

/// What `Engine::go_read` runs after it reads each file, given the file's
/// path from the root: a test that moves the process to another working
/// folder in the middle of a read sets it, in a process of its own.
#[cfg(test)]
pub(crate) static AFTER_READING: std::sync::Mutex<Option<fn(&str)>> = std::sync::Mutex::new(None);

#[cfg(test)]
fn after_reading(rel_path: &str) {
    let after = *AFTER_READING.lock().unwrap();
    if let Some(after) = after {
        after(rel_path);
    }
}

impl GoRead {
    /// Whether this read is the one a fold of the files under `root` asks
    /// for: read in the same folder, for the rows of `only` (every file when
    /// None) with the same `rules` when they are set and for none when not,
    /// with the members of `groups`. A file it holds is then taken as it
    /// is; another read's would name another repository's definitions, lack
    /// the rows asked for, or hold rows whose anchors other rules made.
    pub fn covers(
        &self,
        root: &Path,
        rules: Option<&Rules>,
        only: Option<&BTreeSet<String>>,
        groups: Groups,
    ) -> bool {
        let rows = self
            .rows
            .as_ref()
            .map(|(held, files)| (held, files.as_ref()));
        self.root.is_some()
            && self.root == anchored(root)
            && rows == rules.map(|rules| (rules, only))
            && self.groups == groups
    }

    /// The definitions of the Go file at `path` (from the root), in the
    /// order pass 2 registers them; None for a file this read does not
    /// hold, could not read, or did not finish parsing.
    pub fn definitions(&self, path: &str) -> Option<&[Definition]> {
        let (extracted, _digest) = self.files.get(path)?.as_ref()?;
        extracted.as_ref().map(|file| file.definitions.as_slice())
    }

    /// The names of the Go file at `path` (from the root) that an invalid
    /// byte cut short (`cut_names`).
    pub fn cut_names(&self, path: &str) -> &[String] {
        self.files
            .get(path)
            .and_then(|file| file.as_ref())
            .and_then(|(extracted, _)| extracted.as_ref())
            .map_or(&[], |file| file.go.cut_names.as_slice())
    }

    /// The constant rows are consumed by pass 2 before the fold, alongside
    /// the slot definitions. No second file read or parse is needed.
    pub fn constants(&self, path: &str) -> &[facts::DeclaredConstant] {
        self.files
            .get(path)
            .and_then(|file| file.as_ref())
            .and_then(|(extracted, _)| extracted.as_ref())
            .and_then(|file| file.go.props.as_ref())
            .map(|props| props.constants.as_slice())
            .unwrap_or_default()
    }

    pub fn constant_limit(&self) -> Option<usize> {
        self.groups.constant_limit
    }

    /// The md5 of the bytes this read read of the Go file at `path`; None
    /// for one it could not read, or does not hold.
    pub fn digest(&self, path: &str) -> Option<&str> {
        let (_extracted, digest) = self.files.get(path)?.as_ref()?;
        digest.as_deref()
    }
}

impl Engine {
    /// `work` applied to each Go file of `paths`, read once and parsed on the
    /// pool, each worker with a parser of its own; `None` for a file that
    /// cannot be read or whose parse did not finish. The results keep the
    /// order of `paths`.
    pub fn go_parse_map<P, R, F>(&self, paths: &[P], work: F) -> Vec<R>
    where
        P: AsRef<Path> + Sync,
        R: Send,
        F: Fn(Option<&ParsedFile>) -> R + Sync + Send,
    {
        self.map_init_ordered(paths, go_parser, |parser, path| {
            let parsed = parser.as_mut().and_then(|parser| {
                let source = read_whole(path.as_ref())?;
                let tree = parser.parse(&source, None)?;
                Some(ParsedFile { source, tree })
            });
            work(parsed.as_ref())
        })
    }

    /// The build constraint of each file of `rel_paths` under `root`
    /// (`builds::file_constraint`), in order, each read on the pool.
    pub fn go_build_constraints<S: AsRef<str> + Sync>(
        &self,
        root: &Path,
        rel_paths: &[S],
    ) -> Vec<Expr> {
        self.map_ordered(rel_paths, |rel_path| {
            builds::file_constraint(root, rel_path.as_ref())
        })
    }

    /// For each group of files under `root`, whether one build compiles them
    /// all, as `GoBuilds` decides it: `Some(true)` when one certainly does,
    /// `Some(false)` when none does (the files are apart), `None` when it
    /// cannot tell. Each distinct file is read once and each distinct set of
    /// constraints decided once, on the pool; the answers keep the groups'
    /// order.
    pub fn go_build_decisions<S: AsRef<str> + Sync>(
        &self,
        root: &Path,
        groups: &[Vec<S>],
    ) -> Vec<Option<bool>> {
        let mut index: HashMap<&str, usize> = HashMap::new();
        let mut files: Vec<&str> = Vec::new();
        for path in groups.iter().flatten() {
            index.entry(path.as_ref()).or_insert_with(|| {
                files.push(path.as_ref());
                files.len() - 1
            });
        }
        let constraints = self.go_build_constraints(root, &files);
        let keys: Vec<BTreeSet<Expr>> = groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|path| constraints[index[path.as_ref()]].clone())
                    .collect()
            })
            .collect();
        let mut distinct: HashMap<&BTreeSet<Expr>, usize> = HashMap::new();
        let mut sets: Vec<&BTreeSet<Expr>> = Vec::new();
        let slots: Vec<usize> = keys
            .iter()
            .map(|key| {
                *distinct.entry(key).or_insert_with(|| {
                    sets.push(key);
                    sets.len() - 1
                })
            })
            .collect();
        let decided = self.map_ordered(&sets, |set| builds::decide(set.iter().cloned()));
        slots.into_iter().map(|slot| decided[slot]).collect()
    }

    /// The project's index for a run's files (`claims`), with Go's part
    /// filled: every Go file read and summarised on the pool, its imports
    /// mapped through `module_paths`, the summaries folded in walk order
    /// with every other file's claim, and the receiver methods placed. A Go
    /// file that cannot be read claims nothing, as Python parses nothing of
    /// it, and is named in `GoIndex::unreadable`. The names other languages'
    /// definitions hold (`held`) are taken first (`Registry::hold`). An
    /// error where Python raises on a pattern pathspec refuses.
    pub fn go_index(
        &self,
        claims: Vec<Claim>,
        inputs: &NamingInputs<'_>,
        module_paths: &[ModulePath],
        held: Vec<Held>,
    ) -> Result<ProjectIndex, PatternError> {
        self.go_index_with(claims, inputs, module_paths, held, None)
    }

    /// `go_index`, and with the tree walks' `rules` each Go file's node
    /// properties too (`props`): its Module's and each of its definitions',
    /// under the names the fold gave them (`GoIndex::definition_rows`).
    pub fn go_index_with(
        &self,
        claims: Vec<Claim>,
        inputs: &NamingInputs<'_>,
        module_paths: &[ModulePath],
        held: Vec<Held>,
        rules: Option<&Rules>,
    ) -> Result<ProjectIndex, PatternError> {
        self.go_index_rows(claims, inputs, module_paths, held, rules, None)
    }

    /// `go_index_with`, the rows read for the Go files of `only` alone when
    /// it is given, each by its path from the root: a sync writes the rows
    /// of the files it re-parses, and reads the rest for the index alone.
    pub fn go_index_rows(
        &self,
        claims: Vec<Claim>,
        inputs: &NamingInputs<'_>,
        module_paths: &[ModulePath],
        held: Vec<Held>,
        rules: Option<&Rules>,
        only: Option<&BTreeSet<String>>,
    ) -> Result<ProjectIndex, PatternError> {
        self.go_index_members(
            claims,
            inputs,
            module_paths,
            held,
            rules,
            only,
            Groups::default(),
        )
    }

    /// `go_index_rows`, each file read for its rows also read for the
    /// parameters and fields `groups` asks for (`facts`).
    #[allow(clippy::too_many_arguments)]
    pub fn go_index_members(
        &self,
        claims: Vec<Claim>,
        inputs: &NamingInputs<'_>,
        module_paths: &[ModulePath],
        held: Vec<Held>,
        rules: Option<&Rules>,
        only: Option<&BTreeSet<String>>,
        groups: Groups,
    ) -> Result<ProjectIndex, PatternError> {
        let read = GoRead {
            root: anchored(inputs.root),
            rows: rules.map(|rules| (rules.clone(), only.cloned())),
            groups,
            files: HashMap::new(),
        };
        self.go_index_read(
            &read,
            claims,
            inputs,
            module_paths,
            held,
            (rules, only, groups),
        )
    }

    /// Each Go file of `rel_paths` (from `root`) read and extracted on the
    /// pool, ahead of the fold (`go_index_read`): with `rules`, the files of
    /// `only` (every one when it is None) read for their rows too, and for
    /// the parameters and fields `groups` asks for.
    pub fn go_read(
        &self,
        root: &Path,
        rel_paths: &[String],
        rules: Option<&Rules>,
        only: Option<&BTreeSet<String>>,
        groups: Groups,
    ) -> GoRead {
        // Once, before the first file is read: a relative root resolved
        // after the reads names the folder the process is in by then, which
        // need not be the one the bytes came from.
        let anchor = anchored(root);
        let from = anchor.as_deref().unwrap_or(root);
        let read = self.map_init_ordered(rel_paths, go_parser, |parser, rel_path| {
            let read = read_checkout_head(from, &joined(from, rel_path), true, usize::MAX)?;
            #[cfg(test)]
            after_reading(rel_path);
            let rows_rules = rules.filter(|_| only.is_none_or(|only| only.contains(rel_path)));
            // Every file's, not only those read for rows: the run holds each
            // read against the bytes it commits to its hash cache.
            let digest = Some(md5_bytes(&read));
            // From the bytes read, as the rows and the digest are: a second
            // read could see another build's head.
            let constraint = builds::constraint_of(rel_path, &read);
            let source = source_text(read);
            let extracted = parser.as_mut().and_then(|parser| {
                let tree = parser.parse(&source, None)?;
                Some(extract::extract_members(
                    tree.root_node(),
                    &source,
                    constraint,
                    rows_rules,
                    groups,
                ))
            });
            Some((extracted, digest))
        });
        GoRead {
            root: anchor,
            rows: rules.map(|rules| (rules.clone(), only.cloned())),
            groups,
            files: rel_paths.iter().cloned().zip(read).collect(),
        }
    }

    /// `go_index_members` over the Go files `read` holds, each read once:
    /// a Go claim it does not hold is read now, with `rules`, `only` and
    /// `groups` as `go_read` takes them. A read that does not cover this
    /// fold (`GoRead::covers`), of another folder, with other rules or for
    /// other rows or members, is set aside, and every file is read now. The
    /// read is left as it was, so a fold that did not finish can be made
    /// again from it.
    pub fn go_index_read(
        &self,
        read: &GoRead,
        claims: Vec<Claim>,
        inputs: &NamingInputs<'_>,
        module_paths: &[ModulePath],
        held: Vec<Held>,
        (rules, only, groups): (Option<&Rules>, Option<&BTreeSet<String>>, Groups),
    ) -> Result<ProjectIndex, PatternError> {
        let reused = read
            .covers(inputs.root, rules, only, groups)
            .then_some(&read.files);
        let go: Vec<&Claim> = claims
            .iter()
            .filter(|(_, _, language)| language == GO_LANGUAGE)
            .collect();
        let missing: Vec<String> = go
            .iter()
            .filter(|claim| reused.is_none_or(|files| !files.contains_key(&claim.1)))
            .map(|claim| claim.1.clone())
            .collect();
        let more = self.go_read(inputs.root, &missing, rules, only, groups);
        // The outer `None` is a file that cannot be read, the inner one a
        // parse that did not finish. Each comes with the md5 of the bytes
        // read (`GoIndex::read_digests`).
        let read: Vec<ReadFile> = go
            .iter()
            .map(|claim| {
                reused
                    .and_then(|files| files.get(&claim.1))
                    .or_else(|| more.files.get(&claim.1))
                    .cloned()
                    .flatten()
            })
            .collect();
        let unreadable: Vec<String> = go
            .iter()
            .zip(&read)
            .filter(|(_, file)| file.is_none())
            .map(|(claim, _)| claim.1.clone())
            .collect();
        let mut read_digests = BTreeMap::new();
        let read: Vec<Option<Extracted>> = go
            .iter()
            .zip(read)
            .map(|(claim, file)| {
                let (extracted, digest) = file?;
                if let (Some(_), Some(digest)) = (&extracted, digest) {
                    read_digests.insert(claim.1.clone(), digest);
                }
                extracted
            })
            .collect();
        let written: BTreeSet<String> = read
            .iter()
            .flatten()
            .flat_map(|file| file.imports.iter().map(|import| import.path.clone()))
            .collect();
        let targets: HashMap<String, String> =
            imports::import_targets(module_paths, inputs.project_name, &written)
                .into_iter()
                .collect();
        let mut extracted: HashMap<usize, Extracted> = go
            .iter()
            .zip(read)
            .filter_map(|(claim, file)| Some((claim.0, file?)))
            .collect();
        let summaries = claims
            .into_iter()
            .filter_map(|(walk_index, path, language)| {
                let mut summary = FileSummary::new(walk_index, path, language);
                if summary.language != GO_LANGUAGE {
                    return Some(summary);
                }
                let mut file = extracted.remove(&walk_index)?;
                if let Some(read) = file.go.props.as_mut() {
                    read.imports = file
                        .imports
                        .iter()
                        .map(|import| {
                            (
                                import.local.clone(),
                                targets[&import.path].clone(),
                                import.site,
                            )
                        })
                        .collect();
                }
                summary.definitions = file.definitions;
                summary.parents = file.parents;
                summary.type_locations = file.type_locations;
                summary.imports = file
                    .imports
                    .into_iter()
                    .map(|import| Import {
                        target: targets[&import.path].clone(),
                        local: import.local,
                    })
                    .collect();
                summary.go = Some(file.go);
                Some(summary)
            })
            .collect();
        let mut holding = ProjectIndex::default();
        for name in held {
            holding.registry.hold(name);
        }
        holding.go.props_read = rules.is_some();
        let mut index = self.merge_into(holding, summaries, inputs)?;
        index::place_receivers(&mut index);
        index.go.unreadable = unreadable;
        index.go.read_digests = read_digests;
        Ok(index)
    }

    /// The `package` clause of each Go file of `paths`
    /// (`package::read_package_clause`), in order, each read on the pool.
    pub fn go_package_clauses<P: AsRef<Path> + Sync>(&self, paths: &[P]) -> Vec<Option<String>> {
        self.map_ordered(paths, |path| package::read_package_clause(path.as_ref()))
    }
}
