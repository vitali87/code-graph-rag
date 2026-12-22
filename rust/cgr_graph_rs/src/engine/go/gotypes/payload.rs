//! The helper's answer, read as `_run_tool_once` and `_parse_payload` in
//! `frontend.py` read it once the helper exits 0: output that is not UTF-8
//! is a failed run (#3792); then the last non-blank line of the output
//! (`str.splitlines`, `str.strip`), decoded by the crate's own
//! `json.loads` (`state::json::document`), each section iterated as Python
//! iterates the value it holds, each entry looked up as a `dict` looks it
//! up and each position converted as `int()` converts it. Every way that
//! fails refuses the whole answer, never a part of it (#1462), with the
//! error Python logs: `Infinity` as a position, an int of more digits than
//! `int()` reads and nesting past `json.loads`' limit among them (#3792).
//!
//! Python takes a few values no answer of the helper holds, and Rust
//! refuses them: a file or a name that is not a str (Python keeps the
//! value as it is), a str holding a lone surrogate, which no Rust string
//! holds, a position past an `i64` (Python's ints have no bound), and a
//! number of digits other than ASCII ones in a position spelled as a str.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::events::{self, text, Events};
use super::pytext::{int_of_str, strict_text};
use crate::engine::ignore::python_str::{splitlines, strip};
use crate::engine::state::json::{document, Node, Text};
use crate::engine::state::resolve;

const CALLS: &str = "calls";
const EXTERNALS: &str = "externals";
const IMPLEMENTS: &str = "implements";
const REFUTED: &str = "refuted";
const CHECKED: &str = "checked";
const COMPARED: &str = "compared";
const FILE: &str = "file";
const LINE: &str = "line";
const COL: &str = "col";
const NAME: &str = "name";
const TARGET_FILE: &str = "tfile";
const TARGET_LINE: &str = "tline";
const TARGET_COL: &str = "tcol";
const INTERFACE_FILE: &str = "ifile";
const INTERFACE_LINE: &str = "iline";
const INTERFACE_COL: &str = "icol";
const MODULE: &str = "module";
const DIR: &str = "dir";
const INTERFACE_MODULE: &str = "imodule";
const INTERFACE_DIR: &str = "idir";
const PARENT: &str = "..";
const CURRENT: &str = ".";
const SEPARATOR: char = '/';
const NUL: char = '\0';

/// A call site's join key: the file from the repository's root, the name
/// token's 1-based line and 0-based byte column, and the name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SiteKey {
    pub file: String,
    pub line: i64,
    pub col: i64,
    pub name: String,
}

/// The first-party declaration a call resolves to (`GoCallSite`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Callee {
    pub name: String,
    pub file: String,
    pub line: i64,
    pub col: i64,
}

/// A declaring identifier's place: file, line and byte column.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Position {
    pub file: String,
    pub line: i64,
    pub col: i64,
}

/// A pair `types.Implements` proved (`GoImplements`): the implementer's
/// declaration, then the interface's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pair {
    pub implementer: Position,
    pub interface: Position,
}

/// Everything the type checker's runs learned (`GoSemanticFacts`): a
/// `dict`, a `set`, a list, two sets and three tuples there, each kept here
/// as Python keeps it, in an order that never depends on a hash.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Facts {
    pub call_sites: BTreeMap<SiteKey, Callee>,
    pub external_sites: BTreeSet<SiteKey>,
    pub implements: Vec<Pair>,
    pub degraded_modules: Vec<String>,
    pub analysed_modules: Vec<String>,
    pub checked_files: BTreeSet<String>,
    pub compared_types: BTreeSet<Position>,
    /// The pairs across two in-repo modules the compiler refused although
    /// every method name matches.
    pub refuted: Vec<Pair>,
}

impl Facts {
    /// Whether the run proved nothing a join reads: no call site, no
    /// external one, no pair.
    fn says_nothing(&self) -> bool {
        self.call_sites.is_empty() && self.external_sites.is_empty() && self.implements.is_empty()
    }

    /// `_prefix_facts(facts, prefix)`: every file spelled from the
    /// repository's root, for an anchor `prefix` below it. A sibling
    /// module's declaration is spelled from the anchor (`../core/core.go`).
    pub fn prefixed(self, prefix: &str) -> Facts {
        if prefix.is_empty() {
            return self;
        }
        let rel = |path: &str| normalized(&format!("{prefix}/{path}"));
        let key = |site: &SiteKey| SiteKey {
            file: rel(&site.file),
            ..site.clone()
        };
        let position = |at: &Position| Position {
            file: rel(&at.file),
            ..at.clone()
        };
        let pair = |pair: &Pair| Pair {
            implementer: position(&pair.implementer),
            interface: position(&pair.interface),
        };
        Facts {
            call_sites: self
                .call_sites
                .iter()
                .map(|(site, callee)| {
                    let callee = Callee {
                        file: rel(&callee.file),
                        ..callee.clone()
                    };
                    (key(site), callee)
                })
                .collect(),
            external_sites: self.external_sites.iter().map(key).collect(),
            implements: self.implements.iter().map(pair).collect(),
            refuted: self.refuted.iter().map(pair).collect(),
            degraded_modules: self.degraded_modules,
            analysed_modules: self.analysed_modules,
            checked_files: self.checked_files.iter().map(|path| rel(path)).collect(),
            compared_types: self.compared_types.iter().map(position).collect(),
        }
    }

    /// One anchor's facts merged in, as `run_go_frontend` merges them: a
    /// later call site replaces an earlier one, pairs are appended.
    pub fn merge(&mut self, other: Facts) {
        self.call_sites.extend(other.call_sites);
        self.external_sites.extend(other.external_sites);
        self.implements.extend(other.implements);
        self.checked_files.extend(other.checked_files);
        self.compared_types.extend(other.compared_types);
        self.refuted.extend(other.refuted);
    }
}

/// `posixpath.normpath` of a relative path.
fn normalized(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split(SEPARATOR) {
        match part {
            "" | CURRENT => {}
            PARENT if parts.last().is_some_and(|last| *last != PARENT) => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    if parts.is_empty() {
        return CURRENT.to_owned();
    }
    parts.join("/")
}

/// Each in-repo module path and the resolved folders that hold it
/// (`_in_repo_modules`).
pub type InRepoModules = HashMap<String, HashSet<PathBuf>>;

/// Why an answer was refused: Python's handlers caught an exception.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refused;

type Read<T> = Result<T, Refused>;

/// What `_run_tool_once` makes of the raw output of a run that exited 0:
/// a failed run, warned of, where either stream is not UTF-8, else
/// `read` of it as `subprocess` decodes it.
pub fn read_output(
    stdout: &[u8],
    stderr: &[u8],
    in_repo: &InRepoModules,
    events: &mut Events,
) -> Option<Facts> {
    let (Some(stdout), Some(stderr)) = (strict_text(stdout), strict_text(stderr)) else {
        events.warn(events::RUN_NOT_UTF8, Vec::new());
        return None;
    };
    read(&stdout, &stderr, in_repo, events)
}

/// `_parse_payload(stdout, stderr, in_repo_modules)`: the facts, or `None`
/// once the refusal's error is logged; an answer that proves nothing while
/// the helper wrote diagnostics is warned of.
pub fn read(
    stdout: &str,
    stderr: &str,
    in_repo: &InRepoModules,
    events: &mut Events,
) -> Option<Facts> {
    let Ok(facts) = facts(stdout, in_repo) else {
        refuse(stdout, stderr, events);
        return None;
    };
    let diagnostics = strip(stderr);
    if facts.says_nothing() && !diagnostics.is_empty() {
        events.warn(events::NO_FACTS, vec![("stderr", text(diagnostics))]);
    }
    Some(facts)
}

fn refuse(stdout: &str, stderr: &str, events: &mut Events) {
    events.error(
        events::PARSE_FAILED,
        vec![("stdout", text(stdout)), ("stderr", text(stderr))],
    );
}

/// The line of `stdout` that holds the answer: its last non-blank one, as
/// `str.splitlines` and `str.strip` find it.
pub fn answer_line(stdout: &str) -> Option<&str> {
    splitlines(stdout)
        .filter(|line| !strip(line).is_empty())
        .last()
}

/// The facts the answer line of `stdout` holds.
pub fn facts(stdout: &str, in_repo: &InRepoModules) -> Read<Facts> {
    let line = answer_line(stdout).ok_or(Refused)?;
    let payload = document(line).map_err(|_| Refused)?;
    let Node::Object(members) = &payload else {
        return Err(Refused);
    };
    let section = |name: &str| items(member(members, name));
    let mut facts = Facts::default();
    for site in section(CALLS)? {
        let (key, callee) = call(object(site)?)?;
        facts.call_sites.insert(key, callee);
    }
    for site in section(EXTERNALS)? {
        let site = object(site)?;
        if in_repo_module(member(site, MODULE), member(site, DIR), in_repo)? {
            // The declaration a sibling module holds, where the helper
            // names it.
            if names_target(site) {
                let (key, callee) = call(site)?;
                facts.call_sites.insert(key, callee);
            }
            continue;
        }
        facts.external_sites.insert(SiteKey {
            file: string(get(site, FILE)?)?,
            line: int(get(site, LINE)?)?,
            col: int(get(site, COL)?)?,
            name: string(get(site, NAME)?)?,
        });
    }
    facts.implements = pairs(section(IMPLEMENTS)?, in_repo)?;
    for path in section(CHECKED)? {
        facts.checked_files.insert(match path {
            Item::Node(node) => string(node)?,
            Item::Text(text) => text,
        });
    }
    for fact in section(COMPARED)? {
        let fact = object(fact)?;
        facts.compared_types.insert(Position {
            file: string(get(fact, FILE)?)?,
            line: int(get(fact, LINE)?)?,
            col: int(get(fact, COL)?)?,
        });
    }
    facts.refuted = pairs(section(REFUTED)?, in_repo)?;
    Ok(facts)
}

/// `_parse_pairs`: a section's pairs, without those a module outside the
/// repository declares one side of.
fn pairs(section: Vec<Item<'_>>, in_repo: &InRepoModules) -> Read<Vec<Pair>> {
    let mut found = Vec::new();
    for pair in section {
        let pair = object(pair)?;
        if outside(pair, MODULE, DIR, in_repo)?
            || outside(pair, INTERFACE_MODULE, INTERFACE_DIR, in_repo)?
        {
            continue;
        }
        found.push(Pair {
            implementer: Position {
                file: string(get(pair, FILE)?)?,
                line: int(get(pair, LINE)?)?,
                col: int(get(pair, COL)?)?,
            },
            interface: Position {
                file: string(get(pair, INTERFACE_FILE)?)?,
                line: int(get(pair, INTERFACE_LINE)?)?,
                col: int(get(pair, INTERFACE_COL)?)?,
            },
        });
    }
    Ok(found)
}

/// A call site and the declaration it names.
fn call(site: &[(Text, Node)]) -> Read<(SiteKey, Callee)> {
    let name = string(get(site, NAME)?)?;
    let key = SiteKey {
        file: string(get(site, FILE)?)?,
        line: int(get(site, LINE)?)?,
        col: int(get(site, COL)?)?,
        name: name.clone(),
    };
    let callee = Callee {
        name,
        file: string(get(site, TARGET_FILE)?)?,
        line: int(get(site, TARGET_LINE)?)?,
        col: int(get(site, TARGET_COL)?)?,
    };
    Ok((key, callee))
}

/// Whether an external site names its callee's file.
fn names_target(site: &[(Text, Node)]) -> bool {
    match member(site, TARGET_FILE) {
        None | Some(Node::Null) => false,
        Some(Node::Str(Some(file))) => !file.is_empty(),
        Some(_) => true,
    }
}

/// Whether one side of a pair is declared by a module, named under `module`
/// and `dir`, that is not the repository's. The analysed module's own types
/// name none.
fn outside(
    pair: &[(Text, Node)],
    module: &str,
    dir: &str,
    in_repo: &InRepoModules,
) -> Read<bool> {
    match member(pair, module) {
        None | Some(Node::Null) => Ok(false),
        named => Ok(!in_repo_module(named, member(pair, dir), in_repo)?),
    }
}

/// `members[name]` as a `dict` holds it: the last value of that name.
fn member<'a>(members: &'a [(Text, Node)], name: &str) -> Option<&'a Node> {
    members
        .iter()
        .rev()
        .find(|(key, _)| key.as_deref() == Some(name))
        .map(|(_, value)| value)
}

/// `entry[name]`: a `KeyError` without it.
fn get<'a>(members: &'a [(Text, Node)], name: &str) -> Read<&'a Node> {
    member(members, name).ok_or(Refused)
}

/// One item a section iterates: a value of a list, or a str made from a
/// `dict`'s key or a str's character.
enum Item<'a> {
    Node(&'a Node),
    Text(String),
}

/// An entry looked up by name: only a `dict` can be.
fn object(item: Item<'_>) -> Read<&[(Text, Node)]> {
    match item {
        Item::Node(Node::Object(members)) => Ok(members),
        _ => Err(Refused),
    }
}

/// What `for item in payload.get(name, [])` iterates: nothing without the
/// section, a list's items, a `dict`'s distinct keys in their first places,
/// a str's characters; any other value is no iterable.
fn items(section: Option<&Node>) -> Read<Vec<Item<'_>>> {
    match section {
        None => Ok(Vec::new()),
        Some(Node::Array(items)) => Ok(items.iter().map(Item::Node).collect()),
        Some(Node::Object(members)) => {
            let mut seen: HashSet<&Text> = HashSet::new();
            members
                .iter()
                .filter(|(key, _)| seen.insert(key))
                .map(|(key, _)| key.clone().map(Item::Text).ok_or(Refused))
                .collect()
        }
        Some(Node::Str(Some(text))) => {
            Ok(text.chars().map(|c| Item::Text(c.to_string())).collect())
        }
        Some(_) => Err(Refused),
    }
}

/// A str value, as the facts hold it.
fn string(node: &Node) -> Read<String> {
    match node {
        Node::Str(Some(text)) => Ok(text.clone()),
        _ => Err(Refused),
    }
}

/// `int(value)`: an int as it is, a bool as 0 or 1, a float truncated, a
/// str as `int()` reads one; refused where `int()` raises.
pub fn int(node: &Node) -> Read<i64> {
    match node {
        Node::Bool(value) => Ok(i64::from(*value)),
        Node::Int(token) => token.parse().map_err(|_| Refused),
        Node::Float(value) => {
            let truncated = value.trunc();
            // 2**63, which no `i64` holds and every float past it is.
            const LIMIT: f64 = 9_223_372_036_854_775_808.0;
            if truncated.is_nan() || !(-LIMIT..LIMIT).contains(&truncated) {
                return Err(Refused);
            }
            Ok(truncated as i64)
        }
        Node::Str(Some(text)) => int_of_str(text).ok_or(Refused),
        _ => Err(Refused),
    }
}

/// `_in_repo(module, directory, in_repo_modules)`: whether `module` is one
/// of the repository's own, loaded from its folder here (#2809).
fn in_repo_module(
    module: Option<&Node>,
    dir: Option<&Node>,
    in_repo: &InRepoModules,
) -> Read<bool> {
    let Some(Node::Str(Some(module))) = module else {
        return Ok(false);
    };
    let Some(folders) = in_repo.get(module) else {
        return Ok(false);
    };
    match dir {
        // A payload that names no folder goes by the module alone.
        None | Some(Node::Null) => Ok(true),
        Some(Node::Str(Some(dir))) => {
            // `Path.resolve()` raises `ValueError` on a NUL.
            if dir.contains(NUL) {
                return Err(Refused);
            }
            Ok(folders.contains(&resolve(Path::new(dir))))
        }
        // A str holding a lone surrogate, which Python resolves.
        Some(Node::Str(None)) => Err(Refused),
        Some(_) => Ok(false),
    }
}
