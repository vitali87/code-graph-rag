//! What the repository's configs say through their `extends` chains, each
//! config read once.
//!
//! - **An entry** is followed only inside the root: a relative one as it is
//!   written, else with `.json` added, never one naming the root of the file
//!   system, holding a lone surrogate or a NUL; any other names a config of a
//!   package of the project's (`workspace::configs`) or nothing.
//! - **Options** are merged depth first, the last entry first: each option
//!   its config's own, else the first its bases give, replaced whole.
//! - **A branch ends** at a config on the way down to it met again in a
//!   place alike (`Place`): a true cycle, or a deeper spelling of it through
//!   a folder link back up. With `a` and `b` linking to `.`, `a/base.json`
//!   names itself as `a/a/base.json`, `a/b/a/base.json` and so on, doubling
//!   until the system refuses to follow more links.
//! - **A budget** holds every walk of one reading together, a visit for each
//!   entry followed and each package looked up. A config's own options are
//!   read all the same.
//! - **What a sync has to know** is kept beside the options: every file the
//!   chains name, there or not, the digest of the bytes read, what is there
//!   and could not be read, and whether part of a chain is unknown (`cut`).

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::files::{Files, Read};
use super::paths::{below, from_root, holds_surrogate, lexical, normpath, CURRENT, PARENT, SLASH};
use super::tsconfig::{
    self, own_options, DeclaredPaths, TSCONFIG_EXTENSION, TSCONFIG_FILENAMES, TS_EXTENDS_KEY,
};
use super::value::{get, is_full_object, text};
use super::workspace::{self, Package};
use crate::engine::state::json::Node;
use crate::engine::state::{resolve as real_path, UNREADABLE};

/// Where a config names the projects it references, each by its `path`.
const TS_REFERENCES_KEY: &str = "references";
const TS_REFERENCE_PATH_KEY: &str = "path";

/// The compiler options resolution reads of a config, each None where the
/// config leaves it to the ones it extends. Each is replaced whole, never
/// merged: a `paths` of the config's own, even an empty one, hides the
/// inherited table.
#[derive(Clone, Default)]
pub(super) struct Options {
    pub(super) base_url: Option<String>,
    pub(super) custom_conditions: Option<Rc<BTreeSet<String>>>,
    pub(super) paths: Option<Rc<DeclaredPaths>>,
}

impl Options {
    fn over(&self, base: &Options) -> Options {
        Options {
            base_url: self.base_url.clone().or_else(|| base.base_url.clone()),
            custom_conditions: self
                .custom_conditions
                .clone()
                .or_else(|| base.custom_conditions.clone()),
            paths: self.paths.clone().or_else(|| base.paths.clone()),
        }
    }
}

/// What a reading tells its user, for Python to log: about which file, and
/// of which content (its digest), so a version is told of once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Warning {
    /// It cannot be read, or is no JSON.
    Unparseable,
    /// Its chain is past the budget.
    Cut,
    /// Its chain both ends at a deeper spelling and climbs above the root.
    Unproven,
}

impl Warning {
    pub fn name(self) -> &'static str {
        match self {
            Warning::Unparseable => "unparseable",
            Warning::Cut => "cut",
            Warning::Unproven => "unproven",
        }
    }
}

/// A config file as one place in an `extends` chain: the file it resolves
/// to, and the folder it is written in and each one above that up to the
/// root, its own first, as each resolves. A relative entry climbs those
/// folders as written and then descends by name, so two places alike send
/// every entry to the same file, into a place alike again: the rest of the
/// chain is the same from either.
struct Place {
    identity: PathBuf,
    folders: Vec<PathBuf>,
}

/// The options a config and its `extends` graph give, whether the graph
/// holds a config there but unreadable, and whether one climbs above the root.
struct Chain {
    options: Options,
    has_unread: bool,
    climbed: bool,
}

/// A config whose bases are being walked, and what the counters held when it
/// was entered.
struct Frame {
    path: PathBuf,
    place: Rc<Place>,
    options: Options,
    unread_hits: usize,
    climbed_hits: usize,
    impure_events: usize,
    has_unread: bool,
    climbed: bool,
}

impl Frame {
    fn merge(&mut self, base: &Chain) {
        self.options = self.options.over(&base.options);
        self.has_unread |= base.has_unread;
        self.climbed |= base.climbed;
    }
}

/// A step of a walk: a base to read, or a config whose bases are all read.
enum Step {
    Visit(PathBuf),
    Leave,
}

/// One walk of an `extends` graph, from `cfg`. A branch ended at a deeper
/// spelling (`looped`) misses only what an entry that climbs above the root
/// from the shallower one, out of it or back in by its name, reaches from
/// the deeper: so such ends are sound while no entry read has `climbed` so.
struct Walk {
    cfg: PathBuf,
    visited: HashSet<PathBuf>,
    looped: bool,
    climbed: bool,
    frames: Vec<Frame>,
    above: HashMap<PathBuf, Vec<Rc<Place>>>,
    steps: Vec<Step>,
    climbed_hits: usize,
    /// How often the way down decided what was read, so no config on it has
    /// an answer that holds from elsewhere.
    impure_events: usize,
}

impl Walk {
    fn ends_at(&mut self, place: &Place) -> bool {
        let Some(deeper) = self
            .above
            .get(&place.identity)
            .into_iter()
            .flatten()
            .find(|upper| place.folders.starts_with(&upper.folders))
            .map(|upper| place.folders.len() > upper.folders.len())
        else {
            return false;
        };
        self.looped |= deeper;
        true
    }

    fn merge(&mut self, base: &Chain) {
        if let Some(frame) = self.frames.last_mut() {
            frame.merge(base);
        }
    }
}

/// What one reading of the configs learnt beside their options.
pub struct Learnt {
    /// Every file a chain names, and where each config read through a link
    /// resolves to, from the root, with the digest of its bytes: empty where
    /// there is no file, `UNREADABLE` where it cannot be read.
    pub extended: BTreeMap<String, String>,
    /// The digest of every config read, one that is there.
    pub observed: BTreeMap<String, String>,
    /// The configs there but unreadable, and those found whose chains reach one.
    pub unread: BTreeSet<String>,
    /// Whether the files the rest of some chain names are unknown.
    pub cut: bool,
    pub warnings: Vec<(Warning, PathBuf, String)>,
}

/// One reading of the configs, each file read once.
pub(super) struct Reader<'f> {
    files: &'f Files,
    real_root: PathBuf,
    budget: usize,
    visits: usize,
    cut: bool,
    given: Option<&'f [Package]>,
    found: OnceCell<Vec<Package>>,
    unread: BTreeSet<PathBuf>,
    unread_hits: usize,
    named: BTreeSet<String>,
    warnings: Vec<(Warning, PathBuf, String)>,
    /// Each file read, with the object it holds, in the order read.
    reads: HashMap<PathBuf, (Read, Option<Rc<Node>>)>,
    read_order: Vec<PathBuf>,
    probes: HashMap<PathBuf, Probe>,
    places: HashMap<PathBuf, Rc<Place>>,
    resolved: HashMap<PathBuf, Rc<Chain>>,
    /// The chains of bases that hold from wherever they are extended.
    summaries: HashMap<PathBuf, Rc<Chain>>,
    named_of: HashSet<PathBuf>,
    package_bases: HashMap<String, Vec<PathBuf>>,
}

/// Whether a path is a regular file inside the root, and whether the system
/// would not say.
#[derive(Clone, Copy)]
pub(super) struct Probe {
    pub(super) found: bool,
    pub(super) unreadable: bool,
}

impl<'f> Reader<'f> {
    /// A reading of `files` that follows `budget` entries at most; `packages`
    /// are the project's own, looked for when an entry names one if not given.
    pub(super) fn new(files: &'f Files, packages: Option<&'f [Package]>, budget: usize) -> Self {
        Reader {
            files,
            real_root: real_path(files.root()),
            budget,
            visits: 0,
            cut: false,
            given: packages,
            found: OnceCell::new(),
            unread: BTreeSet::new(),
            unread_hits: 0,
            named: BTreeSet::new(),
            warnings: Vec::new(),
            reads: HashMap::new(),
            read_order: Vec::new(),
            probes: HashMap::new(),
            places: HashMap::new(),
            resolved: HashMap::new(),
            summaries: HashMap::new(),
            named_of: HashSet::new(),
            package_bases: HashMap::new(),
        }
    }

    fn warn(&mut self, kind: Warning, path: &Path, digest: &str) {
        let told = (kind, path.to_path_buf(), digest.to_owned());
        if !self.warnings.contains(&told) {
            self.warnings.push(told);
        }
    }

    fn cut_at(&mut self, cfg: &Path) {
        self.cut = true;
        self.warn(Warning::Cut, cfg, "");
    }

    fn spent(&self) -> bool {
        self.visits >= self.budget
    }

    /// Whether `path` is a config a rule can be read from.
    pub(super) fn probe(&mut self, path: &Path) -> Probe {
        if let Some(known) = self.probes.get(path) {
            return *known;
        }
        let probe = match std::fs::metadata(path) {
            Ok(found) => Probe {
                found: found.is_file() && self.files.is_file_inside(path),
                unreadable: false,
            },
            Err(error) => Probe {
                found: false,
                unreadable: !is_absent(&error),
            },
        };
        self.probes.insert(path.to_path_buf(), probe);
        probe
    }

    fn place(&mut self, path: &Path) -> Rc<Place> {
        if let Some(known) = self.places.get(path) {
            return known.clone();
        }
        let root = self.files.root();
        let folders = path
            .ancestors()
            .skip(1)
            .take_while(|folder| folder.starts_with(root))
            .map(real_path)
            .collect();
        let place = Rc::new(Place {
            identity: real_path(path),
            folders,
        });
        self.places.insert(path.to_path_buf(), place.clone());
        place
    }

    /// `path` from the root as written and as the file it resolves to, each
    /// where it lies in the repository. A sync's walk passes links by, and a
    /// re-ingest names a file by where it resolves to, so an edit to a config
    /// reached through a link arrives under the second.
    fn keys(&self, path: &Path) -> impl Iterator<Item = String> {
        [
            from_root(path, self.files.root()),
            from_root(&real_path(path), &self.real_root),
        ]
        .into_iter()
        .flatten()
        .filter(|key| !key.is_empty())
    }

    /// The object the config at `path` holds, None for one that is no object
    /// or cannot be read. One there but unreadable this moment is remembered,
    /// and with it `found`, the config whose chain reached it, which a sync
    /// walks: a base it never walks (under `node_modules`, say) has no hash to
    /// mark for retry.
    pub(super) fn load(&mut self, path: &Path, found: &Path) -> Option<Rc<Node>> {
        if !self.reads.contains_key(path) {
            let (read, text) = self.files.read_config(path);
            let document = text.as_deref().and_then(super::jsonc::document);
            let absent = matches!(read, Read::Absent);
            if document.is_none() && !absent {
                self.warn(Warning::Unparseable, path, read.digest());
            }
            let data = document
                .filter(|data| matches!(data, Node::Object(_)))
                .map(Rc::new);
            self.keep(path, read, data);
        }
        let (read, data) = &self.reads[path];
        let data = data.clone();
        if matches!(read, Read::Unreadable) {
            self.note_unread(&[path, found]);
        }
        data
    }

    fn keep(&mut self, path: &Path, read: Read, data: Option<Rc<Node>>) {
        self.read_order.push(path.to_path_buf());
        self.reads.insert(path.to_path_buf(), (read, data));
    }

    fn note_unread(&mut self, paths: &[&Path]) {
        self.unread
            .extend(paths.iter().map(|path| path.to_path_buf()));
        self.unread_hits += 1;
    }

    /// The bytes of a config that is a script (Vite's), recorded as read;
    /// None without one that can be read.
    pub(super) fn script(&mut self, path: &Path) -> Option<Vec<u8>> {
        let probe = self.probe(path);
        let mut unreadable = probe.unreadable;
        if probe.found {
            match self.files.read_bytes(path) {
                Some(source) => {
                    let read = Read::Held(crate::engine::md5_bytes(&source));
                    self.keep(path, read, None);
                    return Some(source);
                }
                None => unreadable = true,
            }
        }
        if unreadable {
            self.unread.insert(path.to_path_buf());
        }
        None
    }

    /// For each `extends` entry of `cfg`, the last (most overriding) first,
    /// the paths TypeScript asks for in turn.
    fn candidates(&mut self, data: &Node, cfg: &Path) -> Vec<Vec<PathBuf>> {
        extends_entries(data)
            .into_iter()
            .rev()
            .map(|entry| {
                if entry.starts_with(CURRENT) {
                    self.written(entry, cfg)
                } else {
                    self.package_configs(entry, cfg)
                }
            })
            .collect()
    }

    /// What a relative entry names, as written and with `.json` added;
    /// nothing out of the root, or for the root, which has no file name.
    fn written(&self, entry: &str, cfg: &Path) -> Vec<PathBuf> {
        let root = self.files.root();
        let Some(written) = below(&cfg.parent().unwrap_or(root).join(entry), root) else {
            return Vec::new();
        };
        let Some(name) = written.file_name() else {
            return Vec::new();
        };
        let mut named = name.to_os_string();
        named.push(TSCONFIG_EXTENSION);
        let extended = written.with_file_name(named);
        vec![written, extended]
    }

    /// The configs `entry` can name in a package of the repository; none for
    /// one from outside it (`@tsconfig/node20`), which lives in node_modules
    /// and is never indexed. Each entry is looked up once and charges a
    /// visit, as a base does: a config can list any number, and each reads
    /// the `exports` of the package it names.
    fn package_configs(&mut self, entry: &str, cfg: &Path) -> Vec<PathBuf> {
        if let Some(known) = self.package_bases.get(entry) {
            return known.clone();
        }
        if self.spent() {
            self.cut_at(cfg);
            return Vec::new();
        }
        self.visits += 1;
        let files = self.files;
        let packages = self
            .given
            .unwrap_or_else(|| self.found.get_or_init(|| workspace::discover(files)));
        let bases = workspace::configs(packages, files, entry);
        self.package_bases.insert(entry.to_owned(), bases.clone());
        bases
    }

    /// The files inside the root `cfg` extends, its last entry first. One
    /// that cannot be looked at is recorded, itself and `found`, so a later
    /// sync asks again once it can be.
    fn bases(&mut self, data: &Node, cfg: &Path, found: &Path) -> Vec<PathBuf> {
        let mut bases = Vec::new();
        for candidates in self.candidates(data, cfg) {
            for candidate in candidates {
                let probe = self.probe(&candidate);
                if probe.unreadable {
                    self.note_unread(&[&candidate, found]);
                }
                if probe.found {
                    bases.push(candidate);
                }
                if probe.found || probe.unreadable {
                    break;
                }
            }
        }
        bases
    }

    /// Keep every file `path`'s entries can name.
    fn record_named(&mut self, path: &Path, data: &Node) {
        if !self.named_of.insert(path.to_path_buf()) {
            return;
        }
        for candidate in self.candidates(data, path).into_iter().flatten() {
            let keys: Vec<String> = self.keys(&candidate).collect();
            self.named.extend(keys);
        }
    }

    /// The configs a walk left unread are unknown once it has both ended a
    /// branch at a deeper spelling and read an entry that climbs above the
    /// root, as they are past the budget.
    fn note_unproven(&mut self, walk: &Walk) {
        if walk.looped && walk.climbed {
            self.cut = true;
            self.warn(Warning::Unproven, &walk.cfg, "");
        }
    }

    /// The options `cfg`'s chain gives, depth first across `extends`, the
    /// last entry first. A base whose answer holds from anywhere is kept, so
    /// configs sharing one walk it once, and every step, such a one too,
    /// charges a visit. `cfg` itself is read whatever is left of the budget.
    pub(super) fn options(&mut self, cfg: &Path) -> Options {
        self.resolve(cfg).options.clone()
    }

    fn resolve(&mut self, cfg: &Path) -> Rc<Chain> {
        if let Some(known) = self.resolved.get(cfg) {
            return known.clone();
        }
        let chain = Rc::new(self.walked(cfg));
        self.resolved.insert(cfg.to_path_buf(), chain.clone());
        chain
    }

    fn walked(&mut self, cfg: &Path) -> Chain {
        let Some(data) = self.load(cfg, cfg) else {
            return Chain {
                options: Options::default(),
                has_unread: false,
                climbed: false,
            };
        };
        let options = own_options(cfg, &data, self.files.root());
        self.record_named(cfg, &data);
        if self.spent() {
            if !extends_entries(&data).is_empty() {
                self.cut_at(cfg);
            }
            return Chain {
                options,
                has_unread: false,
                climbed: false,
            };
        }
        let climbed = climbs_above_root(&data, cfg, self.files.root());
        let place = self.place(cfg);
        let mut walk = Walk {
            cfg: cfg.to_path_buf(),
            visited: HashSet::from([cfg.to_path_buf()]),
            looped: false,
            climbed,
            frames: Vec::new(),
            above: HashMap::from([(place.identity.clone(), vec![place.clone()])]),
            steps: Vec::new(),
            climbed_hits: usize::from(climbed),
            impure_events: 0,
        };
        walk.frames.push(Frame {
            path: cfg.to_path_buf(),
            place,
            options,
            unread_hits: self.unread_hits,
            climbed_hits: walk.climbed_hits,
            impure_events: 0,
            has_unread: false,
            climbed: false,
        });
        let bases = self.bases(&data, cfg, cfg);
        walk.steps = bases.into_iter().rev().map(Step::Visit).collect();
        self.run(&mut walk);
        let root = walk.frames.swap_remove(0);
        Chain {
            options: root.options,
            has_unread: root.has_unread,
            climbed: root.climbed,
        }
    }

    fn run(&mut self, walk: &mut Walk) {
        while let Some(step) = walk.steps.pop() {
            let current = match step {
                Step::Leave => {
                    self.leave(walk);
                    continue;
                }
                Step::Visit(path) => path,
            };
            if walk.visited.contains(&current) {
                walk.impure_events += 1;
                continue;
            }
            if self.spent() {
                let cfg = walk.cfg.clone();
                self.cut_at(&cfg);
                break;
            }
            self.visits += 1;
            match self.summaries.get(&current).cloned() {
                Some(summary) => self.apply(walk, current, &summary),
                None => self.visit(walk, current),
            }
        }
        // Left by a budget that ran out: what was read stands.
        while walk.frames.len() > 1 {
            if let Some(child) = walk.frames.pop() {
                walk.merge(&Chain {
                    options: child.options,
                    has_unread: child.has_unread,
                    climbed: child.climbed,
                });
            }
        }
    }

    fn apply(&mut self, walk: &mut Walk, current: PathBuf, summary: &Chain) {
        walk.visited.insert(current);
        if summary.has_unread {
            let cfg = walk.cfg.clone();
            self.note_unread(&[&cfg]);
        }
        if summary.climbed {
            walk.climbed = true;
            walk.climbed_hits += 1;
            self.note_unproven(walk);
        }
        walk.merge(summary);
    }

    fn visit(&mut self, walk: &mut Walk, current: PathBuf) {
        let place = self.place(&current);
        if walk.ends_at(&place) {
            walk.impure_events += 1;
            self.note_unproven(walk);
            return;
        }
        walk.visited.insert(current.clone());
        let unread_hits = self.unread_hits;
        let climbed_hits = walk.climbed_hits;
        let impure_events = walk.impure_events;
        let Some(data) = self
            .load(&current, &walk.cfg)
            .filter(|data| is_full_object(data))
        else {
            return;
        };
        self.record_named(&current, &data);
        if climbs_above_root(&data, &current, self.files.root()) {
            walk.climbed = true;
            walk.climbed_hits += 1;
        }
        self.note_unproven(walk);
        let options = own_options(&current, &data, self.files.root());
        let bases = self.bases(&data, &current, &walk.cfg);
        if bases.is_empty() {
            let leaf = Rc::new(Chain {
                options,
                has_unread: self.unread_hits > unread_hits,
                climbed: walk.climbed_hits > climbed_hits,
            });
            walk.merge(&leaf);
            self.summaries.insert(current, leaf);
            return;
        }
        walk.above
            .entry(place.identity.clone())
            .or_default()
            .push(place.clone());
        walk.frames.push(Frame {
            path: current,
            place,
            options,
            unread_hits,
            climbed_hits,
            impure_events,
            has_unread: false,
            climbed: false,
        });
        walk.steps.push(Step::Leave);
        walk.steps.extend(bases.into_iter().rev().map(Step::Visit));
    }

    /// Every base of the last config entered is read: what they gave goes to
    /// the one that extends it, and is kept when the way down to it decided
    /// none of it.
    fn leave(&mut self, walk: &mut Walk) {
        let Some(frame) = walk.frames.pop() else {
            return;
        };
        if let Some(entries) = walk.above.get_mut(&frame.place.identity) {
            entries.pop();
        }
        let chain = Rc::new(Chain {
            has_unread: frame.has_unread || self.unread_hits > frame.unread_hits,
            climbed: frame.climbed || walk.climbed_hits > frame.climbed_hits,
            options: frame.options,
        });
        walk.merge(&chain);
        if walk.impure_events == frame.impure_events {
            self.summaries.insert(frame.path, chain);
        }
    }

    /// What this reading learnt, once every chain of `candidates`, all the
    /// configs the walk names, is read. A config that is a link is edited
    /// where it resolves to, a file no search by name finds. So is one whose
    /// file is missing: creating that file sets the rules it governs by.
    pub(super) fn learnt(mut self, candidates: &[PathBuf]) -> Learnt {
        let mut keys = BTreeSet::new();
        for candidate in candidates {
            let probe = self.probe(candidate);
            if probe.unreadable {
                self.unread.insert(candidate.clone());
            }
            let is_link = std::fs::symlink_metadata(candidate)
                .is_ok_and(|found| found.file_type().is_symlink());
            if probe.found || is_link {
                keys.extend(
                    self.keys(candidate)
                        .filter(|key| !tsconfig::is_found_by_name(key)),
                );
            }
            if probe.found && !tsconfig::is_vite_config(candidate) {
                self.resolve(candidate);
            }
        }
        keys.append(&mut self.named);
        let read: BTreeMap<String, String> = self
            .read_order
            .iter()
            .flat_map(|path| {
                let digest = self.reads[path].0.digest().to_owned();
                self.keys(path).map(move |key| (key, digest.clone()))
            })
            .collect();
        let extended = keys
            .into_iter()
            .map(|key| {
                let digest = read
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| self.unread_digest(&key));
                (key, digest)
            })
            .collect();
        let unread = self
            .unread
            .iter()
            .flat_map(|path| self.keys(path))
            .collect();
        Learnt {
            extended,
            observed: read
                .into_iter()
                .filter(|(_, digest)| !digest.is_empty())
                .collect(),
            unread,
            cut: self.cut,
            warnings: self.warnings,
        }
    }

    /// Of a file a chain names and the walk did not read: the spelling of an
    /// entry it passed by, or one past the budget.
    fn unread_digest(&mut self, key: &str) -> String {
        let path = self.files.root().join(key);
        let probe = self.probe(&path);
        if probe.unreadable {
            return UNREADABLE.to_owned();
        }
        if !probe.found {
            return String::new();
        }
        self.files.read_config(&path).0.digest().to_owned()
    }

    /// Every config TypeScript reads for `configs`: they themselves, the
    /// projects they reference, and what the chains of both name, a file
    /// there or not.
    pub(super) fn inputs(mut self, configs: Vec<PathBuf>) -> BTreeSet<PathBuf> {
        let mut pending = configs;
        let mut seen = BTreeSet::new();
        while let Some(cfg) = pending.pop() {
            if !seen.insert(cfg.clone()) {
                continue;
            }
            self.resolve(&cfg);
            let data = self.load(&cfg, &cfg);
            for referenced in data.map_or_else(Vec::new, |data| references(&data, &cfg)) {
                let Some(referenced) = below(&referenced, self.files.root()) else {
                    continue;
                };
                if self.probe(&referenced).found {
                    pending.push(referenced);
                }
            }
        }
        let root = self.files.root();
        seen.extend(self.named.iter().map(|key| root.join(key)));
        seen
    }
}

/// Whether a failed look at a path says nothing is there, as Python's
/// `FileNotFoundError` and `NotADirectoryError` do.
pub(super) fn is_absent(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

/// Whether the system can be asked for a file of this name at all.
fn names_a_path(entry: &str) -> bool {
    !holds_surrogate(entry) && !entry.contains('\0')
}

/// The `extends` entries of a config that can name a file, in its order.
fn extends_entries(data: &Node) -> Vec<&str> {
    let entries: Vec<&Node> = match get(data, TS_EXTENDS_KEY) {
        Some(Node::Array(entries)) => entries.iter().collect(),
        Some(entry) => vec![entry],
        None => Vec::new(),
    };
    entries
        .into_iter()
        .filter_map(text)
        .filter(|entry| !entry.is_empty() && names_a_path(entry))
        .collect()
}

/// Whether a relative entry of `cfg` climbs more folders than lie between
/// the folder it is written in and the root.
fn climbs_above_root(data: &Node, cfg: &Path, root: &Path) -> bool {
    let depth = cfg
        .parent()
        .and_then(|folder| folder.strip_prefix(root).ok())
        .map_or(0, |below| below.components().count());
    extends_entries(data)
        .into_iter()
        .filter(|entry| entry.starts_with(CURRENT))
        .any(|entry| {
            normpath(entry)
                .split(SLASH)
                .take_while(|part| *part == PARENT)
                .count()
                > depth
        })
}

/// The configs of the projects `cfg` references; a folder stands for the
/// config in it.
fn references(data: &Node, cfg: &Path) -> Vec<PathBuf> {
    let Some(Node::Array(references)) = get(data, TS_REFERENCES_KEY) else {
        return Vec::new();
    };
    let folder = cfg.parent().unwrap_or(cfg);
    references
        .iter()
        .filter_map(|reference| get(reference, TS_REFERENCE_PATH_KEY).and_then(text))
        .filter(|name| names_a_path(name))
        .map(|name| {
            let path = lexical(&folder.join(name));
            let is_file = path
                .extension()
                .is_some_and(|found| found == &TSCONFIG_EXTENSION[1..]);
            if is_file {
                path
            } else {
                path.join(TSCONFIG_FILENAMES[0])
            }
        })
        .collect()
}
