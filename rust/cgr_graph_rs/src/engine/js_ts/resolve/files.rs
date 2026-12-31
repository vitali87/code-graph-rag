//! What module resolution asks of the file system, each answer kept for the
//! run as the disk does not change under one resolution, and each manifest
//! and tsconfig it reads, with the md5 of the bytes it read: a file edited
//! between the run's walk and this read is one whose rules the walk did not
//! see, and the run's JS/TS files are read again
//! (`GraphUpdater._check_js_ts_resolution_reads`).
//!
//! A file is a regular file as `os.path.isfile` says, a link followed and a
//! path that cannot be read absent, and a folder as `os.path.isdir` says.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use super::chains::is_absent;
use super::paths::from_root;
use crate::engine::checkout_read::{read_checkout_bytes, CheckoutReadError};
use crate::engine::md5_bytes;
use crate::engine::state::UNREADABLE;

/// One folder's names, as `Path.iterdir()` lists them.
pub type Names = Arc<HashSet<String>>;

/// What a read of a file came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Read {
    /// Its bytes, by their md5, the digest the hash cache records of them.
    Held(String),
    /// Nothing is there.
    Absent,
    /// It is there and its bytes cannot be read: an answer about this moment,
    /// not about what the file says.
    Unreadable,
}

impl Read {
    /// The bytes' md5, empty for no file, `UNREADABLE` for one there but
    /// unreadable.
    pub fn digest(&self) -> &str {
        match self {
            Read::Held(digest) => digest,
            Read::Absent => "",
            Read::Unreadable => UNREADABLE,
        }
    }
}

pub struct Files {
    root: PathBuf,
    real_root: PathBuf,
    regular: Mutex<HashMap<PathBuf, bool>>,
    folders: Mutex<HashMap<PathBuf, bool>>,
    listings: Mutex<HashMap<PathBuf, Option<Names>>>,
    texts: Mutex<HashMap<PathBuf, (Read, Option<String>)>>,
    reads: Mutex<BTreeMap<String, Option<String>>>,
}

/// `map[key]`, made by `make` the first time it is asked for.
fn cached<K, V, F>(map: &Mutex<HashMap<K, V>>, key: &K, make: F) -> V
where
    K: std::hash::Hash + Eq + Clone,
    V: Clone,
    F: FnOnce() -> V,
{
    if let Some(found) = map.lock().unwrap_or_else(PoisonError::into_inner).get(key) {
        return found.clone();
    }
    let made = make();
    map.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key.clone(), made.clone());
    made
}

impl Files {
    pub fn new(root: &Path) -> Files {
        let real_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        Files {
            root: root.to_path_buf(),
            real_root,
            regular: Mutex::default(),
            folders: Mutex::default(),
            listings: Mutex::default(),
            texts: Mutex::default(),
            reads: Mutex::default(),
        }
    }

    /// The repository's root, as the run was given it.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `is_regular_file(path)`.
    pub fn is_regular_file(&self, path: &Path) -> bool {
        cached(&self.regular, &path.to_path_buf(), || {
            fs::metadata(path).is_ok_and(|found| found.is_file())
        })
    }

    /// Whether `path` is a regular file that resolves inside the root: a
    /// config a link takes out of the repository sets no rule
    /// (`_stays_inside`).
    pub fn is_file_inside(&self, path: &Path) -> bool {
        self.is_regular_file(path)
            && fs::canonicalize(path).is_ok_and(|real| real.starts_with(&self.real_root))
    }

    /// `os.path.isdir(path)`.
    pub fn is_dir(&self, path: &Path) -> bool {
        cached(&self.folders, &path.to_path_buf(), || {
            fs::metadata(path).is_ok_and(|found| found.is_dir())
        })
    }

    /// The names `folder` holds that are UTF-8, the only ones a name module
    /// resolution asks about can equal; None when it cannot be listed.
    pub fn names(&self, folder: &Path) -> Option<Names> {
        cached(&self.listings, &folder.to_path_buf(), || {
            let mut names = HashSet::new();
            for entry in fs::read_dir(folder).ok()? {
                if let Some(name) = entry.ok()?.file_name().to_str() {
                    names.insert(name.to_owned());
                }
            }
            Some(Arc::new(names))
        })
    }

    /// The text `Path.read_text(encoding="utf-8-sig")` gives for the file
    /// at `path` (`jsonc::read_text`), cached per resolved file so every
    /// consumer sees the same bytes and the bytes read are recorded under
    /// the resolved in-repository path (matching the walk's identity) without
    /// overwriting an earlier digest; None where Python's read raises.
    pub fn read_text(&self, path: &Path) -> Option<String> {
        self.read_config(path).1
    }

    /// `read_text`, with what the read came to.
    pub fn read_config(&self, path: &Path) -> (Read, Option<String>) {
        let canonical = fs::canonicalize(path).ok();
        let cache_key = canonical.as_deref().unwrap_or(path);
        if let Some(found) = self
            .texts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(cache_key)
        {
            return found.clone();
        }
        let (read, bytes) = self.read_recorded(path, canonical.as_deref());
        let text = bytes.and_then(|raw| super::jsonc::read_text(&raw));
        let mut texts = self.texts.lock().unwrap_or_else(PoisonError::into_inner);
        texts
            .entry(cache_key.to_path_buf())
            .or_insert((read, text))
            .clone()
    }

    /// The bytes of the file at `path`, recorded as `read_text` records what
    /// it reads: a config that is a script, not JSON.
    pub fn read_bytes(&self, path: &Path) -> Option<Vec<u8>> {
        self.read_recorded(path, fs::canonicalize(path).ok().as_deref())
            .1
    }

    fn read_recorded(&self, path: &Path, canonical: Option<&Path>) -> (Read, Option<Vec<u8>>) {
        let (read, bytes) = match read_checkout_bytes(&self.root, path, true, usize::MAX) {
            Ok(bytes) => (Read::Held(md5_bytes(&bytes)), Some(bytes)),
            Err(CheckoutReadError::NotFound | CheckoutReadError::Rejected) => (Read::Absent, None),
            Err(CheckoutReadError::Io(error)) if is_absent(&error) => (Read::Absent, None),
            Err(CheckoutReadError::Io(_) | CheckoutReadError::TooLarge) => (Read::Unreadable, None),
        };
        let digest = match &read {
            Read::Held(digest) => Some(digest.clone()),
            _ => None,
        };
        let record_key = canonical
            .and_then(|resolved| from_root(resolved, &self.real_root))
            .filter(|key| key != ".")
            .or_else(|| from_root(path, &self.root).filter(|key| key != "."));
        if let Some(key) = record_key {
            self.reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(key)
                .or_insert(digest);
        }
        (read, bytes)
    }

    /// Each manifest and config read, by its resolved in-repository path
    /// from the root, with the md5 of the bytes read, None where it could
    /// not be read; in path order.
    pub fn reads(&self) -> Vec<(String, Option<String>)> {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(path, digest)| (path.clone(), digest.clone()))
            .collect()
    }
}
