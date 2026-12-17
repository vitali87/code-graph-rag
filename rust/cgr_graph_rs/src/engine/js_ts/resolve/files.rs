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

use super::paths::from_root;
use crate::engine::md5_bytes;

/// One folder's names, as `Path.iterdir()` lists them.
pub type Names = Arc<HashSet<String>>;

pub struct Files {
    root: PathBuf,
    regular: Mutex<HashMap<PathBuf, bool>>,
    folders: Mutex<HashMap<PathBuf, bool>>,
    listings: Mutex<HashMap<PathBuf, Option<Names>>>,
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
        Files {
            root: root.to_path_buf(),
            regular: Mutex::default(),
            folders: Mutex::default(),
            listings: Mutex::default(),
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
    /// at `path` (`jsonc::read_text`), the bytes read recorded by the path
    /// from the root; None where Python's read raises.
    pub fn read_text(&self, path: &Path) -> Option<String> {
        let bytes = fs::read(path).ok();
        if let Some(key) = from_root(path, &self.root) {
            self.reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, bytes.as_deref().map(md5_bytes));
        }
        super::jsonc::read_text(&bytes?)
    }

    /// Each manifest and tsconfig read, by its path from the root, with the
    /// md5 of the bytes read, None where it could not be read; in path
    /// order.
    pub fn reads(&self) -> Vec<(String, Option<String>)> {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(path, digest)| (path.clone(), digest.clone()))
            .collect()
    }
}
