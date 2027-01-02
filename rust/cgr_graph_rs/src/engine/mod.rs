//! The Rust indexing engine's frame (docs/reports/PHASE2_FRAME.md).
//!
//! Phase 2 of the rewrite builds the frame in steps, behind the flag in
//! `codebase_rag/engine_frame.py`, which stays off until the last step. This
//! first part is the thread pool and the rule every later part keeps: work
//! runs on any thread, and results come back in the order of their inputs,
//! never in the order threads finish. So the output is the same for any
//! number of threads, which `tests` checks and
//! `codebase_rag/tests/test_engine_frame.py` checks again from Python.
//!
//! Its first job is the hash the sync's change detection records for each
//! file: the md5 of its raw bytes, as `_hash_file` in
//! `codebase_rag/graph_updater.py` computes it. `ignore` holds the rules the
//! walk leaves paths out by, a port of the Python walk's own, and reads the
//! ignore files; `discover` is the walk, which with the hashes gives the
//! run's file plan. `state` is change detection's file half: the state
//! folder, the hash cache and folder times, the in-sync check, and each
//! run's new, changed and deleted files. `structure` is the structure pass:
//! the Package and Folder rows, the map of each folder's package, and the
//! File rows, built as `rows` that Python's ingestor writes. `merge` folds
//! the files' summaries into the project's index in walk order, and so
//! plans which file claims each module's name. `lstat` reads an entry's own
//! type as Python reads it, which is what each of them calls a link.
//! `string_calls` reads the routine a declared dispatcher's string names, and
//! `callable_flow` follows the functions a run's code hands on to where they
//! are called.
//!
//! `read` is how every language's sources are read: from the disk, and to
//! the UTF-8 the grammars read.
//!
//! `go` is phase 3's Go engine (docs/reports/PHASE3_GO.md), built in steps
//! that nothing a user runs reaches until Go joins the Rust engine's
//! languages.

pub mod base_search;
pub mod callable_flow;
pub(crate) mod checkout_read;
pub mod cut_names;
pub mod discover;
pub mod generics;
pub mod go;
mod held_trees;
pub mod ignore;
pub mod io_callers;
pub mod js_ts;
mod lstat;
pub mod merge;
mod own_language;
pub mod py;
#[cfg(feature = "python")]
pub mod python;
pub mod read;
pub mod rows;
pub mod state;
pub mod string_calls;
pub mod structure;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use md5::{Digest, Md5};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

/// Bytes read at a time while hashing, so a large file is never held whole.
const READ_CHUNK: usize = 1 << 16;
/// Worker threads are named after the engine, for profiles and debuggers.
const THREAD_NAME: &str = "cgr-engine";
/// A batch of fewer items than this runs on the calling thread. Handing a
/// batch to the pool wakes its threads, which then spin a while before they
/// sleep again: for a small repository's few folders and files that costs
/// more than the batch itself, and the spinning takes the cores other work
/// runs on. Either way each item is the same work and the results keep
/// their order, so the output does not change.
const POOLED_FROM: usize = 16;

/// How many results `each_ordered`'s workers may be ahead of the thread that
/// takes them, for each worker.
const AHEAD: usize = 4;

/// The frame's thread pool, of its own: the engine never shares rayon's
/// global pool, so its size is exactly what the caller asked for.
pub struct Engine {
    pool: ThreadPool,
    /// `POOLED_FROM`, or 0 for an engine that pools every batch, which
    /// the tests and the JS/TS fuzz target hold the calling thread's results
    /// to.
    pooled_from: usize,
}

impl Engine {
    /// An engine on `threads` worker threads; 0 means one per available core.
    pub fn new(threads: usize) -> Result<Engine, ThreadPoolBuildError> {
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        };
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("{THREAD_NAME}-{i}"))
            .build()?;
        Ok(Engine {
            pool,
            pooled_from: POOLED_FROM,
        })
    }

    /// An engine that hands every batch to the pool, whatever its size, so
    /// a few files still take the path a repository's many do.
    pub fn always_pooled(threads: usize) -> Result<Engine, ThreadPoolBuildError> {
        Ok(Engine {
            pooled_from: 0,
            ..Engine::new(threads)?
        })
    }

    /// How many worker threads the engine runs.
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// `work` applied to every item on the pool, the results in the items'
    /// order whatever order the threads finish in; on the calling thread
    /// for a batch too small to share (`POOLED_FROM`).
    pub fn map_ordered<T, R, F>(&self, items: &[T], work: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(&T) -> R + Sync + Send,
    {
        if items.len() < self.pooled_from {
            return items.iter().map(work).collect();
        }
        self.pool.install(|| items.par_iter().map(work).collect())
    }

    /// `work` applied to every item on the pool, and each result given to
    /// `take` on the calling thread, in the items' order, as soon as those
    /// before it are: what a repository's files come to is never held at
    /// once, and what `take` does with one goes on beside the work on the
    /// next. The first error of `take` ends the work and is returned.
    pub fn each_ordered<T, R, E, F>(
        &self,
        items: &[T],
        work: F,
        mut take: impl FnMut(&T, R) -> Result<(), E>,
    ) -> Result<(), E>
    where
        T: Sync,
        R: Send,
        F: Fn(&T) -> R + Sync + Send,
    {
        if items.len() < self.pooled_from {
            return items.iter().try_for_each(|item| take(item, work(item)));
        }
        let next = AtomicUsize::new(0);
        let (made, results) = mpsc::sync_channel(self.threads() * AHEAD);
        std::thread::scope(|scope| {
            // The items are handed out one by one from the first, so that the
            // workers are never far ahead of the result that is due.
            let working = scope.spawn(|| {
                let made = made;
                self.pool.broadcast(|_| loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(at) else { break };
                    // Nobody takes them any more.
                    if made.send((at, work(item))).is_err() {
                        break;
                    }
                });
            });
            let mut early = BTreeMap::new();
            let mut due = items.iter().enumerate();
            let mut expected = due.next();
            for (at, result) in results {
                early.insert(at, result);
                while let Some((at, item)) = expected {
                    let Some(result) = early.remove(&at) else {
                        break;
                    };
                    take(item, result)?;
                    expected = due.next();
                }
            }
            // The workers are done, or one of them panicked.
            working
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            Ok(())
        })
    }

    /// `map_ordered` with a state each worker makes with `init` and lends to
    /// every item it takes, such as a parser: rayon's `map_init`, which may
    /// make more than one per worker but never lends one to two items at
    /// once. The results keep the items' order, and a batch too small to
    /// share runs on the calling thread with one state.
    pub fn map_init_ordered<T, S, R, I, F>(&self, items: &[T], init: I, work: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        I: Fn() -> S + Sync + Send,
        F: Fn(&mut S, &T) -> R + Sync + Send,
    {
        self.map_init_weighted(items, |_| 0, init, work)
    }

    /// A small sync can still have hundreds of functions to resolve.
    /// Cap the contribution of any one file because it cannot be split.
    /// Counting is lazy so a full index never pays for estimating the work.
    fn map_init_weighted<T, S, R, I, F>(
        &self,
        items: &[T],
        weight: impl Fn(&T) -> usize,
        init: I,
        work: F,
    ) -> Vec<R>
    where
        T: Sync,
        R: Send,
        I: Fn() -> S + Sync + Send,
        F: Fn(&mut S, &T) -> R + Sync + Send,
    {
        const MIN_DEFINITIONS: usize = 128;
        let heavy = || {
            items.len() > 1
                && self.threads() > 1
                && items
                    .iter()
                    .map(|item| weight(item).min(MIN_DEFINITIONS / 2))
                    .sum::<usize>()
                    >= MIN_DEFINITIONS
        };
        if items.len() < self.pooled_from && !heavy() {
            let mut state = init();
            return items.iter().map(|item| work(&mut state, item)).collect();
        }
        self.pool
            .install(|| items.par_iter().map_init(&init, &work).collect())
    }

    /// Whether `test` holds for every item, asked as `map_ordered` asks.
    pub fn all_of<T, F>(&self, items: &[T], test: F) -> bool
    where
        T: Sync,
        F: Fn(&T) -> bool + Sync + Send,
    {
        if items.len() < self.pooled_from {
            return items.iter().all(test);
        }
        self.pool.install(|| items.par_iter().all(test))
    }

    /// Each file's md5, as lowercase hex, over its raw bytes; `None` for a
    /// file that cannot be opened or read to its end.
    pub fn md5_files<P: AsRef<Path> + Sync>(&self, paths: &[P]) -> Vec<Option<String>> {
        self.map_ordered(paths, |path| md5_file(path.as_ref()))
    }

    /// Each file's md5, confined beneath `root` via `checkout_read`.
    pub fn md5_files_in_root<P: AsRef<Path> + Sync>(
        &self,
        root: &Path,
        paths: &[P],
        allow_in_root_symlinks: bool,
    ) -> Vec<Option<String>> {
        self.map_ordered(paths, |path| {
            md5_file_in_root(root, path.as_ref(), allow_in_root_symlinks)
        })
    }
}

/// `bytes`' md5 as lowercase hex, as `md5_file` gives a file's.
pub(crate) fn md5_bytes(bytes: &[u8]) -> String {
    hex(&Md5::digest(bytes))
}

fn md5_open_file(mut file: File) -> Option<String> {
    let mut hasher = Md5::new();
    let mut chunk = vec![0u8; READ_CHUNK];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => hasher.update(&chunk[..n]),
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(hex(&hasher.finalize()))
}

/// `path`'s md5 as lowercase hex, opened safely beneath `root`.
pub(crate) fn md5_file_in_root(
    root: &Path,
    path: &Path,
    allow_in_root_symlinks: bool,
) -> Option<String> {
    let file = checkout_read::open_checkout_file(root, path, allow_in_root_symlinks).ok()?;
    md5_open_file(file)
}

/// `path`'s md5 as lowercase hex, or `None` when it cannot be read whole.
pub fn md5_file(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    md5_open_file(file)
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}
