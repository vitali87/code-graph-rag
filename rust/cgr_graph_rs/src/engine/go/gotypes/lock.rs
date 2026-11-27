//! The helper's build lock, a port of `codebase_rag/parsers/build_lock.py`:
//! an OS lock on `.build-lock` in the cache, `flock` on POSIX and a locked
//! range on Windows, which the kernel drops however its holder dies. It is
//! the same lock Python takes (`flock` there too, and `msvcrt.locking`'s
//! first byte, which a whole-file `LockFileEx` covers), so a Python cgr and
//! a Rust one sharing a `CGR_HOME` never build at once. A folder of that
//! name is the lock of cgr before #1227, cleared once its holder is gone.

use std::fs::{self, File, OpenOptions};
use std::path::Path;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::pypath::mkdir_parents;
use super::pytext::{int_of_str, path_error_text};
use crate::engine::go::read_head;
use crate::engine::state::python_mtime;

/// A folder lock older than this outlived any build (`_LEGACY_STALE_SECONDS`).
const LEGACY_STALE_SECONDS: f64 = 600.0;
/// The file a folder lock's holder wrote its process id to.
const LEGACY_PID_FILE: &str = "pid";
/// More than a pid file holds.
const PID_FILE_BYTES: usize = 4096;

/// A held lock: the open file the OS lock is on. Dropping it closes the
/// file, which releases the lock.
pub struct Held(#[allow(dead_code)] File);

/// What an `OSError` raised in the cache-and-build step prints, which
/// `_build_tool` warns of (#3792).
pub type Raised = String;

/// `acquire_build_lock(lock, fresh, tries, poll)`: the lock, polled for up
/// to `tries` times `poll` apart; `None` once `fresh` says another build
/// produced the artifact meanwhile, once the tries run out, or when the
/// file cannot be opened at all. An error `fresh` raises ends the wait.
pub fn acquire(
    lock: &Path,
    fresh: &dyn Fn() -> Result<bool, Raised>,
    tries: usize,
    poll: Duration,
) -> Result<Option<Held>, Raised> {
    let mut file: Option<File> = None;
    for _ in 0..tries {
        if file.is_none() {
            clear_stale_legacy_lock_dir(lock);
            file = open(lock);
        }
        if let Some(open) = &file {
            if open.try_lock().is_ok() {
                return Ok(file.map(Held));
            }
        }
        thread::sleep(poll);
        if fresh()? {
            return Ok(None);
        }
    }
    Ok(None)
}

/// `os.open(lock, O_RDWR | O_CREAT, 0o644)`, or `None` where it fails.
fn open(lock: &Path) -> Option<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o644);
    }
    options.open(lock).ok()
}

/// What the holder of a folder lock is known to be; off POSIX only
/// `Unknown`.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum Holder {
    Alive,
    Dead,
    Unknown,
}

/// The process id a folder lock records, if it names one process.
fn legacy_holder_pid(lock: &Path) -> Option<i64> {
    let head = read_head(&lock.join(LEGACY_PID_FILE), PID_FILE_BYTES)?;
    let pid = int_of_str(std::str::from_utf8(&head).ok()?)?;
    // 0 is the caller's own group and a negative id a group, so neither
    // names a holder.
    (pid > 0).then_some(pid)
}

fn legacy_holder(lock: &Path) -> Holder {
    let Some(pid) = legacy_holder_pid(lock) else {
        return Holder::Unknown;
    };
    holder_of(pid)
}

/// `os.kill(pid, 0)`: gone is dead, any other answer alive; a pid no
/// `pid_t` holds is unknown, as Python's `OverflowError` leaves it.
#[cfg(unix)]
fn holder_of(pid: i64) -> Holder {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return Holder::Unknown;
    };
    // SAFETY: signal 0 sends nothing; it only asks whether `pid` exists.
    if unsafe { libc::kill(pid, 0) } == 0 {
        return Holder::Alive;
    }
    if std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
        Holder::Dead
    } else {
        Holder::Alive
    }
}

/// Off POSIX no holder is known.
#[cfg(not(unix))]
fn holder_of(_pid: i64) -> Holder {
    Holder::Unknown
}

fn legacy_dir_expired(lock: &Path) -> bool {
    let Ok(metadata) = fs::metadata(lock) else {
        return false;
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64());
    now - python_mtime(&metadata) > LEGACY_STALE_SECONDS
}

/// A folder lock removed once its holder is provably dead, or it outlived
/// any build when no holder is known; otherwise left for the poll to wait
/// out, as it may be a live old cgr's.
fn clear_stale_legacy_lock_dir(lock: &Path) {
    if !lock.is_dir() {
        return;
    }
    match legacy_holder(lock) {
        Holder::Alive => return,
        Holder::Unknown if !legacy_dir_expired(lock) => return,
        _ => {}
    }
    let pid = lock.join(LEGACY_PID_FILE);
    if fs::remove_file(&pid).is_err() && fs::symlink_metadata(&pid).is_ok() {
        return;
    }
    let _ = fs::remove_dir(lock);
}

/// `build_cached_artifact(cache, artifact, fresh, compile, lock_name, tries,
/// poll)`: whether the artifact is fresh afterwards, built at most once
/// across every cgr sharing `cache`; `Err` for an error the cache's folder,
/// `fresh` or `compile` raised.
pub fn build_cached_artifact(
    cache: &Path,
    lock_name: &str,
    fresh: &dyn Fn() -> Result<bool, Raised>,
    compile: &mut dyn FnMut() -> Result<bool, Raised>,
    tries: usize,
    poll: Duration,
) -> Result<bool, Raised> {
    if fresh()? {
        return Ok(true);
    }
    mkdir_parents(cache).map_err(|(error, path)| path_error_text(&error, &path))?;
    let Some(held) = acquire(&cache.join(lock_name), fresh, tries, poll)? else {
        return fresh();
    };
    let built = fresh()? || compile()?;
    drop(held);
    Ok(built && fresh()?)
}
