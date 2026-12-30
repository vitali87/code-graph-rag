//! The helper's build lock, a port of `codebase_rag/parsers/build_lock.py`:
//! an OS lock on `.build-lock` in the cache, `flock` on POSIX and a locked
//! range on Windows, which the kernel drops however its holder dies. It is
//! the same lock Python takes (`flock` there too, and `msvcrt.locking`'s
//! first byte, which a whole-file `LockFileEx` covers), so a Python cgr and
//! a Rust one sharing a `CGR_HOME` never build at once. A folder of that
//! name is the lock of cgr before #1227, cleared once its holder is gone.
//!
//! Only a lock another process holds is waited for, and a wait that runs out
//! is warned of. A lock that cannot be created (no permission, a read-only
//! file system, a folder on its path that is a file) stays that way for
//! every retry, so it is warned of at once and the build falls back (#3794).
//! A build that succeeded but left no fresh artifact is warned of too, since
//! neither it nor the lock has said why there is none (PR #3800 review).
//!
//! A wait that runs out, and a build that does, are told apart from every
//! other way there is no artifact: time running out says nothing of the
//! next run's, which reads again what this one could only link by name
//! (#1462).

use std::fs::{self, File, OpenOptions};
use std::path::Path;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::events::{self, text, Events, Field};
use super::pypath::mkdir_parents;
use super::pytext::{int_of_str, path_error_text};
use crate::engine::read::read_head;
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

/// How a wait for the lock ended (`LockWait`).
pub struct Waited {
    /// The lock, held, or `None`: another build produced the artifact
    /// meanwhile, or, after one warning, the lock cannot be created or the
    /// tries ran out.
    pub held: Option<Held>,
    /// Whether the tries ran out, another holder keeping the lock
    /// throughout: its build may well be done by the next run, where a lock
    /// that cannot be created stays so.
    pub timed_out: bool,
}

impl Waited {
    fn none() -> Waited {
        Waited {
            held: None,
            timed_out: false,
        }
    }
}

/// How a build ended (`compile_tool`'s answer), or what
/// `build_cached_artifact` found (`CachedArtifact`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Built {
    /// Built, or fresh.
    Yes,
    /// Not, for a reason the next run meets again.
    Failed,
    /// Not, as time ran out, the build's or the wait for its lock's, which
    /// says nothing of whether it builds: the next run tries again.
    TimedOut,
}

/// `wait_for_build_lock(lock, fresh, tries, poll)`: the lock, polled for up
/// to `tries` times `poll` apart; none once `fresh` says another build
/// produced the artifact meanwhile, and, after one warning, when the lock
/// cannot be created or the tries ran out. An error `fresh` raises ends the
/// wait.
pub fn acquire(
    lock: &Path,
    fresh: &dyn Fn() -> Result<bool, Raised>,
    tries: usize,
    poll: Duration,
    events: &mut Events,
) -> Result<Waited, Raised> {
    let mut file: Option<File> = None;
    for _ in 0..tries {
        if file.is_none() {
            clear_stale_legacy_lock_dir(lock);
            match open(lock) {
                Ok(opened) => file = opened,
                Err(error) => {
                    events.warn(events::BUILD_LOCK_UNUSABLE, vec![("error", text(error))]);
                    return Ok(Waited::none());
                }
            }
        }
        if let Some(open) = &file {
            if open.try_lock().is_ok() {
                return Ok(Waited {
                    held: file.map(Held),
                    timed_out: false,
                });
            }
        }
        thread::sleep(poll);
        if fresh()? {
            return Ok(Waited::none());
        }
    }
    events.warn(
        events::BUILD_LOCK_TIMED_OUT,
        vec![
            ("lock", Field::Path(lock.to_path_buf())),
            ("seconds", Field::Float(tries as f64 * poll.as_secs_f64())),
        ],
    );
    Ok(Waited {
        held: None,
        timed_out: true,
    })
}

/// `os.open(lock, O_RDWR | O_CREAT, 0o644)`.
fn open_once(lock: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o644);
    }
    options.open(lock)
}

/// `_open_lock_file(lock)`: the lock file, made with its folder when
/// missing, or `None` while a pre-#1227 lock folder holds the path; any
/// other error, as Python's `OSError` prints it, is the lock's that cannot
/// be created.
fn open(lock: &Path) -> Result<Option<File>, Raised> {
    if let Some(folder) = lock
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
    {
        mkdir_parents(folder).map_err(|(error, path)| path_error_text(&error, &path))?;
    }
    if let Ok(file) = open_once(lock) {
        return Ok(Some(file));
    }
    // A folder lock refuses the open only until its holder is gone.
    if lock.is_dir() {
        return Ok(None);
    }
    // Not a folder now, though it may have been one at the open, which its
    // holder has just removed: this open succeeds then, and gives the error
    // that holds for every retry otherwise.
    open_once(lock)
        .map(Some)
        .map_err(|error| path_error_text(&error, lock))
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
/// poll)`: whether `artifact` is fresh afterwards, built at most once
/// across every cgr sharing `cache`, and, after one warning, why it is not;
/// `Err` for an error `fresh` or `compile` raised. The lock makes the
/// cache's folder.
#[allow(clippy::too_many_arguments)]
pub fn build_cached_artifact(
    cache: &Path,
    artifact: &Path,
    lock_name: &str,
    fresh: &dyn Fn() -> Result<bool, Raised>,
    compile: &mut dyn FnMut(&mut Events) -> Result<Built, Raised>,
    tries: usize,
    poll: Duration,
    events: &mut Events,
) -> Result<Built, Raised> {
    if fresh()? {
        return Ok(Built::Yes);
    }
    let waited = acquire(&cache.join(lock_name), fresh, tries, poll, events)?;
    let Some(held) = waited.held else {
        return Ok(if fresh()? {
            Built::Yes
        } else if waited.timed_out {
            Built::TimedOut
        } else {
            Built::Failed
        });
    };
    let built = if fresh()? {
        Built::Yes
    } else {
        compile(events)?
    };
    drop(held);
    if built != Built::Yes {
        return Ok(built);
    }
    if fresh()? {
        return Ok(Built::Yes);
    }
    // The build reported success: one that wrote elsewhere, or clocks that
    // make what it wrote older than its sources.
    events.warn(
        events::BUILD_ARTIFACT_STALE,
        vec![("artifact", Field::Path(artifact.to_path_buf()))],
    );
    Ok(Built::Failed)
}
