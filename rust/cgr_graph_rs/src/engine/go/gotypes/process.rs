//! A child process as `subprocess.run(..., capture_output=True,
//! timeout=...)` runs it: its output read on two threads, so a full pipe
//! never stalls it, until both pipes close and it exits, and killed at its
//! deadline. A child killed there is waited for, not the pipes: a process
//! it started may hold them open, which is what Python waits for on POSIX.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io::{self, Read};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

/// How often to look whether the child has exited once its output is read.
const EXIT_POLL: Duration = Duration::from_millis(2);
/// Retry budget for Unix `ETXTBSY` ("Text file busy"): in a multithreaded
/// process, a sibling thread's `fork()` while a new executable is open for
/// writing inherits that descriptor until the child calls `execve()`.
#[cfg(unix)]
const ETXTBSY_RETRIES: usize = 100;
#[cfg(unix)]
const ETXTBSY_RETRY_SLEEP: Duration = Duration::from_millis(5);

/// The environment a child runs with, whole: `subprocess` is handed
/// `{**os.environ, ...}`, never the caller's environment plus changes.
#[derive(Debug, Clone, Default)]
pub struct Env(BTreeMap<OsString, OsString>);

impl Env {
    /// This process's environment, as `os.environ` holds it.
    pub fn inherited() -> Env {
        Env(std::env::vars_os().collect())
    }

    pub fn set(&mut self, name: &str, value: impl Into<OsString>) {
        self.remove(name);
        self.0.insert(OsString::from(name), value.into());
    }

    /// `name` taken out, as `os.environ`'s keys match it: exactly, and on
    /// Windows whatever its case.
    pub fn remove(&mut self, name: &str) {
        self.0.retain(|key, _| !same_name(key, name));
    }

    pub fn get(&self, name: &str) -> Option<&OsStr> {
        self.0
            .iter()
            .find(|(key, _)| same_name(key, name))
            .map(|(_, value)| value.as_os_str())
    }

    /// Each variable, as `dict.items()` gives them.
    pub fn iter(&self) -> impl Iterator<Item = (&OsStr, &OsStr)> {
        self.0
            .iter()
            .map(|(name, value)| (name.as_os_str(), value.as_os_str()))
    }
}

fn same_name(key: &OsStr, name: &str) -> bool {
    if cfg!(windows) {
        key.to_str()
            .is_some_and(|key| key.eq_ignore_ascii_case(name))
    } else {
        key == name
    }
}

/// How a child ended.
#[derive(Debug)]
pub enum Finished {
    /// It exited, with Python's `returncode` (minus the signal that ended
    /// it, on POSIX) and everything it wrote.
    Exited {
        code: i64,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    /// Still running, or its output still open, at the deadline.
    TimedOut,
    /// It could not be started.
    NotStarted(io::Error),
}

#[cfg(unix)]
fn is_etxtbsy(error: &io::Error) -> bool {
    error.raw_os_error() == Some(libc::ETXTBSY)
}

#[cfg(unix)]
fn retry_sleep(deadline: Option<Instant>) -> Option<Duration> {
    match deadline {
        Some(deadline) => {
            let remaining = deadline.checked_duration_since(Instant::now())?;
            if remaining.is_zero() {
                return None;
            }
            Some(remaining.min(ETXTBSY_RETRY_SLEEP))
        }
        None => Some(ETXTBSY_RETRY_SLEEP),
    }
}

/// How a file the macOS kernel runs begins: a script's `#!`, or a program's
/// magic number, for one architecture (32 and 64 bits) or for several.
#[cfg(any(target_os = "macos", all(unix, test)))]
const PROGRAM_HEADS: [&[u8]; 5] = [
    b"#!",
    &[0xce, 0xfa, 0xed, 0xfe],
    &[0xcf, 0xfa, 0xed, 0xfe],
    &[0xca, 0xfe, 0xba, 0xbe],
    &[0xca, 0xfe, 0xba, 0xbf],
];
#[cfg(any(target_os = "macos", all(unix, test)))]
const LONGEST_HEAD: u64 = 4;

/// The error `execve` gives for a file that is no program. `Command` starts
/// a child with `posix_spawnp`, and the one of macOS hands such a file to
/// `/bin/sh` instead, where a broken `go` would look like a failed build and
/// be remembered as one. `subprocess` gives the error on every system
/// (#3792). A file that cannot be read is left to the kernel.
#[cfg(any(target_os = "macos", all(unix, test)))]
pub(super) fn refuse_no_program(program: &Path) -> io::Result<()> {
    let mut head = Vec::new();
    let read = std::fs::File::open(program)
        .and_then(|file| file.take(LONGEST_HEAD).read_to_end(&mut head));
    if read.is_err() || PROGRAM_HEADS.iter().any(|known| head.starts_with(known)) {
        return Ok(());
    }
    Err(io::Error::from_raw_os_error(libc::ENOEXEC))
}

/// Spawns `command`, retrying transient Unix `ETXTBSY` errors until a sibling
/// thread's forked child closes the inherited writable descriptor on `exec`.
fn spawn_command(command: &mut Command, deadline: Option<Instant>) -> io::Result<Child> {
    #[cfg(target_os = "macos")]
    refuse_no_program(Path::new(command.get_program()))?;
    #[cfg(unix)]
    {
        for _ in 0..ETXTBSY_RETRIES {
            match command.spawn() {
                Ok(child) => return Ok(child),
                Err(error) if is_etxtbsy(&error) => {
                    let Some(sleep) = retry_sleep(deadline) else {
                        return Err(error);
                    };
                    thread::sleep(sleep);
                }
                Err(error) => return Err(error),
            }
        }
        command.spawn()
    }
    #[cfg(not(unix))]
    {
        let _ = deadline;
        command.spawn()
    }
}

/// `program args` in `cwd` (this process's own when `None`) with exactly
/// `env`, stopped after `timeout`. Its input is closed: neither `go` nor
/// the helper reads one, and cgr's own may be an MCP stream.
pub fn run(
    program: &Path,
    args: &[OsString],
    cwd: Option<&Path>,
    env: &Env,
    timeout: Duration,
) -> Finished {
    let deadline = Instant::now().checked_add(timeout);
    let mut command = Command::new(program);
    command
        .args(args)
        .env_clear()
        .envs(env.0.iter())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(cwd) = cwd {
        command.current_dir(cwd);
    }
    let mut child = match spawn_command(&mut command, deadline) {
        Ok(child) => child,
        Err(error) => return Finished::NotStarted(error),
    };
    let stdout = child.stdout.take().map(reader);
    let stderr = child.stderr.take().map(reader);
    let stdout = stdout.map_or(Some(Vec::new()), |pipe| received(&pipe, deadline));
    let stderr = stdout
        .as_ref()
        .and_then(|_| stderr.map_or(Some(Vec::new()), |pipe| received(&pipe, deadline)));
    let status = match (&stdout, &stderr) {
        (Some(_), Some(_)) => exit_status(&mut child, deadline),
        _ => None,
    };
    match (status, stdout, stderr) {
        (Some(status), Some(stdout), Some(stderr)) => Finished::Exited {
            code: returncode(status),
            stdout,
            stderr,
        },
        _ => {
            let _ = child.kill();
            let _ = child.wait();
            Finished::TimedOut
        }
    }
}

/// A pipe read to its end on a thread of its own.
fn reader<R: Read + Send + 'static>(mut pipe: R) -> Receiver<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut out = Vec::new();
        // A read that fails ends the output there, as a closed pipe would.
        let _ = pipe.read_to_end(&mut out);
        let _ = sender.send(out);
    });
    receiver
}

/// What a reader read, once its pipe closed before `deadline`.
fn received(pipe: &Receiver<Vec<u8>>, deadline: Option<Instant>) -> Option<Vec<u8>> {
    match deadline {
        Some(deadline) => pipe
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .ok(),
        None => pipe.recv().ok(),
    }
}

/// The child's exit, once it comes before `deadline`.
fn exit_status(child: &mut Child, deadline: Option<Instant>) -> Option<ExitStatus> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) if deadline.is_none_or(|deadline| Instant::now() < deadline) => {
                thread::sleep(EXIT_POLL)
            }
            _ => return None,
        }
    }
}

/// `Popen.returncode`: the exit code, or minus the signal that ended the
/// child on POSIX; on Windows the exit code as the unsigned number it is.
fn returncode(status: ExitStatus) -> i64 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return -i64::from(signal);
        }
    }
    match status.code() {
        Some(code) if cfg!(windows) => i64::from(code as u32),
        Some(code) => i64::from(code),
        None => -1,
    }
}
