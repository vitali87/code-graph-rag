//! The helper's build, as `_build_tool` in `frontend.py` makes it: in
//! `<CGR_HOME>/go_gotypes-<the helper's go directive>/`, its sources copied
//! to `src/` and built to `out/gotypes` under the host's own `GOOS` and
//! `GOARCH`, reused while it is newer than the newest of its sources. The
//! `go` on `PATH` is held to the directive before reuse and before a build,
//! a failed build is remembered in `.build-failed` and not retried with the
//! same Go for an hour or until the sources change, and every build runs
//! under the lock Python's takes (`lock`).

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;

use super::events::{self, text, Events, Field};
use super::lock::{build_cached_artifact, Raised};
use super::process::{self, Env, Finished};
use super::pypath::mkdir_parents;
use super::pytext::{
    backslashed_text, lossy_text, os_error_text, os_text, path_error_text, seconds_text,
    spawn_error_text,
};
use super::{Limits, GO_ENV};
use crate::engine::go::read_head;
use crate::engine::ignore::python_str::strip;
use crate::engine::state::json::{self, float_repr, Value};
use crate::engine::state::python_mtime;
use crate::json_text::push_string;

/// The helper's sources, which with `go.sum`'s pins are the whole input of
/// its build (`_TOOL_SOURCES`).
pub const SOURCES: &[&str] = &["main.go", "go.mod", "go.sum"];
/// The helper's module file, whose `go` directive is the oldest Go that
/// builds it.
const GO_MOD: &str = "go.mod";
pub const BINARY_NAME: &str = "gotypes";
const CACHE_DIR_PREFIX: &str = "go_gotypes";
/// The cache's key when the directive cannot be read.
const UNKNOWN_FLOOR: &str = "unknown";
const SOURCE_DIR: &str = "src";
const OUT_DIR: &str = "out";
pub const BUILD_LOCK: &str = ".build-lock";
/// Written when a build fails: `{"go_version": ..., "failed_at": ...}`.
pub const BUILD_FAILED_MARKER: &str = ".build-failed";
const MARKER_GO_VERSION: &str = "go_version";
const MARKER_FAILED_AT: &str = "failed_at";
const SECONDS_PER_MINUTE: f64 = 60.0;
const GO_PREFIX: &str = "go";
/// `go env GOVERSION`.
const VERSION_ARGS: [&str; 2] = ["env", "GOVERSION"];
const BUILD_ARG: &str = "build";
const OUTPUT_FLAG: &str = "-o";
const THIS_FOLDER: &str = ".";
/// Where a binary runs, which the helper's own build leaves to the host.
const TARGET_ENV: [&str; 2] = ["GOOS", "GOARCH"];

/// `_GO_DIRECTIVE`: the helper's `go` line.
static GO_DIRECTIVE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^go\s+(\d+(?:\.\d+)*)\s*$").expect("a valid pattern"));
/// `_GO_VERSION`: what `go env GOVERSION` answers for a release.
static GO_VERSION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\Ago(\d+(?:\.\d+)*)\n?\z").expect("a valid pattern"));

/// A dotted version's numbers; `None` for a part past a `u64`, or of digits
/// other than ASCII ones, which no Go release has.
fn version_parts(dotted: &str) -> Option<Vec<u64>> {
    dotted.split('.').map(|part| part.parse().ok()).collect()
}

fn dotted(version: &[u64]) -> String {
    version
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(".")
}

/// `_required_go_version()`: the helper module's `go` directive.
pub fn required_go_version(helper: &Path) -> Option<Vec<u64>> {
    let source = read_head(&helper.join(GO_MOD), usize::MAX)?;
    let text = String::from_utf8(source).ok()?;
    let found = GO_DIRECTIVE.captures(&text)?;
    version_parts(found.get(1)?.as_str())
}

/// `_cache_dir()`: the cache of the Go the helper requires, one per floor,
/// so a helper an older Go built while the floor was lower is never reused.
pub fn cache_dir(cgr_home: &Path, helper: &Path) -> PathBuf {
    let key = required_go_version(helper).map_or_else(|| UNKNOWN_FLOOR.to_owned(), |v| dotted(&v));
    cgr_home.join(format!("{CACHE_DIR_PREFIX}-{key}"))
}

/// `newest_source_mtime`: the newest `st_mtime` of the helper's sources, a
/// link followed; an error names the source that cannot be read.
fn newest_source_mtime(helper: &Path) -> Result<f64, Raised> {
    let mut newest = f64::NEG_INFINITY;
    for name in SOURCES {
        let source = helper.join(name);
        let metadata = fs::metadata(&source).map_err(|error| path_error_text(&error, &source))?;
        newest = newest.max(python_mtime(&metadata));
    }
    Ok(newest)
}

/// `artifact_fresh`: the binary is a file no older than its newest source.
/// The sources are read only once the binary is there.
fn artifact_fresh(binary: &Path, helper: &Path) -> Result<bool, Raised> {
    if !binary.is_file() {
        return Ok(false);
    }
    let metadata = fs::metadata(binary).map_err(|error| path_error_text(&error, binary))?;
    Ok(python_mtime(&metadata) >= newest_source_mtime(helper)?)
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64())
}

/// `{**os.environ, **_GO_ENV}`.
pub fn go_env() -> Env {
    let mut env = Env::inherited();
    for (name, value) in GO_ENV {
        env.set(name, value);
    }
    env
}

/// `_host_build_env()`: the build's environment, the host's `GOOS` and
/// `GOARCH`, whatever the analysis reads.
fn host_build_env() -> Env {
    let mut env = go_env();
    for name in TARGET_ENV {
        env.remove(name);
    }
    env
}

/// `_toolchain_version(go)`: `go env GOVERSION`, or `None`.
fn toolchain_version(go: &Path, limits: &Limits) -> Option<String> {
    let args: Vec<OsString> = VERSION_ARGS.iter().map(OsString::from).collect();
    match process::run(go, &args, None, &go_env(), limits.probe) {
        Finished::Exited {
            code: 0, stdout, ..
        } => {
            let version = strip(&lossy_text(&stdout)).to_owned();
            (!version.is_empty()).then_some(version)
        }
        _ => None,
    }
}

/// `_too_old(version)`: the floor when `version` is a release below it. A
/// devel build or an unreadable answer is no evidence of an old Go.
fn too_old(version: Option<&str>, helper: &Path) -> Option<Vec<u64>> {
    let required = required_go_version(helper)?;
    let found = GO_VERSION.captures(version.unwrap_or_default())?;
    let found = version_parts(found.get(1)?.as_str())?;
    (found < required).then_some(required)
}

/// `_failed_at(marker, version)`: when a build with this Go failed, from a
/// marker written for it.
fn failed_at(marker: &Path, version: Option<&str>) -> Option<f64> {
    let head = read_head(marker, usize::MAX)?;
    let text = String::from_utf8(head).ok()?;
    let members = json::object_members(&text).ok()??;
    let last = |name: &str| {
        members
            .iter()
            .rev()
            .find(|(key, _)| key.as_deref() == Some(name))
            .map(|(_, value)| value.clone())
    };
    match last(MARKER_GO_VERSION) {
        Some(Value::Str(Some(found))) if found == version.unwrap_or_default() => {}
        _ => return None,
    }
    match last(MARKER_FAILED_AT) {
        Some(Value::Int(Some(at)) | Value::Float(at)) => Some(at),
        _ => None,
    }
}

/// `_failure_retry_in(marker, version)`: the seconds until a remembered
/// failure with this Go is retried, or `None` to build now.
fn failure_retry_in(marker: &Path, version: Option<&str>, helper: &Path, ttl: f64) -> Option<f64> {
    let failed_at = failed_at(marker, version)?;
    if failed_at < newest_source_mtime(helper).ok()? {
        return None;
    }
    let age = now() - failed_at;
    // A failure dated after now means the clock moved back since.
    if !(0.0 <= age && age < ttl) {
        return None;
    }
    Some(ttl - age)
}

/// `_remember_failure(marker, version)`, as `json.dumps` writes it.
fn remember_failure(marker: &Path, version: Option<&str>) -> std::io::Result<()> {
    let mut out = String::from("{");
    push_string(&mut out, MARKER_GO_VERSION);
    out.push_str(": ");
    push_string(&mut out, version.unwrap_or_default());
    out.push_str(", ");
    push_string(&mut out, MARKER_FAILED_AT);
    out.push_str(": ");
    out.push_str(&float_repr(now()));
    out.push('}');
    fs::write(marker, out)
}

/// `_skip_for_recent_failure(marker, version)`: true, after one warning,
/// while a failed build with this Go is remembered and not yet due.
fn skip_for_recent_failure(
    marker: &Path,
    version: Option<&str>,
    helper: &Path,
    limits: &Limits,
    events: &mut Events,
) -> bool {
    let Some(retry_in) = failure_retry_in(marker, version, helper, limits.failure_ttl) else {
        return false;
    };
    events.warn(
        events::BUILD_FAILED_EARLIER,
        vec![
            ("version", Field::Optional(version.map(str::to_owned))),
            (
                "minutes",
                Field::Int((retry_in / SECONDS_PER_MINUTE).ceil() as i64),
            ),
            ("marker", Field::Path(marker.to_path_buf())),
        ],
    );
    true
}

/// How one `go build` ended: built, failed (remembered), or neither (it
/// timed out), which says nothing of whether the helper builds.
#[derive(Debug, PartialEq, Eq)]
enum Built {
    Yes,
    Failed,
    Unknown,
}

/// `shutil.copy2(from, to)`: the bytes, the permissions and the times; an
/// error names the file that could not be opened, as Python's does.
fn copy_file(from: &Path, to: &Path) -> Result<(), Raised> {
    let mut source = fs::File::open(from).map_err(|error| path_error_text(&error, from))?;
    let mut copy = fs::File::create(to).map_err(|error| path_error_text(&error, to))?;
    io::copy(&mut source, &mut copy).map_err(|error| os_error_text(&error))?;
    let permissions = source
        .metadata()
        .map_err(|error| path_error_text(&error, from))?
        .permissions();
    fs::set_permissions(to, permissions).map_err(|error| path_error_text(&error, to))?;
    // The copies' times matter to nothing the build reads, so one that
    // cannot be set leaves the copy as it is.
    let _ = copy_times(from, to);
    Ok(())
}

/// `to` given the access and modification times of `from`.
fn copy_times(from: &Path, to: &Path) -> std::io::Result<()> {
    let metadata = fs::metadata(from)?;
    let times = fs::FileTimes::new()
        .set_accessed(metadata.accessed()?)
        .set_modified(metadata.modified()?);
    fs::File::options().write(true).open(to)?.set_times(times)
}

/// `Path.mkdir(parents=True, exist_ok=True)`, its error as Python's.
fn mkdir(path: &Path) -> Result<(), Raised> {
    mkdir_parents(path).map_err(|(error, failed)| path_error_text(&error, &failed))
}

/// `_compile_tool(go, src, out)`. An error writing the cache or starting
/// `go` is raised to `build_tool`, which warns of it (#3792).
fn compile_tool(
    go: &Path,
    helper: &Path,
    cache: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Result<Built, Raised> {
    let src = cache.join(SOURCE_DIR);
    let out = cache.join(OUT_DIR);
    mkdir(&src)?;
    for name in SOURCES {
        copy_file(&helper.join(name), &src.join(name))?;
    }
    mkdir(&out)?;
    let args: Vec<OsString> = vec![
        BUILD_ARG.into(),
        OUTPUT_FLAG.into(),
        out.join(BINARY_NAME).into_os_string(),
        THIS_FOLDER.into(),
    ];
    match process::run(go, &args, Some(&src), &host_build_env(), limits.build) {
        Finished::TimedOut => {
            let stderr = format!("timed out after {}s", seconds_text(limits.build));
            events.warn(events::BUILD_FAILED, vec![("stderr", text(stderr))]);
            Ok(Built::Unknown)
        }
        Finished::NotStarted(error) => Err(spawn_error_text(&error, &os_text(go.as_os_str()))),
        // The output is only shown, never parsed, and the exit status
        // decides, so a byte that is not UTF-8 is shown as `\xNN`.
        Finished::Exited { code: 0, .. } => Ok(Built::Yes),
        Finished::Exited { stderr, .. } => {
            let stderr = backslashed_text(&stderr);
            events.warn(events::BUILD_FAILED, vec![("stderr", text(strip(&stderr)))]);
            Ok(Built::Failed)
        }
    }
}

/// `_compile_and_remember`: under the lock, the marker checked again, then
/// the build, its failure remembered.
fn compile_and_remember(
    go: &Path,
    helper: &Path,
    cache: &Path,
    version: Option<&str>,
    limits: &Limits,
    events: &mut Events,
) -> Result<bool, Raised> {
    let marker = cache.join(BUILD_FAILED_MARKER);
    if skip_for_recent_failure(&marker, version, helper, limits, events) {
        return Ok(false);
    }
    let built = compile_tool(go, helper, cache, limits, events)?;
    match built {
        Built::Yes => {
            let _ = fs::remove_file(&marker);
        }
        Built::Failed => {
            let _ = remember_failure(&marker, version);
        }
        Built::Unknown => {}
    }
    Ok(built == Built::Yes)
}

/// `_build_tool(go)`: the helper binary, or `None` after exactly one
/// warning. An error the cache or `go` raises on the way is a failed build
/// that is not remembered, as a timed-out one is not: such a cache cannot
/// hold the marker, and a `go` that cannot start says nothing of whether
/// the helper builds (#3792).
pub fn build_tool(
    go: &Path,
    helper: &Path,
    cgr_home: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Option<PathBuf> {
    let version = toolchain_version(go, limits);
    if let Some(required) = too_old(version.as_deref(), helper) {
        let found = version.as_deref().unwrap_or_default();
        events.warn(
            events::TOOLCHAIN_TOO_OLD,
            vec![
                ("required", text(dotted(&required))),
                (
                    "found",
                    text(found.strip_prefix(GO_PREFIX).unwrap_or(found)),
                ),
            ],
        );
        return None;
    }
    match cached_tool(go, helper, cgr_home, version.as_deref(), limits, events) {
        Ok(found) => found,
        Err(raised) => {
            events.warn(events::BUILD_FAILED, vec![("stderr", text(raised))]);
            None
        }
    }
}

/// `_cached_tool(go, version)`: the helper from the cache, built there first
/// when it is stale, or `None` after one warning.
fn cached_tool(
    go: &Path,
    helper: &Path,
    cgr_home: &Path,
    version: Option<&str>,
    limits: &Limits,
    events: &mut Events,
) -> Result<Option<PathBuf>, Raised> {
    let cache = cache_dir(cgr_home, helper);
    let binary = cache.join(OUT_DIR).join(BINARY_NAME);
    if artifact_fresh(&binary, helper)? {
        return Ok(Some(binary));
    }
    let marker = cache.join(BUILD_FAILED_MARKER);
    // The fast path: a remembered failure skips the lock and any wait on it.
    if skip_for_recent_failure(&marker, version, helper, limits, events) {
        return Ok(None);
    }
    let fresh = || artifact_fresh(&binary, helper);
    let mut compile =
        |events: &mut Events| compile_and_remember(go, helper, &cache, version, limits, events);
    let built = build_cached_artifact(
        &cache,
        BUILD_LOCK,
        &fresh,
        &mut compile,
        limits.lock_tries,
        limits.lock_poll,
        events,
    )?;
    Ok(built.then_some(binary))
}
