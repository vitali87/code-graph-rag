//! The helper's build, as `_build_tool` in `frontend.py` makes it: in
//! `<CGR_HOME>/go_gotypes-<the helper's go directive>/`, its sources copied
//! to `src/` and built to `out/gotypes` under the host's own `GOOS` and
//! `GOARCH`, reused while it is newer than the newest of its sources. The
//! build reads none of the indexed module's settings: GOWORK is `off` and
//! GOFLAGS keeps only its `-modcacherw` fields (#3806), one kept in Go's
//! settings file by `go env -w` included (PR #3807 review). The `go` on
//! `PATH` is held to the directive before reuse and before a build, a
//! failed build is remembered in `.build-failed` and not retried with the
//! same Go and the same Go settings for an hour or until the sources
//! change, and every build runs under the lock Python's takes (`lock`). A
//! build, or a wait for its lock, that ran out of time is told apart from
//! every other way there is no helper (`NoHelper`), since only it says
//! nothing of the next run's.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use sha2::{Digest, Sha256};

use super::events::{self, text, Events, Field};
use super::go_env::{go_setting, kept_settings, HOST};
use super::goflags::{self, GOFLAGS};
use super::lock::{build_cached_artifact, Built, Raised};
use super::overlay::{absolute_or_as_is, GOWORK, GOWORK_OFF};
use super::process::{self, Env, Finished};
use super::pypath::mkdir_parents;
use super::pytext::{
    backslashed_text, backslashed_utf8, code_points, lossy_text, os_error_text, os_text,
    path_error_text, seconds_text, spawn_error_text,
};
use super::{Limits, GO_ENV};
use crate::engine::go::read_head;
use crate::engine::ignore::python_str::strip;
use crate::engine::state::json::{self, float_repr, Value};
use crate::engine::state::python_mtime;
use crate::json_text::push_string;
use crate::trees::hex;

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
/// Written when a build fails: `{"go_version": ..., "go_settings": ...,
/// "failed_at": ...}`, the digest of the build's Go settings in the middle
/// (#3806).
pub const BUILD_FAILED_MARKER: &str = ".build-failed";
const MARKER_GO_VERSION: &str = "go_version";
const MARKER_GO_SETTINGS: &str = "go_settings";
const MARKER_FAILED_AT: &str = "failed_at";
/// `_GO_SETTING_PREFIX`: Go takes its own settings from the variables
/// whose names start with this.
const GO_SETTING_PREFIX: [u32; 2] = ['G' as u32, 'O' as u32];
const SETTING_ASSIGN: &[u8] = b"=";
const SETTING_END: &[u8] = b"\0";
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
///
/// Absolute: `go build` runs in the cache's `src` folder, so a relative
/// `-o` would put the helper under it, where nothing looks (#3943 review).
pub fn cache_dir(cgr_home: &Path, helper: &Path) -> PathBuf {
    let key = required_go_version(helper).map_or_else(|| UNKNOWN_FLOOR.to_owned(), |v| dotted(&v));
    absolute_or_as_is(cgr_home.join(format!("{CACHE_DIR_PREFIX}-{key}")))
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
/// `GOARCH`, whatever the analysis reads, and none of the indexed module's
/// settings: GOWORK `off` and GOFLAGS cut to its `-modcacherw` fields, each
/// set even when unset, so Go reads neither from its own settings file
/// (#3806). The GOFLAGS cut is the one the build in `cache`'s `src` takes,
/// so a `-modcacherw` kept in that file is kept (PR #3807 review).
pub(super) fn host_build_env(cache: &Path) -> Env {
    let mut env = go_env();
    for name in TARGET_ENV {
        env.remove(name);
    }
    let goflags = go_setting(GOFLAGS, &cache.join(SOURCE_DIR), &env);
    env.set(GOFLAGS, goflags::build_goflags(&goflags));
    env.set(GOWORK, GOWORK_OFF);
    env
}

/// A variable's name as `os.environ` holds it: upper-cased on Windows.
fn setting_name(name: &OsStr) -> Vec<u32> {
    if cfg!(windows) {
        let upper: OsString = os_text(name).to_uppercase().into();
        code_points(&upper)
    } else {
        code_points(name)
    }
}

/// `_go_settings(env, folder)`: the SHA-256, in hex, of `NAME=VALUE\0` for
/// each Go setting a build in `folder` with `env` takes, sorted by name and
/// encoded as Python encodes the strs it holds for them: every variable
/// whose name starts with GO and whose value is not empty, from `env` where
/// it gives one, else from Go's settings file (`go_settings`, #3815). A
/// failed build is remembered against it, so a change to one, in the
/// environment or by `go env -w`, builds again (#3806).
pub(super) fn go_settings(env: &Env, folder: &Path) -> String {
    let mut found: BTreeMap<Vec<u32>, Vec<u32>> = BTreeMap::new();
    let points = |text: &str| -> Vec<u32> { text.chars().map(u32::from).collect() };
    for (name, value) in kept_settings(HOST, folder, env) {
        let name = points(&name);
        if !value.is_empty() && name.starts_with(&GO_SETTING_PREFIX) {
            found.insert(name, points(&value));
        }
    }
    for (name, value) in env.iter() {
        let name = setting_name(name);
        if !value.is_empty() && name.starts_with(&GO_SETTING_PREFIX) {
            found.insert(name, code_points(value));
        }
    }
    let mut digest = Sha256::new();
    for (name, value) in found {
        Digest::update(&mut digest, backslashed_utf8(&name));
        Digest::update(&mut digest, SETTING_ASSIGN);
        Digest::update(&mut digest, backslashed_utf8(&value));
        Digest::update(&mut digest, SETTING_END);
    }
    hex(&digest.finalize())
}

/// `_BuildInputs`: what a failed build is remembered against besides the
/// helper's sources, the Go that ran it and the digest of its Go settings.
struct BuildInputs<'a> {
    go_version: Option<&'a str>,
    go_settings: String,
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

/// `_failed_at(marker, inputs)`: when a build with this Go and these
/// settings failed, from a marker written for them.
fn failed_at(marker: &Path, inputs: &BuildInputs<'_>) -> Option<f64> {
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
        Some(Value::Str(Some(found))) if found == inputs.go_version.unwrap_or_default() => {}
        _ => return None,
    }
    match last(MARKER_GO_SETTINGS) {
        Some(Value::Str(Some(found))) if found == inputs.go_settings => {}
        _ => return None,
    }
    match last(MARKER_FAILED_AT) {
        Some(Value::Int(Some(at)) | Value::Float(at)) => Some(at),
        _ => None,
    }
}

/// `_failure_retry_in(marker, inputs)`: the seconds until a remembered
/// failure with this Go and these settings is retried, or `None` to build
/// now.
fn failure_retry_in(
    marker: &Path,
    inputs: &BuildInputs<'_>,
    helper: &Path,
    ttl: f64,
) -> Option<f64> {
    let failed_at = failed_at(marker, inputs)?;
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

/// `_remember_failure(marker, inputs)`, as `json.dumps` writes it.
fn remember_failure(marker: &Path, inputs: &BuildInputs<'_>) -> std::io::Result<()> {
    let mut out = String::from("{");
    push_string(&mut out, MARKER_GO_VERSION);
    out.push_str(": ");
    push_string(&mut out, inputs.go_version.unwrap_or_default());
    out.push_str(", ");
    push_string(&mut out, MARKER_GO_SETTINGS);
    out.push_str(": ");
    push_string(&mut out, &inputs.go_settings);
    out.push_str(", ");
    push_string(&mut out, MARKER_FAILED_AT);
    out.push_str(": ");
    out.push_str(&float_repr(now()));
    out.push('}');
    fs::write(marker, out)
}

/// `_skip_for_recent_failure(marker, inputs)`: true, after one warning,
/// while a failed build with this Go and these settings is remembered and
/// not yet due.
fn skip_for_recent_failure(
    marker: &Path,
    inputs: &BuildInputs<'_>,
    helper: &Path,
    limits: &Limits,
    events: &mut Events,
) -> bool {
    let Some(retry_in) = failure_retry_in(marker, inputs, helper, limits.failure_ttl) else {
        return false;
    };
    events.warn(
        events::BUILD_FAILED_EARLIER,
        vec![
            (
                "version",
                Field::Optional(inputs.go_version.map(str::to_owned)),
            ),
            (
                "minutes",
                Field::Int((retry_in / SECONDS_PER_MINUTE).ceil() as i64),
            ),
            ("marker", Field::Path(marker.to_path_buf())),
        ],
    );
    true
}

/// Why a run has no helper, said in one warning (`CachedArtifact`'s
/// `timed_out`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoHelper {
    /// The build, or the wait for its lock, ran out of time, which says
    /// nothing of whether the helper builds: the next run builds it again.
    TimedOut,
    /// Anything else, which the next run meets again until something
    /// changes: no Go new enough, a failed build, remembered for an hour, a
    /// cache or lock that cannot be written, a `go` that cannot start.
    Refused,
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

/// `_compile_tool(go, src, out)`: built, failed (to be remembered), or
/// neither, as it timed out. An error writing the cache or starting `go` is
/// raised to `build_tool`, which warns of it (#3792).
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
    match process::run(go, &args, Some(&src), &host_build_env(cache), limits.build) {
        Finished::TimedOut => {
            let stderr = format!("timed out after {}s", seconds_text(limits.build));
            events.warn(events::BUILD_FAILED, vec![("stderr", text(stderr))]);
            Ok(Built::TimedOut)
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
    inputs: &BuildInputs<'_>,
    limits: &Limits,
    events: &mut Events,
) -> Result<Built, Raised> {
    let marker = cache.join(BUILD_FAILED_MARKER);
    if skip_for_recent_failure(&marker, inputs, helper, limits, events) {
        return Ok(Built::Failed);
    }
    let built = compile_tool(go, helper, cache, limits, events)?;
    match built {
        Built::Yes => {
            let _ = fs::remove_file(&marker);
        }
        Built::Failed => {
            let _ = remember_failure(&marker, inputs);
        }
        Built::TimedOut => {}
    }
    Ok(built)
}

/// `_build_tool(go)`: the helper binary, or, after exactly one warning, why
/// there is none. An error the cache or `go` raises on the way is a failed
/// build that is not remembered, as a timed-out one is not: such a cache
/// cannot hold the marker, and a `go` that cannot start says nothing of
/// whether the helper builds (#3792). Neither is a timeout, though: the
/// next run meets the same cache and the same `go`.
pub fn build_tool(
    go: &Path,
    helper: &Path,
    cgr_home: &Path,
    limits: &Limits,
    events: &mut Events,
) -> Result<PathBuf, NoHelper> {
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
        return Err(NoHelper::Refused);
    }
    let cache = cache_dir(cgr_home, helper);
    let inputs = BuildInputs {
        go_version: version.as_deref(),
        go_settings: go_settings(&host_build_env(&cache), &cache.join(SOURCE_DIR)),
    };
    match cached_tool(go, helper, &cache, &inputs, limits, events) {
        Ok(Built::Yes) => Ok(cache.join(OUT_DIR).join(BINARY_NAME)),
        Ok(Built::TimedOut) => Err(NoHelper::TimedOut),
        Ok(Built::Failed) => Err(NoHelper::Refused),
        Err(raised) => {
            events.warn(events::BUILD_FAILED, vec![("stderr", text(raised))]);
            Err(NoHelper::Refused)
        }
    }
}

/// `_cached_tool(go, inputs)`: whether the helper is in `cache`, built there
/// first when it is stale, and, after one warning, why it is not.
fn cached_tool(
    go: &Path,
    helper: &Path,
    cache: &Path,
    inputs: &BuildInputs<'_>,
    limits: &Limits,
    events: &mut Events,
) -> Result<Built, Raised> {
    let binary = cache.join(OUT_DIR).join(BINARY_NAME);
    if artifact_fresh(&binary, helper)? {
        return Ok(Built::Yes);
    }
    let marker = cache.join(BUILD_FAILED_MARKER);
    // The fast path: a remembered failure skips the lock and any wait on it.
    if skip_for_recent_failure(&marker, inputs, helper, limits, events) {
        return Ok(Built::Failed);
    }
    let fresh = || artifact_fresh(&binary, helper);
    let mut compile =
        |events: &mut Events| compile_and_remember(go, helper, cache, inputs, limits, events);
    build_cached_artifact(
        cache,
        &binary,
        BUILD_LOCK,
        &fresh,
        &mut compile,
        limits.lock_tries,
        limits.lock_poll,
        events,
    )
}
