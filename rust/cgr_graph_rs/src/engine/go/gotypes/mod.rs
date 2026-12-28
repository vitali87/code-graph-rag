//! The Go type checker's driver (docs/reports/PHASE3_GO.md, section 2): a
//! port of `codebase_rag/parsers/go_frontend/frontend.py`, which builds,
//! runs and reads the Go helper in `parsers/go_frontend/gotypes/`. The
//! helper stays a Go program, unchanged, since `go/types` exists only in
//! Go; the engine drives it exactly as `frontend.py` does.
//!
//! - **The build** (`build`, with `lock`): in
//!   `<CGR_HOME>/go_gotypes-<the helper's go directive>/`, with the same
//!   cache, the same lock, the same freshness rule and the same marker of a
//!   failed build as Python's, so the two share one cache. It is built with
//!   `GOWORK=off` and GOFLAGS cut to `-modcacherw`, and the marker holds a
//!   digest of the build's Go settings (#3806). A build that exits 0 but
//!   leaves no fresh helper is warned of (#3800). A build, or a wait for
//!   its lock, that ran out of time records every module degraded, so the
//!   next run reads them all again (#1462); no other way there is no
//!   helper does, as each holds for the next run too.
//! - **The runs**: one per module anchor, in sorted order, as `gotypes
//!   <anchor>` with `CGR_IGNORE_DIRS`, `CGR_GO_OVERLAY` when there is an
//!   overlay, `CGO_ENABLED=0` and the caller's `GOTOOLCHAIN` in this process's
//!   environment, each stopped at its timeout (`process`). A GOFLAGS
//!   `-modfile` is cut out of the run's GOFLAGS and handed over in
//!   `CGR_GO_MODFILE` instead, which the helper makes a build flag (#3805).
//!   A failed anchor is recorded as degraded and the others keep their
//!   facts.
//! - **Go's settings** (`go_env`): GOFLAGS and GOWORK are read as a `go`
//!   command in each folder takes them, from the environment or else from
//!   the file `go env -w` keeps them in, for the scan, each run and the
//!   build alike (#3804, #3807).
//! - **The overlay** (`overlay`): every pipe, socket and device the loads
//!   could open, #3744's `replace` and `go.work` folders included, and the
//!   `replace` of the module file a `-modfile` names (#3797).
//! - **GOFLAGS** (`goflags`): split into fields once, the one way, for the
//!   build, the runs and the overlay.
//! - **The answer** (`payload`): facts or a refusal, never a part of them.
//! - **The events** (`events`): what Python logs, in order, with today's
//!   templates; the engine logs nothing itself.
//!
//! Bad input degrades as #3792 has Python degrade it: an unwritable cache
//! or a `go` that cannot start for the build is a failed build that is not
//! remembered, build output that is not UTF-8 is shown escaped, and a run
//! whose output is not UTF-8 is a failed run. Python finds `go` on `PATH`
//! and the module anchors (`discover_go_module_paths`), and hands both
//! over.

pub mod build;
pub mod events;
pub mod go_env;
pub mod goflags;
mod lock;
pub mod overlay;
pub mod payload;
pub mod process;
pub mod pypath;
pub mod pytext;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use build::NoHelper;
use events::{Events, Field};
use payload::{Facts, InRepoModules};
use process::{Env, Finished};
use pypath::abspath;
use pytext::{backslashed_text, os_text, spawn_error_text, timeout_text};

use crate::engine::state::resolve;

/// The helper and the queries that find its inputs use the module's
/// toolchain selection. Only the helper build and its version probe pin
/// GOTOOLCHAIN to local (#3027).
fn analysis_env() -> Env {
    let mut env = Env::inherited();
    env.set("CGO_ENABLED", "0");
    env
}

/// The ignored folder names the helper leaves out of its facts.
const IGNORE_DIRS_ENV: &str = "CGR_IGNORE_DIRS";
const IGNORE_DIRS_SEPARATOR: &str = ",";
/// The overlay file the helper hands its loads.
const OVERLAY_ENV: &str = "CGR_GO_OVERLAY";
/// The module file a GOFLAGS `-modfile` names, which the helper hands its
/// loads as a build flag (`_MODFILE_ENV`).
const MODFILE_ENV: &str = "CGR_GO_MODFILE";
/// What a module anchor at the repository's root is recorded as.
const ROOT_ANCHOR: &str = ".";
const EXIT_PREFIX: &str = "exit ";

/// The driver's bounds, each `frontend.py`'s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// `go env GOVERSION` (`_VERSION_PROBE_TIMEOUT`).
    pub probe: Duration,
    /// `go build`, which may fetch modules (`_BUILD_TIMEOUT`).
    pub build: Duration,
    /// Each helper run (`_RUN_TIMEOUT`).
    pub run: Duration,
    /// Each `go mod edit -json`, `go work edit -json` and `go env GOWORK`
    /// (`cs.GO_QUERY_TIMEOUT_S`).
    pub query: Duration,
    /// The entries listed under one `replace` target
    /// (`cs.GO_REPLACE_TARGET_MAX_ENTRIES`).
    pub listing: usize,
    /// How long a failed build is remembered, in seconds
    /// (`cs.GO_FRONTEND_BUILD_FAILURE_TTL_S`).
    pub failure_ttl: f64,
    /// The build lock's tries and their spacing (`_LOCK_TRIES`,
    /// `_LOCK_POLL_SECONDS`).
    pub lock_tries: usize,
    pub lock_poll: Duration,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            probe: Duration::from_secs(30),
            build: Duration::from_secs(300),
            run: Duration::from_secs(900),
            query: Duration::from_secs(30),
            listing: 100_000,
            failure_ttl: 3600.0,
            lock_tries: 600,
            lock_poll: Duration::from_millis(500),
        }
    }
}

/// One run of the type checker over a repository.
pub struct Request<'a> {
    /// The repository's root.
    pub repo: &'a Path,
    /// Each go.mod the module-path discovery keeps: its module path and
    /// its folder (`discover_go_module_paths`).
    pub modules: &'a [(String, PathBuf)],
    /// The `go` on `PATH`.
    pub go: &'a Path,
    /// The helper's sources (`parsers/go_frontend/gotypes`).
    pub helper: &'a Path,
    /// `CGR_HOME`, its `~` expanded.
    pub cgr_home: &'a Path,
    /// The folder names the helper leaves out of its facts.
    pub ignored_dirs: &'a [String],
    pub limits: Limits,
}

/// What a run learned, and what Python logs of it, in order.
#[derive(Debug, Default)]
pub struct Outcome {
    pub facts: Facts,
    pub events: Events,
}

/// `_module_anchors`: one run per module root, sorted as paths sort.
fn anchors(modules: &[(String, PathBuf)]) -> Vec<PathBuf> {
    let found: BTreeSet<&PathBuf> = modules.iter().map(|(_, anchor)| anchor).collect();
    found.into_iter().cloned().collect()
}

/// `_in_repo_modules`: each module path and the resolved folders of every
/// go.mod that declares it.
fn in_repo_modules(modules: &[(String, PathBuf)]) -> InRepoModules {
    let mut found = InRepoModules::new();
    for (module, anchor) in modules {
        found
            .entry(module.clone())
            .or_default()
            .insert(resolve(anchor));
    }
    found
}

/// The environment of the helper's run on `anchor` (`_run_tool_once`):
/// GOFLAGS with its `-modfile` fields cut out, since go/packages asks Go
/// its version outside module mode, where Go refuses `-modfile`, and the
/// module file in `CGR_GO_MODFILE`, always set, empty for go.mod (#3805).
/// The user's GOWORK is kept. GOFLAGS is the one the loads take in the
/// anchor's folder, where Go reads a relative GOENV from, so each anchor's
/// is its own.
fn run_env(ignored_dirs: &[String], overlay: Option<&Path>, anchor: &Path) -> Env {
    let module = abspath(anchor);
    let mut env = analysis_env();
    goflags::without_modfile(&mut env, &module);
    let mut names: Vec<&str> = ignored_dirs.iter().map(String::as_str).collect();
    names.sort_unstable();
    names.dedup();
    env.set(IGNORE_DIRS_ENV, names.join(IGNORE_DIRS_SEPARATOR));
    env.set(MODFILE_ENV, goflags::modfile_flag(&module));
    if let Some(overlay) = overlay {
        env.set(OVERLAY_ENV, overlay.as_os_str());
    }
    env
}

/// Keep one line of the diagnostic, including a go.mod version mismatch.
fn exit_error(code: i64, stderr: &[u8]) -> String {
    const LIMIT: usize = 512;
    let message: String = backslashed_text(stderr)
        .chars()
        .take(LIMIT)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let reason = message.split_whitespace().collect::<Vec<_>>().join(" ");
    if reason.is_empty() {
        format!("{EXIT_PREFIX}{code}")
    } else {
        format!("{EXIT_PREFIX}{code}: {reason}")
    }
}

/// `_run_tool_once`: one anchor's facts, or `None` when its run failed.
fn run_tool_once(
    binary: &Path,
    anchor: &Path,
    env: &Env,
    in_repo: &InRepoModules,
    limits: &Limits,
    events: &mut Events,
) -> Option<Facts> {
    let args: Vec<OsString> = vec![anchor.as_os_str().to_owned()];
    let failed = |error: String, events: &mut Events| {
        events.warn(
            events::RUN_FAILED,
            vec![
                ("error", events::text(error)),
                ("anchor", Field::Path(anchor.to_owned())),
            ],
        );
        None
    };
    match process::run(binary, &args, None, env, limits.run) {
        Finished::Exited {
            code: 0,
            stdout,
            stderr,
        } => payload::read_output(&stdout, &stderr, in_repo, events),
        Finished::Exited { code, stderr, .. } => failed(exit_error(code, &stderr), events),
        Finished::TimedOut => {
            let argv = [os_text(binary.as_os_str()), os_text(anchor.as_os_str())];
            failed(timeout_text(&argv, limits.run), events)
        }
        Finished::NotStarted(error) => failed(
            spawn_error_text(&error, &os_text(binary.as_os_str())),
            events,
        ),
    }
}

/// An anchor's path from the repository, and the name its facts record it
/// by: `.` for the repository's own.
fn recorded_anchor(repo: &Path, anchor: &Path) -> (String, String) {
    let prefix = pypath::posix_relative(repo, anchor).unwrap_or_default();
    let recorded = if prefix.is_empty() {
        ROOT_ANCHOR.to_owned()
    } else {
        prefix.clone()
    };
    (prefix, recorded)
}

/// `run_go_frontend(repo, ignored_dirs)`, once Python has found `go`: the
/// helper built (or reused), run on each module anchor with the overlay,
/// and its answers merged.
pub fn type_facts(request: &Request<'_>) -> Outcome {
    let mut outcome = Outcome::default();
    let anchors = anchors(request.modules);
    if anchors.is_empty() {
        return outcome;
    }
    let limits = &request.limits;
    let events = &mut outcome.events;
    let binary =
        match build::build_tool(request.go, request.helper, request.cgr_home, limits, events) {
            Ok(binary) => binary,
            // `build_tool` has said why. Time running out says nothing of
            // the next run's, which builds again: every module is recorded
            // degraded, so that run reads each again, where the heuristics
            // linked them here (`_without_helper`).
            Err(NoHelper::TimedOut) => {
                outcome.facts.degraded_modules = anchors
                    .iter()
                    .map(|anchor| recorded_anchor(request.repo, anchor).1)
                    .collect();
                return outcome;
            }
            Err(NoHelper::Refused) => return outcome,
        };
    let in_repo = in_repo_modules(request.modules);
    let hidden = overlay::hidden_paths(request.go, request.repo, &anchors, limits, events);
    let mut merged = Facts::default();
    let overlay = match overlay::overlay_without(&hidden) {
        Ok(overlay) => overlay,
        Err(why) => {
            // A load the overlay was to protect may wait on a pipe until
            // its timeout: none runs, and each module keeps the heuristics.
            events.warn(
                events::RUN_FAILED,
                vec![(
                    "error",
                    events::text(format!(
                        "the overlay keeping {} special files out of its loads could not be written: {why}",
                        hidden.len()
                    )),
                ), ("anchor", Field::Path(request.repo.to_owned()))],
            );
            for anchor in &anchors {
                merged
                    .degraded_modules
                    .push(recorded_anchor(request.repo, anchor).1);
                events.warn(
                    events::ANCHOR_DEGRADED,
                    vec![("anchor", Field::Path(anchor.clone()))],
                );
            }
            outcome.facts = merged;
            return outcome;
        }
    };
    for anchor in &anchors {
        let (prefix, recorded) = recorded_anchor(request.repo, anchor);
        let env = run_env(
            request.ignored_dirs,
            overlay.as_ref().map(|o| o.file.as_path()),
            anchor,
        );
        let Some(facts) = run_tool_once(&binary, anchor, &env, &in_repo, limits, events) else {
            merged.degraded_modules.push(recorded);
            events.warn(
                events::ANCHOR_DEGRADED,
                vec![("anchor", Field::Path(anchor.clone()))],
            );
            continue;
        };
        merged.analysed_modules.push(recorded);
        merged.merge(facts.prefixed(&prefix));
    }
    drop(overlay);
    outcome.facts = merged;
    outcome
}
