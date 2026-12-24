//! What the driver has to say, as `frontend.py` and `build_lock.py` log it: each event names
//! its template in `codebase_rag/logs.py`, the level Python logs it at, and
//! the fields the template is formatted with. The engine logs nothing
//! itself; Python formats and logs each event in order, so a reader of the
//! log sees what `frontend.py` writes.

use std::path::PathBuf;

/// `ls.GO_FRONTEND_BUILD_FAILED`: `stderr`.
pub const BUILD_FAILED: &str = "GO_FRONTEND_BUILD_FAILED";
/// `ls.GO_FRONTEND_TOOLCHAIN_TOO_OLD`: `required`, `found`.
pub const TOOLCHAIN_TOO_OLD: &str = "GO_FRONTEND_TOOLCHAIN_TOO_OLD";
/// `ls.GO_FRONTEND_BUILD_FAILED_EARLIER`: `version`, `minutes`, `marker`.
pub const BUILD_FAILED_EARLIER: &str = "GO_FRONTEND_BUILD_FAILED_EARLIER";
/// `ls.GO_FRONTEND_PARSE_FAILED`: `stdout`, `stderr`.
pub const PARSE_FAILED: &str = "GO_FRONTEND_PARSE_FAILED";
/// `ls.GO_FRONTEND_RUN_FAILED`: `error`, `anchor`.
pub const RUN_FAILED: &str = "GO_FRONTEND_RUN_FAILED";
/// `ls.GO_FRONTEND_RUN_NOT_UTF8`, which has no fields.
pub const RUN_NOT_UTF8: &str = "GO_FRONTEND_RUN_NOT_UTF8";
/// `ls.GO_FRONTEND_ANCHOR_DEGRADED`: `anchor`.
pub const ANCHOR_DEGRADED: &str = "GO_FRONTEND_ANCHOR_DEGRADED";
/// `ls.GO_FRONTEND_NO_FACTS`: `stderr`.
pub const NO_FACTS: &str = "GO_FRONTEND_NO_FACTS";
/// `ls.GO_FRONTEND_QUERY_FAILED`: `command`, `error`.
pub const QUERY_FAILED: &str = "GO_FRONTEND_QUERY_FAILED";
/// `ls.GO_FRONTEND_REPLACE_LISTING_CUT`: `target`, `limit`.
pub const REPLACE_LISTING_CUT: &str = "GO_FRONTEND_REPLACE_LISTING_CUT";
/// `ls.FRONTEND_BUILD_LOCK_UNUSABLE`, the build lock's: `error`.
pub const BUILD_LOCK_UNUSABLE: &str = "FRONTEND_BUILD_LOCK_UNUSABLE";
/// `ls.FRONTEND_BUILD_LOCK_TIMED_OUT`, the build lock's: `lock`, `seconds`.
pub const BUILD_LOCK_TIMED_OUT: &str = "FRONTEND_BUILD_LOCK_TIMED_OUT";
/// `ls.FRONTEND_BUILD_ARTIFACT_STALE`, the build lock's: `artifact`.
pub const BUILD_ARTIFACT_STALE: &str = "FRONTEND_BUILD_ARTIFACT_STALE";

/// Every template an event names, so a test can hold each to `logs.py`.
pub const KEYS: &[&str] = &[
    BUILD_FAILED,
    TOOLCHAIN_TOO_OLD,
    BUILD_FAILED_EARLIER,
    PARSE_FAILED,
    RUN_FAILED,
    RUN_NOT_UTF8,
    ANCHOR_DEGRADED,
    NO_FACTS,
    QUERY_FAILED,
    REPLACE_LISTING_CUT,
    BUILD_LOCK_UNUSABLE,
    BUILD_LOCK_TIMED_OUT,
    BUILD_ARTIFACT_STALE,
];

/// The level Python logs an event at, as loguru names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Debug,
    Warning,
    Error,
}

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Debug => "DEBUG",
            Level::Warning => "WARNING",
            Level::Error => "ERROR",
        }
    }
}

/// A field's value as `str.format` writes it.
#[derive(Debug, Clone, PartialEq)]
pub enum Field {
    Text(String),
    Int(i64),
    /// A float, which the template formats (`{seconds:g}`).
    Float(f64),
    /// A path, as `str(path)` spells it.
    Path(PathBuf),
    /// `None` where Python formats the field from `None`.
    Optional(Option<String>),
}

/// One event: a template's name, its level and its fields.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub key: &'static str,
    pub level: Level,
    pub fields: Vec<(&'static str, Field)>,
}

/// The events of one run, in the order Python logs them.
#[derive(Debug, Default)]
pub struct Events(pub Vec<Event>);

impl Events {
    pub fn warn(&mut self, key: &'static str, fields: Vec<(&'static str, Field)>) {
        self.push(key, Level::Warning, fields);
    }

    pub fn error(&mut self, key: &'static str, fields: Vec<(&'static str, Field)>) {
        self.push(key, Level::Error, fields);
    }

    pub fn debug(&mut self, key: &'static str, fields: Vec<(&'static str, Field)>) {
        self.push(key, Level::Debug, fields);
    }

    fn push(&mut self, key: &'static str, level: Level, fields: Vec<(&'static str, Field)>) {
        self.0.push(Event { key, level, fields });
    }

    /// The keys of the events so far, in order.
    pub fn keys(&self) -> Vec<&'static str> {
        self.0.iter().map(|event| event.key).collect()
    }
}

/// A text field.
pub fn text(value: impl Into<String>) -> Field {
    Field::Text(value.into())
}
