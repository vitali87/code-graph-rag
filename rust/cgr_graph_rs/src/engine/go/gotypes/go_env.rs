//! Go's own settings, read as a `go` command reads them, without running
//! one: a port of `codebase_rag/parsers/go_frontend/go_env.py` (PR #3804
//! review), the one reader of Go's settings in the driver: GOFLAGS and
//! GOWORK, and every GO setting a failed build's marker is keyed on
//! (#3815).
//!
//! `go env -w` keeps a setting in Go's settings file, and a `go` command
//! takes any setting its environment leaves unset or empty from there, so
//! a GOFLAGS or GOWORK kept that way reaches the helper's loads though
//! cgr's environment lacks it. This follows cmd/go/internal/cfg, as Python
//! does: `EnvFile` for where the file is, `readEnvFile` for how a line
//! reads, and `Getenv` for which value wins. Go's last source, the go.env
//! of its GOROOT, is not read: it sets only GOPROXY, GOSUMDB and
//! GOTOOLCHAIN. The file's bytes are read as lossy UTF-8, as Python now
//! reads them on every system (#3817).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use super::process::Env;
use super::pypath::{join, normpath};

/// `cs.GO_ENV_GOENV`: the settings file, or `off` for none.
pub const GOENV: &str = "GOENV";
const FILE_OFF: &str = "off";
/// The file's path in the user's config folder (`cs.GO_ENV_FILE_PARTS`).
const FILE_PARTS: [&str; 2] = ["go", "env"];
const WINDOWS_CONFIG: &str = "APPDATA";
const HOME: &str = "HOME";
const XDG_CONFIG_HOME: &str = "XDG_CONFIG_HOME";
const APPLE_CONFIG_PARTS: [&str; 2] = ["Library", "Application Support"];
const UNIX_CONFIG: &str = ".config";
const LINE_END: u8 = b'\n';
const KEY_END: u8 = b'=';
/// Go skips a line whose first byte is not an ASCII capital: a comment, a
/// blank line, or a name no setting has.
const FIRST_KEY_BYTES: std::ops::RangeInclusive<u8> = b'A'..=b'Z';

/// Where the user's config folder is, as Go's `os.UserConfigDir` looks for
/// it: Python's `sys.platform`, this build's target here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Windows,
    /// macOS and iOS.
    Apple,
    /// Linux and the other Unix systems.
    Unix,
}

pub const HOST: Platform = if cfg!(windows) {
    Platform::Windows
} else if cfg!(any(target_os = "macos", target_os = "ios")) {
    Platform::Apple
} else {
    Platform::Unix
};

/// `go_setting(name, folder, env)`: the value a `go` command run in
/// `folder` with `env` takes for the setting `name`: the environment's
/// when it is set and not empty, else the settings file's, else empty.
pub fn go_setting(name: &str, folder: &Path, env: &Env) -> OsString {
    setting_on(HOST, name, folder, env)
}

/// `go_setting` as it reads on `platform`.
pub fn setting_on(platform: Platform, name: &str, folder: &Path, env: &Env) -> OsString {
    if let Some(value) = non_empty(env, name) {
        return value;
    }
    settings_file(platform, folder, env)
        .and_then(|path| file_setting(&path, name))
        .unwrap_or_default()
}

fn non_empty(env: &Env, name: &str) -> Option<OsString> {
    env.get(name)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

/// `_settings_file(folder, env)`: the settings file of a `go` command run
/// in `folder` with `env`, or `None` when it has none. Go opens a relative
/// GOENV from the folder it runs in.
pub fn settings_file(platform: Platform, folder: &Path, env: &Env) -> Option<PathBuf> {
    if let Some(goenv) = non_empty(env, GOENV) {
        return (goenv != FILE_OFF).then(|| join(folder, Path::new(&goenv)));
    }
    let config = user_config_dir(platform, env)?;
    Some(normpath(&joined(&config, &FILE_PARTS)))
}

fn joined(folder: &Path, parts: &[&str]) -> PathBuf {
    parts.iter().fold(folder.to_path_buf(), |path, part| {
        join(&path, Path::new(part))
    })
}

/// `_user_config_dir(env)`: the user's config folder as Go's
/// `os.UserConfigDir` reads it from `env`, or `None` where Go finds none.
fn user_config_dir(platform: Platform, env: &Env) -> Option<PathBuf> {
    if platform == Platform::Windows {
        return non_empty(env, WINDOWS_CONFIG).map(PathBuf::from);
    }
    let home = non_empty(env, HOME).map(PathBuf::from);
    if platform == Platform::Apple {
        return home.map(|home| joined(&home, &APPLE_CONFIG_PARTS));
    }
    if let Some(config) = non_empty(env, XDG_CONFIG_HOME).map(PathBuf::from) {
        return config.is_absolute().then_some(config);
    }
    home.map(|home| join(&home, Path::new(UNIX_CONFIG)))
}

/// `_file_settings(path).get(name)`: the setting the file at `path` holds
/// for `name`, as Go reads it. Only a regular file is read, a link to one
/// included, so a pipe is never opened; one that cannot be read holds
/// none.
fn file_setting(path: &Path, name: &str) -> Option<OsString> {
    let data = file_bytes(path)?;
    file_value(&data, name).map(|value| lossy(value).into())
}

/// The bytes of the settings file at `path`, `None` when it is no regular
/// file or cannot be read.
fn file_bytes(path: &Path) -> Option<Vec<u8>> {
    if !path.is_file() {
        return None;
    }
    fs::read(path).ok()
}

/// The lines of a settings file Go reads: those starting with a capital
/// and holding a `=`, each as its name and value.
fn file_lines(data: &[u8]) -> impl DoubleEndedIterator<Item = (&[u8], &[u8])> {
    data.split(|&byte| byte == LINE_END)
        .filter(|line| line.first().is_some_and(|b| FIRST_KEY_BYTES.contains(b)))
        .filter_map(|line| {
            let at = line.iter().position(|&byte| byte == KEY_END)?;
            Some((&line[..at], &line[at + 1..]))
        })
}

/// The value of `name` in a settings file's bytes: one setting a line,
/// named by the bytes before the first `=` and valued by every byte after
/// it, `\r` included, a later line of a name winning. A name is compared
/// as bytes, which is how its lossy text compares with an ASCII name.
pub fn file_value<'a>(data: &'a [u8], name: &str) -> Option<&'a [u8]> {
    file_lines(data)
        .filter(|(found, _)| *found == name.as_bytes())
        .map(|(_, value)| value)
        .next_back()
}

/// `_file_settings(path)`: every setting the file holds, each name and
/// value read as lossy UTF-8 (`bytes.decode("utf-8", "replace")`, #3817),
/// a later line of a name winning, so two names alike once read are one.
pub fn file_settings(data: &[u8]) -> BTreeMap<String, String> {
    file_lines(data)
        .map(|(name, value)| (lossy(name), lossy(value)))
        .collect()
}

/// `go_settings(folder, env)` as far as the settings file goes: what the
/// file of a `go` command run in `folder` with `env` holds, on `platform`,
/// before the environment is laid over it.
pub fn kept_settings(platform: Platform, folder: &Path, env: &Env) -> BTreeMap<String, String> {
    settings_file(platform, folder, env)
        .and_then(|path| file_bytes(&path))
        .map(|data| file_settings(&data))
        .unwrap_or_default()
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}
