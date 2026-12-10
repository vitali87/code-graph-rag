//! GOFLAGS as `frontend.py` reads it, split into fields once, the one way,
//! for every use (#3797, #3805, #3806), each GOFLAGS the one a `go` command
//! takes in its folder, from the environment or else from Go's settings
//! file (`go_env`, PR #3804 and #3807 review):
//!
//! - **The scan** reads `replace` from the module file the last `-modfile`
//!   names (`modfile_flag`).
//! - **Each run** is handed GOFLAGS with every `-modfile` field cut out,
//!   and the module file in `CGR_GO_MODFILE` instead (`without_modfile`).
//!   GOFLAGS is then set, so a `-modfile` kept in the settings file is
//!   overridden too.
//! - **The build** keeps only the `-modcacherw` fields (`build_goflags`).
//!
//! A field is what `_GOFLAGS_FIELD` matches: blanks, then a field that
//! opens with a quote and runs to the next same quote, or else runs to the
//! next blank. Python reads GOFLAGS as a str, so the fields are found in
//! the variable's own units, a byte on POSIX (a byte that is not UTF-8 is
//! the surrogate Python holds for it) and a UTF-16 unit on Windows, and
//! every unit outside a field cut out is kept as it was.

use std::ffi::{OsStr, OsString};
use std::ops::Range;
use std::path::Path;

use super::go_env::go_setting;
use super::process::Env;

/// `cs.GO_ENV_GOFLAGS`.
pub const GOFLAGS: &str = "GOFLAGS";
/// `cs.GO_FLAG_MODFILE`: the module file Go reads in place of go.mod.
const MODFILE_FLAGS: [&str; 2] = ["-modfile", "--modfile"];
/// `cs.GO_FLAG_MODCACHERW`: the one flag the helper's build keeps.
const MODCACHERW_FLAGS: [&str; 2] = ["-modcacherw", "--modcacherw"];
/// `cs.GO_FLAG_VALUE_SEPARATOR`.
const VALUE_SEPARATOR: u8 = b'=';
/// `_GOFLAGS_BLANKS`.
const BLANKS: &[u8] = b" \t\n\r";
const QUOTES: &[u8] = b"'\"";
/// `_GOFLAGS_JOIN`.
const JOIN: u8 = b' ';
/// `_NO_GOFLAGS`: a GOFLAGS with no flag left, kept set, since Go reads
/// GOFLAGS from its own settings file when the variable is empty.
pub const NO_GOFLAGS: &str = " ";

#[cfg(unix)]
mod units {
    use std::ffi::{OsStr, OsString};
    use std::os::unix::ffi::{OsStrExt, OsStringExt};

    pub type Unit = u8;

    pub const fn ascii(byte: u8) -> Unit {
        byte
    }

    pub fn of(text: &OsStr) -> Vec<Unit> {
        text.as_bytes().to_vec()
    }

    pub fn joined(units: &[Unit]) -> OsString {
        OsString::from_vec(units.to_vec())
    }
}

#[cfg(windows)]
mod units {
    use std::ffi::{OsStr, OsString};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    pub type Unit = u16;

    pub const fn ascii(byte: u8) -> Unit {
        byte as Unit
    }

    pub fn of(text: &OsStr) -> Vec<Unit> {
        text.encode_wide().collect()
    }

    pub fn joined(units: &[Unit]) -> OsString {
        OsString::from_wide(units)
    }
}

#[cfg(not(any(unix, windows)))]
mod units {
    use std::ffi::{OsStr, OsString};

    pub type Unit = u8;

    pub const fn ascii(byte: u8) -> Unit {
        byte
    }

    pub fn of(text: &OsStr) -> Vec<Unit> {
        text.to_string_lossy().as_bytes().to_vec()
    }

    pub fn joined(units: &[Unit]) -> OsString {
        String::from_utf8_lossy(units).into_owned().into()
    }
}

use units::{ascii, Unit};

/// One match of `_GOFLAGS_FIELD`.
struct Field {
    /// Where the match starts: the blanks before the field.
    start: usize,
    /// Where the field itself starts, its opening quote included.
    text: usize,
    /// Where the match ends, past a closing quote.
    end: usize,
    /// The field's group: inside the quotes, or the whole field.
    content: Range<usize>,
}

fn is_one_of(unit: Unit, set: &[u8]) -> bool {
    set.iter().any(|&byte| unit == ascii(byte))
}

/// `_GOFLAGS_FIELD.finditer(goflags)`. Blanks with no field after them
/// match nothing.
fn fields(units: &[Unit]) -> Vec<Field> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < units.len() {
        let start = at;
        let mut text = at;
        while text < units.len() && is_one_of(units[text], BLANKS) {
            text += 1;
        }
        if text == units.len() {
            break;
        }
        // A quote with no same quote after it opens a field that runs to
        // the next blank, as any other does.
        let quoted = QUOTES
            .iter()
            .map(|&quote| ascii(quote))
            .find(|&quote| units[text] == quote)
            .and_then(|quote| {
                units[text + 1..]
                    .iter()
                    .position(|&unit| unit == quote)
                    .map(|close| text + 1 + close)
            });
        let (content, end) = match quoted {
            Some(close) => (text + 1..close, close + 1),
            None => {
                let mut end = text;
                while end < units.len() && !is_one_of(units[end], BLANKS) {
                    end += 1;
                }
                (text..end, end)
            }
        };
        found.push(Field {
            start,
            text,
            end,
            content,
        });
        at = end;
    }
    found
}

/// `_field_parts(field)`: the flag's name, whether `=` follows it, and its
/// value.
fn parts<'a>(units: &'a [Unit], field: &Field) -> (&'a [Unit], bool, &'a [Unit]) {
    let content = &units[field.content.clone()];
    match content
        .iter()
        .position(|&unit| unit == ascii(VALUE_SEPARATOR))
    {
        Some(at) => (&content[..at], true, &content[at + 1..]),
        None => (content, false, &[]),
    }
}

/// Whether a flag's name is one of `flags`.
fn named(name: &[Unit], flags: &[&str]) -> bool {
    flags.iter().any(|flag| {
        name.len() == flag.len()
            && name
                .iter()
                .zip(flag.bytes())
                .all(|(&unit, byte)| unit == ascii(byte))
    })
}

/// `_SplitGoFlags`: a GOFLAGS with its -modfile taken out.
#[derive(Debug, PartialEq, Eq)]
pub struct SplitGoFlags {
    /// The module file the last -modfile names; empty for go.mod.
    pub modfile: OsString,
    /// GOFLAGS with each -modfile field, and the blanks before it, cut out,
    /// and every other unit kept.
    pub rest: OsString,
}

/// `_split_modfile(goflags)`. Only a field given a value is a -modfile
/// here: Go refuses one without.
pub fn split_modfile(goflags: &OsStr) -> SplitGoFlags {
    let units = units::of(goflags);
    let mut modfile: &[Unit] = &[];
    let mut rest = Vec::with_capacity(units.len());
    let mut kept_from = 0;
    for field in fields(&units) {
        let (name, given, value) = parts(&units, &field);
        if given && named(name, &MODFILE_FLAGS) {
            modfile = value;
            rest.extend_from_slice(&units[kept_from..field.start]);
            kept_from = field.end;
        }
    }
    rest.extend_from_slice(&units[kept_from..]);
    SplitGoFlags {
        modfile: units::joined(modfile),
        rest: units::joined(&rest),
    }
}

/// `_build_goflags(goflags)`: the -modcacherw fields of `goflags`, each as
/// written and joined by a blank, or `NO_GOFLAGS` when there are none.
pub fn build_goflags(goflags: &OsStr) -> OsString {
    let units = units::of(goflags);
    let mut kept: Vec<Unit> = Vec::new();
    for field in fields(&units) {
        if named(parts(&units, &field).0, &MODCACHERW_FLAGS) {
            if !kept.is_empty() {
                kept.push(ascii(JOIN));
            }
            kept.extend_from_slice(&units[field.text..field.end]);
        }
    }
    if kept.is_empty() {
        return OsString::from(NO_GOFLAGS);
    }
    units::joined(&kept)
}

/// `_modfile_flag(module)`: the module file the -modfile in the GOFLAGS of
/// the helper's loads in `module` names, or empty for go.mod; that GOFLAGS
/// is this process's, or else the one kept in Go's settings file.
pub fn modfile_flag(module: &Path) -> OsString {
    split_modfile(&go_setting(GOFLAGS, module, &Env::inherited())).modfile
}

/// `_without_modfile(env, module)`: `env` with every -modfile taken out of
/// the GOFLAGS the helper's loads in `module` take, set then, and a blank if
/// nothing else is left; left as it is when there is none, for Go to read
/// GOFLAGS itself.
pub fn without_modfile(env: &mut Env, module: &Path) {
    let goflags = go_setting(GOFLAGS, module, env);
    let rest = split_modfile(&goflags).rest;
    if rest == goflags {
        return;
    }
    if rest.is_empty() {
        env.set(GOFLAGS, NO_GOFLAGS);
    } else {
        env.set(GOFLAGS, rest);
    }
}
