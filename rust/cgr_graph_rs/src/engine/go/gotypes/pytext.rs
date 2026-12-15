//! The Python text the driver's events and reads depend on, where Rust
//! would write or read something else: a process's output as `subprocess`
//! decodes it, `int()` of a str, `repr` of a str and of a list of them,
//! `shlex.join`, and the messages of the exceptions `frontend.py` logs.

use std::ffi::OsStr;
use std::io;
use std::time::Duration;

use crate::engine::ignore::python_str::is_space;
use crate::engine::ignore::string_from_os_str;
use crate::engine::state::json::float_repr;

const LINE_FEED: &str = "\n";
const CRLF: &str = "\r\n";
const CARRIAGE_RETURN: char = '\r';
/// What a lone surrogate stands as in a Rust string
/// (`ignore::python_str`): U+10F800 for U+D800, and so on.
const STAND_INS: std::ops::RangeInclusive<u32> = 0x10_F800..=0x10_FFFF;
const FIRST_SURROGATE: u32 = 0xD800;
/// `sys.get_int_max_str_digits()`'s default (`state::json`).
const INT_MAX_STR_DIGITS: usize = crate::engine::state::json::INT_MAX_STR_DIGITS;

/// `s` as `subprocess` hands text back (`Popen._translate_newlines`):
/// `\r\n` and `\r` read as `\n`.
pub fn translated(s: &str) -> String {
    s.replace(CRLF, LINE_FEED)
        .replace(CARRIAGE_RETURN, LINE_FEED)
}

/// A process's output as `subprocess.run(..., text=True, encoding="utf-8")`
/// decodes it, or `None` where that raises: the bytes are not UTF-8.
pub fn strict_text(bytes: &[u8]) -> Option<String> {
    std::str::from_utf8(bytes).ok().map(translated)
}

/// A process's output as `errors="backslashreplace"` decodes it: each byte
/// of an invalid sequence (the maximal subpart, in Python and in Rust) as
/// `\xNN`.
pub fn backslashed_text(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        for byte in chunk.invalid() {
            out.push_str(&format!("\\x{byte:02x}"));
        }
    }
    translated(&out)
}

/// A process's output as `errors="replace"` decodes it: each invalid
/// sequence one U+FFFD (Python and `from_utf8_lossy` both replace the
/// maximal subpart).
pub fn lossy_text(bytes: &[u8]) -> String {
    translated(&String::from_utf8_lossy(bytes))
}

/// `int(s)` for a str, base 10, where it fits an `i64`: surrounding spaces
/// (`str.isspace`), a sign, and ASCII digits with single underscores
/// between them. `None` where `int()` raises, and for a value past an
/// `i64` or a digit outside ASCII, which `int()` takes and no fact the
/// helper writes holds.
pub fn int_of_str(s: &str) -> Option<i64> {
    let body = s.trim_matches(is_space);
    let (negative, digits) = match body.as_bytes().first() {
        Some(b'-') => (true, &body[1..]),
        Some(b'+') => (false, &body[1..]),
        _ => (false, body),
    };
    let bytes = digits.as_bytes();
    if bytes.first().is_none_or(|b| !b.is_ascii_digit())
        || bytes.last().is_none_or(|b| !b.is_ascii_digit())
    {
        return None;
    }
    let mut clean = String::with_capacity(bytes.len() + 1);
    if negative {
        clean.push('-');
    }
    let mut after_underscore = false;
    for &b in bytes {
        match b {
            b'0'..=b'9' => {
                clean.push(char::from(b));
                after_underscore = false;
            }
            b'_' if !after_underscore => after_underscore = true,
            _ => return None,
        }
    }
    if clean.len() - usize::from(negative) > INT_MAX_STR_DIGITS {
        return None;
    }
    clean.parse().ok()
}

/// Whether `str.isprintable()` holds for `c`, as far as the driver's
/// messages need it: exact for ASCII; outside it, controls, spaces other
/// than ` `, the format characters, private use and surrogates are not
/// printable, and every other character is (Python also escapes the
/// unassigned ones, which no table here knows).
fn is_printable(c: char) -> bool {
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    let code = c as u32;
    !(c.is_control()
        || c.is_whitespace()
        || STAND_INS.contains(&code)
        || matches!(code,
            0xAD | 0x600..=0x605 | 0x61C | 0x6DD | 0x70F | 0x890..=0x891 | 0x8E2
            | 0x180E | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064
            | 0x2066..=0x206F | 0xE000..=0xF8FF | 0xFEFF | 0xFFF9..=0xFFFB
            | 0x110BD | 0x110CD | 0x13430..=0x1343F | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A | 0xE0001 | 0xE0020..=0xE007F
            | 0xF0000..=0xFFFFD | 0x100000..=0x10F7FF))
}

/// `repr(s)` for a str, a lone surrogate standing as `ignore::python_str`
/// spells it.
pub fn repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let code = c as u32;
                let code = if STAND_INS.contains(&code) {
                    code - STAND_INS.start() + FIRST_SURROGATE
                } else {
                    code
                };
                if code <= 0xFF {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xFFFF {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// A path or an argument as Python's str spells it
/// (`ignore::string_from_os_str`).
pub fn os_text(s: &OsStr) -> String {
    string_from_os_str(s).into_owned()
}

/// The code points of the str Python holds for `s`, a lone surrogate as
/// itself, so strs sort as `sorted` sorts them.
pub fn code_points(s: &OsStr) -> Vec<u32> {
    os_text(s)
        .chars()
        .map(|c| match c as u32 {
            code if STAND_INS.contains(&code) => code - STAND_INS.start() + FIRST_SURROGATE,
            code => code,
        })
        .collect()
}

/// A str's code points as `str.encode("utf-8", "backslashreplace")`
/// encodes them: a lone surrogate, which UTF-8 cannot hold, as `\udcxx`.
pub fn backslashed_utf8(code_points: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(code_points.len());
    for &code in code_points {
        match char::from_u32(code) {
            Some(c) => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            None => out.extend_from_slice(format!("\\u{code:04x}").as_bytes()),
        }
    }
    out
}

/// `repr` of a list of strs: `['a', 'b']`.
pub fn list_repr(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|item| repr(item)).collect();
    format!("[{}]", parts.join(", "))
}

/// `shlex.quote(s)`: as it is when every character is safe in a shell
/// word, else in single quotes.
pub fn shlex_quote(s: &str) -> String {
    let safe = |c: char| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c);
    if s.is_empty() {
        return "''".to_owned();
    }
    if s.chars().all(safe) {
        return s.to_owned();
    }
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

/// `shlex.join(args)`.
pub fn shlex_join(args: &[String]) -> String {
    args.iter()
        .map(|arg| shlex_quote(arg))
        .collect::<Vec<_>>()
        .join(" ")
}

/// A timeout as `TimeoutExpired` prints it: an int's digits, or a float's
/// `repr`.
pub fn seconds_text(timeout: Duration) -> String {
    if timeout.subsec_nanos() == 0 {
        timeout.as_secs().to_string()
    } else {
        float_repr(timeout.as_secs_f64())
    }
}

/// `str(subprocess.TimeoutExpired(argv, timeout))`.
pub fn timeout_text(argv: &[String], timeout: Duration) -> String {
    format!(
        "Command '{}' timed out after {} seconds",
        list_repr(argv),
        seconds_text(timeout)
    )
}

/// The message of the `OSError` `subprocess` raises when `program` cannot
/// be started: `[Errno 2] No such file or directory: '/x/go'`, as
/// `OSError(errno, os.strerror(errno), program)` prints it; on Windows
/// `[WinError 2] The system cannot find the file specified`.
pub fn spawn_error_text(error: &io::Error, program: &str) -> String {
    let Some(code) = error.raw_os_error() else {
        return error.to_string();
    };
    let message = strerror(error, code);
    if cfg!(windows) {
        format!("[WinError {code}] {message}")
    } else {
        format!("[Errno {code}] {message}: {}", repr(program))
    }
}

/// The message of the `OSError` Python raises for `path`: `[Errno 13]
/// Permission denied: '/x'`, on Windows `[WinError 5] Access is denied:
/// 'C:\\x'`.
pub fn path_error_text(error: &io::Error, path: &std::path::Path) -> String {
    match error.raw_os_error() {
        Some(_) => format!(
            "{}: {}",
            os_error_text(error),
            repr(&os_text(path.as_os_str()))
        ),
        None => error.to_string(),
    }
}

/// The message of an `OSError` with no file name: `[Errno 13] Permission
/// denied`.
pub fn os_error_text(error: &io::Error) -> String {
    match error.raw_os_error() {
        Some(code) if cfg!(windows) => format!("[WinError {code}] {}", strerror(error, code)),
        Some(code) => format!("[Errno {code}] {}", strerror(error, code)),
        None => error.to_string(),
    }
}

/// `os.strerror(code)`: Rust's message without the ` (os error N)` it adds,
/// and on Windows without the system's closing full stop.
fn strerror(error: &io::Error, code: i32) -> String {
    let full = error.to_string();
    let message = full
        .strip_suffix(&format!(" (os error {code})"))
        .unwrap_or(&full);
    message.trim_end_matches(['.', ' ', '\r', '\n']).to_owned()
}
