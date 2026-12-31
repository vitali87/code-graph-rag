//! The path arithmetic module resolution does on text, as Python's
//! `posixpath` and `pathlib` do it, and the one rule it adds: a path holding
//! a lone surrogate names no file.

use std::path::{Component, Path, PathBuf};

use crate::engine::ignore::holds_stand_in;

/// Between a path's parts in a specifier, a manifest and a module's path
/// from the root (`cs.SEPARATOR_SLASH`).
pub const SLASH: char = '/';
/// `cs.PATH_CURRENT_DIR`.
pub const CURRENT: &str = ".";
/// `cs.PATH_PARENT_DIR`.
pub const PARENT: &str = "..";

/// `posixpath.normpath(path)`: `.` and empty parts dropped, each `..` taking
/// the part before it where there is one that is not `..` itself, one or
/// three or more leading slashes kept as one and exactly two as two, `.`
/// for nothing left.
pub fn normpath(path: &str) -> String {
    if path.is_empty() {
        return CURRENT.to_owned();
    }
    let slashes = if path.starts_with("//") && !path.starts_with("///") {
        2
    } else {
        usize::from(path.starts_with(SLASH))
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split(SLASH) {
        if part.is_empty() || part == CURRENT {
            continue;
        }
        if part != PARENT || (slashes == 0 && parts.is_empty()) || parts.last() == Some(&PARENT) {
            parts.push(part);
        } else {
            parts.pop();
        }
    }
    let joined = format!("{}{}", "/".repeat(slashes), parts.join("/"));
    if joined.is_empty() {
        CURRENT.to_owned()
    } else {
        joined
    }
}

/// `os.path.normpath` of an absolute path, as `Path` then holds it: `.`
/// dropped and each `..` taking the part before it, the root keeping any
/// `..` past it.
pub fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(component);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// `lexical(path)` spelt from `folder`, for a path below it alone. A folder
/// given as `.` has no name in a normalised path, so neither side is compared
/// as written.
pub fn below(path: &Path, folder: &Path) -> Option<PathBuf> {
    let path = lexical(path);
    let below = path.strip_prefix(lexical(folder)).ok()?;
    let mut parts = below.components().peekable();
    parts.peek()?;
    parts
        .all(|part| matches!(part, Component::Normal(_)))
        .then(|| folder.join(below))
}

/// A path below the root as `PurePath.as_posix()` spells it from the root:
/// its parts joined with `/`, empty for the root itself; None for one that
/// is not below it.
pub fn from_root(path: &Path, root: &Path) -> Option<String> {
    let below = path.strip_prefix(root).ok()?;
    let parts: Option<Vec<&str>> = below
        .components()
        .map(|component| match component {
            Component::Normal(part) => part.to_str(),
            _ => None,
        })
        .collect();
    Some(parts?.join("/"))
}

/// A relative path as `PurePosixPath` holds it: its empty and `.` parts
/// dropped, `..` kept, as joining a `Path` with one leaves it.
pub fn pure(path: &str) -> String {
    path.split(SLASH)
        .filter(|part| !part.is_empty() && *part != CURRENT)
        .collect::<Vec<_>>()
        .join("/")
}

/// Two paths from the root joined: either alone when the other is empty.
pub fn joined(head: &str, tail: &str) -> String {
    match (head.is_empty(), tail.is_empty()) {
        (true, _) => tail.to_owned(),
        (_, true) => head.to_owned(),
        _ => format!("{head}{SLASH}{tail}"),
    }
}

/// Whether `text` holds a lone surrogate, as the JSON reader keeps one: a
/// str `is_utf8_name` refuses, so a path naming no file the walk keeps
/// (#3722).
pub fn holds_surrogate(text: &str) -> bool {
    holds_stand_in(text)
}

/// How many code points `text` holds, as `len()` counts a str.
pub fn length(text: &str) -> usize {
    text.chars().count()
}
