//! `os.path` as the overlay's reads spell paths: `abspath`, `normpath`,
//! `join`, `dirname` and `commonpath`, by the string, never through the
//! links on the way. The overlay matches a path by its spelling, so each is
//! `posixpath`'s, byte for byte; on Windows each is the nearest `std::path`
//! reading of `ntpath`'s.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

/// `os.path.abspath(path)`: joined to the working folder when relative,
/// then `normpath`.
pub fn abspath(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return normpath(path);
    }
    match std::env::current_dir() {
        Ok(cwd) => normpath(&join(&cwd, path)),
        Err(_) => normpath(path),
    }
}

/// `Path(path).mkdir(parents=True, exist_ok=True)`: each missing folder
/// made, parents first; an error names the folder that could not be made,
/// as Python's does. A folder already there is no error, whatever error
/// making it again gives.
pub fn mkdir_parents(path: &Path) -> Result<(), (std::io::Error, PathBuf)> {
    match std::fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() && parent != path => {
                mkdir_parents(parent)?;
                match std::fs::create_dir(path) {
                    Err(_) if path.is_dir() => Ok(()),
                    made => made.map_err(|error| (error, path.to_path_buf())),
                }
            }
            _ => Err((error, path.to_path_buf())),
        },
        Err(_) if path.is_dir() => Ok(()),
        Err(error) => Err((error, path.to_path_buf())),
    }
}

/// `os.path.lexists(path)`: whether `lstat` succeeds.
pub fn lexists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// `os.path.islink(path)`.
pub fn islink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

#[cfg(unix)]
mod spelled {
    use std::collections::HashMap;
    use std::ffi::{OsStr, OsString};
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    use std::path::{Path, PathBuf};

    const SEP: u8 = b'/';
    const CURDIR: &[u8] = b".";
    const PARDIR: &[u8] = b"..";

    fn bytes(path: &Path) -> &[u8] {
        path.as_os_str().as_bytes()
    }

    fn path(bytes: Vec<u8>) -> PathBuf {
        PathBuf::from(OsString::from_vec(bytes))
    }

    /// `posixpath.normpath`.
    pub fn normpath(path_in: &Path) -> PathBuf {
        let p = bytes(path_in);
        if p.is_empty() {
            return path(CURDIR.to_vec());
        }
        let mut initial = usize::from(p.first() == Some(&SEP));
        // POSIX gives exactly two leading slashes a meaning of their own.
        if initial == 1 && p.starts_with(b"//") && !p.starts_with(b"///") {
            initial = 2;
        }
        let mut parts: Vec<&[u8]> = Vec::new();
        for part in p.split(|&b| b == SEP) {
            if part.is_empty() || part == CURDIR {
                continue;
            }
            if part != PARDIR || (initial == 0 && parts.is_empty()) || parts.last() == Some(&PARDIR)
            {
                parts.push(part);
            } else if !parts.is_empty() {
                parts.pop();
            }
        }
        let mut out = vec![SEP; initial];
        out.extend(parts.join(&SEP));
        if out.is_empty() {
            out.extend_from_slice(CURDIR);
        }
        path(out)
    }

    /// `posixpath.join(a, b)`.
    pub fn join(a: &Path, b: &Path) -> PathBuf {
        let (a, b) = (bytes(a), bytes(b));
        if b.first() == Some(&SEP) {
            return path(b.to_vec());
        }
        let mut out = a.to_vec();
        if !out.is_empty() && out.last() != Some(&SEP) {
            out.push(SEP);
        }
        out.extend_from_slice(b);
        path(out)
    }

    /// `posixpath.dirname(p)`.
    pub fn dirname(path_in: &Path) -> PathBuf {
        let p = bytes(path_in);
        let cut = p.iter().rposition(|&b| b == SEP).map_or(0, |at| at + 1);
        let mut head = &p[..cut];
        if !head.is_empty() && head.iter().any(|&b| b != SEP) {
            while head.last() == Some(&SEP) {
                head = &head[..head.len() - 1];
            }
        }
        path(head.to_vec())
    }

    /// `posixpath.commonpath([a, b])` of two absolute paths: the parts they
    /// share, `.` and empty parts dropped.
    pub fn common_parts(a: &Path, b: &Path) -> Option<PathBuf> {
        let (a, b) = (bytes(a), bytes(b));
        if (a.first() == Some(&SEP)) != (b.first() == Some(&SEP)) {
            return None;
        }
        let parts = |p: &[u8]| -> Vec<Vec<u8>> {
            p.split(|&c| c == SEP)
                .filter(|part| !part.is_empty() && *part != CURDIR)
                .map(<[u8]>::to_vec)
                .collect()
        };
        let (pa, pb) = (parts(a), parts(b));
        let shared = pa.iter().zip(&pb).take_while(|(x, y)| x == y).count();
        let mut out = if a.first() == Some(&SEP) {
            vec![SEP]
        } else {
            Vec::new()
        };
        out.extend(pa[..shared].join(&SEP));
        Some(path(out))
    }

    /// The parts of `p` after `/`, as `str.split("/")` gives them, the
    /// empty ones and `.` dropped.
    pub fn parts(p: &Path) -> Vec<OsString> {
        bytes(p)
            .split(|&c| c == SEP)
            .filter(|part| !part.is_empty() && *part != CURDIR)
            .map(|part| OsStr::from_bytes(part).to_owned())
            .collect()
    }

    /// Whether two spellings are the same string.
    pub fn same(a: &Path, b: &Path) -> bool {
        bytes(a) == bytes(b)
    }

    /// How many links one `realpath` follows before it stops, where
    /// Python's recursion would end in `RecursionError`.
    const MAX_LINKS: usize = 512;

    /// `posixpath.realpath(path)` (not strict): each link on the way
    /// followed, a part that cannot be read kept as it is, `..` taken back
    /// lexically, and a loop left where it closes; an `Err` where
    /// `readlink` raises.
    pub fn realpath(path_in: &Path) -> std::io::Result<PathBuf> {
        let mut seen: HashMap<Vec<u8>, Option<Vec<u8>>> = HashMap::new();
        let (resolved, _) = join_real(Vec::new(), bytes(path_in), &mut seen, 0)?;
        Ok(super::abspath(&path(resolved)))
    }

    /// `_joinrealpath(path, rest, strict=False, seen)`.
    fn join_real(
        mut current: Vec<u8>,
        rest: &[u8],
        seen: &mut HashMap<Vec<u8>, Option<Vec<u8>>>,
        depth: usize,
    ) -> std::io::Result<(Vec<u8>, bool)> {
        let mut rest = rest;
        if rest.first() == Some(&SEP) {
            rest = &rest[1..];
            current = vec![SEP];
        }
        while !rest.is_empty() {
            let (name, tail) = match rest.iter().position(|&b| b == SEP) {
                Some(at) => (&rest[..at], &rest[at + 1..]),
                None => (rest, &rest[rest.len()..]),
            };
            rest = tail;
            if name.is_empty() || name == CURDIR {
                continue;
            }
            if name == PARDIR {
                if current.is_empty() {
                    current = PARDIR.to_vec();
                } else {
                    let (head, last) = split(&current);
                    current = if last == PARDIR {
                        joined_bytes(&joined_bytes(&head, PARDIR), PARDIR)
                    } else {
                        head
                    };
                }
                continue;
            }
            let next = joined_bytes(&current, name);
            let is_link = std::fs::symlink_metadata(path(next.clone()))
                .is_ok_and(|metadata| metadata.file_type().is_symlink());
            if !is_link {
                current = next;
                continue;
            }
            match seen.get(&next) {
                Some(Some(resolved)) => {
                    current = resolved.clone();
                    continue;
                }
                Some(None) => return Ok((joined_bytes(&next, rest), false)),
                None => {}
            }
            if depth >= MAX_LINKS {
                return Ok((joined_bytes(&next, rest), false));
            }
            seen.insert(next.clone(), None);
            let target = std::fs::read_link(path(next.clone()))?;
            let (resolved, ok) = join_real(current, bytes(&target), seen, depth + 1)?;
            if !ok {
                return Ok((joined_bytes(&resolved, rest), false));
            }
            seen.insert(next, Some(resolved.clone()));
            current = resolved;
        }
        Ok((current, true))
    }

    /// `posixpath.split(p)`: the head without its trailing slashes (unless
    /// it is all slashes) and the last part.
    fn split(p: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let cut = p.iter().rposition(|&b| b == SEP).map_or(0, |at| at + 1);
        let (mut head, tail) = (&p[..cut], &p[cut..]);
        if !head.is_empty() && head.iter().any(|&b| b != SEP) {
            while head.last() == Some(&SEP) {
                head = &head[..head.len() - 1];
            }
        }
        (head.to_vec(), tail.to_vec())
    }

    fn joined_bytes(a: &[u8], b: &[u8]) -> Vec<u8> {
        bytes(&join(&path(a.to_vec()), &path(b.to_vec()))).to_vec()
    }
}

#[cfg(not(unix))]
mod spelled {
    use std::ffi::OsString;
    use std::path::{Component, Path, PathBuf};

    /// `ntpath.normpath`, read through `std::path`: `.` dropped, `..`
    /// taken back lexically.
    pub fn normpath(path: &Path) -> PathBuf {
        let mut out = PathBuf::new();
        let mut depth = 0usize;
        for component in path.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir if depth > 0 => {
                    out.pop();
                    depth -= 1;
                }
                Component::ParentDir if !out.has_root() => out.push(".."),
                Component::ParentDir => {}
                Component::Normal(part) => {
                    out.push(part);
                    depth += 1;
                }
                other => out.push(other.as_os_str()),
            }
        }
        if out.as_os_str().is_empty() {
            out.push(".");
        }
        out
    }

    pub fn join(a: &Path, b: &Path) -> PathBuf {
        a.join(b)
    }

    pub fn dirname(path: &Path) -> PathBuf {
        path.parent()
            .map_or_else(|| path.to_path_buf(), Path::to_path_buf)
    }

    pub fn common_parts(a: &Path, b: &Path) -> Option<PathBuf> {
        let mut out = PathBuf::new();
        for (x, y) in a.components().zip(b.components()) {
            if x != y {
                break;
            }
            out.push(x.as_os_str());
        }
        Some(out)
    }

    pub fn parts(p: &Path) -> Vec<OsString> {
        p.components()
            .filter_map(|component| match component {
                Component::Normal(part) => Some(part.to_owned()),
                _ => None,
            })
            .collect()
    }

    pub fn same(a: &Path, b: &Path) -> bool {
        a == b
    }

    /// `ntpath.realpath`, read as `std::fs::canonicalize`: the path as it
    /// is when it cannot be resolved.
    pub fn realpath(path: &Path) -> std::io::Result<PathBuf> {
        Ok(std::fs::canonicalize(path).unwrap_or_else(|_| normpath(path)))
    }
}

pub use spelled::{dirname, join, normpath, realpath};

/// Whether `os.path.commonpath([root, target]) == root`, both absolute and
/// normalized: `target` is `root` or below it, by the spelling.
pub fn is_within(root: &Path, target: &Path) -> bool {
    spelled::common_parts(root, target).is_some_and(|common| spelled::same(&common, root))
}

/// The parts of `target` below `root`, as `Path(os.path.relpath(target,
/// root)).parts` gives them for a `target` within `root` (`is_within`).
pub fn parts_below(root: &Path, target: &Path) -> Vec<OsString> {
    let mut parts = spelled::parts(target);
    parts.drain(..spelled::parts(root).len().min(parts.len()));
    parts
}

/// The path from `root` to `anchor`, its parts joined by `/`, as
/// `anchor.relative_to(root).as_posix()` spells it; empty for `root`
/// itself.
///
/// Both are read as pathlib reads them, `.` parts dropped, so a root of `.`
/// holds `sub` as `sub` (#3943 review).
pub fn posix_relative(root: &Path, anchor: &Path) -> Option<String> {
    let lexical = |path: &Path| -> PathBuf {
        path.components()
            .filter(|component| !matches!(component, Component::CurDir))
            .collect()
    };
    let (root, anchor) = (lexical(root), lexical(anchor));
    let rest = anchor.strip_prefix(&root).ok()?;
    let parts: Vec<String> = rest
        .components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(super::pytext::os_text(part)),
            _ => None,
        })
        .collect();
    Some(parts.join("/"))
}
