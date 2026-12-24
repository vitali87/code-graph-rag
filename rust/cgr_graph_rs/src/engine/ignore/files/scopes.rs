//! Read Git ignore files in precedence order. Each scope owns only the
//! rules that can affect its descendants, never a sibling's rules.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::super::super::{discover, lstat::WalkRoot};
use super::super::{tracked::git_output, IgnoreRules, VCS_METADATA_DIRS};
use super::{
    merged_patterns, read_ignore_lines, IgnorePatterns, Patterns, BACKSLASH, BLOCK_SEPARATOR,
    GITIGNORE_FILENAME, NEGATION,
};

const GIT_DIR: &str = ".git";
const LOCAL_EXCLUDE: &str = "info/exclude";
const GIT_PATH: [&str; 3] = ["rev-parse", "--git-path", LOCAL_EXCLUDE];
const SLASH: char = '/';
const SCOPE_CHARS: &[char] = &['!', '#', '*', '?', '[', ']', BACKSLASH];

fn git_dir(root: &Path) -> Option<PathBuf> {
    let metadata = root.join(GIT_DIR);
    if metadata.is_symlink() {
        return None;
    }
    if metadata.is_dir() {
        return Some(metadata);
    }
    // The checkout's .git file can point at a worktree-specific index
    // while info/exclude lives in the main checkout's common directory.
    if metadata.is_file() {
        let path = root.join(git_output(root, &GIT_PATH)?.trim());
        return path.parent()?.parent().map(Path::to_owned);
    }
    None
}

fn scoped_line(prefix: &str, line: &str) -> String {
    let (sign, rule) = line
        .strip_prefix(NEGATION)
        .map_or(("", line), |rest| ("!", rest));
    if rule.strip_suffix(SLASH).unwrap_or(rule).contains(SLASH) {
        format!(
            "{sign}{prefix}/{}",
            rule.strip_prefix(SLASH).unwrap_or(rule)
        )
    } else {
        format!("{sign}{prefix}/**/{rule}")
    }
}

fn literal_prefix(relative: &str) -> String {
    let mut escaped = String::new();
    for c in relative.chars() {
        if SCOPE_CHARS.contains(&c) {
            escaped.push(BACKSLASH);
        }
        escaped.push(c);
    }
    escaped
}

struct Scope {
    lines: Vec<String>,
    rules: IgnoreRules,
}

impl Scope {
    fn new(cgr: &Patterns, lines: Vec<String>, tracked: &BTreeSet<String>) -> Self {
        let (exclude, unignore) = merged_patterns(cgr, &lines, tracked);
        Self {
            lines,
            rules: IgnoreRules::new(exclude, unignore),
        }
    }
}

pub(super) fn git_lines(
    root: &Path,
    cgr: &Patterns,
    tracked: &BTreeSet<String>,
    found: &mut IgnorePatterns,
) -> Vec<String> {
    let mut all = Vec::new();
    if let Some(dir) = git_dir(root) {
        if !dir.join("info").is_symlink() {
            all.extend(read_ignore_lines(&dir, LOCAL_EXCLUDE, found));
        }
    }
    all.extend(read_ignore_lines(root, GITIGNORE_FILENAME, found));
    let walk_root = WalkRoot::new(root);
    let mut todo = vec![(
        String::new(),
        Rc::new(Scope::new(cgr, all.clone(), tracked)),
    )];
    while let Some((relative, mut scope)) = todo.pop() {
        let path = root.join(&relative);
        let Some(entries) = discover::list(path.as_os_str(), &walk_root) else {
            continue;
        };
        let mut dirs = Vec::new();
        let prefix = if relative.is_empty() {
            String::new()
        } else {
            format!("{relative}/")
        };
        for entry in entries {
            let Some(name) = entry.name.to_str() else {
                continue;
            };
            if entry.is_dir {
                if !entry.is_link()
                    && !VCS_METADATA_DIRS.contains(&name)
                    && !name.contains(BLOCK_SEPARATOR)
                {
                    dirs.push(name.to_owned());
                }
            } else if name == GITIGNORE_FILENAME && !relative.is_empty() {
                let nested = read_ignore_lines(root, &format!("{prefix}{name}"), found);
                if !nested.is_empty() {
                    let literal = literal_prefix(&relative);
                    let mut lines = scope.lines.clone();
                    for line in nested {
                        let scoped = scoped_line(&literal, &line);
                        all.push(scoped.clone());
                        lines.push(scoped);
                    }
                    scope = Rc::new(Scope::new(cgr, lines, tracked));
                }
            }
        }
        dirs.sort_unstable();
        for name in dirs.into_iter().rev() {
            if scope.rules.should_keep_dir(&name, &prefix).unwrap_or(false) {
                todo.push((format!("{prefix}{name}"), Rc::clone(&scope)));
            }
        }
    }
    all
}
