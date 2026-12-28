//! Read Git ignore files in precedence order. Each scope owns only the
//! rules that can affect its descendants, never a sibling's rules.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::super::super::{discover, lstat::WalkRoot};
use super::super::{
    matches_level, tracked::git_output, unignore_could_match_within, Flavor, IgnoreRules, Pattern,
    VCS_METADATA_DIRS,
};
use super::{
    read_ignore_lines, split, IgnorePatterns, Patterns, BACKSLASH, BLOCK_SEPARATOR,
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

/// One ignore file's own rules, which reach the folders below it, and the
/// scope they stand in. Nothing of an outer file is copied into an inner one:
/// a copy per level grew with the square of the depth (PR #4223 review).
struct Scope {
    outer: Option<Rc<Scope>>,
    /// The file's folder from the root, ending in `/`, or "" at the root.
    prefix: String,
    /// The lines as the file writes them, compiled for its own folder.
    lines: Vec<(String, Pattern)>,
    unignore: BTreeSet<String>,
}

impl Scope {
    /// `lines`, and `spelled`, the same lines as the root would write them.
    fn new(
        outer: Option<Rc<Scope>>,
        prefix: String,
        lines: &[String],
        spelled: &[String],
        cgr: &Patterns,
    ) -> Self {
        Self {
            outer,
            prefix,
            lines: lines
                .iter()
                .zip(spelled)
                // An exclude that .cgrignore re-includes ignores nothing.
                .filter(|(_, spelled)| !cgr.1.contains(*spelled))
                .filter_map(|(line, _)| {
                    Some((line.clone(), Pattern::new(line, Flavor::Spec).ok()?))
                })
                .collect(),
            unignore: split(spelled).1,
        }
    }

    fn outward(&self) -> impl Iterator<Item = &Scope> {
        std::iter::successors(Some(self), |scope| scope.outer.as_deref())
    }

    /// `IgnoreFileRules.decision`: whether the last line matching a folder
    /// ignores it. The folders above it are known not to be ignored.
    fn decision(&self, rel_dir: &str) -> Option<bool> {
        let path = rel_dir.strip_prefix(self.prefix.as_str())?;
        let name = path.rsplit(SLASH).next().unwrap_or(path);
        self.lines.iter().rev().find_map(|(line, pattern)| {
            // A line without an inner slash matches a name at any depth.
            let anchored = line.trim_end_matches(SLASH).contains(SLASH);
            let level = if anchored { path } else { name };
            matches_level(line, pattern, level, true)
                .then(|| pattern.include())
                .flatten()
        })
    }

    /// `_walk_enters`: whether the walk for nested ignore files enters a
    /// folder. A rule found below an excluded one cannot bring it back.
    /// `cgr` holds the `.cgrignore` rules and the tracked-source rescue.
    fn enters(&self, name: &str, parent: &str, cgr: &IgnoreRules) -> bool {
        let rel_dir = format!("{parent}{name}");
        if self
            .outward()
            .find_map(|scope| scope.decision(&rel_dir))
            .unwrap_or(false)
        {
            return false;
        }
        let rescued = || {
            self.outward()
                .flat_map(|scope| &scope.unignore)
                .any(|pattern| unignore_could_match_within(pattern, &rel_dir))
        };
        match cgr.should_keep_dir(name, parent) {
            Ok(true) => true,
            Ok(false) => cgr.matches_exclude(&format!("{rel_dir}/")) == Ok(false) && rescued(),
            Err(_) => false,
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
    let kept = IgnoreRules::new(cgr.0.iter(), cgr.1.union(tracked));
    let base = Scope::new(None, String::new(), &all, &all, cgr);
    let mut todo = vec![(String::new(), Rc::new(base))];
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
                    let spelled: Vec<String> = nested
                        .iter()
                        .map(|line| scoped_line(&literal, line))
                        .collect();
                    let outer = Some(scope);
                    let inner = Scope::new(outer, prefix.clone(), &nested, &spelled, cgr);
                    scope = Rc::new(inner);
                    all.extend(spelled);
                }
            }
        }
        dirs.sort_unstable();
        for name in dirs.into_iter().rev() {
            if scope.enters(&name, &prefix, &kept) {
                todo.push((format!("{prefix}{name}"), Rc::clone(&scope)));
            }
        }
    }
    all
}
