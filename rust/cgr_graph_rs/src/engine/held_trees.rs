//! The trees the workers of a run parsed last, for the passes that read a
//! file again: a call can turn on another file's body, and the next file's
//! calls often on the same one. They are bounded by the bytes of their
//! sources, as Python bounds its AST cache (issue #2926).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// How many bytes of source the trees a run keeps for later may hold. A tree
/// takes some twenty times its source, so that these take 200 MB at most.
const KEPT_BYTES: usize = 8 << 20;

/// The trees read last, newest at the back, each by its file's path and with
/// the size of its source, and the bytes of them all.
struct Kept<T> {
    trees: VecDeque<(String, usize, Arc<T>)>,
    bytes: usize,
}

/// Parsed files by their paths, the last ones read.
pub struct HeldTrees<T> {
    kept: Mutex<Kept<T>>,
}

impl<T> Default for HeldTrees<T> {
    fn default() -> Self {
        HeldTrees {
            kept: Mutex::new(Kept {
                trees: VecDeque::new(),
                bytes: 0,
            }),
        }
    }
}

impl<T> HeldTrees<T> {
    fn locked(&self) -> MutexGuard<'_, Kept<T>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The tree of `path`, put back as the newest; else the one `read` makes
    /// with the size of its source, which is kept when it makes one.
    pub fn get(&self, path: &str, read: impl FnOnce() -> Option<(T, usize)>) -> Option<Arc<T>> {
        if let Some(found) = self.taken(path) {
            return Some(found);
        }
        let (tree, bytes) = read()?;
        let tree = Arc::new(tree);
        self.keep(path, bytes, &tree);
        Some(tree)
    }

    fn taken(&self, path: &str) -> Option<Arc<T>> {
        let mut kept = self.locked();
        let at = kept.trees.iter().position(|(held, ..)| held == path)?;
        let entry = kept.trees.remove(at)?;
        let tree = Arc::clone(&entry.2);
        kept.trees.push_back(entry);
        Some(tree)
    }

    fn keep(&self, path: &str, bytes: usize, tree: &Arc<T>) {
        let mut kept = self.locked();
        if kept.trees.iter().any(|(held, ..)| held == path) {
            return;
        }
        kept.bytes += bytes;
        kept.trees
            .push_back((path.to_owned(), bytes, Arc::clone(tree)));
        while kept.bytes > KEPT_BYTES && kept.trees.len() > 1 {
            if let Some((_, dropped, _)) = kept.trees.pop_front() {
                kept.bytes -= dropped;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_is_read_once_until_newer_ones_fill_the_bound() {
        let held: HeldTrees<usize> = HeldTrees::default();
        let third = KEPT_BYTES / 3;
        let get =
            |path: &str, value: usize| held.get(path, || Some((value, third))).map(|tree| *tree);
        assert_eq!(get("a", 1), Some(1));
        assert_eq!(get("b", 2), Some(2));
        assert_eq!(get("a", 9), Some(1));
        assert_eq!(get("c", 3), Some(3));
        // `b` was read least recently: a fourth tree takes its place.
        assert_eq!(get("d", 4), Some(4));
        assert_eq!(get("a", 9), Some(1));
        assert_eq!(get("b", 9), Some(9));
    }

    #[test]
    fn one_tree_over_the_bound_is_kept_and_a_failed_read_is_not() {
        let held: HeldTrees<usize> = HeldTrees::default();
        assert_eq!(held.get("none", || None), None);
        let large = || Some((1, KEPT_BYTES * 2));
        assert_eq!(held.get("large", large).as_deref(), Some(&1));
        assert_eq!(held.get("large", || None).as_deref(), Some(&1));
    }
}
