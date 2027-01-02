//! Values kept at one place each while they are borrowed, which may borrow
//! each other: a file's tables hold nodes that hold the file.
//!
//! `js_ts::calls::file::Arena` drops its values one after another by a `Drop`
//! of its own, which the compiler takes for a use of what they borrow, so they
//! cannot borrow from the arena itself. This one has none. It keeps them by
//! pages, and dropping takes a stack frame for each page, not for each value.

use std::cell::{Cell, OnceCell};

const PAGE: usize = 64;

pub struct Arena<T> {
    first: Page<T>,
    len: Cell<usize>,
}

struct Page<T> {
    held: Vec<OnceCell<Box<T>>>,
    next: OnceCell<Box<Page<T>>>,
}

impl<T> Page<T> {
    fn new() -> Self {
        Page {
            held: (0..PAGE).map(|_| OnceCell::new()).collect(),
            next: OnceCell::new(),
        }
    }
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Arena {
            first: Page::new(),
            len: Cell::new(0),
        }
    }
}

impl<T> Arena<T> {
    /// `value`, kept as long as the arena is.
    pub fn keep(&self, value: T) -> &T {
        let at = self.len.get();
        self.len.set(at + 1);
        let mut page = &self.first;
        for _ in 0..at / PAGE {
            page = page.next.get_or_init(|| Box::new(Page::new()));
        }
        page.held[at % PAGE].get_or_init(|| Box::new(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A value that borrows the one kept before it, as a node does its file.
    struct Link<'a> {
        before: Option<&'a Link<'a>>,
        at: usize,
    }

    #[test]
    fn what_is_kept_stays_where_it_is_and_may_borrow_what_was_kept_before() {
        let arena: Arena<Link<'_>> = Arena::default();
        let mut last = None;
        for at in 0..3 * PAGE + 1 {
            last = Some(arena.keep(Link { before: last, at }));
        }

        let chain = std::iter::successors(last, |link| link.before);
        let places: Vec<usize> = chain.map(|link| link.at).collect();

        assert_eq!(places, (0..3 * PAGE + 1).rev().collect::<Vec<_>>());
    }
}
