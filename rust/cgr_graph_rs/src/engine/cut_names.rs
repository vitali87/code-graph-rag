//! The definitions whose name an invalid byte cut short (issue #1810), as
//! Python's `warn_if_name_truncated` finds them.
//!
//! A byte that is not UTF-8 ends a token for tree-sitter, so the name of
//! `calculate_t\xffotal` is read as `calculate_t`: the symbol is in the graph
//! under a name its callers do not use, and only a warning says so. The byte
//! is next to the name's token, never in it. One anywhere else (a Latin-1
//! copyright line, a comment, a string) cuts no name.

use tree_sitter::Node;

/// The longest UTF-8 sequence: a window of that many bytes beside a token
/// holds a whole character wherever the text there is well formed.
const LONGEST_SEQUENCE: usize = 4;

/// What a decode with replacement leaves for a byte that is not UTF-8.
const REPLACEMENT: char = '\u{fffd}';

/// The text of a file that can hold a name cut short.
pub struct CutNames<'s> {
    /// The source without what follows the tree's last token.
    source: &'s [u8],
    /// Where the tree's first token starts: Python reads what is before it
    /// as spaces.
    start: usize,
}

impl<'s> CutNames<'s> {
    /// None for a file that cannot hold one, as nearly every file: its bytes
    /// are UTF-8 with no replacement character among them.
    pub fn of(root: Node<'_>, source: &'s [u8]) -> Option<Self> {
        if std::str::from_utf8(source).is_ok_and(|text| !text.contains(REPLACEMENT)) {
            return None;
        }
        Some(CutNames {
            source: &source[..root.end_byte()],
            start: root.start_byte(),
        })
    }

    /// Whether `name`, read off `token`, was cut short: it holds a byte the
    /// grammar kept, decoded as a replacement, or lies beside one.
    pub fn cut(&self, name: &str, token: Option<Node<'_>>) -> bool {
        if name.contains(REPLACEMENT) {
            return true;
        }
        let Some(token) = token else {
            return false;
        };
        let (start, end) = (token.start_byte(), token.end_byte());
        let before = self.start.max(start.saturating_sub(LONGEST_SEQUENCE));
        let after = self.source.len().min(end + LONGEST_SEQUENCE);
        ends_badly(self.source.get(before..start).unwrap_or_default())
            || starts_badly(self.source.get(end..after).unwrap_or_default())
    }
}

/// Whether the bytes before a token end in one no character explains: none
/// of their tails is UTF-8, as a whole character the window cuts leaves one.
fn ends_badly(window: &[u8]) -> bool {
    !window.is_empty()
        && (0..window.len()).all(|from| std::str::from_utf8(&window[from..]).is_err())
}

/// The same of the bytes after a token and their heads.
fn starts_badly(window: &[u8]) -> bool {
    !window.is_empty() && (1..=window.len()).all(|to| std::str::from_utf8(&window[..to]).is_err())
}

#[cfg(test)]
mod tests {
    use super::{ends_badly, starts_badly};

    #[test]
    fn a_character_the_window_cuts_is_no_bad_byte() {
        let accented = "é".as_bytes();
        assert!(!ends_badly(b""));
        assert!(!ends_badly(b" = f"));
        assert!(!ends_badly(&[accented[1], b' ', b'f']));
        assert!(!ends_badly(accented));
        assert!(ends_badly(b"f = \xff"));
        assert!(ends_badly(&accented[1..]));
        assert!(!starts_badly(b""));
        assert!(!starts_badly(b"() {"));
        assert!(!starts_badly(&[b' ', accented[0]]));
        assert!(!starts_badly("函数".as_bytes().get(..4).unwrap()));
        assert!(starts_badly(b"\xffeet"));
        assert!(starts_badly(&accented[1..]));
    }
}
