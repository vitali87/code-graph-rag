//! Python's names for its codecs, and the tables of the ones that read a
//! byte by itself (`charsets`).

use super::charsets::{ASK_PYTHON, NAMES, TABLES};

/// `encodings.normalize_encoding` after the lowercasing `codecs.lookup`
/// does: each run of characters other than letters, digits and dots
/// becomes one underscore, and none is kept at either end.
pub(crate) fn python_codec_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut gap = false;
    for c in name.chars() {
        if c.is_alphanumeric() || c == '.' {
            if gap && !out.is_empty() {
                out.push('_');
            }
            if c.is_ascii() {
                out.push(c.to_ascii_lowercase());
            }
            gap = false;
        } else {
            gap = true;
        }
    }
    out
}

/// The index into `TABLES` of the codec a normalised name is Python's for.
pub(crate) fn table_named(name: &str) -> Option<usize> {
    NAMES
        .binary_search_by(|(known, _)| (*known).cmp(name))
        .ok()
        .map(|at| NAMES[at].1)
}

/// The characters bytes 0x80 to 0xFF are in the codec a normalised name is
/// Python's for, 0 where it has none; the other bytes are ASCII. None for a
/// codec that does not read a file one byte at a time, and for a name that
/// is not the same codec in every Python cgr supports.
pub(crate) fn single_byte_codec(name: &str) -> Option<&'static [u16; 128]> {
    match ASK_PYTHON.binary_search(&name) {
        Ok(_) => None,
        Err(_) => table_named(name).map(|index| &TABLES[index]),
    }
}
