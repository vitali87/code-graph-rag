//! The one type of the tree-sitter 0.25 runtime that `tree-sitter-lean4`
//! 0.3.0 names (Cargo.toml says why this crate exists).

/// A grammar's `TSLanguage`, as the 0.25 runtime's `Language` holds it: one
/// pointer, and transparent, so an `extern "C"` entry point that returns a
/// `const TSLanguage *` can be declared as returning this.
#[repr(transparent)]
pub struct Language(*const ());

impl Language {
    /// The grammar's static `TSLanguage`.
    pub fn into_raw(self) -> *const () {
        self.0
    }
}
