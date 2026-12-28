//! Has the linker leave the symbols out of the release library.
//!
//! Cargo's `strip` runs a separate tool over the finished library. On macOS
//! that tool puts the string table wherever the symbols end, off its 8-byte
//! boundary about half the time, and macOS 27 refuses to load such a library.
//! The linker writes the same size and always aligns the table.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("PROFILE").as_deref() != Ok("release") {
        return;
    }
    let flags = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => "-Wl,-x,-S",
        Ok("linux") => "-Wl,-s",
        // MSVC keeps the symbols in a file of their own.
        _ => return,
    };
    println!("cargo:rustc-cdylib-link-arg={flags}");
}
