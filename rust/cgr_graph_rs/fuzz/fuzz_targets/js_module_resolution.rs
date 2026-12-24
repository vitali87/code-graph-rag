// SPDX-License-Identifier: MIT
//! Fuzz target: JS/TS module resolution (`engine::js_ts::resolve`) on any
//! `package.json` and tsconfig bytes and any specifier.
//!
//! A project of a few source files is written with two manifests (the
//! root's and a package's) and two tsconfigs (the root's, which may extend
//! itself or the other, and the package's), each any bytes, then a resolver
//! reads them and resolves a specifier from three importers, as an import
//! and as a `require`. A panic is a bug; so is a resolver that does not end
//! on an `extends` cycle, which the driver's time limit catches; so is one
//! that answers otherwise when it reads the same files again; and so is a
//! digest that is not the md5 of a file read. The input is a run of the
//! fragments manifests, tsconfigs and specifiers are made of, or raw
//! bytes, each file up to 2,048 bytes.
#![no_main]

use std::fs;
use std::path::PathBuf;

use cgr_graph_rs::engine::js_ts::resolve::Resolver;
use cgr_graph_rs::engine::md5_file;
use cgr_graph_rs_fuzz::{require, Input};
use libfuzzer_sys::fuzz_target;

const MAX_FILE_BYTES: usize = 2048;
const MAX_FRAGMENTS: usize = 192;
const MAX_SPECIFIER_BYTES: usize = 64;
const PROJECT: &str = "proj";
/// The fuzzed files, by their path from the root.
const MANIFESTS: [&str; 2] = ["package.json", "packages/p/package.json"];
const TSCONFIGS: [&str; 2] = ["tsconfig.json", "packages/p/tsconfig.base.json"];
/// The project's sources, which every target and alias may name.
const SOURCES: [&str; 6] = [
    "src/index.ts",
    "src/util.ts",
    "packages/p/src/a.ts",
    "packages/p/src/index.js",
    "packages/p/dist/b.d.ts",
    "lib/c/index.tsx",
];
const IMPORTERS: [&str; 3] = ["src/main.ts", "packages/p/src/x.ts", "deep/er/y.js"];
const FRAGMENTS: &[&str] = &[
    "{",
    "}",
    "[",
    "]",
    ",",
    ":",
    "\"",
    "null",
    "true",
    "1",
    "//",
    "/*",
    "*/",
    "\"name\"",
    "\"p\"",
    "\"@s/p\"",
    "\"proj\"",
    "\"exports\"",
    "\"main\"",
    "\"module\"",
    "\"types\"",
    "\".\"",
    "\"./*\"",
    "\"./a\"",
    "\"./a*\"",
    "\"*\"",
    "\"./src/*.js\"",
    "\"./dist/*.js\"",
    "\"./src/a.ts\"",
    "\"../x.js\"",
    "\"/abs\"",
    "\"import\"",
    "\"require\"",
    "\"default\"",
    "\"source\"",
    "\"extends\"",
    "\"./tsconfig.json\"",
    "\"./packages/p/tsconfig.base\"",
    "\"../../tsconfig.json\"",
    "\"compilerOptions\"",
    "\"paths\"",
    "\"baseUrl\"",
    "\"customConditions\"",
    "\"@/*\"",
    "\"src/*\"",
    "\"./src\"",
    "\"..\"",
    "\"\\ud800\"",
    "\"\\u0000\"",
    "\u{feff}",
    " ",
    "\n",
];
const SPECIFIERS: &[&str] = &[
    "p",
    "p/a",
    "@s/p",
    "@s/p/a",
    "@/util",
    "util",
    "./util",
    "../src/util.js",
    "./a.js",
    "lib/c",
    "node:fs",
    "ext:x",
    "",
    ".",
    "..",
    "proj",
    "/",
    "*",
];

/// The fuzzed project, written under a folder of this process.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        let root = std::env::temp_dir().join(format!(
            "cgr-fuzz-js-module-resolution-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        for source in SOURCES {
            let path = root.join(source);
            fs::create_dir_all(path.parent().expect("a folder")).expect("a scratch folder");
            fs::write(path, b"export const x = 1;\n").expect("a source");
        }
        Scratch(root)
    }
}

fn file(input: &mut Input<'_>) -> Vec<u8> {
    if input.bool() {
        return input.bytes(MAX_FILE_BYTES).to_vec();
    }
    let mut out = Vec::new();
    for _ in 0..input.below(MAX_FRAGMENTS) {
        if input.is_empty() || out.len() >= MAX_FILE_BYTES {
            break;
        }
        out.extend_from_slice(input.pick(FRAGMENTS).as_bytes());
    }
    out
}

fn specifier(input: &mut Input<'_>) -> String {
    if input.bool() {
        return input.text(MAX_SPECIFIER_BYTES);
    }
    let mut out = (*input.pick(SPECIFIERS)).to_owned();
    if input.bool() {
        out.push_str(*input.pick(&["/a", "/src/a", ".js", "/", "/*"]));
    }
    out
}

/// Every answer `resolver` gives `specifier` from each importer.
fn answers(resolver: &Resolver, specifier: &str) -> Vec<String> {
    IMPORTERS
        .iter()
        .flat_map(|importer| [false, true].map(|require| (importer, require)))
        .map(|(importer, require)| format!("{:?}", resolver.resolve(importer, specifier, require)))
        .collect()
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let scratch = Scratch::new();
    for path in MANIFESTS.iter().chain(&TSCONFIGS) {
        fs::write(scratch.0.join(path), file(&mut input)).expect("a fuzzed file");
    }
    let specifier = specifier(&mut input);
    let resolver = Resolver::load(&scratch.0, PROJECT);
    let first = answers(&resolver, &specifier);
    let again = answers(&Resolver::load(&scratch.0, PROJECT), &specifier);
    require!(
        first == again,
        "the same files resolve otherwise: {specifier:?}"
    );
    for (path, digest) in resolver.reads() {
        require!(
            digest == md5_file(&scratch.0.join(&path)),
            "the digest of {path} is not its bytes' md5"
        );
    }
});
