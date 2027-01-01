//! Module resolution's own cases; the differential corpus that holds it to
//! Python's resolver is `codebase_rag/tests/test_js_ts_engine_resolution.py`.

use std::fs;
use std::path::Path;

use super::files::Files;
use super::jsonc;
use super::paths::{below, normpath, pure};
use std::collections::HashMap;

use super::{missing_marks, tsconfig, Resolved, Resolver};
use crate::engine::js_ts::imports::{Request, Target};
use crate::engine::md5_bytes;
use crate::engine::state::json::{document_kept, Node};
use crate::engine::tests::Scratch;
use crate::engine::Engine;

const PROJECT: &str = "demo";

/// A tree under a scratch folder, each file `(path from the root, text)`.
fn tree(name: &str, files: &[(&str, &str)]) -> Scratch {
    let scratch = Scratch::new(&format!("resolve-{name}"));
    for (path, text) in files {
        let at = scratch.0.join(path);
        fs::create_dir_all(at.parent().unwrap()).unwrap();
        fs::write(at, text).unwrap();
    }
    scratch
}

fn resolved(root: &Path, importer: &str, specifier: &str, require: bool) -> Resolved {
    Resolver::load(root, PROJECT).resolve(importer, specifier, require)
}

fn module(root: &Path, importer: &str, specifier: &str) -> String {
    resolved(root, importer, specifier, false).target.module_qn
}

/// The object `text` holds, as a config's is read.
fn object(text: &str) -> Option<Node> {
    jsonc::document(text).filter(|document| matches!(document, Node::Object(_)))
}

// `test_tsconfig_jsonc.py`'s cases.

const REPRO: &str = r#"{
  "compilerOptions": {
    "jsx": "preserve",
    // path aliases
    "paths": { "@/*": ["./*"] }
  },
  "include": ["next-env.d.ts", "**/*.ts", "**/*.tsx"]
}
"#;
const REPRO_DATA: &str = r#"{"compilerOptions": {"jsx": "preserve", "paths": {"@/*": ["./*"]}},
"include": ["next-env.d.ts", "**/*.ts", "**/*.tsx"]}"#;
const T3_APP: &str = r#"{
  "compilerOptions": {
    /* Base Options: */
    "esModuleInterop": true,
    "skipLibCheck": true,

    /* Path Aliases */
    "baseUrl": ".",
    "paths": {
      "~/*": ["./src/*"]
    }
  },
  "include": ["next-env.d.ts", "**/*.ts", "**/*.tsx", "**/*.cjs", "**/*.js"],
  "exclude": ["node_modules"]
}
"#;
const TANSTACK_START: &str = r#"{
  "include": ["**/*.ts", "**/*.tsx"],
  "compilerOptions": {
    "target": "ES2022",
    /* Bundler mode */
    "moduleResolution": "bundler",
    "baseUrl": ".",
  }
}
"#;
const SCHEMA: &str = r#"{
  "$schema": "https://json.schemastore.org/tsconfig", // the editor schema
  "compilerOptions": { "paths": { "@app/*": ["src/app/*"], }, },
}
"#;
const SLASH_STAR_IN_LINE_COMMENT: &str = r#"{
  "compilerOptions": {
    // aliases: "@/*" maps to the root (see /* below)
    "paths": { "@/*": ["./*"] }
  },
  "include": ["**/*.ts"]
}
"#;
const STRINGS: &str = r#"{
  "a": "ends with a backslash \\",
  "b": "an escaped \" then // and /* inside",
  "c": "a comma before a bracket ,]",
  "d": "*/"
}
"#;

fn json(text: &str) -> crate::engine::state::json::Node {
    document_kept(text).unwrap()
}

#[test]
fn a_path_below_a_folder_is_spelt_from_the_folder_as_given() {
    let found = |path: &str, folder: &str| {
        below(Path::new(path), Path::new(folder)).map(|path| path.to_str().unwrap().to_owned())
    };

    assert_eq!(
        found("./a/../base.json", ".").as_deref(),
        Some("./base.json")
    );
    assert_eq!(found("/r/a/../b.json", "/r").as_deref(), Some("/r/b.json"));
    for (path, folder) in [
        (".", "."),
        ("./a/..", "."),
        ("./../b.json", "."),
        ("/r", "/r"),
        ("/r/../s/b.json", "/r"),
        ("/rest/b.json", "/r"),
        ("../../b.json", ".."),
    ] {
        assert_eq!(found(path, folder), None, "{path} in {folder}");
    }
}

#[test]
fn a_commented_tsconfig_loads_with_its_strings_intact() {
    assert_eq!(object(REPRO), Some(json(REPRO_DATA)));
    let t3 = object(T3_APP).unwrap();
    let options = super::value::get(&t3, "compilerOptions").unwrap();
    assert_eq!(
        super::value::get(options, "paths"),
        Some(&json(r#"{"~/*": ["./src/*"]}"#))
    );
    assert_eq!(super::value::get(options, "baseUrl"), Some(&json(r#"".""#)));
    let tanstack = object(TANSTACK_START).unwrap();
    assert_eq!(
        super::value::get(&tanstack, "include"),
        Some(&json(r#"["**/*.ts", "**/*.tsx"]"#))
    );
    let schema = object(SCHEMA).unwrap();
    assert_eq!(
        super::value::get(&schema, "$schema"),
        Some(&json(r#""https://json.schemastore.org/tsconfig""#))
    );
    let line = object(SLASH_STAR_IN_LINE_COMMENT).unwrap();
    assert_eq!(
        super::value::get(&line, "compilerOptions"),
        Some(&json(r#"{"paths": {"@/*": ["./*"]}}"#))
    );
}

#[test]
fn strings_keep_every_comment_and_comma_lookalike() {
    assert_eq!(object(&format!("// x\n{STRINGS}")), Some(json(STRINGS)));
    assert_eq!(
        object("{\"x\": [1, 2, /* c */ ], // t\n}"),
        Some(json(r#"{"x": [1, 2]}"#))
    );
}

#[test]
fn an_unparseable_or_unreadable_tsconfig_is_none() {
    assert_eq!(
        object(r#"{"compilerOptions": {"paths": {"@/*": ["./*"]}"#),
        None
    );
    let latin1: Vec<u8> = REPRO
        .replace("preserve", "pr\u{e9}serve")
        .chars()
        .map(|c| u8::try_from(u32::from(c)).unwrap())
        .collect();
    assert_eq!(jsonc::read_text(&latin1), None);
}

#[test]
fn a_bom_does_not_lose_the_config() {
    let bom = format!("\u{feff}{REPRO}");
    let text = jsonc::read_text(bom.as_bytes()).unwrap();
    assert_eq!(object(&text), Some(json(REPRO_DATA)));
    // One mark is the encoding's; a second is text, which JSON refuses.
    let twice = format!("\u{feff}{bom}");
    assert_eq!(object(&jsonc::read_text(twice.as_bytes()).unwrap()), None);
}

#[test]
fn plain_json_still_loads_and_what_is_no_object_is_none() {
    let plain = r#"{"compilerOptions": {"baseUrl": "src"}}"#;
    assert_eq!(object(plain), Some(json(plain)));
    assert_eq!(object("[1, 2]"), None);
    // JSON that is no object is not read again as JSONC.
    assert_eq!(object("[1, 2] // x"), None);
}

#[test]
fn the_stripper_leaves_json_as_it_is() {
    for text in [
        REPRO_DATA,
        STRINGS,
        "[]",
        "\"//\"",
        "{\"a\": \"/*\", \"b\": [1,\n2]}",
    ] {
        assert_eq!(jsonc::strip(text), text);
    }
}

#[test]
fn the_stripper_reads_comments_strings_and_commas_as_python_does() {
    // A line comment keeps its line feed; a block comment becomes a space;
    // one never closed runs to the end.
    assert_eq!(jsonc::strip("[1 // c\n,2]"), "[1 \n,2]");
    assert_eq!(jsonc::strip("[1/* c */2]"), "[1 2]");
    assert_eq!(jsonc::strip("[1 /* open"), "[1  ");
    // Python's `str.isspace()` counts U+00A0 and U+001F, so the comma
    // before them and a bracket goes.
    assert_eq!(jsonc::strip("[1,\u{a0}]"), "[1\u{a0}]");
    assert_eq!(jsonc::strip("[1,\u{1f}]"), "[1\u{1f}]");
    assert_eq!(jsonc::strip("[1,x]"), "[1,x]");
    // A string never closed runs to the end, an escaped quote not closing it.
    assert_eq!(jsonc::strip("[\"a\\\"// b"), "[\"a\\\"// b");
    assert_eq!(jsonc::strip("\"\\"), "\"\\");
}

#[test]
fn universal_newlines_end_a_line_comment_at_a_carriage_return() {
    let text = jsonc::read_text(b"{\"a\": 1 // c\r, \"b\": 2}").unwrap();
    assert_eq!(text, "{\"a\": 1 // c\n, \"b\": 2}");
    assert_eq!(object(&text), Some(json(r#"{"a": 1, "b": 2}"#)));
    assert_eq!(jsonc::read_text(b"a\r\nb\rc").as_deref(), Some("a\nb\nc"));
}

#[test]
fn normpath_is_posixpaths() {
    for (path, expected) in [
        ("", "."),
        (".", "."),
        ("./", "."),
        ("/", "/"),
        ("//", "//"),
        ("///", "/"),
        ("//a//b", "//a/b"),
        ("a/../..", ".."),
        ("../x/../..", "../.."),
        ("/../a", "/a"),
        ("a//b/./c/..", "a/b"),
        ("a/b/", "a/b"),
        ("..x", "..x"),
    ] {
        assert_eq!(normpath(path), expected, "{path}");
    }
    assert_eq!(pure("a/./b//c/."), "a/b/c");
    assert_eq!(pure("a/../b"), "a/../b");
}

#[test]
fn a_relative_specifier_names_a_file_or_a_folders_index() {
    let scratch = tree(
        "relative",
        &[
            ("src/util.ts", ""),
            ("src/fmt/index.js", ""),
            ("src/main.ts", ""),
            ("src/a.b.ts", ""),
        ],
    );
    let root = &scratch.0;
    assert_eq!(module(root, "src/main.ts", "./util"), "demo.src.util");
    assert_eq!(module(root, "src/main.ts", "./util.js"), "demo.src.util");
    assert_eq!(module(root, "src/main.ts", "./fmt"), "demo.src.fmt.index");
    assert_eq!(module(root, "src/main.ts", "./a.b"), "demo.src.a.b");
    assert_eq!(module(root, "src/main.ts", "../../../x"), "x");
    // Written with its extension, a folder's index is no file of its name.
    let missing = resolved(root, "src/main.ts", "./fmt.js", false);
    assert_eq!(missing.target.module_qn, "demo.src.fmt");
    assert!(missing.missing == Some(true) && !missing.target.unresolved);
    let nothing = resolved(root, "src/main.ts", "./gone", true);
    assert_eq!(nothing.target.module_qn, "demo.src.gone");
    assert!(nothing.target.unresolved && !nothing.target.is_package);
    // Outside the project nothing is noted.
    assert!(
        !resolved(root, "main.ts", "../gone", false)
            .target
            .unresolved
    );
}

#[test]
fn a_component_keeps_its_extension_and_a_vite_config_names_folders() {
    let scratch = tree(
        "components",
        &[
            (
                "vite.config.mts",
                "export default defineConfig({ resolve: { alias: {\n\
                 '@': fileURLToPath(new URL('./src', import.meta.url)) } } });\n",
            ),
            ("tsconfig.json", r#"{"compilerOptions": {"baseUrl": "."}}"#),
            ("src/Card.vue", ""),
            ("src/Both.ts", ""),
            ("src/Both.vue", ""),
            ("web/vite.config.js", "export default { plugins: [] };\n"),
        ],
    );
    let root = scratch.0.as_path();
    for (specifier, expected) in [
        ("./src/Card", "demo.src.Card.vue"),
        ("./src/Card.vue", "demo.src.Card.vue"),
        ("./src/Both", "demo.src.Both"),
        ("@/Card", "demo.src.Card.vue"),
        ("@/Both.vue", "demo.src.Both.vue"),
        ("src/Card", "demo.src.Card.vue"),
    ] {
        assert_eq!(module(root, "main.ts", specifier), expected, "{specifier}");
    }
    let card = resolved(root, "main.ts", "./src/Card.js", false);
    assert_eq!(card.missing, Some(true));
    // The nearest Vite config sets no alias, and the one above it is not read.
    assert_eq!(module(root, "web/main.ts", "@/Card"), "@.Card");
    let read = Resolver::load(root, PROJECT).reads();
    assert!(read.iter().any(|(path, _)| path == "vite.config.mts"));
}

#[test]
fn a_bare_specifier_is_an_alias_a_base_url_name_a_package_or_external() {
    let scratch = tree(
        "bare",
        &[
            (
                "tsconfig.json",
                r#"{"compilerOptions": {"paths": {"@/*": ["./src/*"], "*": ["src/*"]}}}"#,
            ),
            ("src/util.ts", ""),
            (
                "apps/web/tsconfig.json",
                r#"{"compilerOptions": {"baseUrl": "src"}}"#,
            ),
            ("apps/web/src/lib/format.ts", ""),
            ("apps/web.test.ts", ""),
            ("apps/web/main.ts", ""),
        ],
    );
    let root = &scratch.0;
    assert_eq!(module(root, "main.ts", "@/util"), "demo.src.util");
    // The catch-all names no file for a package's name.
    let lodash = resolved(root, "main.ts", "lodash", false).target;
    assert_eq!(
        (lodash.module_qn.as_str(), lodash.is_package),
        ("lodash", true)
    );
    assert_eq!(
        module(root, "apps/web/main.ts", "lib/format"),
        "demo.apps.web.src.lib.format"
    );
    // A dotted file beside the folder is not governed by its config.
    assert_eq!(module(root, "apps/web.test.ts", "lib/format"), "lib.format");
    let deno = resolved(root, "main.ts", "ext:deno/x", false).target;
    assert_eq!(
        (deno.module_qn.as_str(), deno.is_package),
        ("ext:deno.x", false)
    );
    assert!(
        resolved(root, "main.ts", "NODE:fs", false)
            .target
            .is_package
    );
}

#[test]
fn a_package_maps_a_subpath_through_its_exports() {
    let manifest = r#"{
      "name": "@acme/sdk",
      "exports": {
        ".": {"source": "./src/index.ts", "import": "./dist/index.js", "require": "./dist/index.cjs"},
        "./*": {"import": [null, "./dist/*.js"], "require": "./cjs/*.cjs"},
        "./internal/*": null,
        "./a*": "./src/x.ts"
      }
    }"#;
    let scratch = tree(
        "exports",
        &[
            ("packages/sdk/package.json", manifest),
            ("packages/sdk/src/index.ts", ""),
            ("packages/sdk/src/admin.ts", ""),
            ("packages/sdk/src/x.ts", ""),
            ("packages/sdk/src/internal/a.ts", ""),
            ("packages/sdk/cjs/admin.cjs", ""),
            (
                "apps/tsconfig.json",
                r#"{"compilerOptions": {"customConditions": ["source"]}}"#,
            ),
            ("main.ts", ""),
            ("apps/main.ts", ""),
        ],
    );
    let root = &scratch.0;
    assert_eq!(
        module(root, "main.ts", "@acme/sdk"),
        "demo.packages.sdk.src.index"
    );
    assert_eq!(
        module(root, "apps/main.ts", "@acme/sdk"),
        "demo.packages.sdk.src.index"
    );
    // The longest literal prefix wins alone.
    assert_eq!(
        module(root, "main.ts", "@acme/sdk/admin"),
        "demo.packages.sdk.src.x"
    );
    assert_eq!(module(root, "main.ts", "@acme/sdk/b"), "@acme.sdk.b");
    // A null target blocks the subpath; a require reads the CommonJS side.
    assert!(
        resolved(root, "main.ts", "@acme/sdk/internal/a", false)
            .target
            .is_package
    );
    assert_eq!(
        resolved(root, "main.ts", "@acme/sdk/bdmin", true)
            .target
            .module_qn,
        "@acme.sdk.bdmin"
    );
    assert_eq!(
        module(root, "main.ts", "@acme/sdk-extras"),
        "@acme.sdk-extras"
    );
}

#[test]
fn of_two_patterns_with_one_prefix_the_longer_key_maps_alone() {
    let scratch = tree(
        "longest-key",
        &[
            (
                "packages/sdk/package.json",
                r#"{"name": "sdk", "exports": {"./*": "./old/*.js", "./*.js": "./new/*.js"}}"#,
            ),
            ("packages/sdk/old/a.ts", ""),
            ("packages/sdk/old/a.js.ts", ""),
            ("packages/sdk/old/b.js.ts", ""),
            ("packages/sdk/new/a.ts", ""),
        ],
    );
    let root = &scratch.0;
    assert_eq!(module(root, "main.ts", "sdk/a"), "demo.packages.sdk.old.a");
    assert_eq!(
        module(root, "main.ts", "sdk/a.js"),
        "demo.packages.sdk.new.a"
    );
    // Not the shorter key's file, though it is there.
    assert_eq!(module(root, "main.ts", "sdk/b.js"), "sdk.b.js");
}

#[test]
fn only_the_nearest_config_maps_an_importers_specifiers() {
    let alias = r#"{"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}"#;
    let scratch = tree(
        "nearest-config",
        &[
            ("tsconfig.json", alias),
            ("src/util.ts", ""),
            ("a/b/c/web/tsconfig.json", alias),
            ("a/b/c/web/src/util.ts", ""),
            ("a/b/api/tsconfig.json", alias),
            ("a/b/bare/tsconfig.json", "{}"),
            // Inherited, a table is read from the folder declaring it; an
            // empty one of the config's own replaces it.
            (
                "a/b/heir/tsconfig.json",
                r#"{"extends": "../c/web/tsconfig.json"}"#,
            ),
            (
                "a/b/none/tsconfig.json",
                r#"{"extends": "../c/web/tsconfig.json", "compilerOptions": {"paths": {}}}"#,
            ),
            ("node_modules/dep/tsconfig.json", alias),
        ],
    );
    let root = &scratch.0;
    assert_eq!(module(root, "main.ts", "@/util"), "demo.src.util");
    assert_eq!(module(root, "a/b/main.ts", "@/util"), "demo.src.util");
    let web = "demo.a.b.c.web.src.util";
    assert_eq!(module(root, "a/b/c/web/x/main.ts", "@/util"), web);
    assert_eq!(module(root, "a/b/heir/main.ts", "@/util"), web);
    for sibling in ["api", "bare", "none"] {
        let importer = format!("a/b/{sibling}/main.ts");
        assert_eq!(module(root, &importer, "@/util"), "@.util", "{sibling}");
    }
    // A path the nearest config maps to no file waits for one.
    assert!(
        resolved(root, "a/b/api/main.ts", "@/util", false)
            .target
            .unresolved
    );
    let resolver = Resolver::load(root, PROJECT);
    let found: Vec<&str> = resolver
        .tsconfigs()
        .iter()
        .map(|rules| rules.directory.as_str())
        .collect();
    assert_eq!(
        found,
        [
            "",
            "a/b/api/",
            "a/b/bare/",
            "a/b/c/web/",
            "a/b/heir/",
            "a/b/none/"
        ]
    );
}

#[test]
fn an_extends_naming_a_package_reads_its_config() {
    let alias = |to: &str| format!(r#"{{"compilerOptions": {{"baseUrl": "{to}"}}}}"#);
    let extends = |entry: &str| format!(r#"{{"extends": "{entry}"}}"#);
    let scratch = tree(
        "package-base",
        &[
            (
                "plain/package.json",
                r#"{"name": "plain", "tsconfig": "./own"}"#,
            ),
            ("plain/own.json", &alias("own")),
            ("plain/base.json", &alias("base")),
            ("plain/lib/tsconfig.json", &alias("in")),
            (
                "strict/package.json",
                r#"{"name": "@org/strict", "exports": {"./*": {"require": "./*.json"}, "./up": "../plain/own.json"}}"#,
            ),
            ("strict/base.json", &alias("base")),
            ("a/tsconfig.json", &extends("plain")),
            ("b/tsconfig.json", &extends("plain/base")),
            ("c/tsconfig.json", &extends("plain/lib")),
            ("d/tsconfig.json", &extends("@org/strict/base")),
            ("e/tsconfig.json", &extends("@org/strict/base.json")),
            ("f/tsconfig.json", &extends("@org/strict/up")),
            ("g/tsconfig.json", &extends("plain/../strict/base")),
            ("h/tsconfig.json", &extends("@tsconfig/node20")),
        ],
    );
    let resolver = Resolver::load(&scratch.0, PROJECT);
    let bases: HashMap<&str, Option<&str>> = resolver
        .tsconfigs()
        .iter()
        .map(|rules| (rules.directory.as_str(), rules.base_url.as_deref()))
        .collect();
    let expected = [
        ("a/", Some("plain/own/")),
        ("b/", Some("plain/base/")),
        ("c/", Some("plain/lib/in/")),
        ("d/", Some("strict/base/")),
        ("e/", None),
        ("f/", None),
        ("g/", None),
        ("h/", None),
    ];
    for (directory, base) in expected {
        assert_eq!(bases[directory], base, "{directory}");
    }
}

#[cfg(unix)]
#[test]
fn a_config_a_link_takes_out_of_the_root_sets_no_rule() {
    use std::os::unix::fs::symlink;

    let base = r#"{"compilerOptions": {"baseUrl": "src"}}"#;
    let scratch = tree(
        "outside-config",
        &[
            ("outside.json", base),
            ("repo/shared/inside.json", base),
            ("repo/c/tsconfig.json", r#"{"extends": "./base.json"}"#),
            ("repo/a/x.ts", ""),
            ("repo/b/x.ts", ""),
        ],
    );
    let root = scratch.0.join("repo");
    let outside = scratch.0.join("outside.json");
    symlink(&outside, root.join("a/tsconfig.json")).unwrap();
    symlink(
        root.join("shared/inside.json"),
        root.join("b/tsconfig.json"),
    )
    .unwrap();
    symlink(&outside, root.join("c/base.json")).unwrap();

    let resolver = Resolver::load(&root, PROJECT);
    let read: Vec<(&str, Option<&str>)> = resolver
        .tsconfigs()
        .iter()
        .map(|rules| (rules.path.as_str(), rules.base_url.as_deref()))
        .collect();
    assert_eq!(
        read,
        [
            ("b/tsconfig.json", Some("b/src/")),
            ("c/tsconfig.json", None)
        ]
    );
}

#[cfg(unix)]
#[test]
fn a_manifest_that_is_a_link_out_or_a_pipe_names_no_package() {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;

    let scratch = tree(
        "outside-manifest",
        &[
            ("package.json", r#"{"name": "escaped"}"#),
            ("repo/packages/linked/index.ts", ""),
            ("repo/packages/piped/index.ts", ""),
            ("repo/packages/own/package.json", r#"{"name": "own"}"#),
        ],
    );
    let root = scratch.0.join("repo");
    let linked = root.join("packages/linked/package.json");
    symlink(scratch.0.join("package.json"), linked).unwrap();
    // A link back to the root is not walked, so nothing is found twice.
    symlink(&root, root.join("packages/around")).unwrap();
    let pipe = root.join("packages/piped/package.json");
    let pipe = std::ffi::CString::new(pipe.as_os_str().as_bytes()).unwrap();
    // SAFETY: a path that ends in a NUL, read for the call alone.
    assert_eq!(unsafe { libc::mkfifo(pipe.as_ptr(), 0o600) }, 0);

    let resolver = Resolver::load(&root, PROJECT);

    let names: Vec<&str> = resolver
        .packages()
        .iter()
        .map(|package| package.name.as_str())
        .collect();
    assert_eq!(names, ["own"]);
}

#[test]
fn an_extends_cycle_and_a_climb_past_the_root_end() {
    let climb = vec![".."; 64].join("/");
    let scratch = tree(
        "extends",
        &[
            (
                "tsconfig.json",
                &format!(r#"{{"extends": ["{climb}", "./a.json"]}}"#),
            ),
            ("a.json", r#"{"extends": "./b"}"#),
            ("b.json", r#"{"extends": ["./a.json", "./tsconfig.json"]}"#),
            ("src/x.ts", ""),
        ],
    );
    let resolver = Resolver::load(&scratch.0, PROJECT);
    assert_eq!(resolver.tsconfigs().len(), 1);
    assert_eq!(resolver.tsconfigs()[0].base_url, None);
    assert_eq!(
        resolver.resolve("main.ts", "x", false).target.module_qn,
        "x"
    );
}

#[test]
fn a_manifest_nested_past_any_stack_still_resolves() {
    let mut target = String::from(r#""./src/a.js""#);
    for _ in 0..5_000 {
        target = format!(r#"{{"import": {target}, "require": null}}"#);
    }
    let manifest = format!(r#"{{"name": "s", "exports": {{"./*": {target}}}}}"#);
    let scratch = tree("deep", &[("s/package.json", &manifest), ("s/src/a.ts", "")]);
    assert_eq!(module(&scratch.0, "main.ts", "s/a"), "demo.s.src.a");
}

#[test]
fn each_manifest_and_tsconfig_read_carries_the_md5_of_its_bytes() {
    let manifest = r#"{"name": "s"}"#;
    let config = r#"{"extends": "./base.json"}"#;
    let scratch = tree(
        "reads",
        &[
            ("s/package.json", manifest),
            ("tsconfig.json", config),
            ("base.json", r#"{"compilerOptions": {"baseUrl": "."}}"#),
        ],
    );
    let reads = Resolver::load(&scratch.0, PROJECT).reads();
    let paths: Vec<&str> = reads.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths, ["base.json", "s/package.json", "tsconfig.json"]);
    assert_eq!(
        reads[1].1.as_deref(),
        Some(md5_bytes(manifest.as_bytes()).as_str())
    );
    assert_eq!(
        reads[2].1.as_deref(),
        Some(md5_bytes(config.as_bytes()).as_str())
    );
}

#[test]
fn the_resolution_lines_are_the_hand_offs() {
    let scratch = tree(
        "lines",
        &[
            ("package.json", r#"{"name": "root\ud800"}"#),
            (
                "tsconfig.json",
                r#"{"compilerOptions": {"baseUrl": "./src", "paths": {"@/*": ["x/*"]}, "customConditions": ["b", "a"]}}"#,
            ),
            ("jsconfig.json", "{}"),
        ],
    );
    let mut lines =
        super::super::index_lines::resolution_lines(&Resolver::load(&scratch.0, PROJECT));
    lines.sort();
    assert_eq!(
        lines,
        [
            r#"js_package	root\ud800	{"path":"."}"#,
            r#"js_tsconfig	jsconfig.json	{"order":1,"paths":[]}"#,
            r#"js_tsconfig	tsconfig.json	{"base_url":"./src/","custom_conditions":["a","b"],"order":0,"paths":[["@/","./src/x/",true]]}"#,
        ]
    );
}

#[test]
fn a_module_keeps_the_mark_its_last_specifier_written_whole_gives() {
    let request = |specifier: &str| Request {
        specifier: specifier.to_owned(),
        require: false,
    };
    let answer = |module_qn: &str, missing: Option<bool>| Resolved {
        target: Target {
            module_qn: module_qn.to_owned(),
            is_package: false,
            unresolved: false,
        },
        missing,
    };
    // `./a.b.js` finds only `a.b/index`, `./a/b.js` the file `a/b.ts`: one
    // name, marked then cleared; `./fmt.js` finds only `fmt/index`, and
    // `./fmt`, written without its extension, leaves the mark alone.
    let (dotted, nested, fmt, bare) = (
        request("./a.b.js"),
        request("./a/b.js"),
        request("./fmt.js"),
        request("./fmt"),
    );
    let resolved: HashMap<(&str, &Request), Resolved> = HashMap::from([
        (("demo.x", &dotted), answer("demo.a.b", Some(true))),
        (("demo.y", &nested), answer("demo.a.b", Some(false))),
        (("demo.x", &fmt), answer("demo.fmt", Some(true))),
        (("demo.y", &bare), answer("demo.fmt.index", None)),
    ]);
    let in_order = [
        ("demo.x", &dotted),
        ("demo.x", &fmt),
        ("demo.y", &nested),
        ("demo.y", &bare),
    ];
    let mut missing: Vec<String> = missing_marks(&in_order, &resolved).into_iter().collect();
    missing.sort();
    assert_eq!(missing, ["demo.fmt"]);
    let again = [("demo.y", &nested), ("demo.x", &dotted)];
    assert_eq!(
        missing_marks(&again, &resolved)
            .into_iter()
            .collect::<Vec<_>>(),
        ["demo.a.b"]
    );
}

/// A manifest target spelled with a drive (`C:/elsewhere/x`) replaces the
/// root when joined on Windows: `_repo_relative` refuses what that names,
/// and so does the engine, before it looks at the folder at all.
#[cfg(windows)]
#[test]
fn a_drive_prefixed_manifest_target_names_no_module_outside_the_root() {
    let scratch = tree(
        "drive-target",
        &[("outside/x.ts", ""), ("repo/main.ts", "")],
    );
    let outside = scratch.0.join("outside").join("x");
    let target = outside.to_str().unwrap().replace('\\', "/");
    fs::write(
        scratch.0.join("repo").join("package.json"),
        format!(r#"{{"name": "pkg", "main": "{target}"}}"#),
    )
    .unwrap();
    let found = module(&scratch.0.join("repo"), "main.ts", "pkg");
    assert!(!found.contains("outside"), "{found}");
}

#[test]
fn a_deep_acyclic_extends_chain_resolves_without_stack_overflow() {
    let scratch = Scratch::new("resolve-deep-extends");
    let depth = 1_500;
    fs::write(
        scratch.0.join("tsconfig.json"),
        r#"{"extends": "./c0.json"}"#,
    )
    .unwrap();
    for index in 0..depth {
        let body = if index + 1 == depth {
            r#"{"compilerOptions": {"baseUrl": "./src", "customConditions": ["deep"]}}"#.to_owned()
        } else {
            format!(r#"{{"extends": "./c{}.json"}}"#, index + 1)
        };
        fs::write(scratch.0.join(format!("c{index}.json")), body).unwrap();
    }
    fs::create_dir_all(scratch.0.join("src")).unwrap();
    fs::write(scratch.0.join("src/widget.ts"), "").unwrap();
    fs::write(scratch.0.join("main.ts"), "").unwrap();

    let resolver = Resolver::load(&scratch.0, PROJECT);
    assert_eq!(resolver.tsconfigs()[0].base_url.as_deref(), Some("./src/"));
    assert!(resolver.tsconfigs()[0].custom_conditions.contains("deep"));
    assert_eq!(
        resolver
            .resolve("main.ts", "widget", false)
            .target
            .module_qn,
        "demo.src.widget"
    );
}

#[test]
fn a_diamond_extends_graph_is_linear_and_cycles_do_not_poison_siblings() {
    // 25-layer diamond with neither option set: exponential without memoization.
    let diamond = Scratch::new("resolve-diamond-extends");
    let layers = 25;
    fs::write(
        diamond.0.join("tsconfig.json"),
        r#"{"extends": ["./d0_a.json", "./d0_b.json"]}"#,
    )
    .unwrap();
    for layer in 0..layers {
        let body = if layer + 1 == layers {
            "{}".to_owned()
        } else {
            format!(
                r#"{{"extends": ["./d{}_a.json", "./d{}_b.json"]}}"#,
                layer + 1,
                layer + 1
            )
        };
        fs::write(diamond.0.join(format!("d{layer}_a.json")), &body).unwrap();
        fs::write(diamond.0.join(format!("d{layer}_b.json")), &body).unwrap();
    }
    let loaded = Resolver::load(&diamond.0, PROJECT);
    assert_eq!(loaded.tsconfigs()[0].base_url, None);
    assert!(loaded.tsconfigs()[0].custom_conditions.is_empty());

    // A cycle-pruned lookup of `shared.json` via `a.json` must not cache None
    // and poison `sub/tsconfig.json`'s later inheritance through `shared.json`.
    let cyclic = tree(
        "cycle-no-poison",
        &[
            ("tsconfig.json", r#"{"extends": "./a.json"}"#),
            (
                "a.json",
                r#"{"extends": ["./winner.json", "./shared.json"]}"#,
            ),
            ("shared.json", r#"{"extends": "./a.json"}"#),
            (
                "winner.json",
                r#"{"compilerOptions": {"baseUrl": "./src", "customConditions": ["win"]}}"#,
            ),
            ("sub/tsconfig.json", r#"{"extends": "../shared.json"}"#),
        ],
    );
    let resolver = Resolver::load(&cyclic.0, PROJECT);
    assert_eq!(resolver.tsconfigs().len(), 2);
    for rules in resolver.tsconfigs() {
        assert_eq!(rules.base_url.as_deref(), Some("./src/"));
        assert!(rules.custom_conditions.contains("win"));
    }
}

#[test]
fn mutual_extends_cycle_does_not_cache_pruned_result_for_peer() {
    let scratch = tree(
        "mutual-cycle",
        &[
            (
                "tsconfig.json",
                r#"{"extends": ["./a-base.json", "./sub/tsconfig.json"]}"#,
            ),
            (
                "sub/tsconfig.json",
                r#"{"extends": ["../b-base.json", "../tsconfig.json"]}"#,
            ),
            (
                "a-base.json",
                r#"{"compilerOptions": {"baseUrl": "./src-a", "customConditions": ["a"]}}"#,
            ),
            (
                "b-base.json",
                r#"{"compilerOptions": {"baseUrl": "./src-b", "customConditions": ["b"]}}"#,
            ),
        ],
    );
    let resolver = Resolver::load(&scratch.0, PROJECT);
    assert_eq!(resolver.tsconfigs().len(), 2);
    assert_eq!(resolver.tsconfigs()[0].path, "tsconfig.json");
    assert_eq!(
        resolver.tsconfigs()[0].base_url.as_deref(),
        Some("./src-b/")
    );
    assert!(resolver.tsconfigs()[0].custom_conditions.contains("b"));
    assert!(!resolver.tsconfigs()[0].custom_conditions.contains("a"));
    assert_eq!(resolver.tsconfigs()[1].path, "sub/tsconfig.json");
    assert_eq!(
        resolver.tsconfigs()[1].base_url.as_deref(),
        Some("./src-a/")
    );
    assert!(resolver.tsconfigs()[1].custom_conditions.contains("a"));
    assert!(!resolver.tsconfigs()[1].custom_conditions.contains("b"));
}

#[cfg(unix)]
#[test]
fn a_symlink_extends_target_records_the_resolved_in_repo_key() {
    use std::os::unix::fs::symlink;

    let shared = r#"{"compilerOptions": {"baseUrl": "../src"}}"#;
    let scratch = tree(
        "symlink-extends",
        &[
            ("tsconfig.json", r#"{"extends": "./link.json"}"#),
            ("config/shared.json", shared),
            ("src/util.ts", ""),
        ],
    );
    symlink(
        scratch.0.join("config/shared.json"),
        scratch.0.join("link.json"),
    )
    .unwrap();

    let resolver = Resolver::load(&scratch.0, PROJECT);
    let reads: HashMap<String, Option<String>> = resolver.reads().into_iter().collect();
    assert!(
        !reads.contains_key("link.json"),
        "reads should key by resolved target, not symlink: {reads:?}"
    );
    assert_eq!(
        reads.get("config/shared.json").and_then(|d| d.as_deref()),
        Some(md5_bytes(shared.as_bytes()).as_str())
    );
}

#[test]
fn a_config_extending_package_json_caches_the_first_read_digest() {
    let version_a = r#"{"name": "demo", "compilerOptions": {"baseUrl": "./src"}}"#;
    let version_b = r#"{"name": "demo", "compilerOptions": {"baseUrl": "./other"}}"#;
    let scratch = tree("cached-read", &[("package.json", version_a)]);
    let files = super::files::Files::new(&scratch.0);
    let manifest = scratch.0.join("package.json");

    assert_eq!(files.read_text(&manifest).as_deref(), Some(version_a));
    fs::write(&manifest, version_b).unwrap();
    assert_eq!(files.read_text(&manifest).as_deref(), Some(version_a));

    let reads: HashMap<String, Option<String>> = files.reads().into_iter().collect();
    assert_eq!(
        reads.get("package.json").and_then(|d| d.as_deref()),
        Some(md5_bytes(version_a.as_bytes()).as_str())
    );
}

#[test]
fn a_manifest_read_for_its_name_serves_its_exports_too() {
    // Read again for them, a manifest unreadable for a moment would say it
    // exports nothing, and the import would take `src/index.ts` with no
    // mark for the next sync to try again.
    let manifest = "packages/a/package.json";
    let scratch = tree(
        "one-manifest-read",
        &[
            (
                manifest,
                r#"{"name": "@acme/a", "exports": {".": "./src/main.ts"}}"#,
            ),
            ("packages/a/src/main.ts", ""),
            ("packages/a/src/index.ts", ""),
            ("main.ts", ""),
        ],
    );
    let resolver = Resolver::load(&scratch.0, PROJECT);
    fs::remove_file(scratch.0.join(manifest)).unwrap();

    let found = resolver.resolve("main.ts", "@acme/a", false);

    assert_eq!(found.target.module_qn, "demo.packages.a.src.main");
}

/// What each import of `main.ts` names, by its specifier and whether a
/// `require` makes it: a module from the root, or none of the project's.
fn assert_modules(root: &Path, cases: &[(&str, bool, Option<&str>)]) {
    let resolver = Resolver::load(root, PROJECT);
    for (specifier, require, expected) in cases {
        let found = resolver.resolve("main.ts", specifier, *require).target;
        let module = (!found.is_package).then_some(found.module_qn);
        let expected = expected.map(|module| format!("{PROJECT}.{module}"));
        assert_eq!(module, expected, "{specifier} require={require}");
    }
}

/// A package `@acme/sdk` with these `exports` and files, each empty.
fn sdk(name: &str, exports: &str, files: &[&str]) -> Scratch {
    let manifest =
        format!(r#"{{"name": "@acme/sdk", "main": "./src/legacy.ts", "exports": {exports}}}"#);
    let files: Vec<String> = files
        .iter()
        .map(|file| format!("packages/sdk/{file}"))
        .collect();
    let mut tree_files = vec![
        ("packages/sdk/package.json", manifest.as_str()),
        ("packages/sdk/src/legacy.ts", ""),
        ("main.ts", ""),
    ];
    tree_files.extend(files.iter().map(|file| (file.as_str(), "")));
    tree(name, &tree_files)
}

#[test]
fn an_exact_export_then_the_longest_pattern_maps_and_a_source_stands_for_its_build() {
    let scratch = sdk(
        "exports-order",
        r#"{
          "./*": "./dist/*.js",
          "./openapi/*": "./dist/gen/openapi/*/index.js",
          "./a/b*": "./src/wrong.ts",
          "./a/b": "./src/right.ts",
          "./missing": "./src/missing.ts"
        }"#,
        &[
            "gen/openapi/admin/index.ts",
            "src/admin.ts",
            "src/wrong.ts",
            "src/right.ts",
            "dist/admin.js",
        ],
    );

    assert_modules(
        &scratch.0,
        &[
            (
                "@acme/sdk/openapi/admin",
                false,
                Some("packages.sdk.gen.openapi.admin.index"),
            ),
            ("@acme/sdk/admin", false, Some("packages.sdk.src.admin")),
            ("@acme/sdk/a/b", false, Some("packages.sdk.src.right")),
            ("@acme/sdk/missing", false, None),
        ],
    );
}

#[test]
fn an_export_s_first_condition_that_holds_decides_by_the_module_system() {
    let scratch = sdk(
        "exports-conditions",
        r#"{
          "./admin": {"types": "./src/declarations.ts", "require": "./src/cjs/admin.ts", "import": "./src/esm/admin.ts"},
          "./ordered": {"default": "./src/universal.ts", "import": "./src/esm/admin.ts"},
          "./nested": {"import": {"browser": "./src/browser.ts"}, "default": "./src/fallback.ts"},
          "./cjs_only": {"import": "./src/missing.ts", "require": "./src/cjs/admin.ts"},
          "./env": {"browser": "./src/browser.ts"},
          "./listed": [null, {"import": null}, "./src/fallback.ts"]
        }"#,
        &[
            "src/declarations.ts",
            "src/cjs/admin.ts",
            "src/esm/admin.ts",
            "src/universal.ts",
            "src/browser.ts",
            "src/fallback.ts",
        ],
    );

    assert_modules(
        &scratch.0,
        &[
            ("@acme/sdk/admin", false, Some("packages.sdk.src.esm.admin")),
            ("@acme/sdk/admin", true, Some("packages.sdk.src.cjs.admin")),
            (
                "@acme/sdk/ordered",
                false,
                Some("packages.sdk.src.universal"),
            ),
            ("@acme/sdk/nested", false, Some("packages.sdk.src.fallback")),
            // The first that holds decides, though its file is missing.
            ("@acme/sdk/cjs_only", false, None),
            (
                "@acme/sdk/cjs_only",
                true,
                Some("packages.sdk.src.cjs.admin"),
            ),
            ("@acme/sdk/env", false, None),
            ("@acme/sdk/listed", false, Some("packages.sdk.src.fallback")),
            // `exports` names no entry of its own, and `main` is not read.
            ("@acme/sdk", false, None),
        ],
    );
}

#[test]
fn conditions_that_are_the_whole_of_exports_name_the_package_alone() {
    let scratch = sdk(
        "exports-root",
        r#"{"import": "./dist/entry.js"}"#,
        &["src/entry.ts", "src/admin.ts"],
    );

    assert_modules(
        &scratch.0,
        &[
            ("@acme/sdk", false, Some("packages.sdk.src.entry")),
            ("@acme/sdk/admin", false, None),
        ],
    );
}

#[test]
fn a_target_out_of_its_package_or_no_path_can_hold_names_nothing() {
    for (name, main, expected) in [
        ("escape", "../shared/index.js", None),
        ("nul", "./src\\u0000/index.js", None),
        ("surrogate", "./src\\ud800/index.js", None),
        (
            "hidden",
            "./.generated/index.js",
            Some("packages.sdk..generated.index"),
        ),
    ] {
        let manifest = format!(r#"{{"name": "@acme/sdk", "main": "{main}"}}"#);
        let scratch = tree(
            &format!("target-{name}"),
            &[
                ("packages/sdk/package.json", manifest.as_str()),
                ("packages/shared/index.ts", ""),
                ("packages/sdk/.generated/index.ts", ""),
                ("main.ts", ""),
            ],
        );

        assert_modules(&scratch.0, &[("@acme/sdk", false, expected)]);
    }
}

#[test]
fn the_packages_are_each_named_manifest_outside_node_modules_longest_name_first() {
    let scratch = tree(
        "packages-order",
        &[
            ("packages/sdk/package.json", r#"{"name": "@acme/sdk"}"#),
            // A byte order mark before the text loses nothing.
            (
                "packages/inner/package.json",
                "\u{feff}{\"name\": \"@acme/sdk-inner\"}",
            ),
            (
                "node_modules/@acme/sdk/package.json",
                r#"{"name": "@acme/sdk"}"#,
            ),
            ("bad_empty/package.json", "{}"),
            ("bad_json/package.json", "{not json"),
            ("apps/copyB/package.json", r#"{"name": "@acme/dup"}"#),
            ("apps/copyA/package.json", r#"{"name": "@acme/dup"}"#),
        ],
    );
    let resolver = Resolver::load(&scratch.0, PROJECT);

    let packages: Vec<(&str, &str)> = resolver
        .packages()
        .iter()
        .map(|package| (package.name.as_str(), package.directory.as_str()))
        .collect();

    assert_eq!(
        packages,
        [
            ("@acme/sdk-inner", "packages/inner"),
            ("@acme/dup", "apps/copyA"),
            ("@acme/dup", "apps/copyB"),
            ("@acme/sdk", "packages/sdk"),
        ]
    );
}

#[test]
fn a_config_governs_its_own_folder_and_no_dotted_namesake() {
    // `packages/app.test.ts` and a file of `packages/app/` have names that
    // start alike, and so have the files of `a.b/` and `a/b/`.
    let base = |folder: &str| format!(r#"{{"compilerOptions": {{"baseUrl": "{folder}"}}}}"#);
    let (src, lib) = (base("src"), base("lib"));
    let scratch = tree(
        "dotted-siblings",
        &[
            ("packages/app/tsconfig.json", src.as_str()),
            ("packages/app/src/util.ts", ""),
            ("packages/app/main.ts", ""),
            ("packages/app.test.ts", ""),
            ("a.b/tsconfig.json", lib.as_str()),
            ("a.b/lib/util.ts", ""),
            ("a/b/tsconfig.json", src.as_str()),
            ("a/b/src/util.ts", ""),
            ("a/b/main.ts", ""),
        ],
    );

    for (importer, expected) in [
        ("packages/app/main.ts", "demo.packages.app.src.util"),
        ("packages/app.test.ts", "util"),
        ("a/b/main.ts", "demo.a.b.src.util"),
    ] {
        assert_eq!(module(&scratch.0, importer, "util"), expected, "{importer}");
    }
}

#[test]
fn a_base_url_that_is_no_string_leaves_the_extended_one() {
    for declared in ["1", "true", r#"["src"]"#, r#"{"x": "src"}"#] {
        let config = format!(
            r#"{{"extends": "./tsconfig.base.json", "compilerOptions": {{"baseUrl": {declared}, "paths": {{"@/*": ["lib/*"]}}}}}}"#
        );
        let scratch = tree(
            "base-url-kind",
            &[
                (
                    "tsconfig.base.json",
                    r#"{"compilerOptions": {"baseUrl": "src"}}"#,
                ),
                ("tsconfig.json", config.as_str()),
                ("src/util.ts", ""),
                ("lib/format.ts", ""),
                ("main.ts", ""),
            ],
        );

        assert_modules(
            &scratch.0,
            &[
                ("util", false, Some("src.util")),
                ("@/format", false, Some("lib.format")),
            ],
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_target_naming_a_file_that_is_not_utf8_names_nothing() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    // The walk leaves such a file out, so no module has its name.
    let scratch = tree(
        "undecodable",
        &[
            (
                "packages/sdk/package.json",
                r#"{"name": "@acme/sdk", "exports": {"./admin": "./src/admin\udcff.js"}}"#,
            ),
            (
                "tsconfig.json",
                r#"{"compilerOptions": {"paths": {"@admin": ["./src/admin\udcff.ts"]}}}"#,
            ),
            ("packages/sdk/src/index.ts", ""),
            ("src/index.ts", ""),
            ("main.ts", ""),
        ],
    );
    for folder in ["packages/sdk/src", "src"] {
        let name = OsStr::from_bytes(b"admin\xff.ts");
        fs::write(scratch.0.join(folder).join(name), "").unwrap();
    }

    assert_modules(
        &scratch.0,
        &[("@acme/sdk/admin", false, None), ("@admin", false, None)],
    );
}

/// A folder link back up doubles the ways down to a config at each step: with
/// two of them the walk of its chain never ended, so an index hung.
#[cfg(unix)]
#[test]
fn a_chain_through_folder_links_back_up_ends() {
    let scratch = tree(
        "links-back-up",
        &[
            (
                "tsconfig.json",
                r#"{"extends": ["./a/tsconfig.json", "./b/tsconfig.json", "./base.json"]}"#,
            ),
            ("base.json", r#"{"compilerOptions": {"baseUrl": "src"}}"#),
            ("src/util.ts", "export const util = 1;"),
        ],
    );
    for name in ["a", "b"] {
        std::os::unix::fs::symlink(".", scratch.0.join(name)).unwrap();
    }
    assert_eq!(module(&scratch.0, "main.ts", "util"), "demo.src.util");
    let (_, learnt) = tsconfig::read(&Files::new(&scratch.0), 100);
    assert!(!learnt.cut);
}

#[test]
fn a_file_awaits_a_module_its_bare_specifiers_name_now() {
    let scratch = tree(
        "awaiting",
        &[
            (
                "app/tsconfig.json",
                r#"{"compilerOptions": {"baseUrl": "src", "paths": {"@/*": ["lib/*"]}}}"#,
            ),
            ("app/src/lib/late.ts", "export const late = 1;"),
            ("app/src/util/index.ts", "export const util = 1;"),
            ("app/src/Card.vue", "<script></script>"),
            (
                "sdk/package.json",
                r#"{"name": "@acme/sdk", "exports": {"./a": {"require": "./cjs.ts", "import": "./esm.ts"}}}"#,
            ),
            ("sdk/cjs.ts", "export const a = 1;"),
            ("sdk/esm.ts", "export const a = 1;"),
        ],
    );
    let resolver = Resolver::load(&scratch.0, "demo");
    let engine = Engine::new(1).unwrap();
    let ask = |importer: &str, specifiers: &[&str], modules: &[&str]| {
        let specifiers = specifiers.iter().map(|one| (*one).to_owned()).collect();
        let modules = modules.iter().map(|one| (*one).to_owned()).collect();
        resolver.awaiting(&engine, &[(importer.to_owned(), specifiers)], &modules)[0]
    };
    let main = "app/main.ts";
    // An alias, the base folder, a folder's index, a component, and a
    // package's entry for either module system.
    assert!(ask(main, &["react", "@/late"], &["app/src/lib/late"]));
    assert!(ask(main, &["lib/late"], &["app/src/lib/late"]));
    assert!(ask(main, &["util"], &["app/src/util/index"]));
    assert!(ask(main, &["Card"], &["app/src/Card.vue"]));
    assert!(ask("web/x.ts", &["@acme/sdk/a"], &["sdk/cjs"]));
    assert!(ask("web/x.ts", &["@acme/sdk/a"], &["sdk/esm"]));
    // Named by no rule from there, another module, one no file holds, a
    // folder whose name only starts alike.
    assert!(!ask("web/x.ts", &["@/late"], &["app/src/lib/late"]));
    assert!(!ask(main, &["@/late"], &["app/src/lib/other"]));
    assert!(!ask(main, &["@/gone"], &["app/src/lib/gone"]));
    assert!(!ask("web/x.ts", &["@acme/sdk/a"], &["sdk-old/cjs"]));
    assert!(!ask(main, &[], &["app/src/lib/late"]));
}
