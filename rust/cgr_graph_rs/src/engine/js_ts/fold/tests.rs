//! The fold on small projects: names across files, names other languages
//! hold, TypeScript's twins, bases named as the walk stood and again at
//! stage 6, JS/TS's own tables and the index lines.
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` holds the
//! fold to Python's registries on every JS/TS source the tests write.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{fold, CompilerBases, Filled, Folded, Inputs, Read};
use crate::engine::base_search::{Other, Others};
use crate::engine::ignore::IgnoreRules;
use crate::engine::js_ts::facts::Groups;
use crate::engine::js_ts::imports::{Request, Target};
use crate::engine::js_ts::resolve::{Answered, FoldTargets, Resolver};
use crate::engine::js_ts::tables::ExportKind;
use crate::engine::js_ts::{index_lines, HeldBytes, Live, Prepared, Sources, WalkRules};
use crate::engine::merge::{Held, Label, NamingInputs, NamingRules, ProjectIndex};
use crate::engine::tests::Scratch;
use crate::engine::{md5_bytes, Engine};
use crate::trees::tests::rules;

const PROJECT: &str = "proj";
/// How many layers of two converging `export *` paths a base's lookup
/// crosses before a barrel leads back to the first: each path walked again
/// would take minutes on a debug build.
const LAYERS: usize = 22;
/// What folding them may take on a debug build, far past what it takes.
const BUDGET: Duration = Duration::from_secs(10);
/// A specifier the stand-in resolver resolves to nothing.
const NOWHERE: &str = "nowhere";

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

pub(crate) fn naming() -> NamingRules {
    let languages = [
        (".py", "python"),
        (".js", "javascript"),
        (".ts", "typescript"),
        (".tsx", "tsx"),
    ];
    NamingRules::new(
        languages
            .iter()
            .map(|(ext, language)| ((*ext).to_owned(), (*language).to_owned()))
            .collect(),
        &[strings(&["javascript", "typescript", "tsx"])],
        strings(&[".d.ts", ".tsx", ".ts", ".js"]),
        ".d.",
        strings(&["__init__.py"]),
        ".ipynb".to_owned(),
    )
}

/// What a relative specifier names from `module_qn`: the module of the
/// same folder by its stem, else an external name.
fn target(module_qn: &str, request: &Request) -> Target {
    let module_qn = match request.specifier.strip_prefix("./") {
        _ if request.specifier == NOWHERE => String::new(),
        Some(stem) => {
            let folder = module_qn
                .rfind('.')
                .map_or(module_qn, |at| &module_qn[..at]);
            format!("{folder}.{}", stem.replace('/', "."))
        }
        None => request.specifier.clone(),
    };
    Target {
        module_qn,
        is_package: false,
        unresolved: false,
    }
}

/// Each `(path, source)` of `files` written under `scratch` and claimed in
/// that order.
fn claimed(scratch: &Scratch, files: &[(&str, &str)]) -> Vec<(usize, String, String)> {
    let mut claims = Vec::new();
    for (walk_index, (path, source)) in files.iter().enumerate() {
        let file = scratch.0.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, source).unwrap();
        let language = match path.rsplit('.').next() {
            Some("ts") => "typescript",
            Some("js") => "javascript",
            _ => "python",
        };
        claims.push((walk_index, (*path).to_owned(), language.to_owned()));
    }
    claims
}

/// The fold of `files`, each `(path, source)` claimed in that order, with
/// what other languages hold and declare.
pub(crate) fn folded(
    name: &str,
    files: &[(&str, &str)],
    held: Vec<(Held, Option<Label>)>,
    others: Vec<Other>,
) -> (ProjectIndex, Vec<Folded>) {
    folded_with(name, files, (held, others), Groups::default())
}

/// `folded`, its definitions' members read for `groups`.
pub(crate) fn folded_with(
    name: &str,
    files: &[(&str, &str)],
    (held, others): (Vec<(Held, Option<Label>)>, Vec<Other>),
    groups: Groups,
) -> (ProjectIndex, Vec<Folded>) {
    folded_between(name, files, (held, others), groups, |_| {})
}

/// `folded_with`, with `between` done to the files' root once the pool read
/// them and before the fold.
fn folded_between(
    name: &str,
    files: &[(&str, &str)],
    (held, others): (Vec<(Held, Option<Label>)>, Vec<Other>),
    groups: Groups,
    between: impl FnOnce(&Path),
) -> (ProjectIndex, Vec<Folded>) {
    let scratch = Scratch::new(name);
    let (index, files, _) = filled(&scratch, files, (held, others), groups, between);
    (index, files)
}

/// The fold of `files` written under `scratch`, which a caller that reads
/// them again keeps.
pub(in crate::engine) fn filled(
    scratch: &Scratch,
    files: &[(&str, &str)],
    (held, others): (Vec<(Held, Option<Label>)>, Vec<Other>),
    groups: Groups,
    between: impl FnOnce(&Path),
) -> Filled {
    let compiler = CompilerBases::new();
    filled_compiled(scratch, files, (held, others), groups, between, &compiler)
}

/// `filled`, with what the TypeScript compiler says the files' bases name.
fn filled_compiled(
    scratch: &Scratch,
    files: &[(&str, &str)],
    (held, others): (Vec<(Held, Option<Label>)>, Vec<Other>),
    groups: Groups,
    between: impl FnOnce(&Path),
    compiler: &CompilerBases,
) -> Filled {
    let naming = naming();
    let claims = claimed(scratch, files);
    let ignore = IgnoreRules::new([""; 0], [""; 0]);
    let inputs = NamingInputs {
        root: &scratch.0,
        project_name: PROJECT,
        rules: &ignore,
        naming: &naming,
        dot_suffix: false,
    };
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups,
    };
    let prepared = Engine::new(1)
        .unwrap()
        .js_ts_prepare(claims, &inputs, &walk, &Sources::new(), None)
        .unwrap();
    let mut targets = HashMap::new();
    for file in &prepared.files {
        let requests = file.steps.iter().filter_map(|step| step.request()).chain(
            file.exports
                .iter()
                .filter_map(|export| export.request.as_ref()),
        );
        for request in requests {
            let key = (file.path.clone(), request.clone());
            targets.insert(key, target(&file.module_qn, request));
        }
    }
    between(&scratch.0);
    let others = Others::new(others);
    let missing = HashSet::new();
    let sources = Sources::new();
    let fold_inputs = Inputs {
        root: &scratch.0,
        sources: &sources,
        targets: &targets,
        held,
        others: &others,
        missing: &missing,
        naming: &inputs,
        rules: &walk,
        compiler,
    };
    fold(prepared.index, prepared.files, &fold_inputs)
}

fn names(folded: &Folded) -> Vec<String> {
    folded
        .extracted
        .rows
        .iter()
        .skip(1)
        .map(|row| row.qualified_name.clone())
        .collect()
}

fn held(qualified_name: &str, label: Label) -> (Held, Option<Label>) {
    let held = Held {
        qualified_name: qualified_name.to_owned(),
        natural: qualified_name.to_owned(),
        line: 0,
        column: 0,
        origin: None,
    };
    (held, Some(label))
}

#[test]
fn a_name_an_earlier_file_took_makes_the_later_file_read_again() {
    let (index, files) = folded(
        "fold-clash",
        &[
            ("foo.ts", "export class bar { baz() {} }\n"),
            ("foo/bar.ts", "export function baz() {}\n"),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(
        files.iter().map(|file| file.reread).collect::<Vec<_>>(),
        [false, true]
    );
    assert_eq!(names(&files[1]), ["proj.foo.bar.baz@1"]);
    assert_eq!(
        index.registry.label("proj.foo.bar.baz"),
        Some(Label::Method)
    );
    assert_eq!(
        index.registry.label("proj.foo.bar.baz@1"),
        Some(Label::Function)
    );
}

#[test]
fn a_file_read_again_is_read_from_the_disk_and_falls_back_when_it_changed() {
    // Both later files clash with an earlier one's names, so the fold reads
    // them again. The one left alone is read as the pool read it, its md5
    // kept. The one edited in between is neither read: its tables are the
    // first bytes' and its definitions would be the new ones', so a class
    // of the edit would extend what the first bytes imported. It holds
    // nothing in the run's index, and its md5 is none pass 2 took, so the
    // run keeps pass 2's rows for it.
    let unchanged = "export function r() {}\n";
    let (index, files) = folded_between(
        "fold-changed",
        &[
            ("foo.ts", "export class bar { baz() {} }\n"),
            (
                "foo/bar.ts",
                "import { A } from './a';\nexport { A };\nexport function baz() {}\n",
            ),
            ("zed.ts", "export class q { r() {} }\n"),
            ("zed/q.ts", unchanged),
        ],
        (Vec::new(), Vec::new()),
        Groups::default(),
        |root| fs::write(root.join("foo/bar.ts"), "export class baz extends A {}\n").unwrap(),
    );

    assert_eq!(
        files.iter().map(|file| file.reread).collect::<Vec<_>>(),
        [false, true, false, true]
    );
    assert!(names(&files[1]).is_empty(), "{:?}", names(&files[1]));
    assert!(files[1].exports.is_empty());
    assert!(files[1].imports.mapping.is_empty());
    assert_eq!(files[1].digest, "");
    assert!(!index.parents.contains_key("proj.foo.bar.baz@1"));
    assert_eq!(index.registry.label("proj.foo.bar.baz@1"), None);
    assert_eq!(names(&files[3]), ["proj.zed.q.r@1"]);
    assert_eq!(files[3].digest, md5_bytes(unchanged.as_bytes()));
}

#[test]
fn a_file_no_earlier_name_touches_keeps_its_read() {
    let (_, files) = folded(
        "fold-kept",
        &[
            ("a.ts", "function f() {}\nfunction f() {}\n"),
            ("b.ts", "function f() {}\n"),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert!(files.iter().all(|file| !file.reread));
    assert_eq!(names(&files[0]), ["proj.a.f", "proj.a.f@2"]);
    assert_eq!(names(&files[1]), ["proj.b.f"]);
}

#[test]
fn a_name_another_language_holds_takes_its_variant_and_its_twin() {
    let (index, files) = folded(
        "fold-held",
        &[(
            "util/x.ts",
            "export function f() {}\nexport interface I {}\nexport class C {}\n",
        )],
        vec![
            held("proj.util.x.f", Label::Method),
            held("proj.util.x.I", Label::Class),
        ],
        Vec::new(),
    );

    assert!(files[0].reread);
    assert_eq!(
        names(&files[0]),
        ["proj.util.x.f@1", "proj.util.x.I", "proj.util.x.C"]
    );
    let text = index_lines::text(&index, &files);
    // The interface is the held class's twin: the entry is the class's.
    assert!(!text.contains("definition\tproj.util.x.I\t"));
    assert!(text.contains("definition\tproj.util.x.f@1\t{\"label\":\"Function\"}\n"));
}

#[test]
fn a_type_and_a_value_of_one_name_in_two_files_both_keep_it() {
    let (index, files) = folded(
        "fold-twins",
        &[
            (
                "foo.ts",
                "export namespace bar { export function X() {} }\n",
            ),
            (
                "foo/bar.ts",
                "export interface X { a: number }\nclass X {}\n",
            ),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(names(&files[1]), ["proj.foo.bar.X", "proj.foo.bar.X@2"]);
    // A namespace's function is its member, a value.
    assert_eq!(index.registry.entry("proj.foo.bar.X"), Some(Label::Method));
    assert_eq!(
        index.registry.twin("proj.foo.bar.X"),
        Some(Label::Interface)
    );
}

#[test]
fn bases_are_named_as_the_walk_stood_then_again_at_stage_six() {
    let (index, files) = folded(
        "fold-bases",
        &[
            ("a.ts", "class A extends B {}\nclass C extends Error {}\n"),
            ("b.ts", "class B {}\n"),
            ("c.ts", "class D extends B {}\nclass E extends Missing {}\n"),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(
        files[0].parents,
        [
            (strings(&["proj.a.B"]), Vec::new()),
            (strings(&["proj.a.Error"]), Vec::new()),
        ]
    );
    assert_eq!(files[2].parents[0].0, ["proj.b.B"]);
    let parents = |class: &str| index.parents[class].clone();
    assert_eq!(parents("proj.a.A"), ["proj.b.B"]);
    assert_eq!(parents("proj.a.C"), ["builtin.Error"]);
    assert_eq!(parents("proj.c.D"), ["proj.b.B"]);
    assert_eq!(parents("proj.c.E"), ["Missing"]);
}

#[test]
fn another_languages_base_is_seen_once_its_file_was_walked() {
    let others = vec![Other {
        qualified_name: "proj.base.Base".to_owned(),
        label: "Class".to_owned(),
        walk_index: 1,
        names: strings(&["Base"]),
    }];
    let (index, files) = folded(
        "fold-others",
        &[
            ("app.ts", "class A extends Base {}\n"),
            ("base.py", "class Base:\n    pass\n"),
            ("zapp.ts", "class Z extends Base {}\n"),
        ],
        Vec::new(),
        others,
    );

    assert_eq!(files[0].parents[0].0, ["proj.app.Base"]);
    assert_eq!(files[1].parents[0].0, ["proj.base.Base"]);
    assert_eq!(index.parents["proj.app.A"], ["proj.base.Base"]);
}

#[test]
fn a_base_a_barrel_renames_is_followed_to_its_class() {
    let (index, _) = folded(
        "fold-barrels",
        &[
            ("index.ts", "export { Animal as Base } from './animal';\n"),
            ("animal.ts", "export class Animal {}\n"),
            (
                "dog.ts",
                "import { Base } from './index';\nclass Dog extends Base {}\n",
            ),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(index.parents["proj.dog.Dog"], ["proj.animal.Animal"]);
}

#[test]
fn a_base_read_through_an_export_assignment_is_what_the_import_reads() {
    // An import of `obj`'s default reads the whole object, which is no
    // class; a property lookup of `default` reads the class of that name.
    let (index, _) = folded(
        "fold-export-assignment",
        &[
            ("box.ts", "class Box {}\nexport = Box;\n"),
            ("obj.ts", "class Named {}\nexport = { default: Named };\n"),
            (
                "app.ts",
                "import Whole = require('./box');\nimport Box from './box';\n\
                 import Obj from './obj';\nclass A extends Whole {}\n\
                 class B extends Box {}\nclass C extends Obj {}\n",
            ),
            (
                "main.js",
                "const { default: Named } = require('./obj');\nconst obj = require('./obj');\n\
                 class D extends Named {}\nclass E extends obj.default {}\n",
            ),
        ],
        Vec::new(),
        Vec::new(),
    );

    let parents = |class: &str| index.parents[class].clone();
    assert_eq!(parents("proj.app.A"), ["proj.box.Box"]);
    assert_eq!(parents("proj.app.B"), ["proj.box.Box"]);
    assert_ne!(parents("proj.app.C"), ["proj.obj.Named"]);
    assert_eq!(parents("proj.main.D"), ["proj.obj.Named"]);
    assert_eq!(parents("proj.main.E"), ["proj.obj.Named"]);
}

#[test]
fn the_functions_two_direct_exports_export_stay_their_modules_own() {
    // `export *` passes on the names a module exports; a function
    // `module.exports = function f` assigns is none of them, the first of
    // two as much as the last, so the other module's is the one passed on.
    let (index, files) = folded(
        "fold-direct-exports",
        &[
            (
                "barrel.ts",
                "export * from './cjs';\nexport * from './other';\n",
            ),
            (
                "cjs.js",
                "module.exports = function Base() {};\nmodule.exports = function Current() {};\n",
            ),
            (
                "other.ts",
                "export class Base {}\nexport class Current {}\n",
            ),
            (
                "app.ts",
                "import { Base, Current } from './barrel';\n\
                 class A extends Base {}\nclass B extends Current {}\n",
            ),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(
        files[1].extracted.extras.direct_export.as_deref(),
        Some("proj.cjs.Current")
    );
    assert_eq!(index.parents["proj.app.A"], ["proj.other.Base"]);
    assert_eq!(index.parents["proj.app.B"], ["proj.other.Current"]);
}

/// How many files the counted runs read, and on how many workers.
const COUNTED_FILES: usize = 64;
const COUNTED_WORKERS: usize = 2;

/// What a run held while it read `COUNTED_FILES` files on
/// `COUNTED_WORKERS` workers, claimed with `gone`, files not on the disk,
/// after them; the length each file has; and the files it could not read.
fn counted(name: &str, gone: &[&str]) -> (Live, usize, Vec<String>) {
    let scratch = Scratch::new(name);
    let sources: Vec<(String, String)> = (0..COUNTED_FILES)
        .map(|k| {
            let source =
                format!("export class C{k:02} {{ m() {{}} }}\nexport function f{k:02}() {{}}\n");
            (format!("m{k}.ts"), source)
        })
        .collect();
    let length = sources[0].1.len();
    let files: Vec<(&str, &str)> = sources
        .iter()
        .map(|(path, source)| (path.as_str(), source.as_str()))
        .collect();
    let mut claims = claimed(&scratch, &files);
    for path in gone {
        let language = match path.rsplit('.').next() {
            Some("tsx") => "tsx",
            Some("ts") => "typescript",
            _ => "javascript",
        };
        claims.push((claims.len(), (*path).to_owned(), language.to_owned()));
    }
    let naming = naming();
    let ignore = IgnoreRules::new([""; 0], [""; 0]);
    let inputs = NamingInputs {
        root: &scratch.0,
        project_name: PROJECT,
        rules: &ignore,
        naming: &naming,
        dot_suffix: false,
    };
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups: Default::default(),
    };
    let live = Live::default();

    let prepared = Engine::always_pooled(COUNTED_WORKERS)
        .unwrap()
        .js_ts_prepare_counted(claims, &inputs, &walk, &Sources::new(), None, &live)
        .unwrap();

    assert_eq!(prepared.files.len(), COUNTED_FILES);
    assert!(prepared
        .files
        .iter()
        .all(|file| file.extracted.rows.len() == 4));
    (live, length, prepared.unreadable)
}

#[test]
fn a_run_keeps_no_more_trees_alive_than_its_workers() {
    let (live, _, _) = counted("fold-live-trees", &[]);

    // Each file was parsed and read, and its tree dropped with it: a tree
    // per worker at most was alive at once, and none is now.
    assert!(
        (1..=COUNTED_WORKERS).contains(&live.trees.peak()),
        "{}",
        live.trees.peak()
    );
    assert_eq!(live.trees.live(), 0);
}

#[test]
fn a_run_holds_no_more_source_bytes_than_its_workers_read() {
    let (live, length, _) = counted("fold-live-bytes", &[]);

    // Each file's bytes were dropped once it was read: a file per worker
    // at most was held at once, not the run's, and none is now.
    let peak = live.bytes.peak();
    assert!(
        (length..=COUNTED_WORKERS * length).contains(&peak),
        "{peak}"
    );
    assert_eq!(live.bytes.live(), 0);
}

#[test]
fn files_the_run_cannot_read_are_left_out_before_any_file_is_read() {
    // Claims of files gone from the disk, three sharing one module's name
    // and one sharing a name with a file that is there, claim no module
    // from the first naming on: each file that is there is read once, not
    // again for each name a gone file held.
    let gone = ["gone.ts", "gone.tsx", "gone.js", "m0.js"];

    let (live, _, unreadable) = counted("fold-unreadable", &gone);

    assert_eq!(live.reads(), COUNTED_FILES);
    assert_eq!(unreadable, gone);
}

#[test]
fn the_tables_hold_exports_stars_symbols_and_overloads() {
    let (index, files) = folded(
        "fold-tables",
        &[
            (
                "m.ts",
                "const kX = Symbol('x');\nconst o = { k: Symbol.for('k') };\n\
                 function f(a: string): void;\nfunction f(a: any) {}\nfunction g() {}\n\
                 export { f as h };\nexport default g;\nexport * from './n';\n\
                 export * as ns from './n';\nexport class C {}\n",
            ),
            ("n.js", "function a() {}\nmodule.exports = { a };\n"),
        ],
        Vec::new(),
        Vec::new(),
    );

    let exports: Vec<(&str, &str, ExportKind)> = files[0]
        .exports
        .iter()
        .map(|(name, export)| (name.as_str(), export.target.as_str(), export.kind))
        .collect();
    assert_eq!(
        exports,
        [
            ("h", "proj.m.f", ExportKind::Local),
            ("default", "proj.m.g", ExportKind::Local),
            ("ns", "proj.n", ExportKind::Namespace),
            ("C", "proj.m.C", ExportKind::Local),
        ]
    );
    assert_eq!(files[0].symbols.minted, ["k", "kX"]);
    assert_eq!(files[0].extracted.folded.as_ref().map(Vec::len), Some(1));
    assert_eq!(files[1].extracted.folded, None);
    let text = index_lines::text(&index, &files);
    for line in [
        "js_star_export\tproj.m\t[\"proj.n\"]",
        "js_export\tproj.n\t{\"binding\":\"proj.n.a\",\"kind\":\"local\",\"name\":\"a\"}",
        "js_default_export\tproj.m\t{\"binding\":\"proj.m.g\"}",
        "imports\tproj.m\t{\"*proj.n\":\"proj.n\"}",
    ] {
        assert!(text.contains(&format!("{line}\n")), "{line}\n{text}");
    }
}

#[test]
fn the_index_text_is_the_header_then_every_line_sorted() {
    let (index, files) = folded(
        "fold-lines",
        &[(
            "b.ts",
            "export function f() {}\nclass B extends A {}\nclass A {}\n",
        )],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(
        index_lines::text(&index, &files),
        "# cgr handoff index.txt 4\n\
         definition\tproj.b.A\t{\"label\":\"Class\"}\n\
         definition\tproj.b.B\t{\"label\":\"Class\"}\n\
         definition\tproj.b.f\t{\"label\":\"Function\"}\n\
         inherits\tproj.b.B\t[\"proj.b.A\"]\n\
         js_export\tproj.b\t{\"binding\":\"proj.b.f\",\"kind\":\"local\",\"name\":\"f\"}\n\
         module\tproj.b\t{\"language\":\"typescript\",\"path\":\"b.ts\"}\n\
         simple_name\tA\t[\"proj.b.A\"]\n\
         simple_name\tB\t[\"proj.b.B\"]\n\
         simple_name\tf\t[\"proj.b.f\"]\n"
    );
}

#[test]
fn a_re_export_of_nothing_publishes_none_of_its_names() {
    // The source resolves to nothing, and a re-export passes on only its
    // source's exports: the module's own import of `a`, which the map holds,
    // is not one of its exports (#4006).
    let (index, files) = folded(
        "fold-unresolved",
        &[
            (
                "m.ts",
                "import { a } from './n';\nexport { a, b } from 'nowhere';\n",
            ),
            ("n.ts", "export function a() {}\n"),
        ],
        Vec::new(),
        Vec::new(),
    );

    assert_eq!(files[0].exports, Vec::new());
    assert_eq!(
        index.imports.get("proj.m"),
        Some(&vec![("a".to_owned(), "proj.n.a".to_owned())])
    );
}

#[test]
fn a_base_no_converging_barrel_defines_keeps_the_class_pass_s_name() {
    // Barrels of `LAYERS` layers of two converging `export *` paths, the last
    // re-exporting the first: the lookup of stage 6 walks each barrel once,
    // where a walk of every path would double at each layer.
    let mut files: Vec<(String, String)> = Vec::new();
    for k in 0..LAYERS {
        let next = format!("./l{}", k + 1);
        files.push((
            format!("l{k}.ts"),
            format!("export * from './a{k}';\nexport * from './b{k}';\n"),
        ));
        for side in ["a", "b"] {
            files.push((
                format!("{side}{k}.ts"),
                format!("export * from '{next}';\n"),
            ));
        }
    }
    files.push((
        format!("l{LAYERS}.ts"),
        "export * from './l0';\n".to_owned(),
    ));
    files.push((
        "c.ts".to_owned(),
        "import { Base } from './l0';\nexport class C extends Base {}\n".to_owned(),
    ));
    let files: Vec<(&str, &str)> = files
        .iter()
        .map(|(path, source)| (path.as_str(), source.as_str()))
        .collect();
    let started = Instant::now();
    let (index, folded) = folded("fold-barrels", &files, Vec::new(), Vec::new());
    let elapsed = started.elapsed();

    assert!(elapsed < BUDGET, "{elapsed:?}");
    let class = folded.iter().find(|file| file.path == "c.ts").unwrap();
    // The class pass's name for the base, as the import binds it.
    assert_eq!(
        class.parents,
        [(vec!["proj.l0.Base".to_owned()], Vec::new())]
    );
    assert_eq!(
        index.parents.get("proj.c.C"),
        Some(&vec!["proj.l0.Base".to_owned()])
    );
}

#[test]
fn files_whose_told_apart_names_collide_are_all_read() {
    let scratch = Scratch::new("fold-colliding-claims");
    let files = [
        ("a.b/c.ts", "export const one = 1;\n"),
        ("a/b.c.ts", "export const two = 2;\n"),
        ("a/b/c.ts", "export const three = 3;\n"),
    ];
    let claims = claimed(&scratch, &files);
    let naming = naming();
    let ignore = IgnoreRules::new([""; 0], [""; 0]);
    let inputs = NamingInputs {
        root: &scratch.0,
        project_name: PROJECT,
        rules: &ignore,
        naming: &naming,
        dot_suffix: false,
    };
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups: Groups::default(),
    };
    let prepared = Engine::new(1)
        .unwrap()
        .js_ts_prepare(claims, &inputs, &walk, &Sources::new(), None)
        .unwrap();

    let named: Vec<(&str, &str)> = prepared
        .index
        .modules
        .iter()
        .map(|(qn, module)| (module.path.as_str(), qn.as_str()))
        .collect();
    assert_eq!(
        named,
        [
            ("a.b/c.ts", "proj.a.b.c"),
            ("a/b.c.ts", "proj.a.b.c.ts"),
            ("a/b/c.ts", "proj.a.b.c.ts.ts"),
        ]
    );
    assert_eq!(prepared.files.len(), files.len());
    assert!(prepared.unreadable.is_empty(), "{:?}", prepared.unreadable);
}

/// The run's own bytes of the files at `paths`.
fn sources(held: &[(&str, &str)]) -> Sources {
    held.iter()
        .map(|(path, source)| {
            let bytes: HeldBytes = Arc::new(source.as_bytes().to_vec());
            ((*path).to_owned(), bytes)
        })
        .collect()
}

/// The files of `claims` read for a fold, over what was read `ahead`.
fn prepared(
    scratch: &Scratch,
    claims: Vec<(usize, String, String)>,
    sources: &Sources,
    ahead: Option<Prepared>,
) -> Prepared {
    let naming = naming();
    let ignore = IgnoreRules::new([""; 0], [""; 0]);
    let inputs = NamingInputs {
        root: &scratch.0,
        project_name: PROJECT,
        rules: &ignore,
        naming: &naming,
        dot_suffix: false,
    };
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups: Groups::default(),
    };
    Engine::new(1)
        .unwrap()
        .js_ts_prepare(claims, &inputs, &walk, sources, ahead)
        .unwrap()
}

/// Each file read, by its path: its module and its definitions.
fn read_names(prepared: &Prepared) -> Vec<(&str, &str, Vec<&str>)> {
    prepared
        .files
        .iter()
        .map(|file| {
            let registered = file.extracted.registrations.iter();
            let names = registered.map(|found| found.qualified_name.as_str());
            (file.path.as_str(), file.module_qn.as_str(), names.collect())
        })
        .collect()
}

#[test]
fn the_bytes_a_run_read_stand_in_the_disk_s_place() {
    let scratch = Scratch::new("fold-held-bytes");
    let files = [
        ("a.ts", "function onDisk() {}\n"),
        ("b.ts", "function b() {}\n"),
    ];
    let claims = claimed(&scratch, &files);
    let held = sources(&[("a.ts", "function held() {}\n")]);

    let found = prepared(&scratch, claims, &held, None);

    assert_eq!(
        read_names(&found),
        [
            ("a.ts", "proj.a", vec!["proj.a.held"]),
            ("b.ts", "proj.b", vec!["proj.b.b"]),
        ]
    );
    assert_eq!(found.files[0].digest, md5_bytes(b"function held() {}\n"));
}

#[test]
fn a_file_read_ahead_is_not_read_again() {
    let scratch = Scratch::new("fold-read-ahead");
    let files = [("a.ts", "function first() {}\n")];
    let claims = claimed(&scratch, &files);
    let ahead = prepared(&scratch, claims.clone(), &Sources::new(), None);
    fs::write(scratch.0.join("a.ts"), "function second() {}\n").unwrap();

    let found = prepared(&scratch, claims, &Sources::new(), Some(ahead));

    assert_eq!(
        read_names(&found),
        [("a.ts", "proj.a", vec!["proj.a.first"])]
    );
}

#[test]
fn a_file_read_ahead_is_read_again_where_its_module_s_name_moved() {
    let scratch = Scratch::new("fold-read-ahead-moved");
    let files = [
        ("a.ts", "function a() {}\n"),
        ("a.js", "function b() {}\n"),
        ("c.ts", "function c() {}\n"),
    ];
    let claims = claimed(&scratch, &files);
    let ahead = prepared(&scratch, claims.clone(), &Sources::new(), None);
    fs::write(scratch.0.join("c.ts"), "function edited() {}\n").unwrap();

    // Without the first file the second takes the bare name.
    let found = prepared(&scratch, claims[1..].to_vec(), &Sources::new(), Some(ahead));

    assert_eq!(
        read_names(&found),
        [
            ("a.js", "proj.a", vec!["proj.a.b"]),
            ("c.ts", "proj.c", vec!["proj.c.c"]),
        ]
    );
    assert_eq!(found.files[0].walk_index, 1);
}

#[test]
fn a_file_unreadable_ahead_is_not_read_by_the_fold() {
    let scratch = Scratch::new("fold-unread-ahead");
    let mut claims = claimed(&scratch, &[("a.ts", "function a() {}\n")]);
    claims.push((1, "late.ts".to_owned(), "typescript".to_owned()));
    let ahead = prepared(&scratch, claims.clone(), &Sources::new(), None);
    assert_eq!(ahead.unreadable, ["late.ts"]);
    fs::write(scratch.0.join("late.ts"), "function late() {}\n").unwrap();

    let found = prepared(&scratch, claims, &Sources::new(), Some(ahead));

    assert_eq!(found.unreadable, ["late.ts"]);
    assert_eq!(read_names(&found).len(), 1);
}

/// What resolution gives the fold of `files`, each `(path, module, source)`,
/// but for what the compiler `answered`.
fn fold_targets(name: &str, files: &[(&str, &str, &str)], answered: &Answered) -> FoldTargets {
    let scratch = Scratch::new(name);
    let trees = rules();
    let walk = WalkRules {
        trees: &trees,
        interface: None,
        groups: Groups::default(),
    };
    let mut parsers = super::super::Parsers::default();
    for (path, _, source) in files {
        let full = scratch.0.join(path);
        fs::create_dir_all(full.parent().unwrap()).unwrap();
        fs::write(full, source).unwrap();
    }
    let sources = Sources::new();
    let disk = super::super::Disk {
        root: &scratch.0,
        sources: &sources,
    };
    let read = |(walk_index, (path, module_qn, _)): (usize, &(&str, &str, &str))| {
        let claimed = super::super::Claimed {
            walk_index,
            path,
            language: "typescript",
            grammar: super::super::Grammar::TypeScript,
        };
        let live = Live::default();
        super::super::read_parts(&mut parsers, disk, &claimed, module_qn, &walk, &live).unwrap()
    };
    let read: Vec<Read> = files.iter().enumerate().map(read).collect();
    let resolver = Resolver::load(&scratch.0, PROJECT);
    Engine::new(1)
        .unwrap()
        .js_ts_fold_targets(&resolver, &read, answered)
}

fn request(specifier: &str) -> Request {
    Request {
        specifier: specifier.to_owned(),
        require: false,
    }
}

#[test]
fn files_with_same_module_qn_resolve_imports_from_their_own_directory() {
    // Both importers are given the same module name.
    let shared = "proj.x.y.a.ts";
    let source = "import { v } from './dep';\nexport const taken = v;\n";
    let found = fold_targets(
        "fold-same-qn-resolve",
        &[
            ("x/y/a.ts", shared, source),
            ("x/y/dep.ts", "proj.x.y.dep", "export const v = 1;\n"),
            ("x/y.a.ts", shared, source),
            ("x/dep.ts", "proj.x.dep", "export const v = 2;\n"),
        ],
        &Answered::new(),
    );
    let named = |path: &str| {
        let key = (path.to_owned(), request("./dep"));
        found.targets[&key].module_qn.as_str()
    };
    assert_eq!(named("x/y/a.ts"), "proj.x.y.dep");
    assert_eq!(named("x/y.a.ts"), "proj.x.dep");
}

#[test]
fn the_compilers_word_for_an_import_stands_before_the_resolvers() {
    // `./dir.js` finds only `dir/index.ts`, which marks its module missing;
    // the compiler's word for it leaves the mark of the file before alone.
    let answered: Answered = [
        ("a.ts", "./dep", ("proj.other", false)),
        ("a.ts", "lib/util", ("lib.util", true)),
        ("a.ts", "./gone", ("proj.gone", false)),
        ("b.ts", "./dir.js", ("proj.dir.index", false)),
    ]
    .into_iter()
    .map(|(path, specifier, (module_qn, is_package))| {
        let key = (path.to_owned(), request(specifier));
        (key, (module_qn.to_owned(), is_package))
    })
    .collect();
    let found = fold_targets(
        "fold-compiled-imports",
        &[
            (
                "a.ts",
                "proj.a",
                "import './dep';\nimport 'lib/util';\nimport './gone';\nimport './dir.js';\n",
            ),
            ("b.ts", "proj.b", "import './dep';\nimport './dir.js';\n"),
            ("dep.ts", "proj.dep", ""),
            ("dir/index.ts", "proj.dir.index", ""),
        ],
        &answered,
    );
    let named = |path: &str, specifier: &str| {
        let target = &found.targets[&(path.to_owned(), request(specifier))];
        (
            target.module_qn.as_str(),
            target.is_package,
            target.unresolved,
        )
    };

    assert_eq!(named("a.ts", "./dep"), ("proj.other", false, false));
    assert_eq!(named("b.ts", "./dep"), ("proj.dep", false, false));
    assert_eq!(named("a.ts", "lib/util"), ("lib.util", true, false));
    // A file that is not there is still waited for.
    assert_eq!(named("a.ts", "./gone"), ("proj.gone", false, true));
    assert_eq!(named("a.ts", "./dir.js"), ("proj.dir", false, false));
    assert_eq!(named("b.ts", "./dir.js"), ("proj.dir.index", false, false));
    assert_eq!(found.missing, HashSet::from(["proj.dir".to_owned()]));
}

#[test]
fn the_compilers_word_for_a_base_stands_before_the_search() {
    let scratch = Scratch::new("fold-compiled-bases");
    let source = "class A extends Base {}\nclass B extends Base {}\n\
                  class C extends Base {}\nclass D extends Base {}\n\
                  class E extends Error {}\n";
    let files = [
        ("a.ts", "export class Base {}\n"),
        ("b.ts", "export class Base {}\n"),
        ("c.ts", source),
    ];
    let named = |line: usize, names: &[&str]| ((line, 16), strings(names));
    let compiler = CompilerBases::from([(
        "c.ts".to_owned(),
        HashMap::from([
            named(2, &["proj.b.Base"]),
            // A mixin's intersection: the last one stands, as Python keeps it.
            named(3, &["proj.b.Base", "proj.a.Base", "proj.c.C"]),
            // Declared outside the project, in a library.
            named(4, &[]),
            // The class itself is no base of its own.
            named(5, &["proj.c.E"]),
        ]),
    )]);

    let (index, _, _) = filled_compiled(
        &scratch,
        &files,
        (Vec::new(), Vec::new()),
        Groups::default(),
        |_| {},
        &compiler,
    );

    let parents = |class: &str| index.parents[class].clone();
    assert_eq!(parents("proj.c.A"), ["proj.a.Base"]);
    assert_eq!(parents("proj.c.B"), ["proj.b.Base"]);
    assert_eq!(parents("proj.c.C"), ["proj.a.Base"]);
    assert_eq!(parents("proj.c.D"), ["Base"]);
    assert_eq!(parents("proj.c.E"), ["builtin.Error"]);
}

#[test]
fn an_interface_keeps_the_classes_that_implement_it() {
    let scratch = Scratch::new("fold-implementers");
    let files = [
        (
            "index.ts",
            "export { Shown as Seen } from './shown';\nexport interface Other {}\n",
        ),
        ("shown.ts", "export interface Shown {}\n"),
        (
            "app.ts",
            "import { Seen } from './index';\nclass A implements Seen {}\n\
             class B implements Seen {}\nclass C implements Told {}\n",
        ),
    ];
    // The compiler's word stands beside the name the source gives.
    let compiler = CompilerBases::from([(
        "app.ts".to_owned(),
        HashMap::from([(
            (4, 19),
            strings(&["proj.index.Other", "proj.shown.Shown", "proj.app.C"]),
        )]),
    )]);

    let (index, _, _) = filled_compiled(
        &scratch,
        &files,
        (Vec::new(), Vec::new()),
        Groups::default(),
        |_| {},
        &compiler,
    );

    let classes = |interface: &str| {
        let held = index.implementers.get(interface).into_iter().flatten();
        held.map(String::as_str).collect::<Vec<_>>()
    };
    assert_eq!(
        classes("proj.shown.Shown"),
        ["proj.app.A", "proj.app.B", "proj.app.C"]
    );
    assert_eq!(classes("proj.index.Other"), ["proj.app.C"]);
    assert!(classes("proj.app.C").is_empty());
}

#[test]
fn a_function_of_two_names_has_both_as_one_definition() {
    let (_, files) = folded(
        "fold-twins",
        &[(
            "old.js",
            "function View() {}\nView.prototype.lookup = function lookup() {};\n\
             View.prototype.render = function draw() {};\nView.prototype.hide = function () {};\n",
        )],
        Vec::new(),
        Vec::new(),
    );

    let mut twins = files[0].extracted.same_definitions.clone();
    twins.sort();
    let pair = |one: &str, other: &str| (format!("proj.old.{one}"), format!("proj.old.{other}"));
    assert_eq!(
        twins,
        [pair("draw", "View.render"), pair("lookup", "View.lookup")]
    );
}
