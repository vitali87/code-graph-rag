use super::published;
use crate::engine::js_ts::tables::Published;
use crate::engine::js_ts::{Grammar, Parsers};

fn read(grammar: Grammar, source: &str) -> Option<Vec<(String, String, bool)>> {
    let tree = Parsers::default()
        .of(grammar)
        .unwrap()
        .parse(source.as_bytes(), None)
        .unwrap();
    published(tree.root_node(), source.as_bytes()).map(|found| {
        let mut found: Vec<(String, String, bool)> = found
            .into_iter()
            .map(
                |Published {
                     name,
                     binding,
                     imported,
                 }| (name, binding, imported),
            )
            .collect();
        found.sort();
        found
    })
}

fn entry(name: &str, binding: &str, imported: bool) -> (String, String, bool) {
    (name.to_owned(), binding.to_owned(), imported)
}

#[test]
fn an_object_of_its_own_bindings_and_an_import_is_published() {
    let source = "const legacy = require('./legacy');\nfunction twice() {}\n\
                  function hidden() {}\nmodule.exports = { twice, legacy, other: hidden };\n";

    assert_eq!(
        read(Grammar::JavaScript, source),
        Some(vec![
            entry("legacy", "legacy", true),
            entry("other", "hidden", false),
            entry("twice", "twice", false),
        ])
    );
}

#[test]
fn an_import_assignment_names_an_import_and_a_comment_hides_nothing() {
    let source = "import legacy = require('./legacy');\nfunction twice() {}\n\
                  export = { /* both */ twice, legacy };\n";

    assert_eq!(
        read(Grammar::TypeScript, source),
        Some(vec![
            entry("legacy", "legacy", true),
            entry("twice", "twice", false),
        ])
    );
}

#[test]
fn property_writes_object_assign_and_an_iife_publish_too() {
    let source = "function a() {}\nfunction b() {}\nfunction c() {}\n\
                  exports.a = a;\n(function () { Object.assign(module.exports, { b }); })();\n\
                  Object.defineProperty(exports, 'c', { value: c });\n";

    assert_eq!(
        read(Grammar::JavaScript, source),
        Some(vec![entry("a", "a", false), entry("b", "b", false)])
    );
}

#[test]
fn replacing_module_exports_drops_what_exports_held() {
    let source = "function a() {}\nfunction b() {}\nexports.a = a;\nmodule.exports = { b };\n";

    assert_eq!(
        read(Grammar::JavaScript, source),
        Some(vec![entry("b", "b", false)])
    );
}

#[test]
fn a_write_the_subset_cannot_follow_publishes_nothing() {
    for source in [
        "function a() {}\nif (x) { module.exports = { a }; }\nexports.a = a;\n",
        "function a() {}\nmodule.exports = { a };\neval('exports.b = 1');\n",
        "function a() {}\nmodule.exports = { a };\nlet a2 = 1; a = 2;\n",
    ] {
        let found = read(Grammar::JavaScript, source).unwrap_or_default();
        assert!(
            found.iter().all(|(name, _, _)| name != "a"),
            "{source}: {found:?}"
        );
    }
}

#[test]
fn an_es_module_or_one_publishing_nothing_is_not_commonjs() {
    assert_eq!(
        read(
            Grammar::JavaScript,
            "export function f() {}\nmodule.exports = { f };\n"
        ),
        None
    );
    assert_eq!(read(Grammar::JavaScript, "function f() {}\n"), None);
    assert_eq!(
        read(
            Grammar::TypeScript,
            "function f() {}\nexport = { f };\nexport type T = number;\n"
        ),
        Some(vec![entry("f", "f", false)])
    );
}

/// The entries of `(name, binding)` pairs, with whether each is imported.
fn entries(pairs: &[(&str, &str, bool)]) -> Vec<(String, String, bool)> {
    pairs
        .iter()
        .map(|(name, binding, imported)| entry(name, binding, *imported))
        .collect()
}

#[test]
fn a_module_that_publishes_as_it_loads_is_commonjs() {
    for (source, is_commonjs) in [
        ("module.exports = { Svc };\n", true),
        ("exports.Svc = Svc;\n", true),
        ("Object.assign(module.exports, { Svc });\n", true),
        ("(function () { exports.Svc = Svc }).call(this);\n", true),
        ("export = { Svc };\n", true),
        (
            "export type { T } from './t';\nmodule.exports = {};\n",
            true,
        ),
        // Later, on another object, or not at all.
        ("setTimeout(() => { module.exports = { Svc } });\n", false),
        ("(function (exports) { exports.Svc = Svc })({});\n", false),
        ("exports = { Svc };\n", false),
        ("console.log('module.exports');\n", false),
        ("export const v = 1;\nmodule.exports = {};\n", false),
        ("export { type T, U };\nmodule.exports = {};\n", false),
    ] {
        let found = read(Grammar::TypeScript, source);
        assert_eq!(found.is_some(), is_commonjs, "{source}: {found:?}");
    }
}

#[test]
fn each_form_of_publishing_names_the_modules_own_bindings() {
    let header = "const { A, B, C, a, b, h, p, r, x, y, S } = require('./m');\n";
    for (source, published) in [
        (
            "module.exports = { A, B: x, 'C': y };\n",
            &[("A", "A"), ("B", "x"), ("C", "y")][..],
        ),
        ("exports.X = y;\n", &[("X", "y")]),
        (
            "Object.assign(module.exports, { A, B: x }, { C });\n",
            &[("A", "A"), ("B", "x"), ("C", "C")],
        ),
        ("module.exports = require('./x');\n", &[]),
        (
            "exports.Hidden = h;\nmodule.exports = { A };\n",
            &[("A", "A")],
        ),
        (
            "module.exports = {};\nexports = module.exports;\nexports.A = a;\n",
            &[("A", "a")],
        ),
        ("exports = {};\nexports.X = x;\n", &[]),
        ("(function (S) { exports.P = S })(o);\n", &[]),
        (
            "(() => { { const S = 0 } exports.P = S })();\n",
            &[("P", "S")],
        ),
        ("exports.A = a;\nif (ok) { exports.B = b }\n", &[]),
        ("exports.A = a;\ndelete exports.A;\n", &[]),
        (
            "exports.A = a;\nif (require.main === module) { a() }\n",
            &[("A", "a")],
        ),
    ] {
        let found = read(Grammar::TypeScript, &format!("{header}{source}"));
        let found: Vec<(&str, &str)> = found
            .iter()
            .flatten()
            .map(|(name, binding, _)| (name.as_str(), binding.as_str()))
            .collect();
        assert_eq!(found, published, "{source}");
    }
}

#[test]
fn a_published_name_is_an_import_or_the_modules_own_or_unsure_and_left_out() {
    for (source, published) in [
        (
            "const { K } = require('./k');\nexports.P = K;\n",
            &[("P", "K", true)][..],
        ),
        ("class K {}\nexports.P = K;\n", &[("P", "K", false)]),
        (
            "class K {}\nfunction later() { const { K } = require('./o') }\n\
             module.exports = { P: K };\n",
            &[],
        ),
        ("var K = 1;\nvar K = 2;\nexports.P = K;\n", &[]),
        ("exports.P = undeclared;\n", &[]),
    ] {
        let found = read(Grammar::TypeScript, source);
        assert_eq!(found.unwrap_or_default(), entries(published), "{source}");
    }
}
