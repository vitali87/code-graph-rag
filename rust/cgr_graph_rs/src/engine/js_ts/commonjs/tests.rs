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
