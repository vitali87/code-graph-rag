//! What imports bind, on the corners of each rule. The expected values are
//! Python's: `test_python_engine_import_tables.py` holds the same rules
//! against the import processor.

use super::super::imports::imports;
use super::super::resolve::Layout;
use super::super::tests::parse;
use super::*;
use crate::engine::js_ts::resolve::files::Files;
use crate::engine::tests::Scratch;

/// What `source` binds, as the module `demo.main` of a project that holds the
/// folder `pkg` alone.
fn read(test: &str, source: &str) -> ImportTables {
    let scratch = Scratch::new(&format!("py-bindings-{test}"));
    std::fs::create_dir_all(scratch.0.join("pkg")).unwrap();
    let (files, layout) = (Files::new(&scratch.0), Layout::default());
    let project = Project {
        name: "demo",
        layout: &layout,
        files: &files,
    };
    let (statements, _) = imports(parse(source).root_node(), source.as_bytes());
    bind(&statements, "demo.main", &project).0
}

fn mapping(tables: &ImportTables) -> Vec<(&str, &str)> {
    let pairs = tables.mapping.iter();
    pairs.map(|(name, to)| (&**name, &**to)).collect()
}

/// Each edge: what it leads to, the names its site gives, and the scope.
type Edge<'t> = (&'t str, Option<&'t str>, Option<&'t str>, Option<Scope>);

fn edges(tables: &ImportTables) -> Vec<Edge<'_>> {
    tables
        .edges
        .iter()
        .map(|(to, site)| {
            (
                &**to,
                site.alias.as_deref(),
                site.imported.as_deref(),
                site.scope,
            )
        })
        .collect()
}

/// The names whose last import does not run with the module.
fn scopes(tables: &ImportTables) -> Vec<(String, Scope)> {
    let names = tables.mapping.iter().zip(&tables.sites);
    names
        .filter_map(|((name, _), site)| Some((name.clone(), site.scope?)))
        .collect()
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

fn targets(of: &str, to: &[&str]) -> (String, BTreeSet<String>) {
    (of.to_owned(), names(to).into_iter().collect())
}

#[test]
fn each_import_binds_its_own_name() {
    let tables = read(
        "names",
        concat!(
            "import pkg.a, os.path, sys as system\n",
            "from pkg import b, c as d\n",
            "from . import e\n",
            "from pkg.f import *\n",
        ),
    );
    assert_eq!(
        mapping(&tables),
        [
            // `import pkg.a` loads the submodule and binds the package.
            ("pkg", "demo.pkg"),
            ("os", "os"),
            ("system", "sys"),
            ("b", "demo.pkg.b"),
            ("d", "demo.pkg.c"),
            ("e", "demo.e"),
            ("*demo.pkg.f", "demo.pkg.f"),
        ]
    );
    assert_eq!(
        edges(&tables),
        [
            ("demo.pkg.a", Some("pkg"), None, None),
            ("os.path", Some("os"), None, None),
            ("sys", Some("system"), None, None),
            ("demo.pkg.b", Some("b"), Some("b"), None),
            ("demo.pkg.c", Some("d"), Some("c"), None),
            ("demo.e", Some("e"), Some("e"), None),
            ("demo.pkg.f", None, Some("*"), None),
        ]
    );
    assert_eq!(tables.edges[0].1.at, (1, 0, 1, 36));
    assert_eq!(tables.order, None);
    assert!(scopes(&tables).is_empty() && tables.rebinds.is_empty());
    assert!(tables.conditional.is_empty());
}

#[test]
fn a_name_bound_again_keeps_its_place_and_its_other_targets() {
    let tables = read(
        "rebinds",
        concat!(
            "from a import x\n",
            "from b import y\n",
            "from c import x\n",
            "from b import y\n",
            "from d import x\n",
        ),
    );
    assert_eq!(mapping(&tables), [("x", "d.x"), ("y", "b.y")]);
    // `y` was bound last on line 4 and `x` on line 5.
    assert_eq!(tables.order, Some(names(&["y", "x"])));
    assert_eq!(tables.rebinds, [targets("x", &["a.x", "c.x", "d.x"])]);
    assert_eq!(
        edges(&tables),
        [
            ("d.x", Some("x"), Some("x"), None),
            ("b.y", Some("y"), Some("y"), None),
        ]
    );
}

#[test]
fn a_statement_is_compared_with_the_names_before_it() {
    // Both items are of one statement: nothing was bound before.
    let tables = read("one-statement", "from a import x as y, z as y\n");
    assert_eq!(mapping(&tables), [("y", "a.z")]);
    assert!(tables.rebinds.is_empty());

    let tables = read(
        "two-statements",
        "import b as y\nfrom a import x as y, z as y\n",
    );
    assert_eq!(tables.rebinds, [targets("y", &["b", "a.z"])]);
}

#[test]
fn a_name_first_bound_under_an_if_is_conditional() {
    let tables = read(
        "conditional",
        concat!(
            "import a\n",
            "if x:\n    import a\n    import b\n",
            "try:\n    from c import *\nexcept E:\n    import b\n",
        ),
    );
    let conditional: Vec<&str> = tables.conditional.iter().map(|name| &**name).collect();
    assert_eq!(conditional, ["*c", "b"]);
}

#[test]
fn an_import_that_runs_later_leaves_the_edge_of_one_that_runs_now() {
    // The same target: both edges stay, the later one first.
    let tables = read("same", "from a import x\ndef f():\n    from a import x\n");
    assert_eq!(scopes(&tables), [("x".to_owned(), Scope::Function)]);
    assert_eq!(
        edges(&tables),
        [
            ("a.x", Some("x"), Some("x"), Some(Scope::Function)),
            ("a.x", Some("x"), Some("x"), None),
        ]
    );

    // Another name of the same module: one edge, and the module is loaded.
    let tables = read(
        "module",
        "from a import x\ndef f():\n    from a import y as x\n",
    );
    assert!(scopes(&tables).is_empty());
    assert_eq!(edges(&tables), [("a.y", Some("x"), Some("y"), None)]);

    // Another module: the name is the later one's alone.
    let tables = read("other", "from a import x\ndef f():\n    from b import x\n");
    assert_eq!(scopes(&tables), [("x".to_owned(), Scope::Function)]);
    let later = ("b.x", Some("x"), Some("x"), Some(Scope::Function));
    assert_eq!(edges(&tables), [later]);
}

#[test]
fn each_name_keeps_the_site_of_its_last_import() {
    let tables = read("sites", "from a import x\nimport b\nfrom c import y as x\n");
    let sites: Vec<_> = tables
        .mapping
        .iter()
        .zip(&tables.sites)
        .map(|((name, _), site)| (&**name, site.at.0, site.imported.as_deref()))
        .collect();
    assert_eq!(tables.mapping.len(), tables.sites.len());
    assert_eq!(sites, [("b", 2, None), ("x", 3, Some("y"))]);
}

#[test]
fn a_plain_import_has_an_edge_of_its_own() {
    // `a` is bound by the second statement, and both submodules are loaded.
    let tables = read("plain", "import a.b\nif TYPE_CHECKING:\n    import a.c\n");
    assert_eq!(mapping(&tables), [("a", "a")]);
    let scope = Some(Scope::TypeChecking);
    assert_eq!(scopes(&tables), [("a".to_owned(), Scope::TypeChecking)]);
    assert_eq!(
        edges(&tables),
        [
            ("a.b", Some("a"), None, None),
            ("a.c", Some("a"), None, scope),
        ]
    );
}
