use std::collections::HashSet;
use std::fs;
use std::path::Path;

use super::{discover, resolve, ModulePath};
use crate::engine::tests::Scratch;

fn write(root: &Path, rel_path: &str, text: &str) {
    let path = root.join(rel_path);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn ignored() -> HashSet<String> {
    ["vendor", "node_modules", ".git"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn summary(modules: &[ModulePath]) -> Vec<(String, String)> {
    modules
        .iter()
        .map(|module| (module.module.clone(), module.dotted.clone()))
        .collect()
}

#[test]
fn modules_come_longest_path_first() {
    let scratch = Scratch::new("go-modules-order");
    let root = &scratch.0;
    write(root, "go.mod", "module example.com/tool\n\ngo 1.22\n");
    write(
        root,
        "sub/go.mod",
        "// a comment\nmodule example.com/tool/sub // trailing\n",
    );
    write(root, "other/go.mod", "module example.com/b\n");
    write(root, "a/b/go.mod", "module example.com/b\n");
    write(root, "nomodule/go.mod", "go 1.22\n");

    assert_eq!(
        summary(&discover(root, &ignored())),
        [
            ("example.com/tool/sub".to_owned(), "sub".to_owned()),
            ("example.com/tool".to_owned(), String::new()),
            ("example.com/b".to_owned(), "a.b".to_owned()),
            ("example.com/b".to_owned(), "other".to_owned()),
        ]
    );
}

#[test]
fn a_module_under_an_ignored_folder_or_not_utf8_is_left_out() {
    let scratch = Scratch::new("go-modules-ignored");
    let root = &scratch.0;
    write(root, "vendor/x/go.mod", "module example.com/x\n");
    write(root, "deep/node_modules/go.mod", "module example.com/y\n");
    write(root, "bad/go.mod", "module example.com/\u{e9}\n");
    // Not UTF-8: Python's strict read fails, and the file declares nothing.
    write(root, "latin/go.mod", "");
    fs::write(root.join("latin/go.mod"), b"module example.com/caf\xe9\n").unwrap();

    assert_eq!(
        summary(&discover(root, &ignored())),
        [("example.com/\u{e9}".to_owned(), "bad".to_owned())]
    );
}

#[test]
fn an_import_resolves_to_the_package_folder_under_its_module() {
    let scratch = Scratch::new("go-modules-resolve");
    let root = &scratch.0;
    write(root, "go.mod", "module example.com/tool\n");
    write(root, "pkg/a.go", "package pkg\n");
    write(root, "sub/go.mod", "module example.com/tool/sub\n");
    let modules = discover(root, &ignored());

    assert_eq!(
        resolve(&modules, "example.com/tool/pkg"),
        Some("pkg".into())
    );
    assert_eq!(
        resolve(&modules, "example.com/tool/pkg/deeper"),
        Some("pkg.deeper".into())
    );
    assert_eq!(
        resolve(&modules, "example.com/tool/sub/x"),
        Some("sub.x".into())
    );
    assert_eq!(resolve(&modules, "example.com/tool"), Some(String::new()));
    assert_eq!(resolve(&modules, "example.com/toolbox"), None);
    assert_eq!(resolve(&modules, "fmt"), None);
}

#[test]
fn among_modules_of_one_path_the_one_holding_the_package_wins() {
    // A dependency-pinning stub declares the real module's path (#941).
    let scratch = Scratch::new("go-modules-stub");
    let root = &scratch.0;
    write(root, "a_stub/go.mod", "module example.com/real\n");
    write(root, "a_stub/main.go", "package main\n");
    write(root, "z_real/go.mod", "module example.com/real\n");
    write(root, "z_real/lib.go", "// doc\npackage real\n");
    write(root, "z_real/pkg/x.go", "package pkg\n");
    let modules = discover(root, &ignored());

    assert_eq!(resolve(&modules, "example.com/real"), Some("z_real".into()));
    assert_eq!(
        resolve(&modules, "example.com/real/pkg"),
        Some("z_real.pkg".into())
    );
    // Neither holds it: the first wins.
    assert_eq!(
        resolve(&modules, "example.com/real/gone"),
        Some("a_stub.gone".into())
    );
}

#[cfg(unix)]
#[test]
fn a_linked_folder_is_not_entered() {
    let scratch = Scratch::new("go-modules-link");
    let root = &scratch.0;
    write(root, "real/go.mod", "module example.com/real\n");
    std::os::unix::fs::symlink(root.join("real"), root.join("linked")).unwrap();

    assert_eq!(
        summary(&discover(root, &ignored())),
        [("example.com/real".to_owned(), "real".to_owned())]
    );
}
