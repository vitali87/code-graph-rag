use std::path::Path;

use super::{fold, GoFile, Registered};
use crate::engine::go::definitions::{
    Declarations, Function, Interface, Label, Method, Receiver, Signature, Start, TypeDecl,
};

fn start(line: usize, col: usize) -> Start {
    Start { line, col }
}

fn method(name: &str, line: usize) -> Method {
    Method {
        name: name.into(),
        start: start(line, 0),
        signature: Signature {
            params: vec![],
            results: vec!["int".into()],
        },
    }
}

fn function(name: &str, line: usize) -> Function {
    Function {
        name: name.into(),
        start: start(line, 0),
        first_return: None,
    }
}

fn type_decl(name: &str, line: usize, label: Label) -> TypeDecl {
    TypeDecl {
        name: name.into(),
        start: start(line, 5),
        label,
        interface: None,
    }
}

fn receiver(receiver_type: &str, name: &str, line: usize) -> Receiver {
    Receiver {
        receiver_type: receiver_type.into(),
        method: method(name, line),
    }
}

fn file<'a>(module: &'a str, rel_path: &'a str, declarations: Declarations) -> GoFile<'a> {
    GoFile {
        module,
        rel_path,
        clause: Some("p"),
        declarations,
    }
}

fn labelled(index: &super::GoIndex) -> Vec<(String, &'static str)> {
    index
        .definitions
        .iter()
        .map(|(qn, label)| (qn.clone(), label.name()))
        .collect()
}

#[test]
fn a_second_definition_of_a_name_takes_its_line_then_its_column() {
    let declarations = Declarations {
        functions: vec![function("init", 3), function("init", 7)],
        types: vec![
            type_decl("T", 9, Label::Class),
            TypeDecl {
                start: start(9, 20),
                ..type_decl("T", 9, Label::Type)
            },
            TypeDecl {
                start: start(9, 30),
                ..type_decl("T", 9, Label::Interface)
            },
        ],
        receivers: vec![],
    };
    let index = fold(Path::new("."), &[file("d.p.a", "p/a.go", declarations)]);

    assert_eq!(
        labelled(&index),
        [
            ("d.p.a.T".into(), "Class"),
            // The first twin on line 9 claims `@9`; one at another column of
            // that line takes its column too.
            ("d.p.a.T@9".into(), "Type"),
            ("d.p.a.T@9_30".into(), "Interface"),
            ("d.p.a.init".into(), "Function"),
            ("d.p.a.init@7".into(), "Function"),
        ]
    );
    // Findable by the name and by the variant's own last part.
    assert!(index.simple_names["init"].contains("d.p.a.init@7"));
    assert!(index.simple_names["init@7"].contains("d.p.a.init@7"));
}

#[test]
fn a_receiver_method_lands_on_its_type_in_another_file_of_the_package() {
    let types = Declarations {
        types: vec![type_decl("Item", 3, Label::Class)],
        ..Declarations::default()
    };
    let methods = Declarations {
        receivers: vec![receiver("Item", "Name", 3), receiver("Gone", "X", 5)],
        ..Declarations::default()
    };
    let index = fold(
        Path::new("."),
        &[
            file("d.store.methods", "store/methods.go", methods),
            file("d.store.item", "store/item.go", types),
        ],
    );

    assert_eq!(index.definitions["d.store.item.Item.Name"], Registered::Method);
    // A receiver no file declares keeps the method's own file's name.
    assert_eq!(index.definitions["d.store.methods.Gone.X"], Registered::Method);
    let spec = &index.methods["d.store.item.Item.Name"];
    assert_eq!(spec.file, "store/methods.go");
    assert_eq!(spec.package, "store:p");
}

#[test]
fn a_test_file_s_type_takes_no_method_of_a_file_built_without_tests() {
    let types = Declarations {
        types: vec![type_decl("T", 3, Label::Class)],
        ..Declarations::default()
    };
    let methods = Declarations {
        receivers: vec![receiver("T", "M", 3)],
        ..Declarations::default()
    };
    let index = fold(
        Path::new("."),
        &[
            file("d.p.t_test", "p/t_test.go", types),
            file("d.p.m", "p/m.go", methods),
        ],
    );

    assert!(index.definitions.contains_key("d.p.m.T.M"));
}

#[test]
fn one_method_declared_in_two_build_files_keeps_both() {
    // `wall` declared by `wall_linux.go` and `wall_windows.go`, each with its
    // own `Now` at the same line: each lands on its own file's type.
    let linux = Declarations {
        types: vec![type_decl("wall", 3, Label::Class)],
        receivers: vec![receiver("wall", "Now", 5)],
        ..Declarations::default()
    };
    let windows = linux.clone();
    let index = fold(
        Path::new("."),
        &[
            file("d.sys.wall_linux", "sys/wall_linux.go", linux),
            file("d.sys.wall_windows", "sys/wall_windows.go", windows),
        ],
    );

    assert!(index.definitions.contains_key("d.sys.wall_linux.wall.Now"));
    assert!(index.definitions.contains_key("d.sys.wall_windows.wall.Now"));
}

#[test]
fn interface_methods_register_under_their_interface_with_its_package() {
    let declarations = Declarations {
        types: vec![TypeDecl {
            interface: Some(Interface {
                embeds: vec!["io.Reader".into()],
                methods: vec![method("Area", 4)],
            }),
            ..type_decl("Shape", 3, Label::Interface)
        }],
        ..Declarations::default()
    };
    let index = fold(Path::new("."), &[file("d.shape", "shape.go", declarations)]);

    assert_eq!(index.definitions["d.shape.Shape.Area"], Registered::Method);
    assert_eq!(index.interfaces["d.shape.Shape"].embeds, ["io.Reader"]);
    assert_eq!(index.interfaces["d.shape.Shape"].package, ".:p");
    assert_eq!(index.methods["d.shape.Shape.Area"].package, ".:p");
}
