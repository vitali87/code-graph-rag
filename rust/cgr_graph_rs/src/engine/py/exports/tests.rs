//! What a module's `__all__` lists, in each form an update takes.

use std::collections::HashSet;

use super::{dunder_all, Exports, Place};
use crate::engine::py::tests::{parse, Stub};

fn assert_listed(source: &str, expected: &[&str]) {
    let tree = parse(source);
    let listed = dunder_all(tree.root_node(), source.as_bytes(), &Stub);
    let expected: HashSet<String> = expected.iter().map(|name| (*name).to_owned()).collect();
    assert_eq!(listed, expected, "{source}");
}

#[test]
fn every_update_adds_and_a_plain_assignment_replaces() {
    assert_listed("__all__ = ['a', 'b' 'c', r'd']\n", &["a", "bc", "d"]);
    assert_listed("__all__ = ['a']\n__all__ = ['b']\n", &["b"]);
    assert_listed("__all__ = ['a']\n__all__ = __all__ + ['b']\n", &["a", "b"]);
    assert_listed(
        "__all__: list[str] = ['a']\n__all__ += ('b',)\n",
        &["a", "b"],
    );
    assert_listed("__all__.append('a')\n__all__.extend(['b'])\n", &["a", "b"]);
    assert_listed("__all__.remove('a')\nother = ['b']\nx.append('c')\n", &[]);
}

#[test]
fn an_update_in_a_block_may_not_run_and_so_adds() {
    let source = "__all__ = ['a']\nif x:\n    __all__ = ['b']\nelse:\n    __all__ = ['c']\n";
    assert_listed(source, &["a", "b", "c"]);
    assert_listed("def f():\n    __all__ = ['a']\n", &[]);
}

#[test]
fn a_private_name_is_exported_only_where_it_is_listed() {
    let source = "__all__ = ['_a']\n";
    let tree = parse(source);
    let exports = Exports::new(tree.root_node(), source.as_bytes(), &Stub);
    let module = Place::default();
    let in_class = Place {
        in_class: true,
        ..module
    };
    let in_function = Place {
        in_function: true,
        ..module
    };
    for (name, place, exported) in [
        ("run", module, true),
        ("run", in_class, true),
        ("run", in_function, false),
        ("_a", module, true),
        ("_a", in_class, false),
        ("_b", module, false),
        ("__init__", in_class, true),
        ("__private", in_class, false),
    ] {
        assert_eq!(
            exports.is_exported(name, place),
            exported,
            "{name} {place:?}"
        );
    }
}
