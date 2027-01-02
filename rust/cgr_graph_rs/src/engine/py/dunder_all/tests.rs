//! What a module's `__all__` lists, on the corners of each rule. The expected
//! values are Python's: `codebase_rag/tests/test_python_engine_import_facts.py`
//! compares the two on every source the tests write and on generated and
//! damaged ones.

use super::super::tests::parse;
use super::listed;

/// The names `source` lists, in order; None where the list is unread.
fn all(source: &str) -> Option<Vec<String>> {
    let names = listed(parse(source).root_node(), source.as_bytes())?;
    Some(names.into_iter().collect())
}

fn assert_all(source: &str, expected: &[&str]) {
    let expected: Vec<String> = expected.iter().map(|name| (*name).to_owned()).collect();
    assert_eq!(all(source), Some(expected), "{source}");
}

#[test]
fn a_list_is_read_from_its_literal_and_what_is_added() {
    assert_all("__all__ = ['b', \"a\"]\n", &["a", "b"]);
    assert_all("__all__: list[str] = (('a',))\n", &["a"]);
    assert_all("__all__ = []\n", &[]);
    assert_all(
        "__all__ = ['a']\n__all__ += ['b']\n__all__.append('c')\n__all__.extend(('d',))\n",
        &["a", "b", "c", "d"],
    );
    assert_all("__all__ = ['a']\n__all__ = ['b']\n", &["b"]);
}

#[test]
fn a_list_is_read_through_its_other_names() {
    assert_all("__all__ = names = ['a']\nnames += ['b']\n", &["a", "b"]);
    assert_all(
        "names = __all__ = ['a']\nnames = []\nnames += ['b']\n",
        &["a"],
    );
    // A tuple is no list two names could share a change of.
    assert_all("__all__ = names = ('a',)\nnames += ('b',)\n", &["a"]);
}

#[test]
fn a_module_without_a_list_or_with_one_not_spelled_out_has_none() {
    for source in [
        "x = 1\n",
        "x = '__all__'\n",
        "def f():\n    __all__ = ['a']\n",
        "__all__ = [name for name in dir()]\n",
        "__all__ = ['a', *more]\n",
        "__all__ = ['a.b']\n",
        "__all__ = ['a\\x41']\n",
        "__all__ = ['a\u{93e}']\n",
        "__all__ = ['a']\n__all__ += more\n",
        "__all__ = ['a']\n__all__ -= ['a']\n",
        "__all__ = ['a']\n__all__.remove('a')\n",
        "__all__ = ['a']\nif x:\n    __all__.append('b')\n",
        "__all__ = ['a']\nregister(__all__)\n",
        "__all__ = ['a']\ndel __all__\n",
    ] {
        assert_eq!(all(source), None, "{source}");
    }
}

#[test]
fn a_later_literal_makes_an_unread_list_readable_again() {
    assert_all("__all__ = make()\n__all__ = ['a']\n", &["a"]);
    // A body that changes it may run after any statement.
    let late = "__all__ = ['a']\ndef f():\n    __all__.append('b')\n__all__ = ['c']\n";
    assert_eq!(all(late), None);
}

#[test]
fn reading_the_list_leaves_it_as_it_was() {
    for reading in [
        "print(len(__all__))\n",
        "assert 'a' in __all__\n",
        "for name in __all__:\n    pass\n",
        "assert __all__ == ['a']\n",
        "names = __all__ + ['b']\n",
        "def f():\n    __all__ = []\n    __all__.append('b')\n",
        "class C:\n    __all__ = []\n",
    ] {
        assert_all(&format!("__all__ = ['a']\n{reading}"), &["a"]);
    }
    // `len` is the project's own here.
    let own = "__all__ = ['a']\ndef len(x): x.append('b')\nprint(len(__all__))\n";
    assert_eq!(all(own), None);
}

#[test]
fn a_default_and_a_class_body_add_to_the_list_as_they_run() {
    assert_all(
        "__all__ = ['a']\ndef f(x=__all__.append('b')): pass\n",
        &["a", "b"],
    );
    assert_all(
        "__all__ = ['a']\nclass C:\n    __all__.append('b')\n",
        &["a", "b"],
    );
    let own = "__all__ = ['a']\nclass C:\n    __all__ = []\n    __all__.append('b')\n";
    assert_all(own, &["a"]);
}

#[test]
fn a_deeply_nested_list_is_read_without_a_deep_stack() {
    let listing = format!(
        "__all__ = {}['a']{}\n",
        "(".repeat(5_000),
        ")".repeat(5_000)
    );
    assert_all(&listing, &["a"]);
}
