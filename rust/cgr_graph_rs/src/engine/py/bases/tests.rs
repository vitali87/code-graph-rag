//! What bases of small projects name, as pass 2 has them and after stage 6.
//! `codebase_rag/tests/test_python_engine_bases.py` holds them to Python's on
//! generated projects.

use super::super::fold::tests::{folded, python, File};
use crate::engine::merge::Held;

/// Each base of the classes of `files`: the class, what pass 2 names the base
/// and what stage 6 does, one outside the project in brackets.
fn bases(test: &str, files: &[File<'_>], held: Vec<(Held, bool)>) -> Vec<String> {
    let fold = folded(test, files, held);
    let shown = fold.bases.iter().map(|base| {
        let parent = match &base.parent {
            None => "-".to_owned(),
            Some(parent) if parent.external => format!("[{}]", parent.name),
            Some(parent) => parent.name.clone(),
        };
        let deferred = &base.deferred;
        format!("{} {} {parent}", deferred.child, deferred.parent)
    });
    shown.collect()
}

#[test]
fn a_base_is_a_name_in_the_list_with_its_place_and_site() {
    let text = "class A(b.C, *D, E[int], metaclass=F, **G): pass\n";

    let fold = folded("written", &[python("a.py", text)], Vec::new());

    let found: Vec<_> = fold
        .bases
        .iter()
        .map(|base| {
            let base = &base.deferred;
            (base.index, base.parent.as_str(), base.site)
        })
        .collect();
    assert_eq!(
        found,
        [(0, "p.a.b.C", (1, 8, 1, 11)), (1, "p.a.E", (1, 17, 1, 18))]
    );
}

#[test]
fn a_base_is_looked_up_from_the_class_outwards() {
    let found = bases(
        "outwards",
        &[
            python(
                "pkg/__init__.py",
                "class Around: pass\nclass Later(Own): pass\n",
            ),
            python(
                "pkg/a.py",
                "import abc\nclass Own: pass\n\
                 class Outer:\n class Own: pass\n class In(Own): pass\n class Out(Around): pass\n\
                 class Top(Own, After, object): pass\n\
                 class After: pass\n",
            ),
        ],
        Vec::new(),
    );

    assert_eq!(
        found,
        [
            // Nothing imported, so it waits; any class of the name after.
            "p.pkg.Later p.pkg.Own p.pkg.a.Own",
            "p.pkg.a.Outer.In p.pkg.a.Outer.Own p.pkg.a.Outer.Own",
            "p.pkg.a.Outer.Out p.pkg.Around p.pkg.Around",
            "p.pkg.a.Top p.pkg.a.Own p.pkg.a.Own",
            "p.pkg.a.Top p.pkg.a.After p.pkg.a.After",
            "p.pkg.a.Top p.pkg.a.object [object]",
        ]
    );
}

#[test]
fn an_import_names_a_base_by_its_path_its_suffix_or_its_package() {
    let found = bases(
        "imported",
        &[
            python("pkg/__init__.py", "from .deep.models import Form\n"),
            python("pkg/deep/models.py", "class Form: pass\nclass Kept: pass\n"),
            python("src/lib/base.py", "class Base: pass\n"),
            python(
                "a.py",
                "import abc\nfrom pkg import Form, Kept\nfrom p.lib.base import Base\n\
                 class A(Form, Kept, Base, abc.ABC): pass\n",
            ),
        ],
        Vec::new(),
    );

    assert_eq!(
        found,
        [
            "p.a.A p.pkg.Form p.pkg.deep.models.Form",
            "p.a.A p.pkg.Kept -",
            "p.a.A p.lib.base.Base p.src.lib.base.Base",
            "p.a.A abc.ABC [abc.ABC]",
        ]
    );
}

#[test]
fn a_star_import_gives_a_base_and_leaves_no_guess() {
    let found = bases(
        "starred",
        &[
            python("one.py", "class Both: pass\nclass One: pass\n"),
            python(
                "two.py",
                "class Both: pass\nclass _Kept: pass\nclass Own: pass\n",
            ),
            python("other.py", "class Elsewhere: pass\n"),
            python(
                "a.py",
                "from one import *\nfrom two import *\nclass Own: pass\n\
                 class A(Both, One, _Kept, Own, Elsewhere): pass\n\
                 class Outer:\n class Hidden: pass\n\
                 class B(Hidden): pass\n",
            ),
        ],
        Vec::new(),
    );

    assert_eq!(
        found,
        [
            "p.a.A p.a.Both p.two.Both",
            "p.a.A p.a.One p.one.One",
            "p.a.A p.a._Kept [_Kept]",
            "p.a.A p.a.Own p.a.Own",
            "p.a.A p.a.Elsewhere [Elsewhere]",
            "p.a.B p.a.Hidden p.a.Outer.Hidden",
        ]
    );
}

#[test]
fn a_name_the_module_binds_below_its_star_imports_is_the_module_s() {
    let found = bases(
        "rebound",
        &[
            python("one.py", "class Base: pass\n"),
            python("two.py", "class Made: pass\n"),
            python(
                "a.py",
                "from one import *\nimport two\nBase = two.Made\nclass A(Base): pass\n",
            ),
        ],
        Vec::new(),
    );

    assert_eq!(found, ["p.a.A p.a.Base p.two.Made"]);
}

#[test]
fn a_class_is_no_base_of_itself() {
    let found = bases(
        "itself",
        &[python(
            "a.py",
            "class Error(Error): pass\n\
             class Outer:\n class Entry(Entry): pass\n",
        )],
        Vec::new(),
    );

    assert_eq!(
        found,
        [
            "p.a.Error p.a.Error [Error]",
            "p.a.Outer.Entry p.a.Outer.Entry -",
        ]
    );
}

#[test]
fn a_name_another_language_s_class_holds_is_python_s_beside_it() {
    let held = |name: &str| {
        let held = Held {
            qualified_name: name.to_owned(),
            natural: name.to_owned(),
            line: 0,
            column: 0,
            origin: None,
        };
        (held, true)
    };
    let text = "class C: pass\nclass D(C): pass\n";

    let found = bases(
        "foreign",
        &[
            python("a.py", text),
            python("b.py", "from a import *\nclass E(C, Only): pass\n"),
        ],
        vec![held("p.a.C"), held("p.a.Only")],
    );

    assert_eq!(
        found,
        [
            "p.a.D p.a.C p.a.C@1",
            "p.b.E p.b.C p.a.C@1",
            "p.b.E p.b.Only [Only]",
        ]
    );
}
