//! The rows of small projects (`rows`): what contains each Module and each
//! definition, the deferred links as stage 6 resolves them, and the nodes
//! pass 2 writes twice. `codebase_rag/tests/test_js_ts_engine_definition_rows.py`
//! holds the rows to the ingestor calls Python makes on every JS/TS source
//! the tests write.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::Path;

use super::{rows, FileRows, RowInputs, FUNCTION, INHERITS, UNRESOLVED_SPECIFIERS};
use crate::engine::go::calls::walk::CALLS;
use crate::engine::go::facts::{FIELD, HAS_FIELD, HAS_PARAMETER, INDEX, PARAMETER};
use crate::engine::go::props::{Value, IS_EXPORTED, MODULE};
use crate::engine::go::rows::{Relationship, CONTAINS_MODULE, DEFINES, DEFINES_METHOD};
use crate::engine::js_ts::facts::{Groups, ENUM_VARIANT, HAS_VARIANT};
use crate::engine::js_ts::fold::tests::{folded, folded_with};
use crate::engine::merge::Label;
use crate::engine::rows::{FOLDER, PACKAGE, PROJECT};

const PROJECT_NAME: &str = "proj";
const ROOT: &str = "/repo";

/// The rows of every file of `files`, `(path, source)` in walk order, with
/// `elements` as the structure map.
fn rows_of(name: &str, files: &[(&str, &str)], elements: &[(&str, Option<&str>)]) -> Vec<FileRows> {
    rows_for(name, files, elements, Groups::default())
}

/// `rows_of`, with the members of `groups`.
fn rows_for(
    name: &str,
    files: &[(&str, &str)],
    elements: &[(&str, Option<&str>)],
    groups: Groups,
) -> Vec<FileRows> {
    let (index, folded) = if groups == Groups::default() {
        folded(name, files, Vec::new(), Vec::new())
    } else {
        folded_with(name, files, (Vec::new(), Vec::new()), groups)
    };
    let elements: Vec<(String, Option<String>)> = elements
        .iter()
        .map(|(folder, qn)| ((*folder).to_owned(), qn.map(str::to_owned)))
        .collect();
    let held = HashMap::new();
    let inputs = RowInputs {
        root: Path::new(ROOT),
        project_name: PROJECT_NAME,
        elements: &elements,
        held: &held,
        case: None,
    };
    let paths: HashSet<String> = files.iter().map(|(path, _)| (*path).to_owned()).collect();
    rows(&index, &folded, &inputs, &paths)
}

/// A relationship as `(start label, start value, rel_type, end value)`.
fn edges(found: &FileRows) -> Vec<(String, OsString, &'static str, OsString)> {
    found
        .relationships
        .iter()
        .map(|row: &Relationship| {
            (
                row.start.label.clone(),
                row.start.value.clone(),
                row.rel_type,
                row.end.value.clone(),
            )
        })
        .collect()
}

fn edge(
    label: &str,
    start: &str,
    rel_type: &'static str,
    end: &str,
) -> (String, OsString, &'static str, OsString) {
    (
        label.to_owned(),
        OsString::from(start),
        rel_type,
        OsString::from(end),
    )
}

#[test]
fn a_module_is_contained_by_its_package_else_its_folder_else_the_project() {
    let found = rows_of(
        "rows-containers",
        &[
            ("a.js", "function f() {}\n"),
            ("dir/b.js", "function g() {}\n"),
            ("pkg/c.js", "function h() {}\n"),
        ],
        &[(".", None), ("dir", None), ("pkg", Some("proj.pkg"))],
    );

    let starts: Vec<(String, OsString)> = found
        .iter()
        .map(|file| {
            let first = &file.relationships[0];
            assert_eq!(first.rel_type, CONTAINS_MODULE);
            (first.start.label.clone(), first.start.value.clone())
        })
        .collect();
    assert_eq!(
        starts[0],
        (PROJECT.to_owned(), OsString::from(PROJECT_NAME))
    );
    assert_eq!(starts[1].0, FOLDER);
    assert!(Path::new(&starts[1].1).ends_with("repo/dir"), "{starts:?}");
    assert_eq!(starts[2], (PACKAGE.to_owned(), OsString::from("proj.pkg")));
}

#[test]
fn each_definition_is_contained_as_pass_2_and_stage_6_contain_it() {
    let source = "function outer() {\n  function inner() {}\n  class Local { m() {} }\n}\n\
                  class A { m() { const arrow = () => 1; } }\n\
                  function Ctor() {}\nCtor.prototype.run = function () {};\n\
                  function wrap(target) { target.prototype.render = function () {}; }\n\
                  Missing.prototype.lost = function () {};\n";
    let found = rows_of("rows-containment", &[("a.js", source)], &[(".", None)]);

    let found = edges(&found[0]);
    for expected in [
        edge(MODULE, "proj.a", DEFINES, "proj.a.outer"),
        edge(FUNCTION, "proj.a.outer", DEFINES, "proj.a.outer.inner"),
        edge(FUNCTION, "proj.a.outer", DEFINES, "proj.a.outer.Local"),
        edge(
            "Class",
            "proj.a.outer.Local",
            DEFINES_METHOD,
            "proj.a.outer.Local.m",
        ),
        edge(MODULE, "proj.a", DEFINES, "proj.a.A"),
        edge("Class", "proj.a.A", DEFINES_METHOD, "proj.a.A.m"),
        // Written in a method the class pass registers after it.
        edge("Method", "proj.a.A.m", DEFINES, "proj.a.A.m.arrow"),
        // A prototype member under its constructor; under the function it
        // is written in when no constructor of its name is registered;
        // else under the module.
        edge(FUNCTION, "proj.a.Ctor", DEFINES, "proj.a.Ctor.run"),
        edge(FUNCTION, "proj.a.wrap", DEFINES, "proj.a.target.render"),
        edge(MODULE, "proj.a", DEFINES, "proj.a.Missing.lost"),
    ] {
        assert!(found.contains(&expected), "{expected:?} not in {found:#?}");
    }
}

#[test]
fn a_guess_by_position_finds_the_definition_a_later_pass_named_there() {
    // The function pass names `helper`'s parent by its position; the
    // CommonJS pass then names that function `receiver`.
    let source = "exports.receiver = function () {\n  function helper() {}\n};\n";
    let found = rows_of("rows-claimed", &[("a.js", source)], &[(".", None)]);

    assert!(edges(&found[0]).contains(&edge(
        FUNCTION,
        "proj.a.receiver",
        DEFINES,
        "proj.a.helper"
    )));
}

#[test]
fn an_interface_beside_a_value_of_its_name_keeps_its_members() {
    let source = "function Foo() {}\ninterface Foo { m(): void; }\n";
    let found = rows_of("rows-twin", &[("a.ts", source)], &[(".", None)]);

    let found = edges(&found[0]);
    assert!(found.contains(&edge(
        "Interface",
        "proj.a.Foo",
        DEFINES_METHOD,
        "proj.a.Foo.m"
    )));
    assert!(found.contains(&edge(MODULE, "proj.a", DEFINES, "proj.a.Foo")));
}

#[test]
fn what_pass_2_writes_twice_is_written_twice() {
    let source = "module.exports = function named() {};\nrequire('./missing');\n";
    let found = rows_of("rows-twice", &[("a.js", source)], &[(".", None)]);

    let file = &found[0];
    let named = file
        .nodes
        .iter()
        .find(|row| row.qualified_name == "proj.a.named")
        .unwrap();
    // As the function pass first wrote it, before the export marked it.
    assert!(!named.properties.contains(&(IS_EXPORTED, Value::Bool(true))));
    let updates: Vec<(&str, &str, &[(&str, Value)])> = file
        .updates
        .iter()
        .map(|row| (row.label, row.qualified_name.as_str(), &row.properties[1..]))
        .collect();
    assert_eq!(updates.len(), 2, "{updates:?}");
    assert_eq!(updates[0].0, MODULE);
    assert_eq!(updates[0].1, "proj.a");
    assert!(matches!(
        updates[0].2,
        [(UNRESOLVED_SPECIFIERS, Value::List(_))]
    ));
    assert_eq!(
        updates[1],
        (
            "Function",
            "proj.a.named",
            &[(IS_EXPORTED, Value::Bool(true))][..]
        )
    );
}

#[test]
fn the_module_extras_link_prototypes_and_call_at_load() {
    let source = "function Parent() {}\nfunction Child() {}\n\
                  Child.prototype = Object.create(Parent.prototype);\n\
                  module.exports = (function () { return 1; })();\n";
    let found = rows_of("rows-extras", &[("a.js", source)], &[(".", None)]);

    let file = &found[0];
    let inherits = file
        .relationships
        .iter()
        .find(|row| row.rel_type == INHERITS)
        .unwrap();
    assert_eq!(inherits.start.value, OsString::from("proj.a.Child"));
    assert_eq!(inherits.end.value, OsString::from("proj.a.Parent"));
    let site: Vec<&str> = inherits
        .properties
        .as_ref()
        .unwrap()
        .iter()
        .map(|(key, _)| *key)
        .collect();
    assert_eq!(site, ["line", "col", "end_line", "end_col"]);
    let calls: Vec<_> = file
        .relationships
        .iter()
        .filter(|row| row.rel_type == CALLS)
        .map(|row| (row.start.value.clone(), row.end.label.clone()))
        .collect();
    assert_eq!(calls, [(OsString::from("proj.a"), FUNCTION.to_owned())]);
}

#[test]
fn only_the_files_asked_for_get_rows() {
    let (index, folded) = folded(
        "rows-asked",
        &[("a.js", "function f() {}\n"), ("b.js", "function g() {}\n")],
        Vec::new(),
        Vec::new(),
    );
    let held = HashMap::new();
    let inputs = RowInputs {
        root: Path::new(ROOT),
        project_name: PROJECT_NAME,
        elements: &[],
        held: &held,
        case: None,
    };

    let found = rows(
        &index,
        &folded,
        &inputs,
        &HashSet::from(["b.js".to_owned()]),
    );

    assert_eq!(
        found
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>(),
        ["b.js"]
    );
}

const MEMBERS: Groups = Groups {
    parameters: true,
    fields: true,
    variants: true,
};

#[test]
fn the_members_follow_the_definitions_rows_and_what_declares_each_their_containment() {
    let found = rows_for(
        "rows-members",
        &[(
            "m.ts",
            "export enum E { A, B }\nexport class C {\n  x: number = 1;\n  m(a: E) {}\n}\nexport function f(b, c: C) {}\n",
        )],
        &[(".", None)],
        MEMBERS,
    );
    let file = &found[0];

    let labels: Vec<&str> = file.nodes.iter().map(|row| row.label).collect();
    assert_eq!(
        labels,
        [
            MODULE,
            FUNCTION,
            "Enum",
            "Class",
            "Method",
            PARAMETER,
            PARAMETER,
            ENUM_VARIANT,
            ENUM_VARIANT,
            FIELD,
            PARAMETER,
        ]
    );
    let declared: Vec<_> = file
        .relationships
        .iter()
        .filter(|row| [HAS_PARAMETER, HAS_FIELD, HAS_VARIANT].contains(&row.rel_type))
        .map(|row| {
            (
                row.start.label.clone(),
                row.start.value.clone(),
                row.rel_type,
                row.end.value.clone(),
                row.properties.clone(),
            )
        })
        .collect();
    let index = |at: usize| Some(vec![(INDEX, Value::Number(at))]);
    assert_eq!(
        declared,
        [
            (
                "Function",
                "proj.m.f",
                HAS_PARAMETER,
                "proj.m.f.0",
                index(0)
            ),
            (
                "Function",
                "proj.m.f",
                HAS_PARAMETER,
                "proj.m.f.1",
                index(1)
            ),
            ("Enum", "proj.m.E", HAS_VARIANT, "proj.m.E.A", index(0)),
            ("Enum", "proj.m.E", HAS_VARIANT, "proj.m.E.B", index(1)),
            ("Class", "proj.m.C", HAS_FIELD, "proj.m.C.x", None),
            (
                "Method",
                "proj.m.C.m",
                HAS_PARAMETER,
                "proj.m.C.m.0",
                index(0)
            ),
        ]
        .map(|(label, start, rel_type, end, properties)| {
            (
                label.to_owned(),
                OsString::from(start),
                rel_type,
                OsString::from(end),
                properties,
            )
        })
    );
    // After every definition's containment, so no batch writes one before
    // the node it joins.
    let first_member = file
        .relationships
        .iter()
        .position(|row| row.rel_type == HAS_PARAMETER)
        .unwrap();
    assert!(file.relationships[..first_member].iter().all(|row| [
        CONTAINS_MODULE,
        DEFINES,
        DEFINES_METHOD
    ]
    .contains(&row.rel_type)));
    let typed: Vec<(&str, &str)> = file
        .pending
        .parameter_types
        .iter()
        .chain(&file.pending.field_types)
        .map(|pending| (pending.qualified_name.as_str(), pending.type_name.as_str()))
        .collect();
    assert_eq!(
        typed,
        [
            ("proj.m.f.1", "C"),
            ("proj.m.C.m.0", "E"),
            ("proj.m.C.x", "number")
        ]
    );
    let facts: Vec<(Label, &str)> = file
        .pending
        .type_facts
        .iter()
        .map(|fact| (fact.label, fact.qualified_name.as_str()))
        .collect();
    assert_eq!(
        facts,
        [(Label::Function, "proj.m.f"), (Label::Method, "proj.m.C.m")]
    );
    assert_eq!(file.language, "typescript");
    assert_eq!(file.module_qn, "proj.m");
}

#[test]
fn a_file_read_again_names_its_members_under_the_names_it_took_then() {
    let found = rows_for(
        "rows-members-clash",
        &[
            ("foo.ts", "export class bar { baz() {} }\n"),
            ("foo/bar.ts", "export function baz(x: number) {}\n"),
        ],
        &[(".", None), ("foo", None)],
        MEMBERS,
    );

    let parameters: Vec<&str> = found[1]
        .nodes
        .iter()
        .filter(|row| row.label == PARAMETER)
        .map(|row| row.qualified_name.as_str())
        .collect();
    assert_eq!(parameters, ["proj.foo.bar.baz@1.0"]);
    assert_eq!(
        found[1].pending.type_facts[0].qualified_name,
        "proj.foo.bar.baz@1"
    );
    assert_eq!(
        found[1].pending.parameter_types[0].qualified_name,
        "proj.foo.bar.baz@1.0"
    );
}

#[test]
fn the_imports_pending_are_the_files_import_map_then_its_side_effect_imports() {
    let found = rows_of(
        "rows-imports",
        &[
            ("a.js", "export const x = 1;\n"),
            (
                "b.js",
                "import { x as y } from './a';\nimport './a';\nimport z from './a';\n",
            ),
        ],
        &[(".", None)],
    );

    let imports: Vec<(&str, Option<&str>)> = found[1]
        .pending
        .imports
        .iter()
        .map(|import| {
            (
                import.full_name.as_str(),
                import.site.as_ref().and_then(|site| site.alias.as_deref()),
            )
        })
        .collect();
    assert_eq!(
        imports,
        [
            ("proj.a.x", Some("y")),
            ("proj.a.default", Some("z")),
            ("proj.a", None)
        ]
    );
    assert!(found[0].pending.imports.is_empty());
}
