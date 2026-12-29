//! Imports pointed at a module JavaScript can load, on small projects: each
//! case's answer is Python's for the same files.
//! `codebase_rag/tests/test_js_ts_engine_definition_props.py` holds the
//! fold's import maps to Python's (`FOLD_CORNERS`' `own_language_*`).

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use super::super::fold::tests::naming;
use super::super::imports::ImportSite;
use super::{OwnLanguage, UNREACHABLE};
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{Module, NamingInputs};

const PROJECT: &str = "proj";
const IMPORTER: &str = "app.ts";

/// A binding of `imported` (None for a bare `require`'s whole module).
fn site(imported: Option<&str>) -> ImportSite {
    ImportSite {
        site: (1, 0, 1, 1),
        alias: None,
        imported: imported.map(str::to_owned),
    }
}

/// Where `target`, bound by the file at `importer` as `site` says, goes
/// beside `modules`, each `(name, path, language)`, with `missing` the
/// modules an import named a missing file of.
fn pointed(
    modules: &[(&str, &str, &str)],
    (importer, target): (&str, &str),
    site: Option<ImportSite>,
    missing: &[&str],
) -> String {
    let modules: BTreeMap<String, Module> = modules
        .iter()
        .map(|(qn, path, language)| {
            let module = Module {
                path: (*path).to_owned(),
                language: (*language).to_owned(),
            };
            ((*qn).to_owned(), module)
        })
        .collect();
    let rules = IgnoreRules::new([""; 0], [""; 0]);
    let naming = naming();
    let inputs = NamingInputs {
        root: Path::new("."),
        project_name: PROJECT,
        rules: &rules,
        naming: &naming,
        dot_suffix: false,
    };
    let missing: HashSet<String> = missing.iter().map(|qn| (*qn).to_owned()).collect();
    let sites: Vec<(String, ImportSite)> = site
        .into_iter()
        .map(|site| ("x".to_owned(), site))
        .collect();
    let mut mapping = vec![("x".to_owned(), target.to_owned())];
    OwnLanguage::new(&modules, &inputs, &missing).point(importer, &mut mapping, &sites);
    mapping.remove(0).1
}

#[test]
fn a_name_only_another_language_holds_reaches_nothing() {
    let python = [("proj.util.x", "util/x.py", "python")];

    let named = pointed(
        &python,
        (IMPORTER, "proj.util.x.Greeter"),
        Some(site(Some("Greeter"))),
        &[],
    );
    let whole = pointed(&python, (IMPORTER, "proj.util.x"), Some(site(None)), &[]);
    let unsited = pointed(&python, (IMPORTER, "proj.util.x.Greeter"), None, &[]);

    assert_eq!([named, whole, unsited], [UNREACHABLE; 3]);
}

#[test]
fn a_shared_stem_is_its_own_languages_file() {
    let shared = [
        ("proj.util.py", "util.py", "python"),
        ("proj.util.js", "util.js", "javascript"),
    ];

    let member = pointed(
        &shared,
        (IMPORTER, "proj.util.f"),
        Some(site(Some("f"))),
        &[],
    );
    let whole = pointed(&shared, (IMPORTER, "proj.util"), Some(site(Some("*"))), &[]);

    assert_eq!(member, "proj.util.js.f");
    assert_eq!(whole, "proj.util.js");
}

#[test]
fn of_two_files_on_a_shared_stem_the_implementation_is_taken_then_the_first_path() {
    let modules = [
        ("proj.util.d.ts", "util.d.ts", "typescript"),
        ("proj.util.py", "util.py", "python"),
        ("proj.util.ts", "util.ts", "typescript"),
        ("proj.util.js", "util.js", "javascript"),
    ];

    let target = (IMPORTER, "proj.util.f");

    assert_eq!(
        pointed(&modules, target, Some(site(Some("f"))), &[]),
        "proj.util.js.f"
    );
    assert_eq!(
        pointed(&modules[..2], target, Some(site(Some("f"))), &[]),
        "proj.util.d.ts.f"
    );
}

#[test]
fn a_folders_index_answers_for_a_name_another_language_holds() {
    let modules = [
        ("proj.pkg", "pkg.py", "python"),
        ("proj.pkg.index", "pkg/index.js", "javascript"),
    ];

    assert_eq!(
        pointed(
            &modules,
            (IMPORTER, "proj.pkg.f"),
            Some(site(Some("f"))),
            &[]
        ),
        "proj.pkg.index.f"
    );
}

#[test]
fn a_folders_init_is_no_entry_point_of_it() {
    let modules = [
        ("proj.pkg", "pkg.py", "python"),
        ("proj.pkg.init", "pkg/init.js", "javascript"),
    ];

    assert_eq!(
        pointed(
            &modules,
            (IMPORTER, "proj.pkg.f"),
            Some(site(Some("f"))),
            &[]
        ),
        UNREACHABLE
    );
}

#[test]
fn a_member_named_as_a_folder_stays_the_modules_own() {
    // `util.js` exports `helper`, which `util/helper/index.js` is named by
    // as well: with no site to say where the source ends, the name stays; a
    // source of that name is the folder's index.
    let modules = [
        ("proj.util", "util.js", "javascript"),
        ("proj.util.helper", "util/helper.py", "python"),
        (
            "proj.util.helper.index",
            "util/helper/index.js",
            "javascript",
        ),
    ];
    let target = (IMPORTER, "proj.util.helper");

    assert_eq!(pointed(&modules, target, None, &[]), "proj.util.helper");
    assert_eq!(
        pointed(&modules, target, Some(site(None)), &[]),
        "proj.util.helper.index"
    );
}

#[test]
fn a_name_its_own_language_holds_stays_as_written() {
    let modules = [
        ("proj.util", "util.ts", "typescript"),
        ("proj.card.vue", "card.vue", "tsx"),
    ];

    for (target, imported) in [
        ("proj.util.f", Some("f")),
        ("proj.util", None),
        ("proj.card.vue", None),
        ("lodash", None),
        ("node.fs.readFile", Some("readFile")),
        ("", None),
    ] {
        assert_eq!(
            pointed(&modules, (IMPORTER, target), Some(site(imported)), &[]),
            target
        );
    }
}

#[test]
fn a_specifier_naming_a_missing_file_stays_as_written() {
    // `./fmt.js` with only `fmt/index.js` there: the call pass reads that no
    // file answers to it.
    let modules = [
        ("proj.fmt.py", "fmt.py", "python"),
        ("proj.fmt.js", "fmt.js", "javascript"),
    ];
    let target = (IMPORTER, "proj.fmt.pad");

    assert_eq!(
        pointed(&modules, target, Some(site(Some("pad"))), &["proj.fmt"]),
        "proj.fmt.pad"
    );
    assert_eq!(
        pointed(&modules, target, Some(site(Some("pad"))), &[]),
        "proj.fmt.js.pad"
    );
}

#[test]
fn a_script_without_an_extension_keeps_its_imports() {
    let python = [("proj.util.x", "util/x.py", "python")];

    for importer in ["tool", "tool.run"] {
        assert_eq!(
            pointed(&python, (importer, "proj.util.x"), Some(site(None)), &[]),
            "proj.util.x"
        );
    }
    assert_eq!(
        pointed(&python, ("card.vue", "proj.util.x"), Some(site(None)), &[]),
        UNREACHABLE
    );
}
