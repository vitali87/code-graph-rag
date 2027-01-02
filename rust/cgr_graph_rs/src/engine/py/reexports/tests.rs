//! Names followed on small projects, and where a walk gives up: star imports
//! nested deeper than Python's walk can go, and ones that double the work
//! with every module.
//! `codebase_rag/tests/test_python_engine_reexports.py` holds the walk to
//! Python's on generated packages.

use std::time::{Duration, Instant};

use super::super::fold::tests::{folded, python};
use super::{Rules, DEEPEST};

const BOTH: [Rules; 2] = [Rules::Imports, Rules::Runtime];
/// What a lookup that gives up may take on a debug build, far past what it
/// takes; without the limits it takes hours.
const BUDGET: Duration = Duration::from_secs(60);

/// Where `name` leads among `files`, each `(path, text)`, by `rules`.
fn lead(test: &str, files: &[(String, String)], name: &str, rules: Rules) -> String {
    let files: Vec<_> = files
        .iter()
        .map(|(path, text)| python(path, text))
        .collect();
    let fold = folded(test, &files, Vec::new());
    fold.tables.follow(name, &fold.index.registry, rules)
}

fn files(texts: &[(&str, &str)]) -> Vec<(String, String)> {
    texts
        .iter()
        .map(|(path, text)| ((*path).to_owned(), (*text).to_owned()))
        .collect()
}

#[test]
fn a_name_leads_through_imports_to_its_definition() {
    let project = files(&[
        ("a.py", "from b import *\nfrom c import run as made\n"),
        ("b.py", "from c import *\n"),
        ("c.py", "def run(): pass\ndef _own(): pass\n"),
    ]);

    for rules in BOTH {
        let lead = |name| lead("leads", &project, name, rules);
        assert_eq!(lead("p.a.run"), "p.c.run");
        assert_eq!(lead("p.a.made"), "p.c.run");
        // A star import takes no private name.
        assert_eq!(lead("p.a._own"), "p.a._own");
        assert_eq!(lead("p.a.gone"), "p.a.gone");
    }
}

#[test]
fn a_later_import_takes_a_definition_s_name_once_the_module_has_run() {
    let project = files(&[
        ("a.py", "def run(): pass\nfrom b import *\n"),
        ("b.py", "def run(): pass\n"),
    ]);

    let lead = |rules| lead("taken", &project, "p.a.run", rules);

    assert_eq!(lead(Rules::Imports), "p.a.run");
    assert_eq!(lead(Rules::Runtime), "p.b.run");
}

#[test]
fn a_name_two_ways_through_a_module_bind_apart_leads_nowhere() {
    let project = files(&[
        (
            "a.py",
            "if x:\n    from b import *\nelse:\n    from c import *\n",
        ),
        ("b.py", "def run(): pass\ndef one(): pass\n"),
        ("c.py", "def run(): pass\nfrom b import one\n"),
    ]);

    let lead = |name| lead("ways", &project, name, Rules::Runtime);

    assert_eq!(lead("p.a.run"), "p.a.run");
    assert_eq!(lead("p.a.one"), "p.b.one");
}

/// `length` modules that star-import the next, the last one defining `run`.
fn chain(length: usize) -> Vec<(String, String)> {
    (0..length)
        .map(|at| {
            let text = if at + 1 == length {
                "def run(): pass\n".to_owned()
            } else {
                format!("from m{} import *\n", at + 1)
            };
            (format!("m{at}.py"), text)
        })
        .collect()
}

#[test]
fn star_imports_are_followed_as_deep_as_python_s_walk_goes_and_no_deeper() {
    for rules in BOTH {
        let lead = |length| lead("deep", &chain(length), "p.m0.run", rules);
        assert_eq!(lead(DEEPEST), format!("p.m{}.run", DEEPEST - 1));
        assert_eq!(lead(DEEPEST + 2), "p.m0.run");
    }
}

#[test]
fn late_reads_of_one_another_are_followed_as_deep_and_no_deeper() {
    // Any star import may take `run`, so each `run = run` is read late, by way
    // of the one before it.
    let lead = |times| {
        let again = "from empty import *\nrun = run\n".repeat(times);
        let project = files(&[
            ("a.py", &format!("from b import run\n{again}")),
            ("b.py", "def run(): pass\n"),
            ("empty.py", "def other(): pass\n"),
        ]);
        lead("late", &project, "p.a.run", Rules::Runtime)
    };

    // The first of them asks each star import in turn.
    assert_eq!(lead(DEEPEST - 2), "p.b.run");
    assert_eq!(lead(20_000), "p.a.run");
}

#[test]
fn a_lookup_that_doubles_with_every_module_gives_up() {
    // Two modules a layer, each star-importing both of the next, the last
    // layer the first: no path's answer can be kept for another.
    const LAYERS: usize = 40;
    let mut project = Vec::new();
    for layer in 0..LAYERS {
        let next = (layer + 1) % LAYERS;
        for side in ["a", "b"] {
            let text = format!("from a{next} import *\nfrom b{next} import *\n");
            project.push((format!("{side}{layer}.py"), text));
        }
    }

    for rules in BOTH {
        let started = Instant::now();
        assert_eq!(lead("circle", &project, "p.a0.run", rules), "p.a0.run");
        assert!(started.elapsed() < BUDGET);
    }
}
