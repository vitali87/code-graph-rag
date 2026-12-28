//! The type checker's join and the interface link on the cases
//! `codebase_rag/tests/test_go_implicit_interfaces.py` indexes through the
//! real parsers, from the files read to the rows and tables the link hands
//! back; the deep chains, diamonds and cascades are timed.
//! `codebase_rag/tests/test_go_engine_interfaces.py` holds the whole link to
//! Python's on these shapes and on every Go snippet the tests write.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::super::imports::ModulePath;
use super::super::GO_LANGUAGE;
use super::{link, Facts, Link, Others, Property};
use crate::engine::ignore::IgnoreRules;
use crate::engine::merge::{Held, NamingInputs, NamingRules, Position, ProjectIndex};
use crate::engine::tests::Scratch;
use crate::engine::Engine;

const PROJECT: &str = "proj";
/// What a deep shape may take on a debug build, far past what it takes: a
/// walk that repeats work per path takes hours on these.
const DEEP_SHAPE_BUDGET: Duration = Duration::from_secs(30);

fn naming() -> NamingRules {
    NamingRules::new(
        vec![(".go".to_owned(), GO_LANGUAGE.to_owned())],
        &[],
        Vec::new(),
        ".d.",
        Vec::new(),
        ".ipynb".to_owned(),
    )
}

/// A repository of `files` under a fresh folder, with a `go.mod` of
/// `module_path` at its root, and its index read on `threads` threads;
/// with what other languages hold under its modules' names, each
/// `(qualified name, label)`.
struct Repo {
    scratch: Scratch,
    index: ProjectIndex,
    others: Vec<(String, String)>,
}

impl Repo {
    fn on(threads: usize, name: &str, module_path: &str, files: &[(&str, String)]) -> Repo {
        Repo::holding(threads, name, module_path, files, &[])
    }

    fn holding(
        threads: usize,
        name: &str,
        module_path: &str,
        files: &[(&str, String)],
        others: &[(&str, &str)],
    ) -> Repo {
        let scratch = Scratch::new(name);
        for (rel, text) in files {
            let path = scratch.0.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, text).unwrap();
        }
        fs::write(scratch.0.join("go.mod"), format!("module {module_path}\n")).unwrap();
        let claims = files
            .iter()
            .enumerate()
            .map(|(at, (rel, _))| (at, (*rel).to_owned(), GO_LANGUAGE.to_owned()))
            .collect();
        let rules = IgnoreRules::new([""; 0], [""; 0]);
        let naming = naming();
        let root: PathBuf = scratch.0.clone();
        let inputs = NamingInputs {
            root: &root,
            project_name: PROJECT,
            rules: &rules,
            naming: &naming,
            dot_suffix: false,
        };
        let module_paths = [ModulePath {
            module_path: module_path.to_owned(),
            dotted: String::new(),
            anchor: root.clone(),
        }];
        // Each other's name is held, as the run holds it, so Go's are named
        // around it.
        let held = others
            .iter()
            .map(|(qualified_name, _)| Held {
                qualified_name: (*qualified_name).to_owned(),
                natural: (*qualified_name).to_owned(),
                line: 0,
                column: 0,
                origin: None,
            })
            .collect();
        let index = Engine::new(threads)
            .unwrap()
            .go_index(claims, &inputs, &module_paths, held)
            .unwrap();
        let others = others
            .iter()
            .map(|(qn, label)| ((*qn).to_owned(), (*label).to_owned()))
            .collect();
        Repo {
            scratch,
            index,
            others,
        }
    }

    fn new(name: &str, files: &[(&str, String)]) -> Repo {
        Repo::on(1, name, PROJECT, files)
    }

    fn link(&self, facts: &Facts) -> Link {
        let imports: HashMap<String, HashMap<String, String>> = self
            .index
            .imports
            .iter()
            .map(|(qn, mapping)| (qn.clone(), mapping.iter().cloned().collect()))
            .collect();
        let others = Others::new(&self.index, self.others.clone());
        link(
            &self.index,
            &self.scratch.0,
            PROJECT,
            &imports,
            &others,
            facts,
        )
    }

    /// The link with no type checker run.
    fn names(&self) -> Link {
        self.link(&Facts::default())
    }
}

fn owned(files: &[(&str, &str)]) -> Vec<(&'static str, String)> {
    files
        .iter()
        .map(|(rel, text)| (leak(rel), (*text).to_owned()))
        .collect()
}

fn leak(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

/// Each `rel_type` edge, `(start, end)`, with its `resolution` if any.
fn edges(found: &Link, rel_type: &str) -> BTreeMap<(String, String), Option<String>> {
    found
        .relationships
        .iter()
        .filter(|row| row.rel_type == rel_type)
        .map(|row| {
            let resolution = row
                .properties
                .iter()
                .flatten()
                .find(|(key, _)| *key == super::RESOLUTION)
                .map(|(_, value)| match value {
                    Property::Text(text) => text.clone(),
                    Property::Number(number) => number.to_string(),
                });
            ((row.start.1.clone(), row.end.1.clone()), resolution)
        })
        .collect()
}

fn implementers(found: &Link, interface_qn: &str) -> BTreeSet<String> {
    edges(found, super::IMPLEMENTS)
        .into_keys()
        .filter(|(_, target)| target == interface_qn)
        .map(|(source, _)| source)
        .collect()
}

/// Each interface's `implementers_unknown` mark.
fn marks(found: &Link) -> BTreeMap<String, String> {
    found
        .nodes
        .iter()
        .map(|row| {
            let text = |key: &str| {
                row.properties
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, value)| match value {
                        Property::Text(text) => text.clone(),
                        Property::Number(number) => number.to_string(),
                    })
                    .unwrap()
            };
            (
                text(super::QUALIFIED_NAME),
                text(super::IMPLEMENTERS_UNKNOWN),
            )
        })
        .collect()
}

fn pair(start: &str, end: &str) -> (String, String) {
    (start.to_owned(), end.to_owned())
}

/// Where `type <name>` is declared in `text`, the file at `rel`: the
/// position the type checker names it by, its name token.
fn declared_at(rel: &str, text: &str, name: &str) -> Position {
    let written = format!("type {name} ");
    let (line, found) = text
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains(&written))
        .unwrap_or_else(|| panic!("no type {name} in {rel}"));
    let column = found.find(&written).unwrap() + "type ".len();
    (rel.to_owned(), line + 1, column)
}

const SHAPES: &str = "package shapes\n\ntype Shape interface {\n\tArea() float64\n}\n\n\
type Square struct{ S float64 }\n\nfunc (s Square) Area() float64 { return s.S * s.S }\n\n\
type Circle struct{ R float64 }\n\nfunc (c *Circle) Area() float64 { return 3.14 * c.R * c.R }\n\n\
type NotAShape struct{}\n\nfunc (n NotAShape) Perimeter() float64 { return 0 }\n";

#[test]
fn value_and_pointer_receiver_types_implement_and_override_by_name() {
    let repo = Repo::new("link-shapes", &owned(&[("shapes.go", SHAPES)]));

    let found = repo.names();

    let implements = edges(&found, super::IMPLEMENTS);
    let heuristic = Some(super::HEURISTIC.to_owned());
    for implementer in ["Square", "Circle"] {
        let edge = pair(&format!("proj.shapes.{implementer}"), "proj.shapes.Shape");
        assert_eq!(implements.get(&edge), Some(&heuristic), "{implements:?}");
    }
    assert!(!implements.contains_key(&pair("proj.shapes.NotAShape", "proj.shapes.Shape")));
    let overrides = edges(&found, super::OVERRIDES);
    for method in ["Square.Area", "Circle.Area"] {
        let edge = pair(&format!("proj.shapes.{method}"), "proj.shapes.Shape.Area");
        assert_eq!(overrides.get(&edge), Some(&heuristic), "{overrides:?}");
    }
    assert_eq!(marks(&found)["proj.shapes.Shape"], "");
    assert_eq!(
        found.guessed,
        [
            pair("proj.shapes.Shape", "proj.shapes.Circle"),
            pair("proj.shapes.Shape", "proj.shapes.Square"),
        ]
    );
    assert!(found.proven.is_empty());
}

const GEO_SHAPE: &str = "package geo\n\ntype Shape interface {\n\tArea() float64\n}\n";
const GEO_SQUARE: &str =
    "package geo\n\ntype Square struct{ S float64 }\n\nfunc (s Square) Area() float64 { return 1 }\n";
const HEX: &str =
    "package tiles\n\ntype Hex struct{ R float64 }\n\nfunc (h *Hex) Area() float64 { return 2 }\n";
const SOLIDS: &str = "package solids\n\nimport \"example.com/goapp/geo\"\n\n\
type Solid interface {\n\tgeo.Shape\n\tVolume() float64\n}\n\n\
type Cube struct{ S float64 }\n\nfunc (c Cube) Area() float64   { return 6 }\n\
func (c Cube) Volume() float64 { return 1 }\n";

#[test]
fn types_of_other_packages_implement_and_an_imported_embed_counts() {
    let files = owned(&[
        ("geo/shape.go", GEO_SHAPE),
        ("geo/square.go", GEO_SQUARE),
        ("tiles/hex.go", HEX),
        ("solids/solid.go", SOLIDS),
    ]);
    let repo = Repo::on(1, "link-goapp", "example.com/goapp", &files);

    let found = repo.names();

    let shape = "proj.geo.shape.Shape";
    let solid = "proj.solids.solid.Solid";
    assert_eq!(
        implementers(&found, shape),
        BTreeSet::from([
            "proj.geo.square.Square".to_owned(),
            "proj.solids.solid.Cube".to_owned(),
            "proj.tiles.hex.Hex".to_owned(),
        ])
    );
    assert_eq!(
        implementers(&found, solid),
        BTreeSet::from(["proj.solids.solid.Cube".to_owned()])
    );
    let inherits = found
        .relationships
        .iter()
        .find(|row| row.rel_type == super::INHERITS)
        .unwrap();
    assert_eq!(inherits.start, (super::INTERFACE, solid.to_owned()));
    assert_eq!(inherits.end, (super::INTERFACE, shape.to_owned()));
    assert_eq!(
        inherits.properties,
        Some(vec![(super::BASE_INDEX, Property::Number(0))])
    );
    assert!(found
        .parents
        .contains(&(solid.to_owned(), vec![shape.to_owned()])));
}

const NEGATIVES: &str = "package shapes\n\nimport \"fmt\"\n\n\
type Shape interface {\n\tArea() float64\n\tPerimeter() float64\n}\n\n\
type Scaler interface {\n\tScale(f float64)\n}\n\n\
type Anything interface{}\n\ntype Whatever interface {\n\tany\n}\n\n\
type Named interface {\n\tfmt.Stringer\n\tName() string\n}\n\n\
type Number interface {\n\t~int | ~float64\n\tString() string\n}\n\n\
type Fault interface {\n\terror\n\tCode() int\n}\n\n\
type Square struct{ S float64 }\n\n\
func (s Square) Area() float64      { return 1 }\nfunc (s Square) Perimeter() float64 { return 4 }\n\
func (s Square) Name() string       { return \"square\" }\nfunc (s Square) String() string     { return \"square\" }\n\n\
type Disc struct{ R float64 }\n\nfunc (d Disc) Area() float64 { return 3 }\n\n\
type Zoom struct{}\n\nfunc (z Zoom) Scale() {}\n\n\
type Painter struct{}\n\nfunc (p Painter) Area(layers int) float64    { return 0 }\n\
func (p Painter) Perimeter(dash int) float64 { return 0 }\n\n\
type Failure struct{}\n\nfunc (f Failure) Error() string { return \"failed\" }\n\
func (f Failure) Code() int     { return 1 }\n";

#[test]
fn a_missing_method_another_arity_an_empty_or_unknown_set_implement_nothing() {
    let repo = Repo::new("link-negatives", &owned(&[("shapes.go", NEGATIVES)]));

    let found = repo.names();

    let of = |name: &str| implementers(&found, &format!("proj.shapes.{name}"));
    assert_eq!(
        of("Shape"),
        BTreeSet::from(["proj.shapes.Square".to_owned()])
    );
    for name in ["Scaler", "Anything", "Whatever", "Named", "Number"] {
        assert_eq!(of(name), BTreeSet::new(), "{name}");
    }
    // The predeclared `error` counts when embedded.
    assert_eq!(
        of("Fault"),
        BTreeSet::from(["proj.shapes.Failure".to_owned()])
    );
    let marks = marks(&found);
    assert_eq!(marks["proj.shapes.Named"], super::UNKNOWN_EMBEDS);
    assert_eq!(marks["proj.shapes.Number"], super::UNKNOWN_EMBEDS);
    assert_eq!(marks["proj.shapes.Shape"], "");
}

const STORE: &str = "package store\n\ntype Store interface {\n\tget(key string) string\n}\n\n\
type mem struct{}\n\nfunc (m mem) get(key string) string { return key }\n";
const STORE_NAMED: &str = "package store\n\ntype named struct{}\n\n\
func (n named) get(key string) string { return key }\nfunc (n named) Name() string { return \"n\" }\n";
const API: &str = "package api\n\nimport \"example.com/unexp/store\"\n\n\
type Named interface {\n\tstore.Store\n\tName() string\n}\n";
const OTHER: &str = "package other\n\ntype Fake struct{}\n\n\
func (f Fake) get(key string) string { return key }\nfunc (f Fake) Name() string { return \"f\" }\n";

#[test]
fn an_unexported_method_is_satisfied_only_inside_its_package() {
    let files = owned(&[
        ("store/store.go", STORE),
        ("store/named.go", STORE_NAMED),
        ("api/api.go", API),
        ("other/other.go", OTHER),
    ]);
    let repo = Repo::on(1, "link-unexported", "example.com/unexp", &files);

    let found = repo.names();

    let store = "proj.store.store.Store";
    assert_eq!(
        implementers(&found, store),
        BTreeSet::from([
            "proj.store.named.named".to_owned(),
            "proj.store.store.mem".to_owned(),
        ])
    );
    // The embedded `get` keeps store's package: only `named` is a Named.
    assert_eq!(
        implementers(&found, "proj.api.api.Named"),
        BTreeSet::from(["proj.store.named.named".to_owned()])
    );
    let overrides = edges(&found, super::OVERRIDES);
    assert!(overrides.contains_key(&pair(
        "proj.store.store.mem.get",
        "proj.store.store.Store.get"
    )));
    assert!(!overrides
        .keys()
        .any(|(source, _)| source.starts_with("proj.other.")));
}

#[test]
fn a_proven_pair_is_joined_and_the_type_checker_owns_what_it_compared() {
    let repo = Repo::new("link-proven", &owned(&[("shapes.go", SHAPES)]));
    let at = |name: &str| declared_at("shapes.go", SHAPES, name);
    let facts = Facts {
        // A pair whose implementer the index holds no type at is dropped.
        implements: vec![
            (at("Square"), at("Shape")),
            (("shapes.go".to_owned(), 1, 0), at("Shape")),
        ],
        analysed_roots: [".".to_owned()].into(),
        checked_files: ["shapes.go".to_owned()].into(),
        compared: vec![at("Shape"), at("Square"), at("Circle"), at("NotAShape")],
        refuted: Vec::new(),
    };

    let found = repo.link(&facts);

    // The join comes first, without a resolution: the compiler's word.
    let first = &found.relationships[0];
    assert_eq!(first.start, ("Class", "proj.shapes.Square".to_owned()));
    assert_eq!(first.end, ("Interface", "proj.shapes.Shape".to_owned()));
    assert_eq!(first.properties, None);
    assert_eq!(
        found.proven,
        [pair("proj.shapes.Shape", "proj.shapes.Square")]
    );
    // Circle's pair the type checker did not prove does not hold.
    assert_eq!(
        implementers(&found, "proj.shapes.Shape"),
        BTreeSet::from(["proj.shapes.Square".to_owned()])
    );
    assert!(found.guessed.is_empty());
    let overrides = edges(&found, super::OVERRIDES);
    assert_eq!(
        overrides.get(&pair("proj.shapes.Square.Area", "proj.shapes.Shape.Area")),
        Some(&None)
    );
}

const PROMOTED: &str = "package p\n\ntype I interface {\n\tM()\n\tN()\n}\n\n\
type S struct{}\n\nfunc (S) N() {}\n\ntype T struct {\n\tS\n}\n\nfunc (T) M() {}\n";

#[test]
fn a_proven_pair_the_names_cannot_see_holds_wherever_both_ends_do() {
    // T has N through the struct it embeds, which the method sets do not
    // read: the names find no build holding the pair the type checker
    // proved, so it holds wherever T does, and T.M is I.M's.
    let repo = Repo::new("link-promoted", &owned(&[("p/p.go", PROMOTED)]));
    let at = |name: &str| declared_at("p/p.go", PROMOTED, name);
    let facts = Facts {
        implements: vec![(at("T"), at("I"))],
        analysed_roots: [".".to_owned()].into(),
        checked_files: ["p/p.go".to_owned()].into(),
        compared: vec![at("I"), at("S"), at("T")],
        refuted: Vec::new(),
    };

    let found = repo.link(&facts);

    let overrides = edges(&found, super::OVERRIDES);
    assert_eq!(
        overrides.get(&pair("proj.p.p.T.M", "proj.p.p.I.M")),
        Some(&None),
        "{overrides:?}"
    );
    assert_eq!(
        found.pair_builds,
        [(
            pair("proj.p.p.I", "proj.p.p.T"),
            crate::engine::go::builds::Expr::always()
        )]
    );
}

#[test]
fn a_module_the_type_checker_did_not_analyse_keeps_the_name_match() {
    let repo = Repo::new("link-degraded", &owned(&[("shapes.go", SHAPES)]));
    let at = |name: &str| declared_at("shapes.go", SHAPES, name);
    let facts = Facts {
        implements: Vec::new(),
        analysed_roots: Default::default(),
        checked_files: ["shapes.go".to_owned()].into(),
        compared: vec![at("Shape"), at("Square"), at("Circle")],
        refuted: Vec::new(),
    };

    let found = repo.link(&facts);

    assert_eq!(implementers(&found, "proj.shapes.Shape").len(), 2);
}

/// `VARIANT_FILES`: `T` declares `Area` once per build, `U`'s other build
/// another result, `W`'s a defined type the names cannot see through.
fn variant_files() -> Vec<(&'static str, String)> {
    owned(&[
        (
            "shape.go",
            "package shapes\n\ntype Shape interface {\n\tArea() float64\n}\n\n\
             type T struct{}\n\ntype U struct{}\n\ntype W struct{}\n\n\
             type Celsius float64\n\ntype Square struct{}\n\n\
             func (s Square) Area() float64 { return 3 }\n",
        ),
        (
            "t_windows.go",
            "package shapes\n\nfunc (t T) Area() float64 { return 1 }\n\n\
             func (t T) Size() float64 { return 1 }\n\nfunc (u U) Area() float64 { return 1 }\n\n\
             func (w W) Area() float64 { return 1 }\n",
        ),
        (
            "t_other.go",
            "//go:build !windows\n\npackage shapes\n\nfunc (t T) Area() float64 { return 2 }\n\n\
             func (t T) Size() float64 { return 2 }\n\nfunc (u U) Area() int { return 2 }\n\n\
             func (w W) Area() Celsius { return 2 }\n",
        ),
    ])
}

#[test]
fn every_build_variant_of_a_method_overrides_the_interface_method() {
    let repo = Repo::new("link-variants", &variant_files());

    let found = repo.names();

    let declared_in = |prefix: &str, file: &str| -> String {
        let matching: Vec<&String> = repo
            .index
            .go
            .methods
            .iter()
            .filter(|(qn, spec)| spec.file == file && qn.split('@').next() == Some(prefix))
            .map(|(qn, _)| qn)
            .collect();
        assert_eq!(matching.len(), 1, "{prefix} in {file}");
        matching[0].clone()
    };
    let overriding: BTreeSet<String> = edges(&found, super::OVERRIDES)
        .into_keys()
        .filter(|(_, target)| target == "proj.shape.Shape.Area")
        .map(|(source, _)| source)
        .collect();
    let expected: BTreeSet<String> = [
        declared_in("proj.shape.T.Area", "t_windows.go"),
        declared_in("proj.shape.T.Area", "t_other.go"),
        declared_in("proj.shape.U.Area", "t_windows.go"),
        declared_in("proj.shape.W.Area", "t_windows.go"),
        declared_in("proj.shape.W.Area", "t_other.go"),
        "proj.shape.Square.Area".to_owned(),
    ]
    .into();
    assert_eq!(overriding, expected);
    assert_eq!(
        implementers(&found, "proj.shape.Shape"),
        ["T", "U", "W", "Square"]
            .iter()
            .map(|name| format!("proj.shape.{name}"))
            .collect()
    );
}

/// `_tagged_embeds(count)`: `J` embeds `count` interfaces each with one
/// method per build of its tag, `2**count` method sets in all.
fn tagged_embeds(count: usize) -> Vec<(&'static str, String)> {
    let mut files = Vec::new();
    for index in 1..=count {
        for (header, method, name) in [
            (format!("t{index}"), "A", "a"),
            (format!("!t{index}"), "B", "b"),
        ] {
            files.push((
                leak(&format!("p/e{index}{name}.go")),
                format!(
                    "//go:build {header}\n\npackage p\n\ntype E{index} interface {{\n\t{method}{index}()\n}}\n"
                ),
            ));
        }
    }
    let embeds: String = (1..=count).map(|index| format!("\tE{index}\n")).collect();
    files.push((
        "p/j.go",
        format!("package p\n\ntype J interface {{\n{embeds}\tN()\n}}\n"),
    ));
    let methods: String = (1..=count)
        .map(|index| format!("func (T) B{index}() {{}}\n"))
        .collect();
    files.push((
        "p/t.go",
        format!("package p\n\ntype T struct{{}}\n\n{methods}func (T) N() {{}}\n"),
    ));
    files.push((
        "p/u.go",
        "package p\n\ntype U struct{}\n\nfunc (U) N() {}\n".to_owned(),
    ));
    files
}

#[test]
fn past_the_alternatives_cap_an_interface_links_nothing() {
    for (count, linked) in [(6, true), (7, false)] {
        let repo = Repo::new(&format!("link-cap-{count}"), &tagged_embeds(count));

        let found = repo.names();

        let of_j = implementers(&found, "proj.p.j.J");
        assert!(!of_j.contains("proj.p.u.U"), "{count}");
        assert_eq!(of_j.contains("proj.p.t.T"), linked, "{count}");
        let mark = &marks(&found)["proj.p.j.J"];
        assert_eq!(
            mark,
            if linked { "" } else { super::UNKNOWN_BUILDS },
            "{count}"
        );
    }
}

#[test]
fn a_pair_resting_on_an_undecided_constraint_marks_its_interface() {
    let header: String = (0..13)
        .map(|k| format!("(t{k} || !t{})", k + 1))
        .collect::<Vec<_>>()
        .join(" && ");
    let files = vec![
        (
            "p/i.go",
            "package p\n\ntype I interface{ M() }\n".to_owned(),
        ),
        (
            "p/t.go",
            "package p\n\ntype T struct{}\n\nfunc (T) M() {}\n\nfunc (T) Other() {}\n".to_owned(),
        ),
        (
            "p/v.go",
            format!("//go:build {header}\n\npackage p\n\ntype V struct{{}}\n\nfunc (V) M() {{}}\n"),
        ),
    ];
    let repo = Repo::new("link-undecided", &files);

    let found = repo.names();

    assert_eq!(marks(&found)["proj.p.i.I"], super::UNKNOWN_CONSTRAINT);
    assert_eq!(
        implementers(&found, "proj.p.i.I"),
        BTreeSet::from(["proj.p.t.T".to_owned()])
    );
}

#[test]
fn a_package_declaring_error_means_its_own_by_the_name() {
    let files = owned(&[
        (
            "p/e.go",
            "package p\n\ntype error interface {\n\tFail()\n}\n\n\
             type Fault interface {\n\terror\n\tCode() int\n}\n\n\
             type Failure struct{}\n\nfunc (Failure) Error() string { return \"\" }\n\
             func (Failure) Code() int { return 1 }\n\n\
             type Broken struct{}\n\nfunc (Broken) Fail() {}\nfunc (Broken) Code() int { return 1 }\n",
        ),
    ]);
    let repo = Repo::new("link-shadow", &files);

    let found = repo.names();

    assert_eq!(
        implementers(&found, "proj.p.e.Fault"),
        BTreeSet::from(["proj.p.e.Broken".to_owned()])
    );
    assert!(found
        .shadows
        .contains(&("p:p".to_owned(), vec!["error".to_owned()])));
}

#[test]
fn the_declarations_one_method_set_joins_are_linked_as_a_tree() {
    let redeclare = "package p\n\ntype A interface {\n\tM()\n}\n\n\
                     type B interface {\n\tA\n\tM()\n}\n";
    let siblings = "package p\n\ntype B interface {\n\tM()\n}\n\n\
                    type C interface {\n\tM()\n}\n\ntype D interface {\n\tB\n\tC\n}\n";
    let diamond = "package p\n\ntype A interface {\n\tM()\n}\n\n\
                   type B interface {\n\tA\n\tM()\n}\n\ntype C interface {\n\tA\n\tM()\n}\n\n\
                   type D interface {\n\tB\n\tC\n\tM()\n}\n";
    let cases = [
        ("redeclare", redeclare, vec![("B", "A")]),
        ("siblings", siblings, vec![("B", "C")]),
        ("diamond", diamond, vec![("B", "A"), ("C", "A"), ("D", "B")]),
    ];
    for (name, text, expected) in cases {
        let repo = Repo::new(&format!("link-tree-{name}"), &owned(&[("p/i.go", text)]));

        let found = repo.names();

        let links: Vec<(String, String)> = found
            .relationships
            .iter()
            .filter(|row| row.rel_type == super::OVERRIDES)
            .map(|row| (row.start.1.clone(), row.end.1.clone()))
            .collect();
        let expected: Vec<(String, String)> = expected
            .iter()
            .map(|(from, to)| (format!("proj.p.i.{from}.M"), format!("proj.p.i.{to}.M")))
            .collect();
        assert_eq!(links, expected, "{name}");
        assert!(found
            .relationships
            .iter()
            .filter(|row| row.rel_type == super::OVERRIDES)
            .all(|row| row.properties == Some(Vec::new())));
    }
}

/// `_diamond(levels)`: two interfaces per level, each embedding both of the
/// level below; T implements every one.
fn diamond(levels: usize) -> Vec<(&'static str, String)> {
    let mut body = vec![
        "package p\n".to_owned(),
        "type A0 interface{ M0() }\n".to_owned(),
        "type B0 interface{ N0() }\n".to_owned(),
    ];
    for k in 1..levels {
        for (name, method) in [("A", "M"), ("B", "N")] {
            body.push(format!(
                "type {name}{k} interface {{\n\tA{}\n\tB{}\n\t{method}{k}()\n}}\n",
                k - 1,
                k - 1
            ));
        }
    }
    let methods: String = (0..levels)
        .flat_map(|k| ["M", "N"].map(|method| format!("func (T) {method}{k}() {{}}\n")))
        .collect();
    vec![
        ("p/d.go", body.join("\n")),
        (
            "p/t.go",
            format!("package p\n\ntype T struct{{}}\n\n{methods}"),
        ),
    ]
}

#[test]
fn a_diamond_of_embeds_is_walked_once_per_interface() {
    for levels in [16, 40] {
        let repo = Repo::new(&format!("link-diamond-{levels}"), &diamond(levels));
        let started = Instant::now();

        let found = repo.names();

        let elapsed = started.elapsed();
        eprintln!("diamond of {levels} levels linked in {elapsed:?}");
        assert!(elapsed < DEEP_SHAPE_BUDGET, "{elapsed:?}");
        let top = levels - 1;
        let implements = edges(&found, super::IMPLEMENTS);
        assert!(implements.contains_key(&pair("proj.p.t.T", &format!("proj.p.d.A{top}"))));
        assert!(implements.contains_key(&pair("proj.p.t.T", "proj.p.d.B0")));
    }
}

/// `_chain(links, order)`: `forward`, I0 embeds I1 declared after it, ...;
/// `backward`, each embeds the one declared before it; the last asks for
/// M().
fn chain(links: usize, forward: bool) -> Vec<(&'static str, String)> {
    let decls: Vec<String> = (0..links)
        .map(|k| {
            let below = if forward { k as i64 + 1 } else { k as i64 - 1 };
            let body = if below == -1 || below == links as i64 {
                "\tM()\n".to_owned()
            } else {
                format!("\tI{below}\n")
            };
            format!("type I{k} interface {{\n{body}}}\n")
        })
        .collect();
    vec![
        ("p/chain.go", format!("package p\n\n{}", decls.join("\n"))),
        (
            "p/t.go",
            "package p\n\ntype T struct{}\n\nfunc (T) M() {}\n".to_owned(),
        ),
    ]
}

#[test]
fn a_long_chain_of_embeds_links_without_a_deep_stack() {
    for (links, forward) in [(1000, true), (1000, false)] {
        let repo = Repo::new(&format!("link-chain-{forward}"), &chain(links, forward));
        let started = Instant::now();

        let found = repo.names();

        let elapsed = started.elapsed();
        eprintln!("chain of {links} (forward {forward}) linked in {elapsed:?}");
        assert!(elapsed < DEEP_SHAPE_BUDGET, "{elapsed:?}");
        let top = if forward {
            "I0".to_owned()
        } else {
            format!("I{}", links - 1)
        };
        let implements = edges(&found, super::IMPLEMENTS);
        assert_eq!(
            implements.get(&pair("proj.p.t.T", &format!("proj.p.chain.{top}"))),
            Some(&Some(super::HEURISTIC.to_owned()))
        );
        assert_eq!(implements.len(), links);
    }
}

/// `_cascade_files(count)`: each A<i> declares M; C0 embeds A0, each C<i>
/// embeds C<i-1> and A<i>, so C<i> gathers i + 1 declarations of M.
fn cascade(count: usize) -> Vec<(&'static str, String)> {
    let mut decls = vec![
        "type A0 interface {\n\tM()\n}\n".to_owned(),
        "type C0 interface {\n\tA0\n}\n".to_owned(),
    ];
    for index in 1..count {
        decls.push(format!("type A{index} interface {{\n\tM()\n}}\n"));
        decls.push(format!(
            "type C{index} interface {{\n\tC{}\n\tA{index}\n}}\n",
            index - 1
        ));
    }
    vec![("p/cascade.go", format!("package p\n\n{}", decls.join("\n")))]
}

#[test]
fn a_cascade_of_gathered_declarations_links_once_per_declaration() {
    let count = 2000;
    let repo = Repo::new("link-cascade", &cascade(count));
    let started = Instant::now();

    let found = repo.names();

    let elapsed = started.elapsed();
    eprintln!("cascade of {count} linked in {elapsed:?}");
    assert!(elapsed < DEEP_SHAPE_BUDGET, "{elapsed:?}");
    let joins = edges(&found, super::OVERRIDES)
        .into_keys()
        .filter(|(source, target)| {
            source.starts_with("proj.p.cascade.A") && target.starts_with("proj.p.cascade.A")
        })
        .count();
    assert_eq!(joins, count - 1);
}

#[test]
fn the_link_is_the_same_on_one_thread_two_and_more() {
    let mut files = variant_files();
    files.extend(owned(&[
        ("shapes/shapes.go", SHAPES),
        ("neg/neg.go", NEGATIVES),
    ]));
    files.extend(
        tagged_embeds(3)
            .into_iter()
            .map(|(rel, text)| (leak(&format!("cap/{rel}")), text)),
    );
    let one = Repo::on(1, "link-threads-1", PROJECT, &files).names();

    for threads in [2, 3, 8] {
        let name = format!("link-threads-{threads}");
        assert_eq!(
            Repo::on(threads, &name, PROJECT, &files).names(),
            one,
            "{threads}"
        );
    }
    assert!(one.relationships.len() > 10);
}

// A C# `namespace Util` in `Core.cs` holds its classes and interfaces
// directly under Go's module `proj.Core.Util` (`Core/Util.go`). Python's
// link reads its one registry, so each is a declaration of Go's package
// there (#3944 review); these hold the engine's link to that.

#[test]
fn an_embed_another_language_declares_too_resolves_to_neither() {
    let files = owned(&[
        (
            "Core/io.go",
            "package util\n\ntype Reader interface {\n\tRead()\n}\n",
        ),
        (
            "Core/Util.go",
            "package util\n\ntype ReadCloser interface {\n\tReader\n\tClose()\n}\n\n\
type File struct{}\n\nfunc (File) Read() {}\n\nfunc (File) Close() {}\n",
        ),
    ]);
    let held = [("proj.Core.Util.Reader", "Class")];
    let repo = Repo::holding(1, "link-held-embed", PROJECT, &files, &held);
    let alone = Repo::on(1, "link-held-embed-alone", PROJECT, &files);

    let found = repo.names();

    let read_closer = "proj.Core.Util.ReadCloser";
    assert_eq!(implementers(&found, read_closer), BTreeSet::new());
    assert_eq!(marks(&found)[read_closer], super::UNKNOWN_EMBEDS);
    assert!(edges(&found, super::INHERITS).is_empty());
    // Go's own `Reader` alone is the embed's.
    assert_eq!(
        implementers(&alone.names(), read_closer),
        BTreeSet::from(["proj.Core.Util.File".to_owned()])
    );
}

#[test]
fn a_class_another_language_names_error_is_the_package_s_own_error() {
    let files = owned(&[(
        "Core/Util.go",
        "package util\n\ntype Fault interface {\n\terror\n\tCode() int\n}\n\n\
type Failure struct{}\n\nfunc (Failure) Error() string { return \"\" }\n\
func (Failure) Code() int { return 1 }\n",
    )]);
    let held = [("proj.Core.Util.error", "Class")];
    let repo = Repo::holding(1, "link-held-shadow", PROJECT, &files, &held);

    let found = repo.names();

    assert_eq!(
        found.shadows,
        [("Core:util".to_owned(), vec!["error".to_owned()])]
    );
    let fault = "proj.Core.Util.Fault";
    assert_eq!(implementers(&found, fault), BTreeSet::new());
    assert_eq!(marks(&found)[fault], super::UNKNOWN_EMBEDS);
}

#[test]
fn an_interface_another_language_declares_for_another_build_is_a_variant() {
    let files = owned(&[
        (
            "Core/Util.go",
            "//go:build linux\n\npackage util\n\nfunc Use() {}\n",
        ),
        (
            "Core/shape_windows.go",
            "package util\n\ntype Shape interface {\n\tArea() float64\n}\n",
        ),
    ]);
    // A C# enum is no type declaration to Go's link, whatever its name.
    let held = [
        ("proj.Core.Util.Shape", "Interface"),
        ("proj.Core.Util.Kind", "Enum"),
    ];
    let repo = Repo::holding(1, "link-held-variant", PROJECT, &files, &held);

    let found = repo.names();

    let shape = "proj.Core.shape_windows.Shape";
    assert_eq!(
        found.declaration_variants,
        [(
            shape.to_owned(),
            vec!["proj.Core.Util.Shape".to_owned(), shape.to_owned()]
        )]
    );
}

#[test]
fn go_s_own_definitions_are_never_others() {
    let files = owned(&[("p/p.go", "package p\n\ntype T struct{}\n")]);
    let repo = Repo::on(1, "link-own-others", PROJECT, &files);

    let others = Others::new(&repo.index, vec![pair("proj.p.p.T", "Interface")]);

    assert_eq!(others, Others::default());
}

// Python's `def M` of `Core/Util/T.py` holds `proj.Core.Util.T.M`, and each
// build's `M` on Go's `T` takes a variant of it: both override the
// interface method, as with no holder, and the Python function does not
// (#3954).

#[test]
fn a_method_s_builds_beside_another_language_s_holder_override_alone() {
    let files = owned(&[
        (
            "Core/Util.go",
            "package util\n\ntype I interface {\n\tM()\n}\n\ntype T struct{}\n",
        ),
        (
            "Core/t_linux.go",
            "//go:build linux\n\npackage util\n\nfunc (T) M() {}\n",
        ),
        (
            "Core/t_windows.go",
            "//go:build windows\n\npackage util\n\nfunc (T) M() {}\n",
        ),
    ]);
    let repo = Repo::holding(
        1,
        "link-variants-held",
        PROJECT,
        &files,
        &[("proj.Core.Util.T.M", "Function")],
    );

    let found = repo.names();

    let overriding: BTreeSet<String> = edges(&found, super::OVERRIDES)
        .into_keys()
        .filter(|(_, target)| target == "proj.Core.Util.I.M")
        .map(|(source, _)| source)
        .collect();
    assert_eq!(overriding.len(), 2, "{overriding:?}");
    assert!(overriding
        .iter()
        .all(|source| source.starts_with("proj.Core.Util.T.M@")));
}
