//! The method sets and the links between interface methods, case for case
//! from the pure tests of `codebase_rag/tests/test_go_build_constraints.py`
//! and `test_go_implicit_interfaces.py`, the long chains and cascades timed.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{
    candidates, compatible, covering, definers, embedded_method_links, full_method_sets,
    method_key, Alternatives, BuildSet, Decider, MethodSet, Ordered, Signature, TypeMethods,
};
use crate::engine::go::builds::{all_of, any_of, header_constraint, name_constraint, negate, Expr};

/// What a long walk may take on a debug build, far past what it takes.
const LONG_WALK_BUDGET: Duration = Duration::from_secs(10);

fn signature(params: &[&str], results: &[&str], shadowed: &[&str]) -> Signature {
    Signature {
        params: params.iter().map(|param| (*param).to_owned()).collect(),
        results: Some(results.iter().map(|result| (*result).to_owned()).collect()),
        shadowed: shadowed.iter().map(|name| (*name).to_owned()).collect(),
    }
}

#[test]
fn a_signature_differs_only_where_two_predeclared_types_or_counts_differ() {
    let int = signature(&["int"], &["error"], &[]);
    assert!(compatible(&int, &signature(&["int"], &["error"], &[])));
    // Another count, a variadic against a plain parameter, or two
    // predeclared types differ for certain.
    assert!(!compatible(
        &int,
        &signature(&["int", "int"], &["error"], &[])
    ));
    assert!(!compatible(&int, &signature(&["...int"], &["error"], &[])));
    assert!(!compatible(&int, &signature(&["string"], &["error"], &[])));
    assert!(!compatible(&int, &signature(&["int"], &[], &[])));
    // A name of the package's own may be an alias of anything.
    assert!(compatible(&int, &signature(&["Count"], &["error"], &[])));
    // `byte` is `uint8`, `rune` is `int32`.
    assert!(compatible(
        &signature(&["byte"], &[], &[]),
        &signature(&["uint8"], &[], &[])
    ));
    assert!(!compatible(
        &signature(&["rune"], &[], &[]),
        &signature(&["uint8"], &[], &[])
    ));
    // A package that declares `int` itself means its own by it.
    assert!(compatible(
        &signature(&["int"], &[], &["int"]),
        &signature(&["string"], &[], &[])
    ));
    // A result list that could not be read is no difference.
    let unread = Signature {
        results: None,
        ..signature(&["int"], &[], &[])
    };
    assert!(compatible(&unread, &int));
}

#[test]
fn an_exported_name_has_no_package() {
    assert_eq!(method_key("Get", "p:p"), (String::new(), "Get".to_owned()));
    assert_eq!(
        method_key("get", "p:p"),
        ("p:p".to_owned(), "get".to_owned())
    );
    assert_eq!(method_key("\u{c9}crire", "p:p").0, "");
    assert_eq!(method_key("", "p:p"), ("p:p".to_owned(), String::new()));
}

#[test]
fn only_the_types_defining_a_sets_rarest_method_are_asked_whether_they_cover_it() {
    // 200 types define `AlphaCommon` and one of them `ZetaRare` too. Starting
    // from the set's smallest method name asks all 201 about an interface
    // that wants both (#3823); its rarest method names the one type that can.
    let common = method_key("AlphaCommon", "p");
    let rare = method_key("ZetaRare", "p");
    let signatures = vec![Arc::new(signature(&[], &[], &[]))];
    let names: Vec<String> = (0..200).map(|k| format!("proj.p.T{k}")).collect();
    let mut types: Vec<(&str, TypeMethods)> = names
        .iter()
        .map(|name| (name.as_str(), HashMap::from([(&common, &signatures)])))
        .collect();
    types.push((
        "proj.p.Match",
        HashMap::from([(&common, &signatures), (&rare, &signatures)]),
    ));
    let set = BuildSet {
        methods: vec![
            (common.clone(), signatures.clone()),
            (rare.clone(), signatures.clone()),
        ],
        builds: Expr::always(),
    };

    let asked = candidates(&[&set], &definers(&types), &types);

    assert_eq!(asked, BTreeSet::from(["proj.p.Match"]));
    let interfaces = HashMap::from([("proj.p.Iface".to_owned(), Some(Rc::new(vec![set])))]);
    let found: Vec<(&str, &str)> = covering(&interfaces, &types)
        .into_iter()
        .map(|(type_qn, interface_qn, _)| (type_qn, interface_qn))
        .collect();
    assert_eq!(found, vec![("proj.p.Match", "proj.p.Iface")]);
}

fn one(name: &str) -> MethodSet {
    vec![(
        method_key(name, "p"),
        vec![Arc::new(signature(&[], &[], &[]))],
    )]
}

fn chain_embeds(links: usize) -> Ordered<String, Option<Vec<Alternatives>>> {
    (0..links)
        .map(|k| {
            let embeds = if k < links - 1 {
                vec![vec![(format!("I{}", k + 1), Expr::always())]]
            } else {
                Vec::new()
            };
            (format!("I{k}"), Some(embeds))
        })
        .collect()
}

#[test]
fn a_chain_far_past_any_stack_is_walked() {
    let links = 5000;
    let tail = format!("I{}", links - 1);
    for unresolved in [false, true] {
        let mut embeds = chain_embeds(links);
        if unresolved {
            embeds.set(tail.clone(), None);
        }
        let own = |qn: &str| if qn == tail { one("M") } else { Vec::new() };
        let started = Instant::now();

        let full = full_method_sets(&own, &embeds, &HashMap::new(), &mut Decider::default());

        assert!(
            started.elapsed() < LONG_WALK_BUDGET,
            "{:?}",
            started.elapsed()
        );
        let top = &full.sets["I0"];
        if unresolved {
            assert!(top.is_none());
        } else {
            let sets = top.as_ref().unwrap();
            assert_eq!(sets.len(), 1);
            assert_eq!(sets[0].methods, one("M"));
        }
    }
}

#[test]
fn past_the_alternatives_cap_a_method_set_varies() {
    // J embeds E1..En, each one method under tag t<k> and another without:
    // 2**n method sets, 64 at six.
    for (count, varying) in [(6, false), (7, true)] {
        let mut embeds: Ordered<String, Option<Vec<Alternatives>>> = Ordered::default();
        let mut own_sets: HashMap<String, MethodSet> = HashMap::new();
        let mut alternatives = Vec::new();
        for k in 1..=count {
            let tagged = format!("E{k}a");
            let untagged = format!("E{k}b");
            let tag = header_constraint(&format!("//go:build t{k}\n"), false);
            own_sets.insert(tagged.clone(), one(&format!("A{k}")));
            own_sets.insert(untagged.clone(), one(&format!("B{k}")));
            embeds.set(tagged.clone(), Some(Vec::new()));
            embeds.set(untagged.clone(), Some(Vec::new()));
            alternatives.push(vec![(tagged, tag.clone()), (untagged, negate(tag))]);
        }
        embeds.set("J".to_owned(), Some(alternatives));
        own_sets.insert("J".to_owned(), one("N"));
        let own = |qn: &str| own_sets.get(qn).cloned().unwrap_or_default();

        let full = full_method_sets(&own, &embeds, &HashMap::new(), &mut Decider::default());

        assert_eq!(full.varying.contains("J"), varying, "{count}");
        assert_eq!(
            full.sets["J"].as_ref().map(|sets| sets.len()),
            (!varying).then_some(64)
        );
    }
}

#[test]
fn merged_builds_along_a_chain_stay_small() {
    let linux = name_constraint("x_linux.go");
    let cgo = header_constraint("//go:build cgo\n", false);
    let mut builds = cgo.clone();
    let started = Instant::now();
    for _ in 0..5000 {
        builds = any_of([
            all_of([builds.clone(), linux.clone()]),
            all_of([builds, negate(linux.clone())]),
        ]);
    }
    assert!(started.elapsed() < LONG_WALK_BUDGET);
    assert_eq!(builds, cgo);
}

/// `_links(own, bases, files)`: exported names only, each method's key its
/// name.
fn links(
    own: &[(&str, &str, &str)],
    bases: &[(&str, &[&str])],
    files: &[(&str, Expr)],
) -> HashSet<(String, String)> {
    let mut held: Ordered<String, Vec<(super::MethodKey, String)>> = Ordered::default();
    for (interface, name, qn) in own {
        held.entry((*interface).to_owned(), Vec::new)
            .push((method_key(name, "p"), (*qn).to_owned()));
    }
    let bases: Ordered<String, Vec<String>> = bases
        .iter()
        .map(|(interface, below)| {
            (
                (*interface).to_owned(),
                below.iter().map(|base| (*base).to_owned()).collect(),
            )
        })
        .collect();
    let files: HashMap<String, Expr> = files
        .iter()
        .map(|(interface, builds)| ((*interface).to_owned(), builds.clone()))
        .collect();
    embedded_method_links(&held, &bases, &files, &mut Decider::default())
        .into_iter()
        .collect()
}

fn pairs(found: &[(&str, &str)]) -> HashSet<(String, String)> {
    found
        .iter()
        .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
        .collect()
}

#[test]
fn a_chain_of_redeclarations_links_each_link_once() {
    let links_count = 10_000;
    let names: Vec<(String, String)> = (0..links_count)
        .map(|k| (format!("I{k}"), format!("I{k}.M")))
        .collect();
    let below: Vec<(String, Vec<String>)> = (0..links_count - 1)
        .map(|k| (format!("I{k}"), vec![format!("I{}", k + 1)]))
        .collect();
    for every in [true, false] {
        let own: Vec<(&str, &str, &str)> = names
            .iter()
            .enumerate()
            .filter(|(k, _)| every || *k == 0 || *k == links_count - 1)
            .map(|(_, (interface, qn))| (interface.as_str(), "M", qn.as_str()))
            .collect();
        let bases_refs: Vec<Vec<&str>> = below
            .iter()
            .map(|(_, below)| below.iter().map(String::as_str).collect())
            .collect();
        let bases: Vec<(&str, &[&str])> = below
            .iter()
            .zip(&bases_refs)
            .map(|((interface, _), below)| (interface.as_str(), below.as_slice()))
            .collect();
        let started = Instant::now();

        let found = links(&own, &bases, &[]);

        assert!(
            started.elapsed() < LONG_WALK_BUDGET,
            "{:?}",
            started.elapsed()
        );
        let expected: HashSet<(String, String)> = if every {
            (0..links_count - 1)
                .map(|k| (format!("I{k}.M"), format!("I{}.M", k + 1)))
                .collect()
        } else {
            pairs(&[("I0.M", &format!("I{}.M", links_count - 1))])
        };
        assert_eq!(found, expected, "{every}");
    }
}

#[test]
fn embeds_bringing_one_method_together_are_linked_once() {
    let found = links(
        &[
            ("A", "M", "A.M"),
            ("B", "M", "B.M"),
            ("E", "M", "E.M"),
            ("F", "M", "F.M"),
        ],
        &[
            ("B", &["A"]),
            ("C", &["A"]),
            ("D", &["B", "C"]),
            ("G", &["E", "F"]),
        ],
        &[],
    );
    assert_eq!(found, pairs(&[("B.M", "A.M"), ("E.M", "F.M")]));
}

#[test]
fn unexported_methods_of_two_packages_are_two_methods() {
    let mut own: Ordered<String, Vec<(super::MethodKey, String)>> = Ordered::default();
    own.set(
        "p.A".to_owned(),
        vec![(method_key("m", "p"), "p.A.m".to_owned())],
    );
    own.set(
        "q.B".to_owned(),
        vec![(method_key("m", "q"), "q.B.m".to_owned())],
    );
    let bases: Ordered<String, Vec<String>> = [("q.B".to_owned(), vec!["p.A".to_owned()])]
        .into_iter()
        .collect();
    let found = embedded_method_links(&own, &bases, &HashMap::new(), &mut Decider::default());
    assert!(found.is_empty());
}

#[test]
fn an_undecided_constraint_joins_two_builds_declarations() {
    // D embeds IU, in a file whose constraint cannot be read, and IL, a
    // Linux one's, each declaring M: whether one build holds both is
    // unknown, and a rename that missed one would break that build, so they
    // are joined.
    let found = links(
        &[("IU", "M", "IU.M"), ("IL", "M", "IL.M")],
        &[("D", &["IU", "IL"])],
        &[
            ("IU", Expr::unknown()),
            ("IL", name_constraint("i_linux.go")),
        ],
    );
    assert_eq!(found, pairs(&[("IU.M", "IL.M")]));
}

#[test]
fn an_embed_cycle_in_the_method_sets_ends() {
    // Go rejects it; the walk from A skips B's embed of A, on its path.
    let embeds: Ordered<String, Option<Vec<Alternatives>>> = [
        (
            "A".to_owned(),
            Some(vec![vec![("B".to_owned(), Expr::always())]]),
        ),
        (
            "B".to_owned(),
            Some(vec![vec![("A".to_owned(), Expr::always())]]),
        ),
    ]
    .into_iter()
    .collect();
    let own = |qn: &str| one(&format!("{qn}M"));

    let full = full_method_sets(&own, &embeds, &HashMap::new(), &mut Decider::default());

    let methods = |qn: &str| -> Vec<super::MethodKey> {
        full.sets[qn].as_ref().unwrap()[0]
            .methods
            .iter()
            .map(|(key, _)| key.clone())
            .collect()
    };
    assert_eq!(methods("B"), [method_key("BM", "p")]);
    assert_eq!(methods("A"), [method_key("AM", "p"), method_key("BM", "p")]);
}

#[test]
fn an_embed_cycle_ends() {
    let found = links(
        &[("A", "M", "A.M"), ("B", "M", "B.M")],
        &[("A", &["B"]), ("B", &["A"])],
        &[],
    );
    assert_eq!(found, pairs(&[("A.M", "B.M")]));
}

#[test]
fn two_builds_declarations_are_paired_only_where_one_build_holds_both() {
    let linux = name_constraint("i_linux.go");
    let windows = name_constraint("i_windows.go");
    let found = links(
        &[
            ("IL", "M", "IL.M"),
            ("IW", "M", "IW.M"),
            ("B", "M", "B.M"),
            ("W", "M", "W.M"),
        ],
        &[
            ("J", &["IL", "IW"]),
            ("B", &["IL", "IW"]),
            ("W", &["IL", "IW"]),
        ],
        &[("IL", linux), ("IW", windows.clone()), ("W", windows)],
    );
    assert_eq!(
        found,
        pairs(&[("B.M", "IL.M"), ("B.M", "IW.M"), ("W.M", "IW.M")])
    );
}

#[test]
fn a_cascade_of_gathered_declarations_is_joined_in_linear_work() {
    // Each C<i> gathers i + 1 declarations of M; `alternating` puts every
    // other A in a Linux file and the rest in Windows ones.
    let count = 3000;
    for alternating in [false, true] {
        let own: Vec<(String, String)> = (0..count)
            .map(|k| (format!("A{k}"), format!("A{k}.M")))
            .collect();
        let mut bases: Vec<(String, Vec<String>)> = vec![("C0".to_owned(), vec!["A0".to_owned()])];
        bases.extend((1..count).map(|k| {
            (
                format!("C{k}"),
                vec![format!("C{}", k - 1), format!("A{k}")],
            )
        }));
        let files: Vec<(String, Expr)> = if alternating {
            (0..count)
                .map(|k| {
                    let file = if k % 2 == 0 {
                        "a_linux.go"
                    } else {
                        "a_windows.go"
                    };
                    (format!("A{k}"), name_constraint(file))
                })
                .collect()
        } else {
            Vec::new()
        };
        let held: Ordered<String, Vec<(super::MethodKey, String)>> = own
            .iter()
            .map(|(interface, qn)| (interface.clone(), vec![(method_key("M", "p"), qn.clone())]))
            .collect();
        let bases: Ordered<String, Vec<String>> = bases.into_iter().collect();
        let files: HashMap<String, Expr> = files.into_iter().collect();
        let started = Instant::now();

        let found = embedded_method_links(&held, &bases, &files, &mut Decider::default());

        assert!(
            started.elapsed() < LONG_WALK_BUDGET,
            "{:?}",
            started.elapsed()
        );
        let joined: BTreeSet<&String> = found.iter().flat_map(|(a, b)| [a, b]).collect();
        if alternating {
            // Two trees, one per build: the Linux ones joined, the Windows
            // ones joined, never across.
            assert_eq!(found.len(), count - 2);
        } else {
            assert_eq!(found.len(), count - 1);
        }
        assert_eq!(joined.len(), count);
    }
}
