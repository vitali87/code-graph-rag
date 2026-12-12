//! The method sets and the links between interface methods, case for case
//! from the pure tests `test_go_build_constraints.py` held until phase 3's
//! step 11 moved them here, and from `test_go_implicit_interfaces.py`, the
//! long chains and cascades timed.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{
    candidates, combined, compatible, covering, definers, embedded_method_links, full_method_sets,
    method_key, Alternatives, BuildSet, Decider, MethodSet, Ordered, Signature, TypeMethods,
    Varying,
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

/// A reproducible stream for the random cases (splitmix64). Python's
/// `random.Random(seed)` draws differently, so the hierarchies are drawn
/// here by the same rules rather than copied.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `randint(0, n - 1)`.
    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).unwrap()
    }

    /// `random() < p`.
    fn chance(&mut self, p: f64) -> bool {
        let unit = (self.next() >> 11) as f64 / (1_u64 << 53) as f64;
        unit < p
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    /// `sample(items, count)`: `count` of them, each once.
    fn sample<T: Clone>(&mut self, items: &[T], count: usize) -> Vec<T> {
        let mut left = items.to_vec();
        (0..count)
            .map(|_| {
                let at = self.below(left.len());
                left.swap_remove(at)
            })
            .collect()
    }
}

type Embeds = Ordered<String, Option<Vec<Alternatives>>>;

/// A hierarchy's own method sets, embeds and files' constraints.
struct Hierarchy {
    own: HashMap<String, MethodSet>,
    embeds: Embeds,
    files: HashMap<String, Expr>,
}

/// What a walk found for one interface.
#[derive(Debug, PartialEq)]
enum Found {
    Sets(Vec<BuildSet>),
    Unknown,
    Varying,
}

/// The walk as it was before its memo (`_walk_without_memo` in the Python
/// test it replaces): each embed walked again on every path.
fn walk_without_memo(
    interface: &str,
    hierarchy: &Hierarchy,
    seen: &HashSet<String>,
    decider: &mut Decider,
) -> Result<Option<Vec<BuildSet>>, Varying> {
    let Some(Some(written)) = hierarchy.embeds.get(&interface.to_owned()) else {
        return Ok(None);
    };
    let mut sets = vec![BuildSet {
        methods: hierarchy.own.get(interface).cloned().unwrap_or_default(),
        builds: hierarchy.files[interface].clone(),
    }];
    let mut below = seen.clone();
    below.insert(interface.to_owned());
    let mut resolved = true;
    for alternatives in written {
        let mut options = Vec::new();
        let mut known = true;
        for (base, builds) in alternatives {
            if below.contains(base) {
                continue;
            }
            match walk_without_memo(base, hierarchy, &below, decider)? {
                None => known = false,
                Some(inherited) => options.extend(inherited.into_iter().map(|found| BuildSet {
                    methods: found.methods,
                    builds: all_of([found.builds, builds.clone()]),
                })),
            }
        }
        if !known {
            resolved = false;
        } else if !options.is_empty() {
            sets = combined(&sets, &options, decider)?;
        }
    }
    Ok(resolved.then_some(sets))
}

/// Every interface's sets with the memo and without it agree, unknown and
/// varying ones included.
fn assert_memo_agrees(hierarchy: &Hierarchy, case: &str) {
    let own = |qn: &str| hierarchy.own.get(qn).cloned().unwrap_or_default();
    let full = full_method_sets(
        &own,
        &hierarchy.embeds,
        &hierarchy.files,
        &mut Decider::default(),
    );
    let mut reference = Decider::default();
    for interface in hierarchy.embeds.keys() {
        let expected =
            match walk_without_memo(interface, hierarchy, &HashSet::new(), &mut reference) {
                Err(Varying) => Found::Varying,
                Ok(None) => Found::Unknown,
                Ok(Some(sets)) => Found::Sets(sets),
            };
        let found = if full.varying.contains(interface) {
            Found::Varying
        } else {
            match &full.sets[interface] {
                None => Found::Unknown,
                Some(sets) => Found::Sets(sets.as_ref().clone()),
            }
        };
        assert_eq!(found, expected, "{case}: {interface}");
    }
}

fn drawn_constraints() -> Vec<Expr> {
    vec![
        Expr::always(),
        name_constraint("x_linux.go"),
        name_constraint("x_windows.go"),
        header_constraint("//go:build !linux\n", false),
    ]
}

/// `_random_hierarchy(seed)`: nine interfaces, each a method of its own,
/// its file under a drawn constraint, and up to three embeds of earlier
/// ones with one or two meanings each, one in ten unresolved.
fn random_hierarchy(seed: u64) -> Hierarchy {
    let mut draws = Draws(seed);
    let constraints = drawn_constraints();
    let names: Vec<String> = (0..9).map(|k| format!("I{k}")).collect();
    let mut hierarchy = Hierarchy {
        own: HashMap::new(),
        embeds: Ordered::default(),
        files: HashMap::new(),
    };
    for (index, name) in names.iter().enumerate() {
        let result = *draws.pick(&["int", "string"]);
        let method = format!("M{}", draws.below(6));
        hierarchy.own.insert(
            name.clone(),
            vec![(
                method_key(&method, "p"),
                vec![Arc::new(signature(&[], &[result], &[]))],
            )],
        );
        hierarchy
            .files
            .insert(name.clone(), draws.pick(&constraints).clone());
        if index > 0 && draws.chance(0.1) {
            hierarchy.embeds.set(name.clone(), None);
            continue;
        }
        let lower = &names[..index];
        let count = if lower.is_empty() {
            0
        } else {
            draws.below(lower.len().min(3) + 1)
        };
        let embeds = (0..count)
            .map(|_| {
                let meanings = 1 + draws.below(lower.len().min(2));
                draws
                    .sample(lower, meanings)
                    .into_iter()
                    .map(|base| (base, draws.pick(&constraints).clone()))
                    .collect()
            })
            .collect();
        hierarchy.embeds.set(name.clone(), Some(embeds));
    }
    hierarchy
}

#[test]
fn the_memo_gives_what_the_walk_without_it_gives() {
    // The same method sets, unknown ones and varying ones, interface by
    // interface, on small hierarchies with per-build embeds and files.
    for seed in 0..40 {
        assert_memo_agrees(&random_hierarchy(seed), &format!("seed {seed}"));
    }
}

/// `_random_chain(seed, links)`: I0 embeds I1, and so on, each link's
/// embed under a drawn constraint (one meaning, so the walk without a memo
/// stays linear), each file under one, a method of its own now and then.
fn random_chain(seed: u64, links: usize) -> Hierarchy {
    let mut draws = Draws(seed);
    let constraints = drawn_constraints();
    let constraints = [
        constraints[0].clone(),
        constraints[1].clone(),
        constraints[3].clone(),
    ];
    let mut hierarchy = Hierarchy {
        own: HashMap::new(),
        embeds: Ordered::default(),
        files: HashMap::new(),
    };
    for k in 0..links {
        let name = format!("I{k}");
        let own = if draws.chance(0.3) {
            one(&format!("M{k}"))
        } else {
            Vec::new()
        };
        hierarchy.own.insert(name.clone(), own);
        hierarchy
            .files
            .insert(name.clone(), draws.pick(&constraints).clone());
        let embeds = if k == links - 1 {
            Vec::new()
        } else {
            vec![vec![(
                format!("I{}", k + 1),
                draws.pick(&constraints).clone(),
            )]]
        };
        hierarchy.embeds.set(name, Some(embeds));
    }
    hierarchy
}

#[test]
fn the_memo_gives_what_the_walk_without_it_gives_on_a_chain() {
    // Long enough to need many steps, short enough for the reference's own
    // recursion.
    for seed in 0..10 {
        assert_memo_agrees(&random_chain(seed, 150), &format!("seed {seed}"));
    }
}
