//! The finalize over records written by hand, for definitions of its own:
//! what no language's walk can be made to record, such as a callback whose
//! function is gone, is checked here.

use std::collections::HashMap;

use super::*;

/// A run's definitions: every name is a function but for those `labels` say.
#[derive(Default)]
struct Known {
    labels: HashMap<&'static str, Option<Label>>,
    /// The parameters each function calls.
    invoked: HashMap<&'static str, Vec<(String, usize)>>,
    twins: HashMap<&'static str, Vec<&'static str>>,
    keeps_unwalked: bool,
}

impl Definitions for Known {
    type Verdict = &'static str;

    fn label_of(&self, qualified_name: &str) -> Option<Label> {
        let label = self.labels.get(qualified_name).copied();
        label.unwrap_or(Some(Label::Function))
    }

    fn variants_of(&self, qualified_name: &str) -> Vec<String> {
        let twins = self.twins.get(qualified_name).into_iter().flatten();
        std::iter::once(qualified_name)
            .chain(twins.copied())
            .map(str::to_owned)
            .collect()
    }

    fn invoked_parameters(&self, qualified_name: &str) -> &[(String, usize)] {
        self.invoked.get(qualified_name).map_or(&[], Vec::as_slice)
    }

    fn keeps_unwalked(&self, _: &str) -> bool {
        self.keeps_unwalked
    }

    fn row(
        &self,
        (start_label, start): (&'static str, &str),
        written: &'static str,
        (label, end): (Label, &str),
        site: SiteProperties,
        verdict: Option<&&'static str>,
    ) -> Row {
        Row {
            start: (start_label, start.to_owned()),
            rel_type: match (written, verdict) {
                (CALLS, verdict) => verdict.copied().unwrap_or("sure"),
                (other, _) => other,
            },
            end: (label.name(), end.to_owned()),
            properties: site,
        }
    }
}

type Flow = FileFlow<&'static str>;

/// `calls("f", ["a", "b"])`: a function of these parameters that calls the
/// first.
fn calls(known: &mut Known, flow: &mut Flow, function: &'static str, parameters: &[&str]) {
    takes(flow, function, parameters);
    let called = parameters[0].to_owned();
    let slot = (function.to_owned(), called.clone());
    known.invoked.insert(function, vec![(called, 0)]);
    flow.invocations.push((slot, vec![at(1, None)]));
}

fn takes(flow: &mut Flow, function: &str, parameters: &[&str]) {
    let names = parameters.iter().map(|name| (*name).to_owned()).collect();
    flow.param_names.push((function.to_owned(), names));
}

fn at(line: usize, owner: Option<&str>) -> Invocation {
    Invocation {
        owner: owner.map(str::to_owned),
        site: vec![("line", Property::Number(line))],
    }
}

fn hands(flow: &mut Flow, callee: &str, position: usize, source: FlowSource) {
    flow.args.push(FlowArg {
        callee_qn: callee.to_owned(),
        place: Place::Position(position),
        source,
    });
}

fn concrete(function: &str) -> FlowSource {
    FlowSource::Concrete(function.to_owned())
}

fn parameter(function: &str, name: &str) -> FlowSource {
    FlowSource::Parameter((function.to_owned(), name.to_owned()))
}

fn passes(flow: &mut Flow, function: &str, name: &str, target: &str) {
    flow.passed.push(Passed {
        source: (Label::Function, function.to_owned()),
        param_name: name.to_owned(),
        rel_type: CALLS,
        target: (Label::Function, target.to_owned()),
        verdict: "guessed",
    });
}

/// Each row as `caller:line verdict target`, the line left out where the
/// row stands at none.
fn rows(known: &Known, flows: &[&Flow]) -> Vec<String> {
    let shown = finalize(known, flows).into_iter().map(|row| {
        let place = match row.properties.as_slice() {
            [("line", Property::Number(line))] => format!(":{line}"),
            _ => String::new(),
        };
        format!("{}{place} {} {}", row.start.1, row.rel_type, row.end.1)
    });
    shown.collect()
}

#[test]
fn a_function_reaches_every_parameter_it_is_passed_on_to_whatever_file_says_so() {
    let mut known = Known::default();
    let (mut kit, mut code) = (Flow::default(), Flow::default());
    calls(&mut known, &mut kit, "kit.apply", &["fn"]);
    // `outer` and `back` hand each other what they are given.
    takes(&mut code, "outer", &["cb"]);
    takes(&mut code, "back", &["first", "cb"]);
    hands(&mut code, "back", 1, parameter("outer", "cb"));
    hands(&mut code, "outer", 0, parameter("back", "cb"));
    hands(&mut code, "kit.apply", 0, parameter("back", "cb"));
    hands(&mut code, "outer", 0, concrete("show"));
    hands(&mut code, "back", 0, concrete("dropped"));
    hands(&mut code, "back", 7, concrete("too far"));
    hands(&mut code, "unknown", 0, concrete("nowhere"));
    hands(&mut code, "back", 1, concrete("hide"));

    let followed = ["kit.apply:1 sure hide", "kit.apply:1 sure show"];
    assert_eq!(rows(&known, &[&kit, &code]), followed);
    assert_eq!(rows(&known, &[&code, &kit]), followed);
}

#[test]
fn the_last_of_two_functions_of_a_name_has_the_parameters() {
    let mut known = Known::default();
    let mut code = Flow::default();
    takes(&mut code, "apply", &["other", "fn"]);
    calls(&mut known, &mut code, "apply", &["fn"]);
    hands(&mut code, "apply", 0, concrete("show"));

    assert_eq!(rows(&known, &[&code]), ["apply:1 sure show"]);
}

#[test]
fn a_call_of_what_a_factory_returned_runs_it_and_hands_it_its_arguments() {
    let mut known = Known::default();
    let mut code = Flow::default();
    calls(&mut known, &mut code, "make.built", &["fn", "next"]);
    let returned = ["make.built", "gone"].map(str::to_owned).to_vec();
    code.returned_callables.push(("make".to_owned(), returned));
    known.labels.insert("gone", None);
    let made = |factory: &str, positional: &[Option<&str>]| FactoryCall {
        scope: ("Function", "go".to_owned()),
        factory_qn: factory.to_owned(),
        positional: positional
            .iter()
            .map(|name| name.map(str::to_owned))
            .collect(),
        named: Vec::new(),
        depth: 1,
    };
    code.factory_calls
        .push(made("make", &[Some("show"), None, Some("too far")]));
    code.factory_calls.push(made("other", &[Some("hide")]));

    assert_eq!(
        rows(&known, &[&code]),
        ["go sure make.built", "make.built:1 sure show"]
    );
}

#[test]
fn the_function_that_makes_the_call_runs_what_it_calls() {
    let mut known = Known::default();
    let mut code = Flow::default();
    takes(&mut code, "f", &["fn"]);
    known.invoked.insert("f", vec![("fn".to_owned(), 0)]);
    known.labels.insert("f.A", Some(Label::Class));
    known.labels.insert("f.gone", None);
    known.labels.insert("f.A.on", Some(Label::Method));
    let owners = [
        at(1, Some("f.inner")),
        at(2, Some("f.A")),
        at(3, Some("f.gone")),
        at(4, Some("f.A.on")),
        at(5, None),
    ];
    let slot = ("f".to_owned(), "fn".to_owned());
    code.invocations.push((slot, owners.to_vec()));
    hands(&mut code, "f", 0, concrete("show"));

    assert_eq!(
        rows(&known, &[&code]),
        ["f.inner:1 sure show", "f.A.on:4 sure show", "f:5 sure show"]
    );
}

#[test]
fn each_function_of_a_name_is_run_and_none_that_is_gone() {
    let mut known = Known::default();
    let mut code = Flow::default();
    calls(&mut known, &mut code, "apply", &["fn"]);
    calls(&mut known, &mut code, "deleted", &["fn"]);
    known.twins.insert("show", vec!["show@2"]);
    known.labels.insert("deleted", None);
    known.labels.insert("gone", None);
    for callee in ["apply", "deleted"] {
        hands(&mut code, callee, 0, concrete("show"));
        hands(&mut code, callee, 0, concrete("gone"));
    }

    assert_eq!(
        rows(&known, &[&code]),
        ["apply:1 sure show", "apply:1 sure show@2"]
    );
}

#[test]
fn what_is_handed_straight_over_is_as_sure_as_its_name_and_comes_last() {
    let mut known = Known::default();
    let mut code = Flow::default();
    calls(&mut known, &mut code, "apply", &["fn", "next"]);
    known.labels.insert("gone", None);
    passes(&mut code, "apply", "fn", "show");
    passes(&mut code, "apply", "fn", "gone");
    passes(&mut code, "apply", "next", "show");
    hands(&mut code, "apply", 0, concrete("show"));

    assert_eq!(
        rows(&known, &[&code]),
        ["apply:1 sure show", "apply:1 guessed show"]
    );
}

#[test]
fn a_function_no_walk_read_runs_a_callback_where_its_language_keeps_it() {
    let mut known = Known::default();
    let mut code = Flow::default();
    known.invoked.insert("apply", vec![("fn".to_owned(), 0)]);
    passes(&mut code, "apply", "fn", "show");

    assert!(rows(&known, &[&code]).is_empty());
    known.keeps_unwalked = true;
    assert_eq!(rows(&known, &[&code]), ["apply guessed show"]);
    // Walked, but the walk recorded no place for the call.
    let slot = ("apply".to_owned(), "fn".to_owned());
    code.invocations.push((slot, Vec::new()));
    assert_eq!(rows(&known, &[&code]), ["apply guessed show"]);
}

#[test]
fn what_is_handed_by_name_reaches_the_parameter_of_that_name_alone() {
    let mut known = Known::default();
    let mut code = Flow::default();
    calls(&mut known, &mut code, "apply", &["fn", "next"]);
    for (name, source) in [("next", "hide"), ("fn", "show"), ("other", "gone")] {
        code.args.push(FlowArg {
            callee_qn: "apply".to_owned(),
            place: Place::Name(name.to_owned()),
            source: concrete(source),
        });
    }

    assert_eq!(rows(&known, &[&code]), ["apply:1 sure show"]);
}

#[test]
fn what_a_returned_call_returns_is_returned_too() {
    let mut known = Known::default();
    let (mut kit, mut code) = (Flow::default(), Flow::default());
    calls(&mut known, &mut kit, "built", &["fn"]);
    let returns = |function: &str, others: &[&str]| {
        let others = others.iter().map(|other| (*other).to_owned()).collect();
        (function.to_owned(), others)
    };
    // `outer` and `back` return what a call of the other does.
    code.returned_calls
        .push(returns("outer", &["back", "make"]));
    code.returned_calls.push(returns("back", &["outer"]));
    kit.returned_callables.push(returns("make", &["built"]));
    code.factory_calls.push(FactoryCall {
        scope: ("Function", "go".to_owned()),
        factory_qn: "back".to_owned(),
        positional: Vec::new(),
        named: vec![("fn".to_owned(), "show".to_owned())],
        depth: 1,
    });

    assert_eq!(
        rows(&known, &[&code, &kit]),
        ["go sure built", "built:1 sure show"]
    );
}

#[test]
fn a_call_goes_as_deep_as_it_is_written() {
    let mut code = Flow::default();
    for (function, returned) in [("maker", "make"), ("make", "built"), ("built", "last")] {
        let returned = vec![returned.to_owned()];
        code.returned_callables
            .push((function.to_owned(), returned));
    }
    for depth in 1..=4 {
        code.factory_calls.push(FactoryCall {
            scope: ("Function", format!("go{depth}")),
            factory_qn: "maker".to_owned(),
            positional: Vec::new(),
            named: Vec::new(),
            depth,
        });
    }

    assert_eq!(
        rows(&Known::default(), &[&code]),
        ["go1 sure make", "go2 sure built", "go3 sure last"]
    );
}
