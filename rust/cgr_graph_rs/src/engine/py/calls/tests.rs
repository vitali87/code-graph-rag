//! What is read off a call's name and of a caller's text; what the calls
//! themselves lead to and reach is held to Python's answers by
//! `test_python_engine_callees.py` and `test_python_engine_reached.py` in
//! `codebase_rag/tests/`.

use super::reached::writes_of;
use super::text::{
    called, chain, head_and_rest, is_method_chain, last_member, own_name, without_none,
};
use super::{Receiver, Verdict};

#[test]
fn a_dot_in_a_bracket_parts_nothing() {
    assert_eq!(chain("a.b(c.d).e"), Some(vec!["a", "b(c.d)", "e"]));
    assert_eq!(chain("(a.b)[c.d].e"), Some(vec!["(a.b)[c.d]", "e"]));
    assert_eq!(chain("a"), Some(vec!["a"]));
    assert_eq!(chain(""), Some(vec![""]));
    // One that closes more than it opened goes on outside of any.
    assert_eq!(chain("a).b"), Some(vec!["a)", "b"]));
}

#[test]
fn a_chain_of_more_parts_than_a_receiver_has_is_none() {
    let parts = |count: usize| vec!["a"; count].join(".");

    assert_eq!(chain(&parts(64)).map(|parts| parts.len()), Some(64));
    assert_eq!(chain(&parts(65)), None);
}

#[test]
fn a_chain_calls_a_member_of_what_a_call_gives() {
    assert!(is_method_chain("a().b"));
    assert!(is_method_chain("a.b().c"));
    assert!(is_method_chain("(a.b()).c"));
    assert!(!is_method_chain("a.b"));
    assert!(!is_method_chain("a(b.c)"));
    assert!(!is_method_chain("(a).b"));
}

#[test]
fn a_chain_ends_in_the_name_after_its_last_dot() {
    assert_eq!(last_member("a().b.c"), Some(("a().b", "c")));
    assert_eq!(last_member("a.b(c.d)"), None);
    assert_eq!(last_member("a."), None);
    assert_eq!(last_member("a"), None);
}

#[test]
fn a_name_is_what_its_last_part_and_its_call_say() {
    assert_eq!(called("run(a, b)"), "run");
    assert_eq!(own_name("a.b.run"), "run");
    assert_eq!(own_name("a::run"), "run");
    assert_eq!(head_and_rest("a.b.c"), ("a", Some("b.c")));
    assert_eq!(head_and_rest("a"), ("a", None));
}

#[test]
fn a_union_with_none_is_its_one_class() {
    assert_eq!(without_none("Job | None"), "Job");
    assert_eq!(without_none("None|Job"), "Job");
    assert_eq!(without_none("Job | Box | None"), "Job | Box | None");
    assert_eq!(without_none("None | None"), "None | None");
    assert_eq!(without_none("Job"), "Job");
}

#[test]
fn a_receiver_is_known_by_the_call_pass_s_word_for_it() {
    assert_eq!(Receiver::named("none"), Receiver::Nobody);
    assert_eq!(Receiver::named("self"), Receiver::Own);
    assert_eq!(Receiver::named("other"), Receiver::Other);
}

#[test]
fn how_sure_an_answer_is_has_the_graph_s_word_for_it() {
    let nearest = Verdict::NameMatch {
        nearest: "a.run".to_owned(),
        count: 2,
    };

    assert_eq!(Verdict::Exact.label(), "exact");
    assert_eq!(Verdict::ReceiverName.label(), "receiver_name");
    assert_eq!(Verdict::StarImport.label(), "wildcard_import");
    assert_eq!(nearest.label(), "heuristic");
    assert_eq!(Verdict::Guess.label(), "heuristic");
    assert_eq!(Verdict::Overload.label(), "overload");
}

#[test]
fn a_name_is_written_where_an_equals_sign_follows_it_on_its_line() {
    let writes = |source: &str| writes_of(source.as_bytes(), b"job");

    assert_eq!(writes("job = Job()\njob.run()\n"), 1);
    assert_eq!(writes("job = 1; job = 2\n"), 2);
    assert_eq!(writes("run(job, by=job)\n"), 1);
    assert_eq!(writes("job, kit = pair()\nkit = job\n"), 1);
    assert_eq!(writes("job\n= 1"), 0);
    assert_eq!(writes("jobs = 1\nmy_job = 2"), 0);
    // A letter outside ASCII parts two words, as in Python's bytes.
    assert_eq!(writes("\u{e9}job = 1"), 1);
    assert_eq!(writes_of(b"a = 1", b""), 0);
}
