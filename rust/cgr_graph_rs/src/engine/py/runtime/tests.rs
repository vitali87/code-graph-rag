//! What a module's names hold in the end, on the corners of each rule, and
//! how ways join. The expected values are Python's:
//! `test_python_engine_runtime_exports.py` holds the same rules against it.

use std::fmt::Write;

use super::super::bindings::bind;
use super::super::imports::imports;
use super::super::resolve::{Layout, Project};
use super::super::tests::parse;
use super::*;
use crate::engine::js_ts::resolve::files::Files;
use crate::engine::tests::Scratch;

fn run(test: &str, source: &str) -> Option<RuntimeExports> {
    let scratch = Scratch::new(&format!("py-runtime-{test}"));
    let (files, layout) = (Files::new(&scratch.0), Layout::default());
    let project = Project {
        name: "demo",
        layout: &layout,
        files: &files,
    };
    let tree = parse(source);
    let (root, source) = (tree.root_node(), source.as_bytes());
    let (statements, mut guards) = imports(root, source);
    let (_, bound) = bind(&statements, "demo.main", &project);
    exports(root, source, &bound, &mut guards)
}

/// Names with what they hold: `name=target`, `name=?` for one not known and
/// `name=#0` for a late read.
fn shown(path: &[(String, Value)]) -> String {
    let mut out = String::new();
    for (name, value) in path {
        let _ = match value {
            Value::Unknown => write!(out, " {name}=?"),
            Value::Target(target) => write!(out, " {name}={target}"),
            Value::Late(late) => write!(out, " {name}=#{late}"),
        };
    }
    out.trim_start().to_owned()
}

/// Each way through `source`, which opens with `from m import f, g`.
fn ways(test: &str, source: &str) -> Vec<String> {
    let exports = run(test, &format!("from m import f, g\n{source}")).unwrap();
    exports.paths.iter().map(|path| shown(path)).collect()
}

#[test]
fn statements_bind_and_forget_in_order() {
    let held = |source: &str| ways("order", source).join(" | ");
    assert_eq!(held(""), "f=m.f g=m.g");
    assert_eq!(held("def f(): g = 1\n"), "g=m.g f=?");
    assert_eq!(held("@(g := x)\nclass f: pass\n"), "g=? f=?");
    assert_eq!(held("h = i = f.a\n"), "f=m.f g=m.g h=m.f.a i=m.f.a");
    assert_eq!(held("h: T = (f)\ni: T\n"), "f=m.f g=m.g h=m.f");
    assert_eq!(held("f, g = g, f\n"), "f=m.g g=m.f");
    assert_eq!(held("f, *g = g, f\n"), "g=? f=?");
    assert_eq!(held("f, h = g\n"), "g=m.g h=? f=?");
    assert_eq!(held("h = f = (f := g)\n"), "g=m.g h=? f=?");
    assert_eq!(held("f.a = g[0] = h\n"), "f=m.f g=m.g");
    assert_eq!(held("del (f, [g])\n"), "g=? f=?");
    assert_eq!(held("f += (g := 1)\n"), "g=? f=?");
    assert_eq!(held("type f[T] = T\n"), "g=m.g f=?");
    assert_eq!(held("h = lambda: (f := 1)\n"), "f=m.f g=m.g h=?");
}

#[test]
fn a_read_below_a_star_import_is_late() {
    let source = "from s import *\nh = f\nh = h.a\nfrom s import *\ni = h\nj = f = new\n";
    let exports = run("late", &format!("from m import f\n{source}")).unwrap();
    let paths: Vec<String> = exports.paths.iter().map(|path| shown(path)).collect();
    // The second star import takes the first one's place, below `h`.
    assert_eq!(paths, ["h=#0 *s=s i=#1 j=#2 f=#2"]);
    let late: Vec<(String, &str, Option<&str>)> = exports
        .late
        .iter()
        .map(|late| (shown(&late.among), &*late.name, late.attribute.as_deref()))
        .collect();
    assert_eq!(
        late,
        [
            ("f=m.f *s=s".to_owned(), "f", Some("a")),
            ("h=#0 *s=s".to_owned(), "h", None),
            ("*s=s".to_owned(), "new", None),
        ]
    );
}

#[test]
fn ways_part_and_meet() {
    let held = |source: &str| ways("meet", source).join(" | ");
    assert_eq!(
        held("if x:\n    h = f\nelse:\n    h = f\n"),
        "f=m.f g=m.g h=m.f"
    );
    assert_eq!(held("if x:\n    h = f\n"), "f=m.f g=m.g h=?");
    assert_eq!(
        held("if x:\n    raise\nelse:\n    h = f\n"),
        "f=m.f g=m.g h=m.f"
    );
    assert_eq!(held("if (f := x):\n    raise\n"), "g=m.g f=?");
    assert_eq!(
        held("if TYPE_CHECKING:\n    f = 1\nelse:\n    h = f\n"),
        "f=m.f g=m.g h=m.f"
    );
    assert_eq!(held("raise\n"), "");
    // A way with a star import above other names is not joined with one
    // without.
    assert_eq!(
        held("if x:\n    from s import *\nh = 1\n"),
        "f=m.f g=m.g *s=s h=? | f=m.f g=m.g h=?"
    );
    assert_eq!(held("if x:\n    f = f\n"), "f=m.f g=m.g");
}

#[test]
fn an_exception_may_leave_before_any_statement() {
    let held = |source: &str| ways("raised", source).join(" | ");
    let caught = "try:\n    f = 1\n    g = 1\nexcept E as e:\n    pass\n";
    assert_eq!(held(caught), "e=? f=? g=?");
    // Before the first of its names is bound, an import has bound nothing.
    let imported = "try:\n    from n import f\nexcept E:\n    from m import f\n";
    assert_eq!(held(imported), "f=? g=m.g");
    let bare = "try:\n    try:\n        f = 1\n    except:\n        pass\nexcept E:\n    g = 1\n";
    assert_eq!(held(bare), "f=? g=m.g");
    let finally = "try:\n    f = 1\nexcept E:\n    f = 2\nfinally:\n    f = g\n";
    assert_eq!(held(finally), "g=m.g f=m.g");
    let suppressed = "from contextlib import suppress\nwith suppress(E):\n    f = 1\n    f = g\n";
    assert_eq!(held(suppressed), "f=? g=m.g suppress=contextlib.suppress");
    assert_eq!(
        held("with open(x) as h:\n    f = 1\n    f = g\n"),
        "g=m.g h=? f=m.g"
    );
}

#[test]
fn a_loop_runs_until_its_names_settle() {
    let held = |source: &str| ways("loop", source).join(" | ");
    assert_eq!(held("for h in x:\n    i = f\n"), "f=m.f g=m.g h=? i=?");
    assert_eq!(
        held("while x:\n    pass\nelse:\n    f = g\n"),
        "g=m.g f=m.g"
    );
    let broken = "while x:\n    f = 1\n    break\nelse:\n    g = 1\n";
    assert_eq!(held(broken), "f=? g=?");
    let skipped = "while x:\n    continue\n    f = 1\n";
    assert_eq!(held(skipped), "f=m.f g=m.g");
    // `a0` loses `f` in the tenth round, and all is given up after eight.
    let chain: String = (0..9).map(|n| format!("    a{n} = a{}\n", n + 1)).collect();
    let names: String = (0..10).map(|n| format!("a{n} = ")).collect();
    let unsettled = format!("{names}f\nwhile x:\n    f = f\n{chain}    a9 = 1\n");
    let lost: String = (0..10).map(|n| format!(" a{n}=?")).collect();
    assert_eq!(held(&unsettled), format!("g=m.g{lost} f=?"));
}

#[test]
fn loops_in_loops_are_followed_once_for_all_that_reach_them_alike() {
    let heads: String = (0..60)
        .map(|level| format!("{}for a{level} in b:\n", " ".repeat(level)))
        .collect();
    let (way, rest) = {
        let mut ways = ways("loops", &format!("{heads}{}f = g\n", " ".repeat(60)));
        (ways.remove(0), ways)
    };
    assert!(rest.is_empty());
    assert!(way.ends_with("f=? g=m.g"), "{way}");
}

/// Two ways reach the `with`, one that has `suppress` from a star import and
/// one that has lost it, and its `as` leaves both alike. So the loop is reached
/// twice by the same names, and only once does an exception leave it.
const SUPPRESSED_ONCE: &str = "\
while x:
    if y:
        suppress = 1
        from contextlib import *
    else:
        from contextlib import *
        suppress = 1
    f = g
    with suppress(E) as suppress:
        for h in z:
            f = 1
            f = g
";

#[test]
fn a_loop_is_followed_again_where_an_exception_may_leave_it() {
    assert_eq!(
        ways("suppressed-once", SUPPRESSED_ONCE),
        [
            "f=m.f g=m.g",
            "g=m.g *contextlib=contextlib f=? h=? suppress=?",
            "g=m.g h=? *contextlib=contextlib f=#0 suppress=?",
        ]
    );
}

#[test]
fn a_module_nested_too_deep_has_no_exports() {
    let nested = |levels: usize| {
        let heads: String = (0..levels)
            .map(|level| format!("{}if x:\n", " ".repeat(level)))
            .collect();
        run("deep", &format!("{heads}{}f = 1\n", " ".repeat(levels)))
    };
    assert!(nested(DEEPEST).is_some());
    assert_eq!(nested(DEEPEST + 1), None);
}

#[test]
fn a_case_binds_its_captures_and_may_be_the_last() {
    let held = |source: &str| ways("case", source).join(" | ");
    let captures =
        "match x:\n    case [h, *i] | A(y=j) | {'k': k, **l} | m.g as n:\n        f = 1\n";
    assert_eq!(held(captures), "f=? g=m.g h=? i=? j=? k=? l=? n=?");
    for always in ["_", "h", "_ as h", "1 | _", "1 | h"] {
        let arms =
            format!("match x:\n    case {always}:\n        f = g\n    case 2:\n        g = 1\n");
        let held = held(&arms);
        assert!(
            held.contains("g=m.g") && held.contains("f=m.g"),
            "{always}: {held}"
        );
    }
    for not_always in ["_ if y", "1", "a.b", "1 as h", "[_]"] {
        let arms = format!("match x:\n    case {not_always}:\n        f = g\n");
        assert!(held(&arms).contains("f=?"), "{not_always}");
    }
}

/// A path that binds each name, `*s` a star import, `f` to itself and `f?`
/// to nothing known.
fn path(names: &mut Names, bound: &[&str]) -> Path {
    let mut path = Path::default();
    for text in bound {
        let known = text.strip_suffix('?');
        let name = names.number(known.unwrap_or(text));
        let held = match known {
            Some(_) => Held::Unknown,
            None => names.held(text.trim_start_matches('*')),
        };
        path.bind(name, held, names);
    }
    path
}

fn texts(paths: &[Path], names: &Names) -> Vec<String> {
    let exports = written_out(paths, names);
    exports.paths.iter().map(|path| shown(path)).collect()
}

#[test]
fn ways_join_in_the_order_of_their_texts() {
    let mut names = Names::default();
    let bound: [&[&str]; 3] = [&["b", "a"], &["b", "a"], &["a", "b", "c"]];
    let paths = bound.map(|bound| path(&mut names, bound));
    let mut joined = |from: &[&Path]| {
        let mut ways = Ways::default();
        for path in from {
            ways.add(path);
        }
        let paths = ways.joined(&mut names);
        texts(&paths, &names)
    };
    let [first, same, other] = &paths;
    // One way, or two alike, are left as they are.
    assert_eq!(joined(&[]), [""]);
    assert_eq!(joined(&[first]), ["b=b a=a"]);
    assert_eq!(joined(&[first, same]), ["b=b a=a"]);
    assert_eq!(joined(&[first, same, same]), ["a=a b=b"]);
    assert_eq!(joined(&[first, other]), ["a=a b=b c=?"]);
    assert_eq!(joined(&[first, first, first]), ["a=a b=b"]);
}

#[test]
fn lists_of_ways_join_as_one_list() {
    let mut names = Names::default();
    let bound: [&[&str]; 9] = [
        &["b", "a"],
        &["b", "a"],
        &["a", "b?"],
        &["a", "*s", "b"],
        &["a", "*s", "b", "c"],
        &["*s", "a"],
        &["a", "*s", "*t"],
        &["c", "*t", "a"],
        &["*t", "*s", "b"],
    ];
    let paths = bound.map(|bound| path(&mut names, bound));
    // Every way to cut a list in two, each list given twice over so that some
    // are long enough to be joined into one.
    for length in 0..=paths.len() * 3 {
        let list: Vec<&Path> = paths.iter().cycle().take(length).collect();
        let stars = (0..length).map(|star| {
            let star = format!("*s{}", star % 20);
            path(&mut names, &["a", &star, "b"])
        });
        let stars: Vec<Path> = stars.collect();
        for list in [list, stars.iter().collect()] {
            let mut whole = Ways::default();
            list.iter().for_each(|path| whole.add(path));
            let whole = whole.joined(&mut names);
            let whole = texts(&whole, &names);
            for cut in 0..=list.len() {
                let (mut left, mut right) = (Ways::default(), Ways::default());
                list[..cut].iter().for_each(|path| left.add(path));
                list[cut..].iter().for_each(|path| right.add(path));
                left.extend(&right);
                let cut_in_two = left.joined(&mut names);
                assert_eq!(texts(&cut_in_two, &names), whole, "{length} cut at {cut}");
            }
        }
    }
}

#[test]
fn more_than_sixteen_ways_keep_what_all_bind_below_their_star_imports() {
    let mut names = Names::default();
    let mut joined = |ways_of: usize| {
        let mut ways = Ways::default();
        for star in 0..ways_of {
            let star = format!("*s{star}");
            ways.add(&path(&mut names, &["a", &star, "b"]));
        }
        let paths = ways.joined(&mut names);
        texts(&paths, &names)
    };
    assert_eq!(joined(16).len(), 16);
    assert_eq!(joined(17), ["*?=? a=? b=b"]);
}

#[test]
fn a_dotted_name_is_one_however_it_was_put_together() {
    let mut names = Names::default();
    let whole = names.held("a.b.c");
    let Held::Target(package) = names.held("a.b") else {
        panic!("no target");
    };
    assert_eq!(whole, Held::Target(names.dotted(Some(package), "c")));
    assert_eq!(names.dotted_text(package), "a.b");
    assert_eq!(names.held(""), Held::Unknown);
}
