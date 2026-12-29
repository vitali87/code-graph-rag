use super::*;

fn shown(source: &str, suffix: &str) -> String {
    let view = component_source(source.as_bytes(), suffix);
    assert_eq!(view.len(), source.len());
    String::from_utf8(view).expect("whole characters are shown or blanked")
}

/// What the view shows, its blanks taken out.
fn packed(source: &str, suffix: &str) -> String {
    shown(source, suffix)
        .split_ascii_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn a_vue_file_shows_its_script_and_its_templates_code() {
    let source = "<!-- <script>no()</script> -->\r\n<script setup lang='ts'>\r\nrun(1)\r\n</script>\r\n\
                  <template>\r\n<Card :title=\"title(x)\" class=\"no()\">é {{ show() }}</Card>\r\n</template>\r\n\
                  <style>.a { b: no() }</style>\r\n";
    let view = shown(source, ".vue");

    assert!(!view.contains("no"));
    for code in ["run(1)", "Card", "title(x)", "show()"] {
        assert_eq!(view.find(code), source.find(code), "{code}");
    }
    assert_eq!(view.matches("\r\n").count(), source.matches("\r\n").count());
}

#[test]
fn only_a_script_the_grammar_reads_is_shown() {
    for tag in [
        "<script lang=\"coffee\">",
        "<script type=\"application/json\">",
        "<script src=\"./a.js\">",
        "<style>",
    ] {
        assert_eq!(packed(&format!("{tag}a()</script></style>"), ".vue"), "");
    }
    assert_eq!(
        packed("<SCRIPT TYPE=module>a()</Script >", ".svelte"),
        ";a();"
    );
}

#[test]
fn a_svelte_block_shows_its_code_without_the_names_it_binds() {
    for (head, code) in [
        ("#await load() then value", ";load();"),
        (
            "#each rows() as Row[] as row, i (row.id)",
            ";rows() as Row[]; ;row.id;",
        ),
        ("#if ready(' then ')", ";ready(' then ');"),
        ("#key {a: 1}", "!{a: 1};"),
        ("/if", ""),
    ] {
        assert_eq!(packed(&format!("{{{head}}}"), ".svelte"), code, "{head}");
    }
}

#[test]
fn an_astro_fence_is_code_and_the_markup_after_it_is_read() {
    let source = "---\nconst a = 1\n---\n<Link to={a}>{ok && <p>Don't</p>}</Link>{b()}\n";

    assert_eq!(
        packed(source, ".astro"),
        "const a = 1 ; ;Link; ;a; ;ok && <p>Don't</p>; ;b();"
    );
    assert_eq!(packed("---\nconst a = 1\n", ".astro"), "");
}

#[test]
fn an_expression_that_never_ends_hides_no_script_after_it() {
    for text in ["{{ `open }}", "{{ /* open }}", "<p title=\"open></p>"] {
        let source = format!("<template>{text}</template>\n<script>\nrun(1)\n</script>\n");
        assert!(shown(&source, ".vue").contains("\nrun(1)\n"), "{text}");
    }
}

#[test]
fn a_file_that_is_no_component_is_read_as_it_is() {
    let source = b"<div>{a}</div>".to_vec();

    assert_eq!(viewed(source.clone(), "pkg/a.tsx"), source);
    assert_ne!(viewed(source.clone(), "pkg/a.svelte"), source);
}
