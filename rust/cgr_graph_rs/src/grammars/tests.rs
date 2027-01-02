//! The compiled grammars on this crate's runtime. That py-tree-sitter reads
//! them alike, and that they are the grammars cgr's Python packages pin, is
//! test_grammar_pins.py's to check.

use tree_sitter::{Node, Parser, Tree, LANGUAGE_VERSION, MIN_COMPATIBLE_LANGUAGE_VERSION};

use super::bounded_scanner::{bounded, RawLanguage, Serialize, ABI, SERIALIZATION_BUFFER};
use super::*;

/// The shape of issue #555: a block comment between two tokens of a macro's
/// value. Upstream tree-sitter-c has one `preproc_arg` for the value, so the
/// text after the comment matches no rule and the definition that follows is
/// lost in an ERROR; the forks repeat `preproc_arg`.
const COMMENTED_MACRO: &str = "#define TEN(x)   \\\n  do {           \\\n    f(x);        \\\n    /*comment*/; \\\n  } while (0)\n\nvoid after(void) {}\n";

fn parse(name: &str, source: &str) -> Tree {
    let mut parser = Parser::new();
    parser
        .set_language(&grammar(name).expect("compiled in").language())
        .expect("a language this runtime loads");
    parser.parse(source, None).expect("a finished parse")
}

fn named_kinds(node: Node) -> Vec<String> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor)
        .map(|child| child.kind().to_owned())
        .collect()
}

#[test]
fn every_grammar_loads_on_this_runtime() {
    for grammar in &GRAMMARS {
        let abi = grammar.language().abi_version();
        assert!(
            (MIN_COMPATIBLE_LANGUAGE_VERSION..=LANGUAGE_VERSION).contains(&abi),
            "{} is ABI {abi}",
            grammar.name
        );
        // A grammar generated before ABI 15 records no name (the C++ fork's).
        let language = grammar.language();
        let name = language.name();
        assert!(name.is_none() || name == Some(grammar.name), "{name:?}");
        // Lean's crate ships no queries. cgr reads a Lean declaration's
        // modifiers and attributes from the tree, so it needs none.
        assert_eq!(
            grammar.highlights.is_empty(),
            grammar.name == "lean",
            "{}",
            grammar.name
        );
    }
}

#[test]
fn grammars_are_found_by_name_only() {
    let names: Vec<&str> = GRAMMARS.iter().map(|grammar| grammar.name).collect();
    assert_eq!(
        names,
        [
            "c",
            "cpp",
            "go",
            "javascript",
            "lean",
            "python",
            "tsx",
            "typescript"
        ]
    );
    for name in names {
        assert_eq!(grammar(name).map(|grammar| grammar.name), Some(name));
    }
    assert!(grammar("java").is_none());
    assert!(grammar("C").is_none());
    // Lean 4 goes by the name its grammar gives itself, and by no other.
    assert!(grammar("lean4").is_none());
    assert!(grammar("Lean").is_none());
    // JavaScript, Python, TypeScript and TSX go by cgr's names for them, not
    // by their extensions.
    assert!(grammar("js").is_none());
    assert!(grammar("py").is_none());
    assert!(grammar("ts").is_none());
    assert!(grammar("").is_none());
}

#[test]
fn the_raw_language_is_the_grammars_own() {
    for grammar in &GRAMMARS {
        assert_eq!(grammar.raw(), grammar.raw());
        assert_eq!(
            grammar.raw().cast::<tree_sitter::ffi::TSLanguage>(),
            grammar.language().into_raw()
        );
    }
}

#[test]
fn the_c_and_cpp_forks_keep_what_follows_a_commented_macro() {
    for name in ["c", "cpp"] {
        let tree = parse(name, COMMENTED_MACRO);
        let root = tree.root_node();
        assert!(!root.has_error(), "{name}: {}", root.to_sexp());
        assert_eq!(
            named_kinds(root),
            ["preproc_function_def", "function_definition"],
            "{name}"
        );
        let value = named_kinds(root.named_child(0).unwrap());
        assert_eq!(
            value,
            [
                "identifier",
                "preproc_params",
                "preproc_arg",
                "comment",
                "preproc_arg"
            ],
            "{name}"
        );
    }
}

#[test]
fn go_parses_without_errors() {
    let tree = parse(
        "go",
        "package p\n\nfunc Map[T, U any](xs []T, f func(T) U) []U {\n\tout := make([]U, 0, len(xs))\n\tfor _, x := range xs {\n\t\tout = append(out, f(x))\n\t}\n\treturn out\n}\n",
    );
    let root = tree.root_node();
    assert!(!root.has_error(), "{}", root.to_sexp());
    assert_eq!(
        named_kinds(root),
        ["package_clause", "function_declaration"]
    );
}

/// A CommonJS module and an ES module as libraries write them: `require`, a
/// class with a private field and a getter, an arrow, a template string, a
/// regex, and `module.exports`; then imports, `export *`, a default export
/// and an async generator.
const JAVASCRIPT_MODULES: [&str; 2] = [
    "'use strict';\nconst path = require('path');\n\nclass Store {\n  #items = new Map();\n  get size() { return this.#items.size; }\n  put(key, value) { this.#items.set(key, value); return this; }\n}\n\nconst slug = (name) => `${name}`.replace(/[^a-z]+/g, '-');\n\nmodule.exports = { Store, slug, base: path.sep };\n",
    "import fs from 'node:fs';\nimport { join as joinPath } from './paths.js';\nexport * from './util.js';\nexport { default as Store } from './store.js';\n\nexport default async function* lines(file) {\n  for await (const line of fs.createReadStream(joinPath('.', file))) yield line;\n}\n",
];

/// TypeScript's own syntax: an interface, a generic class with an access
/// modifier and a decorator, overload signatures, a type alias of a union,
/// an enum, a namespace, and the `<T>x` assertion TSX cannot write.
const TYPESCRIPT_MODULE: &str = "export interface Shape { area(): number }\n\n@sealed\nexport class Box<T extends Shape> implements Shape {\n  constructor(private readonly items: T[]) {}\n  area(): number { return this.items.reduce((n, s) => n + s.area(), 0); }\n}\n\nexport function pick(x: string): string;\nexport function pick(x: number): number;\nexport function pick(x: string | number) { return x; }\n\ntype Id = string | number;\nenum Color { Red, Green = 'g' }\nnamespace Geo { export const origin = 0; }\nconst n = <number>pick(1);\n";

/// A TSX component: a typed props interface and JSX with an expression, an
/// attribute and a nested element.
const TSX_COMPONENT: &str = "interface Props { name: string; count?: number }\n\nexport function Badge({ name, count = 0 }: Props) {\n  return <span className=\"badge\">{name}<b>{count}</b></span>;\n}\n";

#[test]
fn javascript_typescript_and_tsx_parse_without_errors() {
    for source in JAVASCRIPT_MODULES {
        let tree = parse("javascript", source);
        let root = tree.root_node();
        assert!(!root.has_error(), "{}", root.to_sexp());
        assert_eq!(root.kind(), "program");
    }
    let tree = parse("typescript", TYPESCRIPT_MODULE);
    let root = tree.root_node();
    assert!(!root.has_error(), "{}", root.to_sexp());
    assert_eq!(
        named_kinds(root),
        [
            "export_statement",
            "export_statement",
            "export_statement",
            "export_statement",
            "export_statement",
            "type_alias_declaration",
            "enum_declaration",
            "expression_statement",
            "lexical_declaration"
        ]
    );
    let tree = parse("tsx", TSX_COMPONENT);
    let root = tree.root_node();
    assert!(!root.has_error(), "{}", root.to_sexp());
}

#[test]
fn typescript_and_tsx_are_two_grammars_of_one_release() {
    let typescript = grammar("typescript").unwrap();
    let tsx = grammar("tsx").unwrap();
    assert_eq!(typescript.pin, tsx.pin);
    assert_eq!(typescript.highlights, tsx.highlights);
    assert_ne!(typescript.raw(), tsx.raw());
    // JSX is TSX's alone, and `<T>x` TypeScript's alone: each reads the
    // other's as an error.
    assert!(parse("typescript", TSX_COMPONENT).root_node().has_error());
    assert!(parse("tsx", TYPESCRIPT_MODULE).root_node().has_error());
}

/// Lean 4 as a library writes it: a namespace, a documented definition with
/// an attribute and a modifier, a proof by tactics, a structure that extends
/// another, an inductive type and an instance.
const LEAN_LIBRARY: &str = "import Init.Data.Nat.Basic\n\nnamespace Geometry\n\n/-- A point. -/\nstructure Point where\n  x : Nat\n  y : Nat\n  deriving Repr\n\nstructure Point3 extends Point where\n  z : Nat\n\ninductive Shape where\n  | circle (r : Nat)\n  | square (side : Nat)\n\n@[simp] private def Point.add (p q : Point) : Point :=\n  { x := p.x + q.x, y := p.y + q.y }\n\ntheorem add_comm' (p q : Point) : Point.add p q = Point.add q p := by\n  simp [Point.add, Nat.add_comm]\n\ninstance : Add Point where\n  add := Point.add\n\nend Geometry\n";

#[test]
fn lean_parses_a_library_without_errors() {
    let tree = parse("lean", LEAN_LIBRARY);
    let root = tree.root_node();
    assert!(!root.has_error(), "{}", root.to_sexp());
    assert_eq!(root.kind(), "module");
    assert_eq!(
        named_kinds(root),
        [
            "import",
            "namespace",
            "comment",
            "structure",
            "structure",
            "inductive",
            "declaration",
            "definition",
            "definition",
            "end"
        ]
    );
}

#[test]
fn lean_is_the_release_the_crate_pins() {
    let lean = grammar("lean").expect("compiled in");
    assert_eq!(lean.pin, "0.3.0");
    let found = fingerprint(&lean.language());
    assert_eq!(found.abi_version, 15);
    assert_eq!(found.name.as_deref(), Some("lean"));
    assert!(found.node_kind_count > 0 && found.field_count > 0 && found.parse_state_count > 0);
}

#[test]
fn leans_layout_scanner_is_linked_in() {
    // A `do` block's statements are split by the grammar's external scanner,
    // on indentation alone: without `scanner.c` the two lines are one
    // application, or the link fails.
    let tree = parse(
        "lean",
        "def main : IO Unit := do\n  IO.println \"a\"\n  IO.println \"b\"\n",
    );
    let root = tree.root_node();
    assert!(!root.has_error(), "{}", root.to_sexp());
    let definition = root.named_child(0).unwrap();
    let body = definition.child_by_field_name("body").unwrap();
    assert_eq!(body.kind(), "do");
    assert_eq!(named_kinds(body), ["application", "application"]);
}

#[test]
fn lean_reports_what_it_cannot_parse() {
    // Not Lean at all, and a declaration cut off mid-binder: both come back
    // as trees that say so, never as a clean parse.
    for broken in [
        "def broken (x : Nat :=\n",
        "structure where where where\n",
        "#include <stdio.h>\nint main(void) { return 0; }\n",
    ] {
        let tree = parse("lean", broken);
        assert!(tree.root_node().has_error(), "{broken:?}");
    }
    // An empty file is a module with nothing in it, and no error.
    let empty = parse("lean", "");
    assert!(!empty.root_node().has_error());
    assert_eq!(empty.root_node().named_child_count(), 0);
}

#[test]
fn lean_is_not_parsed_by_another_grammar() {
    // The same source under C's grammar is an error forest: a name finds its
    // own grammar, not whichever was compiled in first.
    assert!(parse("c", LEAN_LIBRARY).root_node().has_error());
    assert_ne!(grammar("lean").unwrap().raw(), grammar("c").unwrap().raw());
}

#[test]
fn a_fingerprint_reads_the_grammar_it_is_given() {
    let c = fingerprint(&grammar("c").unwrap().language());
    assert_eq!(c, fingerprint(&grammar("c").unwrap().language()));
    assert_eq!(c.name.as_deref(), Some("c"));
    assert_eq!(c.digest.len(), 64);
    assert!(c
        .digest
        .bytes()
        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    assert!(c.node_kind_count > 0 && c.field_count > 0 && c.parse_state_count > 0);
    for other in ["cpp", "go", "javascript", "lean", "tsx", "typescript"] {
        let found = fingerprint(&grammar(other).unwrap().language());
        assert_ne!(found.digest, c.digest, "{other}");
    }
}

#[test]
fn a_fingerprint_digest_is_the_documented_encoding() {
    // The first kind of every grammar is the end of input, "end", hidden and
    // anonymous; a field's ids start at 1. Rebuilt by hand, byte for byte.
    let language = grammar("go").unwrap().language();
    let mut expected = Sha256::new();
    for id in 0..language.node_kind_count() as u16 {
        expected.update([
            u8::from(language.node_kind_is_named(id)),
            u8::from(language.node_kind_is_visible(id)),
        ]);
        let name = language.node_kind_for_id(id).unwrap();
        expected.update((name.len() as u32).to_be_bytes());
        expected.update(name.as_bytes());
    }
    for id in 1..=language.field_count() as u16 {
        let name = language.field_name_for_id(id).unwrap();
        expected.update((name.len() as u32).to_be_bytes());
        expected.update(name.as_bytes());
    }
    assert_eq!(language.node_kind_for_id(0), Some("end"));
    assert_eq!(fingerprint(&language).digest, hex(&expected.finalize()));
}

#[test]
fn a_missing_name_is_its_own_marker() {
    let mut missing = Sha256::new();
    name_into(&mut missing, None);
    let mut empty = Sha256::new();
    name_into(&mut empty, Some(""));
    assert_ne!(hex(&missing.finalize()), hex(&empty.finalize()));
}

#[test]
fn parse_described_is_the_tree_this_runtime_parses() {
    let source = "int f(int a) { return a; }\n";
    let described = parse_described(grammar("c").unwrap(), source.as_bytes())
        .unwrap()
        .unwrap();
    assert_eq!(described, describe(parse("c", source).root_node()));
    let root = &described[0];
    assert_eq!(
        (root.1.as_str(), root.2, root.3, root.4),
        ("translation_unit", true, 0, source.len())
    );
    assert!(described.iter().any(|node| node.1 == "return_statement"));
}

// `bounded_scanner`, on tree-sitter-python 0.25.0, the grammar it repairs
// (issue #3831).

extern "C" {
    fn tree_sitter_python_external_scanner_serialize(
        payload: *mut std::ffi::c_void,
        buffer: *mut std::ffi::c_char,
    ) -> std::ffi::c_uint;
}

fn python_raw() -> *const () {
    // SAFETY: a grammar's entry point takes nothing and returns its static
    // language.
    unsafe { tree_sitter_python::LANGUAGE.into_raw()() }
}

fn python_bounded() -> *const () {
    // SAFETY: tree-sitter-python's static language.
    unsafe { bounded(python_raw()) }.expect("an ABI 15 grammar with a scanner")
}

fn raw_language(raw: *const ()) -> RawLanguage {
    // SAFETY: an ABI 15 grammar, laid out as `RawLanguage`.
    unsafe { std::ptr::read(raw.cast::<RawLanguage>()) }
}

fn as_language(raw: *const ()) -> tree_sitter::Language {
    // SAFETY: a static language, never freed.
    unsafe { tree_sitter::Language::from_raw(raw.cast()) }
}

fn parse_with(raw: *const (), source: &str) -> Tree {
    let mut parser = Parser::new();
    parser.set_language(&as_language(raw)).expect("ABI 15");
    parser.parse(source, None).expect("a finished parse")
}

/// A function `depth` `if`s deep, one space a level, whose innermost line
/// holds a string: the scanner saves its state inside it with one delimiter
/// open, an odd count ahead of the levels.
fn nested(depth: usize) -> String {
    let mut source = String::from("def deep(x):\n");
    for level in 0..depth {
        source += &format!("{}if x == {level}:\n", " ".repeat(level + 1));
    }
    source + &" ".repeat(depth + 1) + "print(\"deep\")\n return 0\n"
}

/// A saved Python scanner state: no f-string, one delimiter (a plain `"`),
/// then `levels` indentation levels of 1, 2, 3, ... columns.
fn python_state(levels: u16) -> Vec<u8> {
    let mut state = vec![0, 1, 0];
    for level in 1..=levels {
        state.extend(level.to_le_bytes());
    }
    state
}

/// What `serialize` writes for a scanner restored from `state`, into a
/// buffer of `SERIALIZATION_BUFFER` bytes followed by a canary: the length
/// it returns and whether the canary is intact.
fn serialize_from(raw: *const (), state: &[u8]) -> (usize, Vec<u8>, bool) {
    let scanner = raw_language(raw).external_scanner;
    let mut buffer = vec![0xAAu8; SERIALIZATION_BUFFER + 64];
    // SAFETY: the grammar's own create, deserialize and destroy on the
    // scanner it made, and a buffer larger than any `serialize` here writes.
    let length = unsafe {
        let payload = scanner.create.unwrap()();
        scanner.deserialize.unwrap()(payload, state.as_ptr().cast(), state.len() as _);
        let length = scanner.serialize.unwrap()(payload, buffer.as_mut_ptr().cast());
        scanner.destroy.unwrap()(payload);
        length as usize
    };
    let canary = buffer[SERIALIZATION_BUFFER..].iter().all(|&b| b == 0xAA);
    buffer.truncate(length.min(SERIALIZATION_BUFFER));
    (length, buffer, canary)
}

#[test]
fn the_mirrored_layout_reads_python_as_the_runtime_does() {
    let raw = raw_language(python_raw());
    let language = as_language(python_raw());
    assert_eq!(raw.abi_version, ABI);
    assert_eq!(raw.abi_version as usize, language.abi_version());
    assert_eq!(raw.state_count as usize, language.parse_state_count());
    assert_eq!(raw.field_count as usize, language.field_count());
    // SAFETY: the grammar's static, NUL-terminated name.
    let name = unsafe { std::ffi::CStr::from_ptr(raw.name) };
    assert_eq!(name.to_str(), Ok("python"));
    let metadata = language.metadata().expect("ABI 15 records its version");
    assert_eq!(
        raw.metadata,
        [
            metadata.major_version,
            metadata.minor_version,
            metadata.patch_version
        ]
    );
    assert_eq!(
        raw.external_scanner.serialize.map(|f| f as usize),
        Some(tree_sitter_python_external_scanner_serialize as Serialize as usize)
    );
}

#[test]
fn pythons_own_scanner_writes_past_the_buffer() {
    // The bug: from 511 levels behind one open string, 1,025 bytes.
    let (length, _, canary) = serialize_from(python_raw(), &python_state(600));
    assert_eq!(length, SERIALIZATION_BUFFER + 1);
    assert!(!canary);
}

#[test]
fn the_bounded_scanner_writes_only_the_buffer() {
    let (length, kept, canary) = serialize_from(python_bounded(), &python_state(600));
    assert_eq!(length, SERIALIZATION_BUFFER);
    assert!(canary);
    let (_, own, _) = serialize_from(python_raw(), &python_state(600));
    assert_eq!(kept, own);
}

#[test]
fn below_the_buffers_end_the_bounded_scanner_saves_the_grammars_bytes() {
    for levels in [0, 1, 100, 509, 510] {
        let own = serialize_from(python_raw(), &python_state(levels));
        let bounded = serialize_from(python_bounded(), &python_state(levels));
        assert!(own.2 && bounded.2, "{levels}");
        assert_eq!(bounded, own, "{levels}");
    }
}

#[test]
fn the_bounded_copy_parses_a_string_open_past_the_buffer() {
    // The parse finishes, over the whole source. Past the buffer the grammar
    // has lost the nesting (it does without a string open too), so the tree
    // is an error; what matters is that it is a tree.
    for depth in [510, 1200] {
        let source = nested(depth);
        let tree = parse_with(python_bounded(), &source);
        assert_eq!(tree.root_node().end_byte(), source.len(), "{depth}");
    }
}

#[test]
fn the_bounded_copy_parses_as_the_grammar_does() {
    let sources = [
        nested(2),
        nested(509),
        "x = f\"{y!r:>{w}}\" + \"\"\"a\n  b\"\"\" + rb\"\\d\"\n".to_owned(),
        "class A:\n\tdef f(self):\n\t\treturn [\n  1]\n".to_owned(),
    ];
    for source in &sources {
        let own = parse_with(python_raw(), source).root_node().to_sexp();
        assert_eq!(
            parse_with(python_bounded(), source).root_node().to_sexp(),
            own
        );
    }
}

#[test]
fn the_bounded_copy_is_one_static_with_the_grammars_structure() {
    let copy = python_bounded();
    assert_eq!(python_bounded(), copy);
    assert_ne!(copy, python_raw());
    assert_eq!(
        fingerprint(&as_language(copy)),
        fingerprint(&as_language(python_raw()))
    );
    // Bounding the copy again is no second repair.
    // SAFETY: the copy is a static language.
    assert_eq!(unsafe { bounded(copy) }, None);
}

#[test]
fn bounded_declines_what_it_cannot_copy() {
    // SAFETY: null, and the compiled grammars' static languages.
    unsafe {
        assert_eq!(bounded(std::ptr::null()), None);
        // Go's grammar has no external scanner; the C++ fork is ABI 14.
        assert_eq!(raw_language(grammar("go").unwrap().raw()).abi_version, ABI);
        assert_eq!(bounded(grammar("go").unwrap().raw()), None);
        assert_ne!(
            grammar("cpp").unwrap().language().abi_version(),
            ABI as usize
        );
        assert_eq!(bounded(grammar("cpp").unwrap().raw()), None);
    }
}

#[test]
fn the_compiled_python_is_bounded() {
    let compiled = grammar("python").expect("compiled in");
    assert_eq!(compiled.pin, "0.25.0");
    assert_ne!(compiled.raw(), python_raw());
    // A slot of its own, so the package's grammar can be bounded beside it.
    assert_ne!(compiled.raw(), python_bounded());
    let (length, kept, canary) = serialize_from(compiled.raw(), &python_state(600));
    assert_eq!((length, kept.len()), (1024, 1024));
    assert!(canary, "nothing past the buffer was written");
    // Issue #3831's file: a string open 511 levels deep.
    let source = nested(1_200);
    let tree = parse("python", &source);
    assert_eq!(tree.root_node().end_byte(), source.len());
    // SAFETY: the copy is a static language, and no second repair is needed.
    assert_eq!(unsafe { bounded(compiled.raw()) }, None);
    assert_eq!(
        fingerprint(&compiled.language()),
        fingerprint(&as_language(python_raw()))
    );
}

#[test]
fn only_the_grammar_bounded_first_is_bounded() {
    let copy = python_bounded();
    // Another ABI 15 grammar with a scanner: the bounded `serialize` could
    // call only Python's.
    let other: &'static RawLanguage = Box::leak(Box::new(raw_language(python_raw())));
    // SAFETY: a static ABI 15 language.
    assert_eq!(
        unsafe { bounded((other as *const RawLanguage).cast()) },
        None
    );
    assert_eq!(python_bounded(), copy);
}
