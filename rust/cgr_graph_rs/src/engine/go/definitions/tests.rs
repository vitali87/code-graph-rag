use tree_sitter::{Parser, Tree};

use super::{declarations, Declarations, Label, Signature, Start};
use crate::engine::go::language;

fn parse(source: &str) -> Tree {
    let mut parser = Parser::new();
    parser.set_language(&language()).unwrap();
    parser.parse(source, None).unwrap()
}

fn declared(source: &str) -> Declarations {
    declarations(parse(source).root_node(), source.as_bytes())
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| item.to_string()).collect()
}

#[test]
fn free_functions_come_in_order_with_their_first_result() {
    let source = concat!(
        "package p\n\n",
        "func New(key string) (*Item, error) { return nil, nil }\n",
        "func Name() *model.Item { return nil }\n",
        "func Many() (a, b []Item) { return }\n",
        "func Ptr() *pkg.T { return nil }\n",
        "func Gen() Box[int] { return Box[int]{} }\n",
        "func List() []Item { return nil }\n",
        "func None() {}\n",
    );
    let found = declared(source);
    let summary: Vec<(String, usize, Option<String>)> = found
        .functions
        .iter()
        .map(|function| (function.name.clone(), function.start.line, function.first_return.clone()))
        .collect();
    assert_eq!(
        summary,
        [
            ("New".into(), 3, Some("Item".into())),
            ("Name".into(), 4, Some("model.Item".into())),
            ("Many".into(), 5, None),
            ("Ptr".into(), 6, Some("pkg.T".into())),
            ("Gen".into(), 7, Some("Box".into())),
            ("List".into(), 8, None),
            ("None".into(), 9, None),
        ]
    );
    assert!(found.types.is_empty() && found.receivers.is_empty());
}

#[test]
fn types_are_labelled_by_what_they_name() {
    let source = concat!(
        "package p\n\n",
        "type S struct{ A int }\n",
        "type I interface{ M() }\n",
        "type N int\n",
        "type A = struct{}\n",
        "type (\n\tG[T any] struct{ v T }\n\tF func()\n)\n",
        "func f() {\n\ttype local struct{}\n}\n",
    );
    let found = declared(source);
    let labels: Vec<(String, Label, Start)> = found
        .types
        .iter()
        .map(|declared| (declared.name.clone(), declared.label, declared.start))
        .collect();
    assert_eq!(
        labels,
        [
            ("S".into(), Label::Class, Start { line: 3, col: 5 }),
            ("I".into(), Label::Interface, Start { line: 4, col: 5 }),
            ("N".into(), Label::Type, Start { line: 5, col: 5 }),
            ("A".into(), Label::Class, Start { line: 6, col: 5 }),
            ("G".into(), Label::Class, Start { line: 8, col: 1 }),
            ("F".into(), Label::Type, Start { line: 9, col: 1 }),
            ("local".into(), Label::Class, Start { line: 12, col: 6 }),
        ]
    );
    assert_eq!(found.functions.len(), 1);
}

#[test]
fn an_interface_holds_its_embeds_as_written_and_its_methods() {
    let source = concat!(
        "package p\n\n",
        "type Solid interface {\n",
        "\tShape\n",
        "\tio.Reader\n",
        "\t~int | ~string\n",
        "\tVolume(scale float64, names ...string) (v float64, ok bool)\n",
        "\tArea() float64\n",
        "}\n",
    );
    let found = declared(source);
    let interface = found.types[0].interface.as_ref().unwrap();
    assert_eq!(interface.embeds, strings(&["Shape", "io.Reader", "~int | ~string"]));
    let methods: Vec<(String, Signature)> = interface
        .methods
        .iter()
        .map(|method| (method.name.clone(), method.signature.clone()))
        .collect();
    assert_eq!(
        methods,
        [
            (
                "Volume".into(),
                Signature {
                    params: strings(&["float64", "...string"]),
                    results: strings(&["float64", "bool"]),
                }
            ),
            (
                "Area".into(),
                Signature {
                    params: vec![],
                    results: strings(&["float64"]),
                }
            ),
        ]
    );
}

#[test]
fn receiver_methods_wait_for_their_type_with_its_name() {
    let source = concat!(
        "package p\n\n",
        "func (i *Item) Name() string { return i.Key }\n",
        "func (Item) Size(a, b int, rest ...string) (int, error) { return 0, nil }\n",
        "func (b *Box[T]) Get() T { var v T; return v }\n",
    );
    let found = declared(source);
    let receivers: Vec<(String, String, Signature)> = found
        .receivers
        .iter()
        .map(|receiver| {
            (
                receiver.receiver_type.clone(),
                receiver.method.name.clone(),
                receiver.method.signature.clone(),
            )
        })
        .collect();
    assert_eq!(
        receivers,
        [
            (
                "Item".into(),
                "Name".into(),
                Signature {
                    params: vec![],
                    results: strings(&["string"]),
                }
            ),
            (
                "Item".into(),
                "Size".into(),
                Signature {
                    params: strings(&["int", "int", "...string"]),
                    results: strings(&["int", "error"]),
                }
            ),
            (
                "Box".into(),
                "Get".into(),
                Signature {
                    params: vec![],
                    results: strings(&["T"]),
                }
            ),
        ]
    );
    assert!(found.functions.is_empty());
}
