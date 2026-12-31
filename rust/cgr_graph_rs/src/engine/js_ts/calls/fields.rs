//! What a class declares each of its properties as (`_js_property_type` in
//! `call_processor.py`), and a callable each of its parameters: by an
//! annotation, by JSDoc, or, for a property nothing types, by the one class
//! of every value the class writes to it.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;
use tree_sitter::Node;

use super::annotations::{plain_jsdoc_name, Declared};
use super::nodes::{field_text, is_static_member, CLASSES, FIELDS};
use super::types::Typer;
use super::view::remembered;
use crate::engine::go::extract::{children, named_children, text};
use crate::engine::ignore::python_str::strip;
use crate::engine::js_ts::extract::kind_in;
use crate::engine::js_ts::facts::field_nodes;
use crate::engine::js_ts::syntax as sx;

/// The expressions that write their target (`_JS_FIELD_WRITE_TYPES`).
const WRITES: [&str; 3] = [
    sx::ASSIGNMENT_EXPRESSION,
    sx::AUGMENTED_ASSIGNMENT_EXPRESSION,
    sx::UPDATE_EXPRESSION,
];
const ACCESSES: [&str; 2] = [sx::MEMBER_EXPRESSION, sx::SUBSCRIPT_EXPRESSION];

/// A pattern over JSDoc, whose `\s` is Python's: `str.isspace`, which also
/// takes the four separators Rust's leaves.
fn jsdoc(pattern: &str) -> Regex {
    Regex::new(&pattern.replace(r"\s", r"[\s\x1c-\x1f]")).expect("a valid pattern")
}

static TEMPLATE: LazyLock<Regex> = LazyLock::new(|| {
    jsdoc(r"@template\s+(?:\{[^{}]*\}\s+)?([A-Za-z_$][\w$]*(?:\s*,\s*[A-Za-z_$][\w$]*)*)")
});
static PARAMETER: LazyLock<Regex> =
    LazyLock::new(|| jsdoc(r"@param\s+\{([^{}]*)\}\s+\[?([A-Za-z_$][\w$]*)"));
static TYPE: LazyLock<Regex> = LazyLock::new(|| jsdoc(r"@type\s+\{([^{}]*)\}"));

/// What a class says of a property.
pub enum Property {
    /// Nothing: a class above it may.
    Missing,
    /// That it is its own, and what it is declared as.
    Own(Option<Declared>),
}

/// What an expression writes to `this.f`.
enum Written<'t> {
    Nothing,
    Value(Node<'t>),
    /// Perhaps something, and nothing that tells its class.
    Unread,
}

impl<'c, 't> Typer<'c, 't> {
    /// `_js_param_declaration`: what a callable's parameter is declared as,
    /// by its annotation else by the callable's JSDoc.
    pub fn parameter_type(self, callable: Node<'t>, name: &str) -> Option<Declared> {
        match self.parameter_annotation(callable, name) {
            Some(annotation) => self.annotated(annotation),
            None => self.documented_parameter(callable, name),
        }
    }

    /// `_js_param_annotation`.
    pub fn parameter_annotation(self, callable: Node<'t>, name: &str) -> Option<Node<'t>> {
        let parameters = callable.child_by_field_name(sx::FIELD_PARAMETERS)?;
        named_children(parameters)
            .into_iter()
            .filter(|parameter| {
                kind_in(
                    *parameter,
                    &[sx::REQUIRED_PARAMETER, sx::OPTIONAL_PARAMETER],
                ) && parameter
                    .child_by_field_name(sx::FIELD_PATTERN)
                    .is_some_and(|pattern| {
                        pattern.kind() == sx::IDENTIFIER && text(pattern, self.source()) == name
                    })
            })
            .find_map(|parameter| parameter.child_by_field_name(sx::FIELD_TYPE))
    }

    /// `_jsdoc_param_type`: a type `@template` names is none the project or
    /// the platform defines.
    fn documented_parameter(self, callable: Node<'t>, name: &str) -> Option<Declared> {
        let doc = self.file.documentation(callable)?;
        let written = PARAMETER
            .captures_iter(&doc)
            .find(|found| &found[2] == name)
            .and_then(|found| found.get(1))?;
        let written = strip(written.as_str());
        let bare = plain_jsdoc_name(written);
        let is_template = TEMPLATE
            .captures_iter(&doc)
            .any(|found| found[1].split(',').any(|template| strip(template) == bare));
        if is_template {
            return None;
        }
        self.documented(written, callable)
    }

    /// `_js_documented_field`: what the `@type` above a declaration names.
    fn documented_type(self, declaration: Node<'t>) -> Option<Declared> {
        let doc = self.file.documentation(declaration)?;
        let written = TYPE.captures(&doc)?.get(1)?;
        self.documented(strip(written.as_str()), declaration)
    }

    /// What the class of the name, or the nearest above it that has the
    /// property, declares it as.
    pub fn property_type(self, class_qn: &str, field: &str) -> Option<Declared> {
        let key = (class_qn.to_owned(), field.to_owned());
        remembered(&self.view.properties, key, || {
            let found = self.nearest_property(class_qn, field);
            (!self.is_giving_up()).then_some(found)
        })
        .flatten()
    }

    fn nearest_property(self, class_qn: &str, field: &str) -> Option<Declared> {
        for owner in self.view.lineage(class_qn) {
            let (there, body) = self.class_body(owner)?;
            let class = there.file.parent(body)?;
            if let Property::Own(declared) = there.own_property(class, field) {
                return declared;
            }
        }
        None
    }

    /// `_js_own_property_type`: what the class itself says. An untyped
    /// field, a method or a setter hides any inherited field.
    pub fn own_property(self, class: Node<'t>, field: &str) -> Property {
        let Some(body) = class.child_by_field_name(sx::FIELD_BODY) else {
            return Property::Missing;
        };
        let is_typescript = self.file.grammar.is_typescript();
        let fields: Vec<Node<'t>> = field_nodes(class, is_typescript, self.source())
            .into_iter()
            .filter(|declared| !declared.is_static && declared.name(self.source()) == field)
            .map(|declared| declared.node)
            .collect();
        for declaration in &fields {
            if let Some(annotation) = declaration.child_by_field_name(sx::FIELD_TYPE) {
                return Property::Own(self.annotated(annotation));
            }
            let documented = (!is_typescript)
                .then(|| self.documented_type(*declaration))
                .flatten();
            if documented.is_some() {
                return Property::Own(documented);
            }
        }
        if let Some(getter) = self.getter(body, field) {
            let returned = getter.child_by_field_name(sx::FIELD_RETURN_TYPE);
            return Property::Own(returned.and_then(|returned| self.annotated(returned)));
        }
        let Some(writes) = self.field_writes(body, field) else {
            return Property::Own(None);
        };
        let mut values: Vec<Node<'t>> = fields
            .iter()
            .filter_map(|declaration| declaration.child_by_field_name(sx::FIELD_VALUE))
            .collect();
        if let (false, true, [only]) = (is_typescript, values.is_empty(), writes.as_slice()) {
            let documented = self.documented_write(*only);
            if documented.is_some() {
                return Property::Own(documented);
            }
        }
        values.extend(writes);
        if !values.is_empty() {
            return Property::Own(self.agreed_class(&values).map(Declared::own));
        }
        if self.sides_in(body, field).instance {
            Property::Own(None)
        } else {
            Property::Missing
        }
    }

    /// `_js_getter`: the instance getter of the name a class body declares.
    fn getter(self, body: Node<'t>, name: &str) -> Option<Node<'t>> {
        named_children(body).into_iter().find(|member| {
            member.kind() == sx::METHOD_DEFINITION
                && field_text(*member, sx::FIELD_NAME, self.source()).as_deref() == Some(name)
                && !is_static_member(*member)
                && children(*member)
                    .iter()
                    .any(|child| child.kind() == sx::GET)
        })
    }

    /// `_js_documented_write`: `/** @type {Client} */ this.client = make();`.
    fn documented_write(self, value: Node<'t>) -> Option<Declared> {
        let assignment = self.file.parent(value)?;
        let statement = self
            .file
            .parent(assignment)
            .filter(|statement| statement.kind() == sx::EXPRESSION_STATEMENT)?;
        self.documented_type(statement)
    }

    /// `_js_agreed_class`: the one class every value is an instance of.
    fn agreed_class(self, values: &[Node<'t>]) -> Option<String> {
        let mut classes: BTreeSet<Option<String>> = values
            .iter()
            .map(|value| self.instance_class(*value, 0))
            .collect();
        classes.pop_first()?.filter(|_| classes.is_empty())
    }

    /// `_js_this_field_writes`: every value the class's instances write to
    /// `this.f`, None when a write gives none that can be typed: under a
    /// computed key, which may be `f`, by destructuring or by `+=`.
    fn field_writes(self, body: Node<'t>, field: &str) -> Option<Vec<Node<'t>>> {
        let mut values = Vec::new();
        let mut pending = children(body);
        while let Some(node) = pending.pop() {
            if kind_in(node, &CLASSES) {
                continue;
            }
            if kind_in(node, &WRITES) {
                match self.field_write(node, field) {
                    Written::Nothing => {}
                    Written::Value(value) => values.push(value),
                    Written::Unread => return None,
                }
            }
            pending.extend(named_children(node));
        }
        Some(values)
    }

    /// `_js_field_write_values`.
    fn field_write(self, write: Node<'t>, field: &str) -> Written<'t> {
        let target = write.child_by_field_name(if write.kind() == sx::UPDATE_EXPRESSION {
            sx::FIELD_ARGUMENT
        } else {
            sx::FIELD_LEFT
        });
        match target.map(|target| self.writes_field(target, field)) {
            None | Some(Some(false)) => Written::Nothing,
            Some(None) => Written::Unread,
            Some(Some(true)) => write
                .child_by_field_name(sx::FIELD_RIGHT)
                .filter(|_| write.kind() == sx::ASSIGNMENT_EXPRESSION)
                .map_or(Written::Unread, Written::Value),
        }
    }

    /// `_js_writes_this_field`: whether a write's target is the field, None
    /// when it may be, or is a part of a pattern.
    fn writes_field(self, target: Node<'t>, field: &str) -> Option<bool> {
        if kind_in(target, &ACCESSES) {
            return self.is_field(target, field);
        }
        let mut pending = vec![target];
        while let Some(node) = pending.pop() {
            if !kind_in(node, &ACCESSES) {
                pending.extend(named_children(node));
            } else if self.is_field(node, field) != Some(false) {
                return None;
            }
        }
        Some(false)
    }

    /// `_js_this_target_field`: whether an access is `this.f`, None when its
    /// key does not tell.
    fn is_field(self, access: Node<'t>, field: &str) -> Option<bool> {
        let source = self.source();
        if !self.is_instance_this(access.child_by_field_name(sx::FIELD_OBJECT)) {
            return Some(false);
        }
        if access.kind() == sx::MEMBER_EXPRESSION {
            return Some(field_text(access, sx::FIELD_PROPERTY, source).as_deref() == Some(field));
        }
        let key = access
            .child_by_field_name(sx::FIELD_INDEX)
            .filter(|key| key.kind() == sx::STRING)?;
        let written: String = named_children(key)
            .into_iter()
            .map(|part| (part.kind() == sx::STRING_FRAGMENT).then(|| text(part, source)))
            .collect::<Option<_>>()?;
        Some(written == field)
    }

    /// `_js_instance_this`: whether a node is a `this` that is an instance
    /// of the class around it: never in a static member or block, where it
    /// is the class.
    pub fn is_instance_this(self, node: Option<Node<'t>>) -> bool {
        let Some(node) = node
            .filter(|node| node.kind() == sx::THIS)
            .filter(|node| self.this_is_of_class(*node))
        else {
            return false;
        };
        let mut current = self.file.parent(node);
        while let Some(here) = current {
            if here.kind() == sx::CLASS_STATIC_BLOCK {
                return false;
            }
            if here.kind() == sx::METHOD_DEFINITION || kind_in(here, &FIELDS) {
                return !is_static_member(here);
            }
            current = self.file.parent(here);
        }
        true
    }
}
