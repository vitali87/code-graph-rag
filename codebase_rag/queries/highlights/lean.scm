; tree-sitter-lean4's crate packages no queries, so this file is Lean's only
; highlights source. It is read for a declaration's decorators and
; modifiers: an attribute list (`@[simp, inline]`) is one decorator per
; entry, and the modifier keywords are anonymous tokens written before the
; declaration they apply to.
(attribute_entry) @function.decorator

[
  "private"
  "protected"
  "public"
  "noncomputable"
  "partial"
  "unsafe"
  "scoped"
  "local"
  "meta"
] @keyword.modifier
