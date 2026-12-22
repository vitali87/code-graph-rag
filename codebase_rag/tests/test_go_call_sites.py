"""What an edit of a Go file may have moved at its call sites
(`go_call_sites.py`, issue #3781).

Go has no interface fingerprint, so a sync reads an edited Go file against
what the graph kept of it: each function's anchor hash, and the functions
each one named as values. Only the functions whose code moved are read, and
of their calls' arguments only those naming a function of the project, by
its package and name; a function of another file a changed function no
longer names may have been a callback it handed on.
"""

from __future__ import annotations

import pytest
from tree_sitter import Node

from codebase_rag import constants as cs
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.anchor_hash import anchor_hash
from codebase_rag.parsers.go_call_sites import (
    GoFileEdit,
    GoFunctionBefore,
    HandedValue,
    dropped_values,
    handed_functions,
    package_dir,
    read_go_edit,
    rebound,
)

_MODULE = "example.com/m/"
_IMPORTS = (
    'package q\n\nimport (\n\t"fmt"\n\t"strings"\n\n'
    '\t"example.com/m/p"\n\tpp "example.com/m/p"\n\t"example.com/vendor/ext"\n)\n\n'
)
_SITE = _IMPORTS + "func Main() int {\n\treturn p.Apply(p.A)\n}\n"


def _root(source: str) -> Node:
    queries = load_parsers()[1]
    if cs.SupportedLanguage.GO not in queries:
        pytest.skip("go parser not available")
    parser = queries[cs.SupportedLanguage.GO][cs.KEY_PARSER]
    return parser.parse(source.encode(cs.ENCODING_UTF8)).root_node


def _ordered_hashes(source: str) -> list[str]:
    return [
        anchor_hash(node)
        for node in _root(source).named_children
        if node.type in (cs.TS_GO_FUNCTION_DECLARATION, cs.TS_GO_METHOD_DECLARATION)
    ]


def _hashes(source: str) -> set[str]:
    return set(_ordered_hashes(source))


def _package_of(path: str) -> str | None:
    if not path.startswith(_MODULE):
        return None
    return path.removeprefix(_MODULE).replace("/", ".")


def _edit(before: str, after: str) -> GoFileEdit:
    return read_go_edit(_root(after), _hashes(before), "q", _package_of)


def _handed(before: str, after: str) -> list[HandedValue]:
    return [
        value for function in _edit(before, after).changed for value in function.handed
    ]


@pytest.mark.parametrize(
    "after",
    [
        _SITE + "\n// edited\n",
        _SITE.replace("func Main", "// Main hands p.B on.\nfunc Main"),
        _SITE.replace("return p.Apply(p.A)", "return p.Apply(\n\t\tp.A,\n\t)"),
        _SITE + "\nfunc Other() {}\n",
    ],
    ids=["comment", "comment_naming_another", "layout", "a_function_with_no_call"],
)
def test_a_function_whose_code_holds_hands_on_nothing(after: str) -> None:
    assert _handed(_SITE, after) == []


def test_only_the_functions_whose_code_moved_are_read() -> None:
    before = _SITE + "\nfunc Other() int {\n\treturn p.Apply(p.B)\n}\n"
    after = before.replace("return p.Apply(p.A)", "return p.Apply(p.A) + 1")

    edit = _edit(before, after)

    assert [function.name for function in edit.changed] == ["Main"]
    assert edit.hashes == _hashes(after)


def test_a_member_of_a_project_package_is_that_packages_whatever_the_alias() -> None:
    after = _SITE.replace("p.Apply(p.A)", "pp.Apply(pp.B)")

    assert _handed(_SITE, after) == [HandedValue("Apply", 0, "p", "B")]


def test_a_bare_name_no_scope_binds_is_the_files_packages() -> None:
    before = _IMPORTS + "func h() int { return 1 }\n\nfunc Main() {}\n"
    after = before.replace(
        "func Main() {}", "func Main() int {\n\treturn p.Apply(h)\n}"
    )

    assert _handed(before, after) == [HandedValue("Apply", 0, "q", "h")]


def test_a_literals_parameter_binds_nothing_outside_it() -> None:
    # CodeRabbit on PR #3986: the literal's `h` is no binding of the call
    # beside it.
    after = _IMPORTS + (
        "func Main() int {\n\t_ = func(h int) int { return h }\n"
        "\treturn p.Apply(h)\n}\n"
    )

    assert _handed(_SITE, after) == [HandedValue("Apply", 0, "q", "h")]


@pytest.mark.parametrize(
    "body",
    [
        "func Main(h func() int) int {\n\treturn p.Apply(h)\n}\n",
        "func Main() int {\n\th := p.A\n\treturn p.Apply(h)\n}\n",
        "func Main() int {\n\tvar h = p.A\n\treturn p.Apply(h)\n}\n",
        "func Main(hs []func() int) int {\n\tfor _, h := range hs {\n"
        "\t\tp.Apply(h)\n\t}\n\treturn 0\n}\n",
        "func Main() int {\n\t_ = func(h func() int) int { return p.Apply(h) }\n"
        "\treturn 0\n}\n",
        "func Main() int {\n\tp := server\n\treturn p.Apply(p.A)\n}\n",
        "func Main() int {\n\treturn p.Apply(server.Handle)\n}\n",
        "func Main() int {\n\tfmt.Println(p.A)\n\treturn 0\n}\n",
        "func Main() int {\n\treturn p.Apply(strings.ToUpper)\n}\n",
        "func Main() int {\n\treturn p.Apply(ext.Handle)\n}\n",
        "func Main() int {\n\treturn ext.Apply(p.A)\n}\n",
        "func Main() int {\n\treturn p.Apply(func() int { return 2 })\n}\n",
    ],
    ids=[
        "parameter",
        "local",
        "var",
        "range",
        "literal_parameter",
        "shadowed_import",
        "method_value",
        "standard_library_callee",
        "standard_library_member",
        "outside_member",
        "outside_callee",
        "literal",
    ],
)
def test_a_changed_function_hands_on_no_function_of_the_project(body: str) -> None:
    assert _handed(_SITE, _IMPORTS + body) == []


def test_a_project_package_is_the_projects_whatever_its_path() -> None:
    # A module path need not name a host (`module app`): the repository's
    # go.mod files say which imports are the project's.
    before = (
        'package q\n\nimport "app/p"\n\nfunc Main() int {\n\treturn p.Apply(p.A)\n}\n'
    )
    after = before.replace("p.Apply(p.A)", "p.Apply(p.B)")

    edit = read_go_edit(
        _root(after),
        _hashes(before),
        "q",
        lambda path: path.removeprefix("app/") if path.startswith("app/") else None,
    )

    assert edit.changed[0].handed == (HandedValue("Apply", 0, "p", "B"),)


def test_an_argument_keeps_the_position_the_call_pass_counts() -> None:
    # A comment between arguments counts as `callable_flow_scope._arguments`
    # counts it.
    after = _SITE.replace("p.Apply(p.A)", "p.Apply(1, /* then */ p.B)")

    assert _handed(_SITE, after) == [HandedValue("Apply", 2, "p", "B")]


def test_every_project_function_a_changed_function_hands_on_counts() -> None:
    # Whatever it named before: the graph's REFERENCES cannot tell a callback
    # from a name the call pass resolved past a local of the same name.
    after = _SITE.replace(
        "p.Apply(p.A)", "pp.Apply(pp.A) + p.Apply(p.B) + p.Apply(p.Z)"
    )

    found = handed_functions(_edit(_SITE, after), {("p", "A"), ("p", "B")})

    assert sorted(found) == [
        HandedValue("Apply", 0, "p", "A"),
        HandedValue("Apply", 0, "p", "B"),
    ]


@pytest.mark.parametrize(
    ("after", "dropped"),
    [
        (_SITE.replace("p.Apply(p.A)", "p.Apply(nil)"), {("p/p.go", "A")}),
        (
            _SITE.replace("p.Apply(p.A)", "p.Apply(nil)")
            + "\nfunc Keep() {\n\t_ = p.A\n}\n",
            {("p/p.go", "A")},
        ),
        (
            _SITE.replace(
                '\t"example.com/m/p"\n', '\t"example.com/m/p"\n\t"example.com/m/r"\n'
            ).replace("p.Apply(p.A)", "p.Apply(r.A)"),
            {("p/p.go", "A")},
        ),
        (_SITE.replace("p.Apply(p.A)", "pp.Apply(pp.A)"), set()),
        (
            _SITE.replace("p.Apply(p.A)", "p.Apply(nil) // was p.A"),
            {("p/p.go", "A")},
        ),
        (_SITE.replace("p.Apply(p.A)", "p.Apply(x.A)"), {("p/p.go", "A")}),
        (_IMPORTS, {("p/p.go", "A")}),
        # CodeRabbit on PR #3986: a name the function still writes but hands
        # on to nothing no longer keeps its old callback.
        (
            _SITE.replace("return p.Apply(p.A)", "_ = p.A\n\treturn p.Apply(nil)"),
            {("p/p.go", "A")},
        ),
        (
            _SITE.replace("return p.Apply(p.A)", "_ = p.A\n\treturn 0"),
            {("p/p.go", "A")},
        ),
        (_SITE.replace("return p.Apply(p.A)", "_ = 1\n\treturn p.Apply(p.A)"), set()),
    ],
    ids=[
        "gone",
        "named_by_another_function",
        "named_through_another_package",
        "named_through_another_alias",
        "only_in_a_comment",
        "a_member_of_a_value",
        "the_function_deleted",
        "still_named_but_handed_to_nothing",
        "named_with_no_call",
        "handed_on_as_before",
    ],
)
def test_a_function_of_another_file_a_changed_function_no_longer_names_is_dropped(
    after: str, dropped: set[tuple[str, str]]
) -> None:
    before = [
        GoFunctionBefore(
            "Main", next(iter(_hashes(_SITE))), frozenset({("p/p.go", "A")})
        )
    ]

    assert dropped_values("q/q.go", _edit(_SITE, after), before) == dropped


def test_an_unchanged_function_and_the_files_own_functions_drop_nothing() -> None:
    keep = "\nfunc Keep() {\n\t_ = 1\n}\n"
    before = [
        GoFunctionBefore(
            "Main", next(iter(_hashes(_SITE))), frozenset({("q/q.go", "h")})
        ),
        GoFunctionBefore(
            "Keep", next(iter(_hashes(_IMPORTS + keep))), frozenset({("p/p.go", "A")})
        ),
    ]
    after = _SITE.replace("p.Apply(p.A)", "p.Apply(nil)") + keep

    assert dropped_values("q/q.go", _edit(_SITE, after), before) == set()


_DOT_IMPORTS = (
    'package q\n\nimport (\n\t. "example.com/m/h"\n\t"example.com/m/p"\n)\n\n'
)
_DOT_SITE = _DOT_IMPORTS + "func Main() int {\n\treturn p.Apply(nil)\n}\n"


def test_a_bare_name_may_be_a_dot_imported_packages() -> None:
    # CodeRabbit on PR #3986: `B` binds in q, or in h, which q imports with
    # a dot; the project's definitions say which, as they do for the call
    # pass, and a local of the name binds neither.
    after = _DOT_SITE.replace("p.Apply(nil)", "p.Apply(B)")
    shadowed = _DOT_IMPORTS + "func Main(B func() int) int {\n\treturn p.Apply(B)\n}\n"

    assert _handed(_DOT_SITE, after) == [
        HandedValue("Apply", 0, "q", "B"),
        HandedValue("Apply", 0, "h", "B"),
    ]
    assert handed_functions(_edit(_DOT_SITE, after), {("h", "B")}) == [
        HandedValue("Apply", 0, "h", "B")
    ]
    assert _handed(_DOT_SITE, shadowed) == []


def test_a_dot_imported_callback_handed_on_as_before_is_kept() -> None:
    site = _DOT_SITE.replace("p.Apply(nil)", "p.Apply(B)")
    before = [
        GoFunctionBefore(
            "Main", next(iter(_hashes(site))), frozenset({("h/h.go", "B")})
        )
    ]
    after = site.replace("return p.Apply(B)", "_ = 1\n\treturn p.Apply(B)")

    assert dropped_values("q/q.go", _edit(site, after), before) == set()


_REBOUND = (
    'package q\n\nimport (\n\th "example.com/m/a"\n\t"example.com/m/p"\n)\n\n'
    "func Use() int {\n\treturn p.Apply(h.Callback)\n}\n\n"
    "func Keep() {\n\t_ = p.A\n}\n"
)


def _rebound(after: str) -> GoFileEdit:
    values = {
        "Use": frozenset({("a/a.go", "Callback")}),
        "Keep": frozenset({("p/p.go", "A")}),
    }
    before = [
        GoFunctionBefore(name, digest, values[name])
        for name, digest in zip(("Use", "Keep"), _ordered_hashes(_REBOUND), strict=True)
    ]
    defined = {("a", "Callback"), ("b", "Callback"), ("p", "A")}
    edit = rebound(_edit(_REBOUND, after), before, defined)
    assert dropped_values("q/q.go", edit, before) == (
        {("a/a.go", "Callback")} if edit.changed else set()
    )
    return edit


def test_code_that_binds_another_package_now_counts_as_changed() -> None:
    # CodeRabbit on PR #3986: only the import moved, so Use's code and hash
    # held, but `h.Callback` is b's now: Use counts as changed, hands b's on
    # and drops a's. Keep's `p.A`, named as before, keeps its fast path.
    edit = _rebound(_REBOUND.replace('h "example.com/m/a"', 'h "example.com/m/b"'))

    assert [function.name for function in edit.changed] == ["Use"]
    assert handed_functions(edit, {("b", "Callback")}) == [
        HandedValue("Apply", 0, "b", "Callback")
    ]


@pytest.mark.parametrize(
    "after",
    [_REBOUND + "\n// edited\n", _REBOUND.replace("h.Callback", "h.Callback /* a */")],
    ids=["comment", "comment_inside"],
)
def test_code_that_binds_as_before_keeps_its_fast_path(after: str) -> None:
    assert _rebound(after).changed == ()


@pytest.mark.parametrize(
    ("path", "package"),
    [
        ("p/p.go", "p"),
        ("x.go", ""),
        ("gopls/internal/cache/check.go", "gopls.internal.cache"),
    ],
)
def test_a_files_package_is_its_dotted_directory(path: str, package: str) -> None:
    assert package_dir(path) == package


_SWAP_WITH_ASSIGNMENT = (
    'package q\n\nimport (\n\th "example.com/m/a"\n\tother "example.com/m/b"\n'
    '\t"example.com/m/p"\n)\n\n'
    "var Saved func() int\n\n"
    "func Use() int {\n\tSaved = other.Callback\n\treturn p.Apply(h.Callback)\n}\n"
)


def test_swapped_import_aliases_rebound_even_when_target_already_referenced() -> None:
    # CodeRabbit Major on PR #3986: Use already referenced b.Callback via
    # `Saved = other.Callback`, so swapping `h` and `other` keeps every
    # callback in Use's old REFERENCES set. Comparing import bindings (or
    # falling back conservatively when absent) still marks Use as changed,
    # while a comment-only edit with unchanged imports keeps the fast path.
    digest = next(iter(_ordered_hashes(_SWAP_WITH_ASSIGNMENT)))
    before = [
        GoFunctionBefore(
            "Use",
            digest,
            frozenset({("a/a.go", "Callback"), ("b/b.go", "Callback")}),
        )
    ]
    defined = {("a", "Callback"), ("b", "Callback")}
    prior_imports = frozenset({("h", "a"), ("other", "b"), ("p", "p")})

    swapped = _SWAP_WITH_ASSIGNMENT.replace(
        'h "example.com/m/a"', 'h "example.com/m/b"'
    ).replace('other "example.com/m/b"', 'other "example.com/m/a"')
    edit_with_imports = rebound(
        _edit(_SWAP_WITH_ASSIGNMENT, swapped),
        before,
        defined,
        before_imports=prior_imports,
    )
    assert [fn.name for fn in edit_with_imports.changed] == ["Use"]
    assert dropped_values("q/q.go", edit_with_imports, before) == {
        ("a/a.go", "Callback")
    }

    edit_without_imports = rebound(
        _edit(_SWAP_WITH_ASSIGNMENT, swapped), before, defined
    )
    assert [fn.name for fn in edit_without_imports.changed] == ["Use"]

    comment_only = rebound(
        _edit(_SWAP_WITH_ASSIGNMENT, _SWAP_WITH_ASSIGNMENT + "\n// note\n"),
        before,
        defined,
        before_imports=prior_imports,
    )
    assert comment_only.changed == ()


_RECEIVER_REBOUND = (
    'package q\n\nimport (\n\trun "example.com/m/a"\n\t"example.com/m/h"\n)\n\n'
    "func Use() int {\n\treturn run.Apply(h.Callback)\n}\n\n"
    "func Keep() {\n\t_ = h.Callback\n}\n"
)


def test_receiver_import_change_rebinds_and_refreshes_old_receiver() -> None:
    # Greptile P1 on PR #3986: moving `run` from package `a` to `b` (or to an
    # external package) while `h.Callback` stays unchanged must still mark Use
    # changed and drop `a.Apply` as a stale receiver.
    from codebase_rag.parsers.go_call_sites import dropped_receivers

    before = [
        GoFunctionBefore(name, digest, frozenset({("h/h.go", "Callback")}))
        for name, digest in zip(
            ("Use", "Keep"), _ordered_hashes(_RECEIVER_REBOUND), strict=True
        )
    ]
    defined = {("h", "Callback")}
    prior_imports = frozenset({("run", "a"), ("h", "h")})
    existing = {("h/h.go", "Callback"): {("a/a.go", "Apply")}}

    moved_to_b = _RECEIVER_REBOUND.replace(
        'run "example.com/m/a"', 'run "example.com/m/b"'
    )
    edit_b = rebound(
        _edit(_RECEIVER_REBOUND, moved_to_b),
        before,
        defined,
        before_imports=prior_imports,
    )
    assert [fn.name for fn in edit_b.changed] == ["Use"]
    assert handed_functions(edit_b, defined) == [
        HandedValue("Apply", 0, "h", "Callback")
    ]
    assert dropped_receivers("q/q.go", edit_b, before, existing) == {"a/a.go"}

    moved_to_ext = _RECEIVER_REBOUND.replace('run "example.com/m/a"', 'run "fmt"')
    edit_ext = rebound(
        _edit(_RECEIVER_REBOUND, moved_to_ext),
        before,
        defined,
        before_imports=prior_imports,
    )
    assert [fn.name for fn in edit_ext.changed] == ["Use"]
    assert dropped_receivers("q/q.go", edit_ext, before, existing) == {"a/a.go"}


def test_moved_handoff_drops_old_receiver_even_when_callback_stays_handed() -> None:
    # Greptile P1 on PR #3986: changing `a.Apply(h.Callback)` to `b.Run(h.Callback)`
    # still hands `h.Callback` on, so `dropped_receivers` must still refresh `a.Apply`.
    from codebase_rag.parsers.go_call_sites import dropped_receivers

    site = (
        'package q\n\nimport (\n\t"example.com/m/a"\n\t"example.com/m/b"\n'
        '\t"example.com/m/h"\n)\n\n'
        "func Use() int {\n\treturn a.Apply(h.Callback)\n}\n"
    )
    before = [
        GoFunctionBefore(
            "Use", next(iter(_hashes(site))), frozenset({("h/h.go", "Callback")})
        )
    ]
    existing = {("h/h.go", "Callback"): {("a/a.go", "Apply")}}

    moved = site.replace("a.Apply(h.Callback)", "b.Run(h.Callback)")
    assert dropped_receivers("q/q.go", _edit(site, moved), before, existing) == {
        "a/a.go"
    }

    kept = site.replace(
        "return a.Apply(h.Callback)", "_ = 1\n\treturn a.Apply(h.Callback)"
    )
    assert dropped_receivers("q/q.go", _edit(site, kept), before, existing) == set()
