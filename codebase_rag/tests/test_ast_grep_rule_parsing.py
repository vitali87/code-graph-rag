"""Direct pins for `_parse_rule` edges the YAML-driven tests cannot reach.

`test_ast_grep_tier_languages.py` already covers the main validation branches
end to end through `load_pattern_configs`, which is the right level for them.
Going through YAML constrains what those can express, so this file calls
`_parse_rule` directly to pin what is left: the truthiness edges (an empty
string is not an absent value), stringification of non-string field values,
the ORDER the three applies-to guards fire in, and `_parse_rules` itself.

The guard order matters because #1669 turned three sequential `if`s into one
loop; the loop's order is now what preserves which error a multi-violation
rule reports. Each test asserts the WHOLE rule rather than one field, so a
refactor that drops or invents a field fails here -- which only holds while
some test expects a TRUTHY value for each field, since a slot left at its
default is invisible to equality. The last two tests exist for that reason.
"""

from pathlib import Path

import pytest

from codebase_rag.parsers.ast_grep_tier import (
    _parse_rule,
    _parse_rules,
    _require_scoped_names,
    _Rule,
)

PATH = "nix.yaml"


SECTION = "functions"


def _parse(raw: object) -> _Rule:
    return _parse_rule(raw, PATH, SECTION)


def test_an_empty_string_is_still_a_pattern_rule() -> None:
    # isinstance(str) is checked before any truthiness, so "" never reaches
    # the mapping branch's exactly-one-of validation.
    assert _parse("") == _Rule(pattern="")


def test_an_empty_pattern_beside_a_real_kind_is_a_kind_rule() -> None:
    assert _parse({"pattern": "", "kind": "binding"}) == _Rule(kind="binding")


def test_a_truthy_has_child_reaches_the_rule() -> None:
    # Without a positive value for has_child somewhere, whole-object equality
    # cannot see that slot being dropped: every other expectation here leaves
    # it at its default.
    assert _parse({"kind": "k", "has_child": "c"}) == _Rule(kind="k", has_child="c")


def test_a_truthy_receiver_child_reaches_the_rule() -> None:
    # Same for receiver_child (issue #2589).
    assert _parse({"kind": "k", "receiver_child": "r"}) == _Rule(
        kind="k", receiver_child="r"
    )


def test_every_item_is_parsed_in_order() -> None:
    assert _parse_rules(["a", {"kind": "k"}, "b"], PATH, SECTION) == (
        _Rule(pattern="a"),
        _Rule(kind="k"),
        _Rule(pattern="b"),
    )


def test_a_rule_without_a_selector_matches_nothing(tmp_path: Path) -> None:
    # Negative: `_parse_rule` never builds one, but a hand-built rule with
    # neither selector must not take the whole file down with it.
    from unittest.mock import MagicMock

    from ast_grep_py import SgRoot

    from codebase_rag.parsers.ast_grep_tier import AstGrepTier

    tier = AstGrepTier(MagicMock(), tmp_path, "proj")
    root = SgRoot("x = 1", "python").root()
    assert tier._find_all(root, _Rule(), tmp_path / "x.py") == []


def test_name_paths_are_preserved_and_kind_only() -> None:
    paths = ["prefix_id/operator", "infix/infix_id/variable", "infix/operator"]
    assert _parse({"kind": "function", "name_child": 7, "name_paths": paths}) == _Rule(
        kind="function", name_child="7", name_paths=tuple(paths)
    )
    with pytest.raises(ValueError, match="'name_paths' applies to 'kind'"):
        _parse({"pattern": "p", "name_paths": paths})
    with pytest.raises(ValueError, match="'name_child' applies to 'kind'"):
        _parse({"pattern": "p", "name_child": "n", "name_paths": paths})


def test_binding_scopes_require_a_scoped_named_function_rule() -> None:
    fields = {
        "kind": "binding",
        "has_child": "lambda",
        "name_child": "attrpath",
        "binding_scopes": True,
    }
    for missing in ("name_child", "has_child"):
        partial = {k: v for k, v in fields.items() if k != missing}
        with pytest.raises(ValueError, match="binding_scopes"):
            _parse(partial)
    with pytest.raises(ValueError, match="binding_scopes"):
        _parse_rule(fields, PATH, "classes")
    parsed_rules = (_parse(fields),)
    with pytest.raises(ValueError, match="scoped_names"):
        _require_scoped_names(False, parsed_rules, (), PATH)
