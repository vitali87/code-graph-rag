# Unit tests for the parameter specs and mapping of `change_signature`
# (issue #1533): the `NEW=SOURCE` mapping, the new parameter list, and the
# literal-against-annotation check. No graph and no tree-sitter walking.

from __future__ import annotations

import pytest

from codebase_rag.editing.signature_spec import (
    ParamSpec,
    SignatureRefused,
    SignatureSite,
    UnmappedSite,
    _check_literal,
    _new_specs,
    _parse_new_param,
    _resolve_sources,
    _Source,
    parse_mapping,
    sites_for,
    unmapped_for,
)


def _spec(name: str, annotation: str | None = None, default: bool = False) -> ParamSpec:
    text = name if annotation is None else f"{name}: {annotation}"
    if default:
        text += " = None"
    return ParamSpec(name, text, annotation, default)


OLD = [_spec("a"), _spec("b", "int"), _spec("c", "str", default=True)]


# --- parse_mapping -----------------------------------------------------------------


def test_parse_mapping_valid_and_malformed() -> None:
    assert parse_mapping(["x=a", "n==1", "k=0"]) == {"x": "a", "n": "=1", "k": "0"}
    for entry in ("noequals", "=a"):
        with pytest.raises(SignatureRefused, match="NEW=SOURCE"):
            parse_mapping([entry])


def test_resolve_sources_mapping_and_refusals() -> None:
    assert _resolve_sources([_spec("b"), _spec("a"), _spec("z")], OLD, {}) == [
        _Source(index=1),
        _Source(index=0),
        None,
    ]
    sources = _resolve_sources(
        [_spec("x"), _spec("y"), _spec("z")],
        OLD,
        {"x": "b", "y": "2", "z": "= 'hi' "},
    )
    assert sources == [_Source(index=1), _Source(index=2), _Source(literal="'hi'")]

    refusals = (
        ([_spec("a")], {"q": "a"}, "not a new parameter"),
        ([_spec("x"), _spec("y")], {"x": "a", "y": "0"}, "cannot feed both x and y"),
        ([_spec("x")], {"x": "=  "}, "empty literal"),
        ([_spec("x")], {"x": "3"}, "only 3 old"),
        ([_spec("x")], {"x": "nope"}, "neither an old parameter"),
    )
    for specs, mapping, pattern in refusals:
        with pytest.raises(SignatureRefused, match=pattern):
            _resolve_sources(specs, OLD, mapping)


def test_parse_new_param_and_new_specs_rules() -> None:
    by_name = {spec.name: spec for spec in OLD}
    assert _parse_new_param(" c ", by_name) is by_name["c"]
    non_ascii = ParamSpec("élan", "élan: int = 1", "int", True)
    assert _parse_new_param("élan", {"élan": non_ascii}) is non_ascii

    for text, expected in (
        ("d", ParamSpec("d", "d", None, False)),
        ("d: int", ParamSpec("d", "d: int", "int", False)),
        ("d: list[str] = []", ParamSpec("d", "d: list[str] = []", "list[str]", True)),
        ("d=3", ParamSpec("d", "d=3", None, True)),
    ):
        assert _parse_new_param(text, {}) == expected

    for bad in ("*args", "**kw", "a, b", "1bad", "a): pass\ndef g(", "/", "*, k"):
        with pytest.raises(SignatureRefused, match="Not a parameter"):
            _parse_new_param(bad, {})

    specs = _new_specs(["b", "e: str", "c"], OLD)
    assert [s.name for s in specs] == ["b", "e", "c"]
    assert specs[0] is OLD[1]
    assert specs[2] is OLD[2]
    with pytest.raises(SignatureRefused, match="listed twice"):
        _new_specs(["a", "a"], OLD)
    with pytest.raises(SignatureRefused, match="comes after a defaulted"):
        _new_specs(["c", "a"], OLD)


def test_check_literal_accepts_compatible_and_refuses_mismatched_types() -> None:
    for annotation, literal in (
        (None, "'anything'"),
        ("int", "3"),
        ("float", "3"),
        ("complex", "1.5"),
        ("str | None", "None"),
        ("Optional[int]", "None"),
        ("Union[int, str]", "'x'"),
        ("Union[int]", "4"),
        ("list[int]", "[1, 2]"),
        ("dict", "{}"),
        ("MyClass", "3"),
        ("int | MyClass", "'x'"),
        ("Optional[MyClass]", "'x'"),
        ("pkg.Type", "'x'"),
        ("int", "LIMIT"),
        ("int[", "3"),
    ):
        _check_literal(_spec("p", annotation), literal)

    for annotation, literal in (
        ("int", "'x'"),
        ("int", "True"),
        ("int", "1.5"),
        ("str", "None"),
        ("Optional[int]", "'x'"),
        ("Union[int, str]", "1.5"),
        ("int | None", "b'x'"),
        ("list[int]", "(1,)"),
    ):
        _arg_1 = _spec("p", annotation)
        with pytest.raises(SignatureRefused, match="does not fit the declared type"):
            _check_literal(_arg_1, literal)


def test_sites_and_unmapped_serialise_to_dicts() -> None:
    site = SignatureSite("call", "m.py", 3, 4, "pkg.m.f", "exact")
    unmapped = UnmappedSite("pkg.m.f", "m.py", None, None, "why")
    assert sites_for([site]) == [
        {
            "kind": "call",
            "path": "m.py",
            "line": 3,
            "col": 4,
            "owner": "pkg.m.f",
            "resolution": "exact",
        }
    ]
    assert unmapped_for([unmapped]) == [
        {"owner": "pkg.m.f", "path": "m.py", "line": None, "col": None, "reason": "why"}
    ]
