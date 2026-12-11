from __future__ import annotations

from codebase_rag.types_defs import ResultRow
from codebase_rag.utils.token_utils import count_tokens, truncate_results_by_tokens


def test_count_tokens_basics_and_special_spellings() -> None:
    assert count_tokens("") == 0
    assert count_tokens("hello world") > 0
    assert count_tokens(
        "hello world this is a longer string with more tokens"
    ) > count_tokens("hello")
    for text in (
        "<|endoftext|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|endofprompt|>",
    ):
        assert count_tokens(text) > 1, text


def test_truncate_results_by_tokens() -> None:
    assert truncate_results_by_tokens([], max_tokens=1000) == ([], 0, False)

    special: list[ResultRow] = [
        {"content": "A source comment mentioning <|endoftext|>"},
        {"content": "another result"},
    ]
    res, tok, trunc = truncate_results_by_tokens(special, max_tokens=1)
    assert res == special[:1]
    assert tok > 1
    assert trunc is True

    ordered: list[ResultRow] = [
        {"name": "first"},
        {"name": "second"},
        {"name": "third"},
    ]
    res2, tok2, trunc2 = truncate_results_by_tokens(ordered, max_tokens=10000)
    assert [r["name"] for r in res2] == ["first", "second", "third"]
    assert tok2 > 0
    assert trunc2 is False

    many: list[ResultRow] = [
        {"name": f"function_{i}", "path": f"src/module_{i}/file_{i}.py"}
        for i in range(100)
    ]
    res3, tok3, trunc3 = truncate_results_by_tokens(many, max_tokens=200)
    assert 0 < len(res3) < 100
    assert tok3 <= 200
    assert trunc3 is True

    large: list[ResultRow] = [{"content": "x" * 5000}]
    res4, _tok4, trunc4 = truncate_results_by_tokens(large, max_tokens=10)
    assert len(res4) == 1
    assert trunc4 is False

    _res5, tok5, _trunc5 = truncate_results_by_tokens(
        [{"name": "hello world"}], max_tokens=10000
    )
    assert tok5 == count_tokens('{"name": "hello world"}')
