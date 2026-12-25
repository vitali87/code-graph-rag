from __future__ import annotations

from codebase_rag.utils.token_utils import count_tokens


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
