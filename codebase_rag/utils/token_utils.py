from __future__ import annotations

import json
from collections.abc import Iterable
from functools import cache

import tiktoken
from loguru import logger

from .. import constants as cs
from ..types_defs import ResultRow


@cache
def _get_encoding() -> tiktoken.Encoding | None:
    # tiktoken downloads the encoding's BPE file on first use. Out of reach of
    # that host (air-gapped, an egress allow-list, offline), every count, and
    # with it every graph query, failed after the database had answered
    # (issue #2914). A budget needs no exact count, so the miss is warned
    # once (the cache keeps the None) and counts are estimated.
    try:
        return tiktoken.get_encoding(cs.TIKTOKEN_ENCODING)
    except Exception as e:  # noqa: BLE001 - any load failure falls back alike
        logger.warning(
            f"Cannot load the {cs.TIKTOKEN_ENCODING} token encoding ({e}); token counts are estimated from text length. Set TIKTOKEN_CACHE_DIR to a directory holding the encoding for exact counts offline."
        )
        return None


def count_tokens(text: str) -> int:
    if (encoding := _get_encoding()) is None:
        # Rounded up, so a budget errs toward truncating.
        return -(-len(text.encode()) // cs.TOKEN_ESTIMATE_BYTES_PER_TOKEN)
    return len(encoding.encode_ordinary(text))


def truncate_results_by_tokens(
    results: list[ResultRow],
    max_tokens: int,
    original_total: int | None = None,
) -> tuple[list[ResultRow], int, bool]:
    if not results:
        return results, 0, False

    kept: list[ResultRow] = []
    total_tokens = 0
    total_for_log = original_total if original_total is not None else len(results)

    for row in results:
        row_text = json.dumps(row, default=str)
        row_tokens = count_tokens(row_text)

        if total_tokens + row_tokens > max_tokens and kept:
            logger.warning(
                f"[Tool:QueryGraph] Results truncated: showing {len(kept)} of {total_for_log} rows ({total_tokens} tokens, limit {max_tokens})"
            )
            return kept, total_tokens, True

        kept.append(row)
        total_tokens += row_tokens

    return kept, total_tokens, False


def estimate_message_tokens(messages: Iterable[object]) -> int:
    """A provider-independent estimate of what a message history costs.

    Exists because the exact count is only available from Anthropic, and a
    counter that runs for one provider is a counter that silently does not
    bound anyone else's context (#1500). This is deliberately the same
    tiktoken measure the rest of the codebase already budgets in, so the
    pruning floor and this trigger speak one unit.

    Content that is not a string is stringified rather than skipped. Skipping
    would under-report exactly the structured tool payloads that dominate a
    long session, and under-reporting is the direction that fails to compact.
    """
    total = 0
    for message in messages:
        for part in getattr(message, "parts", ()) or ():
            total += _part_tokens(part)
    return total


def _part_tokens(part: object) -> int:
    """One message part's cost, whichever field carries its payload.

    `ToolCallPart` is the one part type with NO `content`: its payload lives
    in `args`, so reading `content` alone counted every tool call as zero.
    That is the under-reporting direction -- a history of file writes measured
    0.1% of the window when it was really over 100% of it, so the compaction
    this estimate exists to trigger never fired for exactly the tool-heavy
    sessions that need it (greptile-local, #1500).

    `args_as_json_str()` is preferred over `str(args)` because it is what
    actually goes on the wire; the repr of a dict is a near-enough number by
    accident rather than by construction.
    """
    if (as_json := getattr(part, "args_as_json_str", None)) is not None:
        try:
            return count_tokens(as_json())
        except Exception:  # noqa: S110
            # A malformed or unserialisable payload still occupies context;
            # falling through to the fields below beats counting it as zero.
            pass
    total = 0
    for field in ("content", "args"):
        value = getattr(part, field, None)
        if value is None:
            continue
        total += count_tokens(value if isinstance(value, str) else str(value))
    return total
