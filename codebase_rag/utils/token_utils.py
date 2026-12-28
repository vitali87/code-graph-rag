from functools import cache

import tiktoken
from loguru import logger

from .. import constants as cs


@cache
def _get_encoding() -> tiktoken.Encoding | None:
    # tiktoken downloads the encoding's BPE file on first use. Out of reach of
    # that host (air-gapped, an egress allow-list, offline), every count failed
    # (issue #2914). A budget needs no exact count, so the miss is warned once
    # (the cache keeps the None) and counts are estimated.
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
