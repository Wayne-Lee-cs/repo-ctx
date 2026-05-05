from __future__ import annotations

import tiktoken

_ENCODING = None


def _get_encoding(model: str = "gpt-4o"):
    global _ENCODING
    if _ENCODING is None:
        try:
            _ENCODING = tiktoken.encoding_for_model(model)
        except KeyError:
            _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    return len(_get_encoding(model).encode(text))
