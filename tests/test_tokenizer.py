from __future__ import annotations

from unittest.mock import patch

from repo_ctx.tokenizer import _ENCODING, _get_encoding, count_tokens


def test_count_tokens_returns_positive_for_nonempty_text() -> None:
    result = count_tokens("hello world")
    assert result > 0


def test_count_tokens_returns_zero_for_empty_string() -> None:
    result = count_tokens("")
    assert result == 0


def test_count_tokens_longer_text_has_more_tokens() -> None:
    short = count_tokens("hello")
    long_text = count_tokens("hello world this is a longer piece of text for testing")
    assert long_text > short


def test_count_tokens_is_deterministic() -> None:
    text = "def foo(): return 42"
    assert count_tokens(text) == count_tokens(text)


def test_get_encoding_caches_result() -> None:
    with patch("repo_ctx.tokenizer._ENCODING", None):
        enc1 = _get_encoding("gpt-4o")
        enc2 = _get_encoding("gpt-4o")
        assert enc1 is enc2


def test_get_encoding_falls_back_for_unknown_model() -> None:
    with patch("repo_ctx.tokenizer._ENCODING", None):
        enc = _get_encoding("nonexistent-model-xyz")
        assert enc is not None
        assert len(enc.encode("test")) > 0


def test_count_tokens_consistent_with_encoding_length() -> None:
    text = "The quick brown fox jumps over the lazy dog"
    tokens = count_tokens(text)
    enc = _get_encoding("gpt-4o")
    assert tokens == len(enc.encode(text))
