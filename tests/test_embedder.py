from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

np = pytest.importorskip("numpy")

from repo_ctx.embedder import (
    build_candidate_text,
    build_chunk_text,
    cosine_similarity_scores,
    embed_texts,
    get_model,
)


def test_build_candidate_text() -> None:
    result = build_candidate_text("src/auth.py")
    assert result == "src/auth.py"


def test_build_chunk_text_includes_symbol_and_summary() -> None:
    result = build_chunk_text(
        relative_path="src/auth.py",
        content="def login():\n    pass",
        symbol_name="login",
        summary_text="authentication entry point",
    )
    assert "src/auth.py" in result
    assert "symbol: login" in result
    assert "summary: authentication entry point" in result
    assert "def login():" in result


def test_build_chunk_text_handles_none_symbol_and_summary() -> None:
    result = build_chunk_text(
        relative_path="src/utils.py",
        content="x = 1",
    )
    assert result == "src/utils.py\nx = 1"
    assert "symbol:" not in result
    assert "summary:" not in result


@patch("repo_ctx.embedder._model", None)
def test_get_model_raises_import_error_when_missing() -> None:
    with patch.dict("sys.modules", {"sentence_transformers": None}):
        with pytest.raises(ImportError, match="pip install repo-ctx\\[semantic\\]"):
            get_model()


@patch("repo_ctx.embedder._model", None)
def test_embed_texts_calls_model_encode() -> None:
    mock_model = MagicMock()
    expected = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    mock_model.encode.return_value = expected

    with patch("repo_ctx.embedder.get_model", return_value=mock_model):
        result = embed_texts(["hello world"])

    mock_model.encode.assert_called_once_with(
        ["hello world"], batch_size=64, show_progress_bar=False, normalize_embeddings=True
    )
    np.testing.assert_array_equal(result, expected)


def test_cosine_similarity_scores_with_known_vectors() -> None:
    query = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    corpus = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.6, 0.8, 0.0],
        ],
        dtype=np.float32,
    )

    scores = cosine_similarity_scores(query, corpus)

    assert scores.shape == (3, 1)
    assert scores[0, 0] == pytest.approx(1.0)
    assert scores[1, 0] == pytest.approx(0.0)
    assert scores[2, 0] == pytest.approx(0.6, abs=1e-5)


def test_cosine_similarity_scores_normalizes_unnormalized_inputs() -> None:
    query = np.array([[3.0, 0.0, 0.0]], dtype=np.float32)
    corpus = np.array([[0.0, 5.0, 0.0]], dtype=np.float32)

    scores = cosine_similarity_scores(query, corpus)

    assert scores[0, 0] == pytest.approx(0.0)
