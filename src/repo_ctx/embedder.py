from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_model = None


def get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for semantic ranking mode. "
                "Install it with: pip install repo-ctx[semantic]"
            ) from None
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def build_candidate_text(relative_path: str) -> str:
    return relative_path


def build_chunk_text(
    relative_path: str,
    content: str,
    symbol_name: str | None = None,
    summary_text: str | None = None,
) -> str:
    parts = [relative_path]
    if symbol_name:
        parts.append(f"symbol: {symbol_name}")
    if summary_text:
        parts.append(f"summary: {summary_text}")
    parts.append(content)
    return "\n".join(parts)


def embed_texts(texts: list[str]) -> NDArray[np.float32]:
    model = get_model()
    return model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)


def cosine_similarity_scores(
    query_embedding: NDArray[np.float32],
    corpus_embeddings: NDArray[np.float32],
) -> NDArray[np.float32]:
    return corpus_embeddings @ query_embedding.T
