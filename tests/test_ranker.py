from pathlib import Path
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")

from repo_ctx.models import FileCandidate, FileChunk, RankingRequest
from repo_ctx.ranker import (
    DEFAULT_RANKING_MODE,
    chunk_priority_key,
    rank_candidates,
    rank_candidates_for_request,
    rank_candidates_with_mode,
    rank_chunks,
    rank_chunks_for_request,
    rank_chunks_with_mode,
    validate_ranking_mode,
)


def make_candidate(path_text: str, size_bytes: int = 128) -> FileCandidate:
    relative_path = Path(path_text)
    return FileCandidate(path=relative_path, relative_path=relative_path, size_bytes=size_bytes)


def test_query_relevant_file_ranks_first() -> None:
    candidates = [
        make_candidate("docs/notes.md"),
        make_candidate("src/login_service.py"),
        make_candidate("src/main.py"),
    ]

    ranked = rank_candidates(candidates, "login")

    assert ranked[0].relative_path.as_posix() == "src/login_service.py"


def test_query_relevant_chunk_ranks_first() -> None:
    chunks = [
        FileChunk(
            relative_path=Path("src/utils.py"),
            content="def helper():\n    return True",
            line_start=1,
            line_end=2,
            estimated_tokens=10,
            symbol_name="helper",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(username, password):\n    return authenticate(username, password)",
            line_start=10,
            line_end=11,
            estimated_tokens=12,
            symbol_name="login_user",
        ),
    ]

    ranked = rank_chunks(chunks, "login auth")

    assert ranked[0].relative_path.as_posix() == "src/auth.py"


def test_symbol_name_boosts_chunk_ranking() -> None:
    chunks = [
        FileChunk(
            relative_path=Path("src/a.py"),
            content="def foo():\n    pass",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="foo",
        ),
        FileChunk(
            relative_path=Path("src/b.py"),
            content="def bar():\n    pass",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="important_handler",
        ),
    ]

    ranked = rank_chunks(chunks, "important")
    assert ranked[0].symbol_name == "important_handler"


def test_summary_text_can_boost_chunk_ranking() -> None:
    chunks = [
        FileChunk(
            relative_path=Path("src/a.py"),
            content="def handler():\n    pass",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="handler",
            summary_text="generic handler",
        ),
        FileChunk(
            relative_path=Path("src/b.py"),
            content="def handler():\n    pass",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="handler",
            summary_text="payment settlement flow",
        ),
    ]

    ranked = rank_chunks(chunks, "payment")
    assert ranked[0].relative_path.as_posix() == "src/b.py"


def test_definition_priority_is_higher_than_definition_window() -> None:
    definition_chunk = FileChunk(
        relative_path=Path("src/auth.py"),
        content="def login_user(name):\n    return validate(name)",
        line_start=10,
        line_end=11,
        estimated_tokens=12,
        chunk_kind="definition",
        symbol_name="login_user",
    )
    definition_window_chunk = FileChunk(
        relative_path=Path("src/auth.py"),
        content="def login_user(name):\n    return validate(name)\n    return True",
        line_start=10,
        line_end=12,
        estimated_tokens=20,
        chunk_kind="definition_window",
        symbol_name="login_user",
    )

    assert chunk_priority_key(definition_chunk) > chunk_priority_key(definition_window_chunk)


def test_same_kind_symbol_chunks_have_stable_priority_key() -> None:
    earlier_chunk = FileChunk(
        relative_path=Path("src/auth.py"),
        content="def login_user(name):\n    return validate(name)",
        line_start=10,
        line_end=11,
        estimated_tokens=20,
        chunk_kind="definition",
        symbol_name="login_user",
    )
    later_chunk = FileChunk(
        relative_path=Path("src/auth.py"),
        content="def login_user(name):\n    return sanitize(name)",
        line_start=20,
        line_end=21,
        estimated_tokens=12,
        chunk_kind="definition",
        symbol_name="login_user",
    )

    assert chunk_priority_key(earlier_chunk) == chunk_priority_key(later_chunk)


def test_default_ranking_mode_is_heuristic() -> None:
    assert DEFAULT_RANKING_MODE == "heuristic"
    assert validate_ranking_mode(DEFAULT_RANKING_MODE) == "heuristic"


def test_explicit_heuristic_mode_matches_default_candidate_ranking() -> None:
    candidates = [
        make_candidate("docs/notes.md"),
        make_candidate("src/login_service.py"),
        make_candidate("src/main.py"),
    ]

    ranked_default = rank_candidates_with_mode(candidates, "login")
    ranked_explicit = rank_candidates_with_mode(candidates, "login", ranking_mode="heuristic")

    assert ranked_default == rank_candidates(candidates, "login")
    assert ranked_explicit == ranked_default


def test_explicit_heuristic_mode_matches_default_chunk_ranking() -> None:
    chunks = [
        FileChunk(
            relative_path=Path("src/a.py"),
            content="def helper():\n    pass",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="helper",
        ),
        FileChunk(
            relative_path=Path("src/b.py"),
            content="def payment_handler():\n    pass",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="payment_handler",
        ),
    ]

    ranked_default = rank_chunks_with_mode(chunks, "payment")
    ranked_explicit = rank_chunks_with_mode(chunks, "payment", ranking_mode="heuristic")

    assert ranked_default == rank_chunks(chunks, "payment")
    assert ranked_explicit == ranked_default


def test_semantic_candidate_ranking_uses_cosine_similarity() -> None:
    candidates = [
        make_candidate("src/utils.py"),
        make_candidate("src/auth/login_service.py"),
    ]
    query_emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    candidate_embs = np.array([[0.1, 0.9, 0.0], [0.95, 0.1, 0.0]], dtype=np.float32)

    with patch("repo_ctx.embedder.embed_texts", side_effect=[query_emb, candidate_embs]):
        ranked = rank_candidates_with_mode(candidates, "login", ranking_mode="semantic")

    assert ranked[0].relative_path.as_posix() == "src/auth/login_service.py"


def test_semantic_chunk_ranking_uses_cosine_similarity() -> None:
    chunks = [
        FileChunk(
            relative_path=Path("src/utils.py"),
            content="def helper():\n    return True",
            line_start=1,
            line_end=2,
            estimated_tokens=10,
            symbol_name="helper",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user(username, password):\n    return authenticate(username, password)",
            line_start=10,
            line_end=11,
            estimated_tokens=12,
            symbol_name="login_user",
        ),
    ]
    query_emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    chunk_embs = np.array([[0.1, 0.9, 0.0], [0.95, 0.1, 0.0]], dtype=np.float32)

    with patch("repo_ctx.embedder.embed_texts", side_effect=[query_emb, chunk_embs]):
        ranked = rank_chunks_with_mode(chunks, "login", ranking_mode="semantic")

    assert ranked[0].relative_path.as_posix() == "src/auth.py"


def test_semantic_ranking_falls_back_to_heuristic_when_query_is_none() -> None:
    candidates = [
        make_candidate("src/utils.py"),
        make_candidate("src/auth/login_service.py"),
    ]
    chunks = [
        FileChunk(
            relative_path=Path("src/utils.py"),
            content="def helper():\n    return True",
            line_start=1,
            line_end=2,
            estimated_tokens=10,
            symbol_name="helper",
        ),
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user():\n    pass",
            line_start=10,
            line_end=11,
            estimated_tokens=8,
            symbol_name="login_user",
        ),
    ]

    with patch("repo_ctx.embedder.embed_texts") as mock_embed:
        candidate_result = rank_candidates_with_mode(candidates, None, ranking_mode="semantic")
        chunk_result = rank_chunks_with_mode(chunks, None, ranking_mode="semantic")

    mock_embed.assert_not_called()
    assert candidate_result == rank_candidates(candidates, None)
    assert chunk_result == rank_chunks(chunks, None)


def test_ranking_request_dispatch_matches_with_mode_helpers() -> None:
    candidates = [
        make_candidate("docs/notes.md"),
        make_candidate("src/login_service.py"),
    ]
    chunks = [
        FileChunk(
            relative_path=Path("src/auth.py"),
            content="def login_user():\n    return True",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="login_user",
        ),
        FileChunk(
            relative_path=Path("src/utils.py"),
            content="def helper():\n    return True",
            line_start=1,
            line_end=2,
            estimated_tokens=8,
            symbol_name="helper",
        ),
    ]
    request = RankingRequest(query="login", ranking_mode="heuristic")

    assert rank_candidates_for_request(candidates, request) == rank_candidates_with_mode(
        candidates, "login", ranking_mode="heuristic"
    )
    assert rank_chunks_for_request(chunks, request) == rank_chunks_with_mode(
        chunks, "login", ranking_mode="heuristic"
    )
