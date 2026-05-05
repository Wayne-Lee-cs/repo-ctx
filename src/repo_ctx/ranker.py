from __future__ import annotations

from repo_ctx.models import FileCandidate, FileChunk, RankingMode, RankingRequest


DEFAULT_RANKING_MODE: RankingMode = "heuristic"
SUPPORTED_RANKING_MODES = (DEFAULT_RANKING_MODE, "semantic")


def validate_ranking_mode(ranking_mode: RankingMode) -> RankingMode:
    if ranking_mode not in SUPPORTED_RANKING_MODES:
        supported_modes = ", ".join(SUPPORTED_RANKING_MODES)
        raise ValueError(f"unsupported ranking mode: {ranking_mode}. supported modes: {supported_modes}")
    return ranking_mode


PRIORITY_FILENAMES = {
    "readme.md": 10,
    "package.json": 8,
    "pyproject.toml": 8,
    "cargo.toml": 8,
    "go.mod": 8,
    "main.py": 7,
    "__init__.py": 6,
}

PRIORITY_EXTENSIONS = {
    ".py": 6,
    ".ts": 6,
    ".tsx": 6,
    ".js": 5,
    ".jsx": 5,
    ".rs": 6,
    ".go": 6,
    ".java": 5,
    ".md": 3,
    ".json": 2,
    ".yaml": 2,
    ".yml": 2,
}

CHUNK_KIND_PRIORITIES = {
    "definition": 3,
    "definition_window": 2,
    "preamble": 1,
    "window": 0,
}


def chunk_kind_priority(chunk_kind: str) -> int:
    return CHUNK_KIND_PRIORITIES.get(chunk_kind, 0)


def _tokenize_query(query: str) -> set[str]:
    normalized = query.replace("/", " ").replace("_", " ").replace("-", " ")
    return {part.strip().lower() for part in normalized.split() if len(part.strip()) >= 2}


def _base_score(path_text: str, filename: str, suffix: str) -> int:
    return PRIORITY_FILENAMES.get(filename, 0) + PRIORITY_EXTENSIONS.get(suffix, 0)


def _query_terms(query: str | None) -> set[str]:
    return _tokenize_query(query) if query else set()


def _score_filename_and_path(
    *,
    filename: str,
    path_text: str,
    terms: set[str],
    filename_weight: int,
    path_weight: int,
) -> int:
    score = 0
    for term in terms:
        if term in filename:
            score += filename_weight
        if term in path_text:
            score += path_weight
    return score


def _score_content_matches(content_text: str, terms: set[str], weight: int, max_hits_per_term: int = 5) -> int:
    score = 0
    for term in terms:
        score += min(content_text.count(term), max_hits_per_term) * weight
    return score


def _candidate_sort_key(candidate: FileCandidate, terms: set[str]) -> tuple[int, int, str]:
    path_text = candidate.relative_path.as_posix().lower()
    filename = candidate.relative_path.name.lower()
    suffix = candidate.relative_path.suffix.lower()

    score = _base_score(path_text, filename, suffix)
    score += _score_filename_and_path(
        filename=filename,
        path_text=path_text,
        terms=terms,
        filename_weight=8,
        path_weight=4,
    )
    score -= min(candidate.size_bytes // 4096, 20)
    return (-score, candidate.size_bytes, path_text)


def rank_candidates(candidates: list[FileCandidate], query: str | None) -> list[FileCandidate]:
    terms = _query_terms(query)
    return sorted(candidates, key=lambda candidate: _candidate_sort_key(candidate, terms))


def _chunk_kind_bonus(chunk_kind: str) -> int:
    return chunk_kind_priority(chunk_kind) * 3


def chunk_priority_key(chunk: FileChunk) -> tuple[int, int]:
    return (
        chunk_kind_priority(chunk.chunk_kind),
        1 if chunk.symbol_name else 0,
    )


def _chunk_sort_key(
    chunk: FileChunk,
    terms: set[str],
    content_lower: str,
    summary_lower: str,
) -> tuple[int, int, str, int]:
    path_text = chunk.relative_path.as_posix().lower()
    filename = chunk.relative_path.name.lower()
    suffix = chunk.relative_path.suffix.lower()

    score = _base_score(path_text, filename, suffix)
    score += _chunk_kind_bonus(chunk.chunk_kind)
    score += _score_filename_and_path(
        filename=filename,
        path_text=path_text,
        terms=terms,
        filename_weight=8,
        path_weight=5,
    )
    if terms:
        if chunk.symbol_name:
            score += _score_content_matches(chunk.symbol_name.lower(), terms, weight=10, max_hits_per_term=1)
        if summary_lower:
            score += _score_content_matches(summary_lower, terms, weight=5, max_hits_per_term=2)
        score += _score_content_matches(content_lower, terms, weight=4)

    score -= min(chunk.estimated_tokens // 256, 12)
    return (-score, chunk.estimated_tokens, path_text, chunk.line_start)


def rank_chunks(chunks: list[FileChunk], query: str | None) -> list[FileChunk]:
    terms = _query_terms(query)
    lowered = [
        (c.content.lower(), c.summary_text.lower() if c.summary_text else "")
        for c in chunks
    ]
    order = sorted(
        range(len(chunks)),
        key=lambda i: _chunk_sort_key(chunks[i], terms, lowered[i][0], lowered[i][1]),
    )
    return [chunks[i] for i in order]


def _rank_candidates_semantic(candidates: list[FileCandidate], query: str | None) -> list[FileCandidate]:
    if not query:
        return rank_candidates(candidates, query)
    import numpy as np

    from repo_ctx.embedder import build_candidate_text, cosine_similarity_scores, embed_texts

    texts = [build_candidate_text(c.relative_path.as_posix()) for c in candidates]
    query_emb = embed_texts([query])
    corpus_emb = embed_texts(texts)
    scores = cosine_similarity_scores(query_emb, corpus_emb).ravel()
    order = np.argsort(-scores)
    return [candidates[i] for i in order]


def rank_candidates_with_mode(
    candidates: list[FileCandidate],
    query: str | None,
    *,
    ranking_mode: RankingMode = DEFAULT_RANKING_MODE,
) -> list[FileCandidate]:
    validated_mode = validate_ranking_mode(ranking_mode)
    if validated_mode == "semantic":
        return _rank_candidates_semantic(candidates, query)
    return rank_candidates(candidates, query)


def rank_candidates_for_request(
    candidates: list[FileCandidate],
    request: RankingRequest,
) -> list[FileCandidate]:
    return rank_candidates_with_mode(candidates, request.query, ranking_mode=request.ranking_mode)


def _rank_chunks_semantic(chunks: list[FileChunk], query: str | None) -> list[FileChunk]:
    if not query:
        return rank_chunks(chunks, query)
    import numpy as np

    from repo_ctx.embedder import build_chunk_text, cosine_similarity_scores, embed_texts

    texts = [
        build_chunk_text(
            chunk.relative_path.as_posix(),
            chunk.content,
            symbol_name=chunk.symbol_name,
            summary_text=chunk.summary_text,
        )
        for chunk in chunks
    ]
    query_emb = embed_texts([query])
    corpus_emb = embed_texts(texts)
    scores = cosine_similarity_scores(query_emb, corpus_emb).ravel()
    order = np.argsort(-scores)
    return [chunks[i] for i in order]


def rank_chunks_with_mode(
    chunks: list[FileChunk],
    query: str | None,
    *,
    ranking_mode: RankingMode = DEFAULT_RANKING_MODE,
) -> list[FileChunk]:
    validated_mode = validate_ranking_mode(ranking_mode)
    if validated_mode == "semantic":
        return _rank_chunks_semantic(chunks, query)
    return rank_chunks(chunks, query)


def rank_chunks_for_request(
    chunks: list[FileChunk],
    request: RankingRequest,
) -> list[FileChunk]:
    return rank_chunks_with_mode(chunks, request.query, ranking_mode=request.ranking_mode)
