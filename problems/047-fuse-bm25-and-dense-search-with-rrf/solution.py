from collections import defaultdict


def rrf(rankings: list[list[str]], k=60):
    """Fuse ranked lists of ids. Highest fused score first; ties by id."""
    # k controls how much we care about ranking position versus
    # agreement between search methods:
    #   Small k: Being ranked first matters significantly more than being ranked lower.
    #   Large k: Ranking positions become less important. Appearing in multiple rankings matters more.
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (k + rank)

    return sorted(scores, key=lambda d: (-scores[d], d))


def hybrid_search(query, docs, k=3):
    """BM25 + dense, fused with RRF. Returns the top k documents."""
    keyword_ranking = bm25_rank(query, docs)
    semantic_ranking = dense_rank(query, docs)
    ranking = rrf([keyword_ranking, semantic_ranking])
    return [docs[i] for i in ranking[:k]]
