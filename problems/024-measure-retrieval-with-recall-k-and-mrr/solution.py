def recall_at_k(retrieved, relevant, k):
    """Fraction of relevant documents appearing in the top k."""
    if not relevant:
        return 0.0

    hits = set(retrieved[:k]) & set(relevant)
    return len(hits) / len(relevant)


def mrr(runs):
    """Mean reciprocal rank over (retrieved, relevant) pairs."""
    if not runs:
        return 0.0

    score = 0.0
    for retrieved, relevant in runs:
        for rank_id, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                score += 1 / rank_id
                break

    return score / len(runs)
