import heapq


def build_index(docs):
    texts = [doc["text"] for doc in docs]
    embeddings = embedder.embed(texts)

    return {
        doc["id"]: embedding
        for doc, embedding in zip(docs, embeddings)
    }


def search(index, query, k=3):
    """The ids of the k articles nearest the query, nearest first."""
    query_embed = embedder.embed(query)

    scores = [
        (cosine(query_embed, doc_embed), doc_id)
        for doc_id, doc_embed in index.items()
    ]

    ranked = heapq.nsmallest(k, scores, key=lambda x: (-x[0], x[1]))
    return [doc_id for _, doc_id in ranked]
