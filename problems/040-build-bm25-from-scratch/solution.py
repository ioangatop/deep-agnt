import heapq
import math
import re


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(query, docs, k1=1.5, b=0.75):
    query = tokenize(query)
    docs = [tokenize(doc) for doc in docs]

    n_docs = len(docs)
    if not n_docs:
        return []

    avgdl = sum(map(len, docs)) / n_docs
    if not avgdl:
        return [0.0] * n_docs

    scores = []

    for doc in docs:
        score = 0.0
        length_ratio = len(doc) / avgdl
        length_norm = 1 - b + b * length_ratio

        for term in query:
            tf = doc.count(term)
            if tf == 0:
                continue

            # rare words will have more weight
            df = sum(term in d for d in docs)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

            # lower the score of lengthy saturated docs
            saturated_tf = tf * (k1 + 1) / (tf + k1 * length_norm)

            score += saturated_tf * idf

        scores.append(score)

    return scores


def bm25_top(query, docs, k=3):
    scores = bm25_scores(query, docs)
    candidates = [
        (score, doc)
        for score, doc in zip(scores, docs)
        if score > 0
    ]

    ranked = heapq.nlargest(k, candidates, key=lambda x: x[0])
    return [doc for _, doc in ranked]
