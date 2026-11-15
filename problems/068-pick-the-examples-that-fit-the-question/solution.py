import numpy as np


INDEX = None
INDEX_KEY = None


def pick_with_embeddings(
    question: str, pool: list[dict[str, str]], k: int = 2
) -> list[dict[str, str]]:
    """Select the k most similar examples using cached embeddings."""
    global INDEX, INDEX_KEY

    if not pool or k <= 0:
        return []

    key = tuple((x["ticket"], x["label"]) for x in pool)

    if INDEX is None or INDEX_KEY != key:
        texts = [x["ticket"] for x in pool]
        INDEX = np.asarray(embedder.embed(texts), dtype=float)
        INDEX /= np.maximum(np.linalg.norm(INDEX, axis=1, keepdims=True), 1e-12)
        INDEX_KEY = key

    query = np.asarray(embedder.embed([question])[0], dtype=float)
    query /= max(np.linalg.norm(query), 1e-12)

    scores = INDEX @ query
    indices = np.argsort(-scores, kind="stable")[:k]

    return [pool[i] for i in indices]


def pick_examples(
    question: str, pool: list[dict[str, str]], k: int = 2
) -> list[dict[str, str]]:
    """Select the most relevant few-shot examples."""
    return pick_with_embeddings(question, pool, k)


def few_shot_messages(question, examples):
    """Place the best example closest to the question."""
    messages = []

    for example in reversed(examples):
        messages.append({"role": "user", "content": example["ticket"]})
        messages.append({"role": "assistant", "content": example["label"]})

    messages.append({"role": "user", "content": question})
    return messages

