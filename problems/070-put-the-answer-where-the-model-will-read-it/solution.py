def build_prompt(question, docs, k=3):
    """The instruction, the k most relevant documents (most relevant last), then the question."""
    texts = [question] + [doc["text"] for doc in docs]
    embeddings = embedder.embed(texts)

    question_embedding = embeddings[0]
    doc_embeddings = embeddings[1:]

    scores = [
        cosine(question_embedding, embedding)
        for embedding in doc_embeddings
    ]

    ranked_indices = sorted(
        range(len(docs)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    parts = [INSTRUCTION]

    for i in reversed(ranked_indices):
        doc = docs[i]
        parts.append(f'<doc id="{doc["id"]}">{doc["text"]}</doc>')

    parts.append(f"Question: {question}")

    return "\n\n".join(parts)
