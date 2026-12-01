import json


def rerank(question, passages, k=3):
    if not passages or k <= 0:
        return []

    prompt = f"""
    Rank the passages by how well they answer the question.

    Prioritize:
    - Direct answers and factual information.
    - Information that resolves the question.
    - Relevant supporting details.

    Penalize passages that merely repeat the question
    or discuss the same topic without answering it.

    Question: {question}

    Passages:
    {json.dumps(passages)}

    Return only a JSON list of passage IDs,
    ordered from most to least useful.
    """

    response = llm.ask(prompt)
    ranking = json.loads(response.strip().strip("`").removeprefix("json").strip())

    return ranking[:k]
