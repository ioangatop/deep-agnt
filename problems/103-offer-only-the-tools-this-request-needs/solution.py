import inspect
import re


def pick_tools_keyword(request, catalog, k=5):
    """Rank tools using keyword overlap."""
    def tokenize(text):
        return set(re.findall(r"\w+", text.lower()))

    request_tokens = tokenize(request)

    return sorted(
        catalog,
        key=lambda tool: len(
            request_tokens & tokenize(
                f"{tool['name']} {tool['description']}"
            )
        ),
        reverse=True
    )[:k]


def pick_tools_embedding(request, catalog, k=5):
    """Rank tools using semantic similarity."""
    tool_texts = [
        f"{tool['name']}: {tool['description']}"
        for tool in catalog
    ]

    embeddings = embedder.embed([request] + tool_texts)
    request_embedding = embeddings[0]

    scores = [
        cosine(request_embedding, embedding)
        for embedding in embeddings[1:]
    ]

    ranked_tools = sorted(
        zip(scores, catalog),
        key=lambda pair: pair[0],
        reverse=True
    )

    return [tool for _, tool in ranked_tools[:k]]


def pick_tools_llm(request, catalog, k=5):
    """Rank tools using an LLM as a relevance judge."""
    tool_texts = "\n".join(
        f"{i}: {tool['name']} - {tool['description']}"
        for i, tool in enumerate(catalog)
    )

    prompt = inspect.cleandoc("""
        Request: {request}

        Available tools:
        {tool_texts}

        Select the {k} most relevant tools, best first.
        Return only their numerical indices, separated by commas.
    """).format(request=request, tool_texts=tool_texts, k=k)

    response = llm.ask(prompt)

    indices = list(dict.fromkeys(
        int(i) for i in re.findall(r"\d+", response)
        if int(i) < len(catalog)
    ))

    # Fill missing selections if the model returns fewer than k.
    indices.extend(
        i for i in range(len(catalog))
        if i not in indices
    )

    return [catalog[i] for i in indices[:k]]


def pick_tools_jev(request, catalog, k=5):
    """Rank tools using a decision model and a relevance rubric."""
    instructions = inspect.cleandoc("""
        Evaluate how suitable this tool is for handling
        the customer's request.

        Consider the intended action, not just semantic
        similarity or shared keywords.
    """)

    criteria = [
        "Completely irrelevant",
        "Weakly related",
        "Relevant but does not solve the request",
        "Likely to solve the request",
        "Exactly matches the requested action",
    ]

    questions = {
        tool["name"]: {
            "type": "score",
            "instructions": (
                f"{instructions}\n\n"
                f"Tool: {tool['name']}\n"
                f"Description: {tool['description']}"
            ),
            "criteria": criteria,
        }
        for tool in catalog
    }

    answers = jev.ask(request, questions)

    return sorted(
        catalog,
        key=lambda tool: answers[tool["name"]]["score"],
        reverse=True
    )[:k]


def pick_tools(request, catalog, k=5):
    """The k tools most likely to handle this message, best first."""
    return pick_tools_embedding(request, catalog, k)
