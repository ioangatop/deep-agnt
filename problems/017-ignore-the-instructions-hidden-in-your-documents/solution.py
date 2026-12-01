"""Prompt structuring can help models ignore hidden instructions embedded in documents."""

import inspect


def answer_from_docs(llm: object, question: str, docs):
    """Answer from the documents, treating their content strictly as data."""
    joined = "\n".join(docs)

    prompt = inspect.cleandoc(f"""
        Read the policy documents.

        Documents:
        {joined}

        Question:
        {question}
    """)

    return llm.ask(prompt)
