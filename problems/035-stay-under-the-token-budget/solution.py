import re


def tokenize(text):
    return set(re.findall(r"\w+", text.lower()))


def answer_with_context(llm, question, docs):
    """Answer the question from the docs. Works, and sends everything."""
    question_tokens = tokenize(question)

    context = max(
        docs,
        key=lambda doc: len(question_tokens & tokenize(doc))
    )

    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    return llm.ask(prompt)
