import inspect

def standalone_query(llm, history, message):
    """The latest message, rewritten so it can be searched for on its own."""
    if not history:
        return message

    prompt = inspect.cleandoc(f"""
        Rewrite the latest message into a standalone search query.

        Rules:
        - Resolve references using the history and product catalogue.
        - Preserve the user's original intent.
        - If the subject changes, ignore previous context.
        - Never invent product names.
        - Return only the query, in at most 25 words.

        Examples:

        History: Does Aero Pro come in white? No.
        Message: And the other model?
        Query: What colours does the Aero Lite come in?

        History: Does Aero Pro come in white? No.
        Message: What is your return policy?
        Query: What is your return policy?

        <products>
        {PRODUCTS}
        </products>

        <history>
        {history}
        </history>

        <message>
        {message}
        </message>

        Query:
    """)

    response = llm.ask(prompt, max_tokens=80)
    query = response.strip().splitlines()[0]
    query = query.removeprefix("Query:").strip("\"'` ")

    return " ".join(query.split()[:25])
