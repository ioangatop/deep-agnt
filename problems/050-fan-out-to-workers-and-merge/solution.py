import inspect


def orchestrate(llm, task, max_workers=4):
    """Split the task, run each piece, merge. Returns subtasks, answer, calls."""

    # 1. Plan
    prompt = inspect.cleandoc(f"""
        Split the task into up to {max_workers} independent subtasks.

        Task: {task}

        Return only a JSON list of strings.
    """)
    response = llm.ask(prompt)
    subtasks = _json_reply(response)

    if not isinstance(subtasks, list) or not subtasks:
        subtasks = [task]

    subtasks = subtasks[:max_workers]

    # 2. Work
    outputs = [
        llm.ask(f"Answer the following task: {subtask}")
        for subtask in subtasks
    ]

    # 3. Merge
    answer = llm.ask(inspect.cleandoc(f"""
        Original task: {task}

        Worker outputs:
        {json.dumps(outputs)}

        Combine the outputs into a single coherent answer.
    """))

    return {
        "subtasks": subtasks,
        "answer": answer,
        "calls": len(subtasks) + 2,
    }
