def build_messages(
    role: str,
    question: str,
    chunks: list[Chunk],
    history: list[Message],
) -> list[dict]:
    """Собрать список сообщений для LLM."""

    if role not in SYSTEM_PROMPTS:
        raise ValueError(f"Неизвестная роль: {role}")

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPTS[role],
        }
    ]

    for item in history:
        messages.append(
            {
                "role": item.role,
                "content": item.content,
            }
        )

    context = format_chunks(chunks)

    user_content = (
        f"Фрагменты базы знаний:\n{context}\n\n"
        f"Вопрос пользователя:\n{question}"
    )

    messages.append(
        {
            "role": "user",
            "content": user_content,
        }
    )

    return messages