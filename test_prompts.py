from contracts import Chunk, Message
from prompts import format_chunks, build_messages

c = Chunk(
    text="Портрет выполнен на деревянной основе.",
    source="masterpieces.json",
    page=0,
    category="живопись",
    score=0.912,
)

h = [
    Message(role="user", content="Что это за предмет?"),
    Message(role="assistant", content="Уточните название."),
]

print("=== FORMAT CHUNKS ===")
print(format_chunks([c]))

print("\n=== EMPTY CHUNKS ===")
print(format_chunks([]))

print("\n=== ROLES ===")
for role in ("analyst", "verifier", "clarifier"):
    messages = build_messages(
        role,
        "Из чего изготовлен портрет?",
        [c],
        h,
    )
    print(
        role,
        "| messages:", len(messages),
        "| system:", messages[0]["role"],
        "| last:", messages[-1]["role"],
    )

print("\n=== INVALID ROLE ===")
try:
    build_messages("unknown", "Вопрос", [], [])
except ValueError as error:
    print(type(error).__name__, error)