
import hashlib
import re
from collections import Counter
from pathlib import Path

import config


BASE_DIR = Path(__file__).parent
RAW_DIR = config.RAW_DIR

CORPUS_FILES = [
    "hermitage.md",
    "russian_museum.md",
    "historical_museum.md",
    "pushkin_museum.md",
    "east_museum.md",
]

CATEGORY_KEYWORDS = {
    "collection": [
        "инвентарный номер", "коллекционер",
        "происхождение", "поступление",
    ],
    "object": [
        "название", "типология", "музей",
        "описание", "размер",
    ],
    "period": [
        "период", "датировка", "дата создания",
    ],
    "attribution": [
        "автор", "техника", "место создания",
    ],
}


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text, chunk_size, overlap):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Некорректные CHUNK_SIZE или CHUNK_OVERLAP")

    if not text:
        return []

    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break

    return chunks


def detect_category(text):
    low = text.lower()
    scores = {
        category: sum(word in low for word in keywords)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }

    best = max(scores, key=scores.get)
    return best if scores[best] else "object"


def make_chunk_id(source, record_id, number, text):
    raw = f"{source}:{record_id}:{number}:{text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def read_markdown(path):
    """Извлекает отдельные музейные объекты из Markdown-файла."""

    content = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## ", content)

    records = []

    for section in sections[1:]:
        text = clean_text(section)

        if not text:
            continue

        match = re.search(r"\bID:\s*(\S+)", text)
        if not match:
            raise ValueError(
                f"У объекта нет ID в файле {path.name}"
            )

        record_id = match.group(1)
        records.append((record_id, text))

    return records


def ingest():
    """Пересобирает ChromaDB из нового корпуса пяти музеев."""

    all_records = []

    for filename in CORPUS_FILES:
        path = RAW_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Не найден новый корпус: {path}"
            )

        records = read_markdown(path)

        print(f"{filename}: найдено объектов — {len(records)}")

        if len(records) != 50:
            raise ValueError(
                f"Ожидалось 50 объектов в {filename}, "
                f"найдено {len(records)}. Индекс не изменён."
            )

        all_records.extend((filename, rid, text) for rid, text in records)

    print(f"\nВсего объектов для индексации: {len(all_records)}")

    # Сбрасываем старую коллекцию только после проверки всех файлов.
    collection = config.reset_collection()

    ids = []
    documents = []
    metadatas = []

    for source, record_id, text in all_records:
        chunks = chunk_text(
            text,
            config.CHUNK_SIZE,
            config.CHUNK_OVERLAP,
        )

        for number, chunk in enumerate(chunks):
            ids.append(make_chunk_id(source, record_id, number, chunk))
            documents.append(chunk)

            metadatas.append({
                "source": source,
                "page": 0,
                "category": detect_category(chunk),
                "record_id": record_id,
            })

    if documents:
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

    print("\nИндекс успешно пересобран.")
    print(f"Объектов: {len(all_records)}")
    print(f"Проиндексировано чанков: {len(documents)}")
    print(f"Всего в ChromaDB: {collection.count()}")

    sources = Counter(
        metadata["source"] for metadata in metadatas
    )

    print("\nРаспределение по источникам:")
    for source, count in sorted(sources.items()):
        print(f"  {source}: {count} чанков")


if __name__ == "__main__":
    ingest()
