
"""
ingest.py — индексация музейных корпусов П6 и исходного корпуса П2.
"""

import hashlib
import html
import json
import re
import argparse
from collections import Counter
from pathlib import Path

import config


BASE_DIR = Path(__file__).parent
RAW_DIR = config.RAW_DIR
JSON_FILE = RAW_DIR / "masterpieces.json"

CORPUS_FILES = [
    RAW_DIR / "hermitage.md",
    RAW_DIR / "russian_museum.md",
    RAW_DIR / "historical_museum.md",
    RAW_DIR / "pushkin_museum.md",
    RAW_DIR / "east_museum.md",
]

CATEGORY_KEYWORDS = {
    "collection": [
        "инвентарный номер", "коллекционер",
        "происхождение", "год поступления",
        "поступление", "коллекция",
    ],
    "object": [
        "название", "тип", "страна",
        "описание", "аннотация", "размер",
    ],
    "period": [
        "период", "дата создания",
        "год создания", "эпоха", "династия", "век",
    ],
    "attribution": [
        "автор", "авторы", "материал",
        "техника", "место создания",
    ],
}


def value_to_text(value):
    """Преобразует вложенные значения JSON в текст."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, (int, float, bool)):
        return str(value)

    if isinstance(value, list):
        return "; ".join(
            text for item in value
            if (text := value_to_text(item))
        )

    if isinstance(value, dict):
        ru_value = value.get("ru")

        if isinstance(ru_value, str) and ru_value.strip():
            return ru_value.strip()

        return "; ".join(
            f"{key}: {text}"
            for key, item in value.items()
            if (text := value_to_text(item))
        )

    return str(value)


def ru_value(record, field):
    """Получает русское значение поля."""
    value = record.get(field, "")

    if isinstance(value, dict):
        return value_to_text(value.get("ru", ""))

    return value_to_text(value)


def read_json(path):
    """Читает masterpieces.json, сохраняя ID записей."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        if data and all(
            isinstance(value, dict)
            for value in data.values()
        ):
            return [
                (str(record_id), record)
                for record_id, record in data.items()
            ]

        raise ValueError(
            "Неизвестная структура masterpieces.json"
        )

    if isinstance(data, list):
        return [
            (str(index + 1), record)
            for index, record in enumerate(data)
            if isinstance(record, dict)
        ]

    raise ValueError(
        "Неизвестная структура masterpieces.json"
    )


def record_to_text(record_id, record):
    """Преобразует запись П2 в поисковый текст."""
    period_data = record.get("period", {})

    if isinstance(period_data, dict):
        period_name = ru_value(period_data, "name")
        period_text = ru_value(period_data, "text")
    else:
        period_name = ""
        period_text = ""

    if period_name and period_text:
        period = f"{period_name} — {period_text}"
    else:
        period = period_name or period_text

    fields = [
        ("ID объекта", record_id),
        ("Название", ru_value(record, "name")),
        ("Инвентарный номер", record.get("inv_num", "")),
        ("Тип", ru_value(record, "type")),
        ("Страна", ru_value(record, "country")),
        ("Период", period),
        ("Год создания", record.get("year", "")),
        ("Год поступления", record.get("get_year", "")),
        ("Место создания", ru_value(record, "producein")),
        ("Происхождение", ru_value(record, "from")),
        ("Материал", ru_value(record, "material")),
        ("Размер", ru_value(record, "size")),
        ("Авторы", value_to_text(record.get("authors"))),
        ("Коллекционеры", value_to_text(record.get("collectors"))),
        ("Описание", ru_value(record, "text")),
        ("Аннотация", ru_value(record, "annotation")),
    ]

    return "\n".join(
        f"{label}: {value_to_text(value)}"
        for label, value in fields
        if value_to_text(value)
    )


def clean_text(text):
    """Детерминированная очистка текста."""
    text = html.unescape(text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text, chunk_size, overlap):
    """Фиксированное чанкирование с перекрытием."""
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE должен быть больше 0")

    if overlap < 0:
        raise ValueError("CHUNK_OVERLAP не может быть отрицательным")

    if overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP должен быть меньше CHUNK_SIZE"
        )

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


def read_markdown(path):
    """Извлекает музейные объекты из Markdown."""
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^##\s+", text)

    records = []

    for section in sections[1:]:
        lines = section.strip().splitlines()

        if not lines:
            continue

        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()

        if not body:
            continue

        match = re.search(
            r"(?m)^-\s*ID(?:\s+записи)?:\s*(\S+)",
            body,
        )

        if not match:
            continue

        records.append({
            "record_id": match.group(1).strip(),
            "text": clean_text(f"{title}\n{body}"),
        })

    return records


def detect_category(text):
    """Определяет категорию фрагмента."""
    text_lower = text.lower()
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        scores[category] = sum(
            keyword in text_lower
            for keyword in keywords
        )

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "object"

    return best_category


def make_chunk_id(source, record_id, chunk_number, chunk):
    """Создаёт стабильный уникальный ID чанка."""
    raw = f"{source}:{record_id}:{chunk_number}:{chunk}"

    return hashlib.sha1(
        raw.encode("utf-8")
    ).hexdigest()


def ingest():
    """Индексирует пять Markdown-корпусов и masterpieces.json."""

    all_records = []

    # Индексация пяти Markdown-корпусов П6.
    for path in CORPUS_FILES:
        if not path.exists():
            raise FileNotFoundError(
                f"Файл корпуса не найден: {path}"
            )

        records = read_markdown(path)

        print(
            f"{path.name}: найдено объектов — {len(records)}"
        )

        if len(records) != 50:
            raise ValueError(
                f"В {path.name} ожидалось 50 объектов, "
                f"получено {len(records)}"
            )

        for record in records:
            all_records.append({
                "record_id": record["record_id"],
                "text": record["text"],
                "source": path.name,
            })

    # Индексация исходного корпуса П2.
    if not JSON_FILE.exists():
        raise FileNotFoundError(
            f"Файл не найден: {JSON_FILE}"
        )

    json_records = read_json(JSON_FILE)

    print(
        f"\nmasterpieces.json: найдено объектов — "
        f"{len(json_records)}"
    )

    for record_id, record in json_records:
        text = clean_text(
            record_to_text(record_id, record)
        )

        if not text:
            continue

        all_records.append({
            "record_id": record_id,
            "text": text,
            "source": JSON_FILE.name,
        })

    print(
        f"\nВсего объектов для индексации: "
        f"{len(all_records)}"
    )

    # Пересобираем общую коллекцию.
    config.reset_collection()
    collection = config.get_collection()

    all_ids = []
    all_documents = []
    all_metadatas = []

    for record in all_records:
        chunks = chunk_text(
            record["text"],
            config.CHUNK_SIZE,
            config.CHUNK_OVERLAP,
        )

        for chunk_number, chunk in enumerate(chunks):
            chunk_id = make_chunk_id(
                record["source"],
                record["record_id"],
                chunk_number,
                chunk,
            )

            all_ids.append(chunk_id)
            all_documents.append(chunk)

            all_metadatas.append({
                "source": record["source"],
                "record_id": record["record_id"],
                "page": 0,
                "category": detect_category(chunk),
            })

    # Добавляем чанки пакетами.
    batch_size = 500

    for start in range(0, len(all_ids), batch_size):
        end = start + batch_size

        collection.add(
            ids=all_ids[start:end],
            documents=all_documents[start:end],
            metadatas=all_metadatas[start:end],
        )

    print("\nИндекс успешно пересобран.")
    print(f"Объектов: {len(all_records)}")
    print(f"Проиндексировано чанков: {len(all_documents)}")
    print(f"Всего в ChromaDB: {collection.count()}")

    show_statistics(collection)


def show_statistics(collection):
    """Показывает распределение чанков по источникам."""
    result = collection.get(include=["metadatas"])

    sources = Counter(
        metadata.get("source", "unknown")
        for metadata in result["metadatas"]
    )

    print("\nРаспределение по источникам:")

    for source, count in sorted(sources.items()):
        print(f"  {source}: {count} чанков")


def evaluate_retrieval():
    """Механическая оценка hit-rate@5 по expected_sources."""
    gold_path = BASE_DIR / "gold_dataset.json"

    if not gold_path.exists():
        print(f"\nGold dataset не найден: {gold_path}")
        return

    with gold_path.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    collection = config.get_collection()

    if collection.count() == 0:
        print("\nКоллекция пуста.")
        return

    evaluated = 0
    hits_at_5 = 0
    hits_at_1 = 0
    skipped = []

    print(
        f"\n--- Retrieval evaluation: hit-rate@5 ---"
    )

    for case in cases:
        case_id = case.get("id", "unknown")

        if case.get("type") == "out_of_scope":
            continue

        question = case.get("question", "").strip()
        expected_sources = case.get("expected_sources", [])

        if not question or not expected_sources:
            skipped.append(case_id)
            print(f"[SKIP] {case_id}: нет вопроса или источника")
            continue

        result = collection.query(
            query_texts=[question],
            n_results=min(config.TOP_K, collection.count()),
        )

        metadatas = result.get("metadatas", [[]])[0]

        found_sources = [
            metadata.get("source")
            for metadata in metadatas
        ]

        hit_5 = any(
            source in expected_sources
            for source in found_sources[:5]
        )

        hit_1 = bool(
            found_sources
            and found_sources[0] in expected_sources
        )

        evaluated += 1
        hits_at_5 += int(hit_5)
        hits_at_1 += int(hit_1)

        print(
            f"[{'HIT' if hit_5 else 'MISS'}] "
            f"{case_id}: {question}"
        )

        print(f"    Найденные источники: {found_sources}")

    print(f"\nОценено вопросов: {evaluated}")

    if evaluated:
        print(
            f"hit-rate@5 = "
            f"{hits_at_5 / evaluated * 100:.1f}% "
            f"({hits_at_5}/{evaluated})"
        )

        print(
            f"hit-rate@1 = "
            f"{hits_at_1 / evaluated * 100:.1f}% "
            f"({hits_at_1}/{evaluated})"
        )
    else:
        print("Hit-rate не рассчитан: нет подходящих вопросов.")

    if skipped:
        print(f"Пропущенные вопросы: {skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval",
        action="store_true",
        help="Оценить существующую коллекцию без переиндексации",
    )

    args = parser.parse_args()

    if args.eval:
        evaluate_retrieval()
    else:
        ingest()
        evaluate_retrieval()
