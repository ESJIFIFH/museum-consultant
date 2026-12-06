import json
from pathlib import Path

SOURCE = Path("data/raw/data_1.jsonl")
OUTPUT = Path("data/raw")

MUSEUMS = {
    "hermitage.md": 'Федеральное государственное бюджетное учреждение культуры "Государственный Эрмитаж"',
    "russian_museum.md": 'Федеральное государственное бюджетное учреждение культуры "Государственный Русский музей"',
    "historical_museum.md": 'Федеральное государственное бюджетное учреждение культуры "Государственный исторический музей"',
    "pushkin_museum.md": 'Государственное бюджетное учреждение культуры города Москвы "Государственный музей А.С. Пушкина"',
    "east_museum.md": 'Федеральное государственное бюджетное учреждение культуры "Государственный музей искусства народов Востока"',
}


def format_object(x: dict) -> str:
    museum = x.get("museum", {}).get("name", "")
    typology = x.get("typology", {}).get("name", "")
    authors = ", ".join(x.get("authors", []))
    technologies = ", ".join(x.get("technologies", []))

    start = x.get("startDate", "")[:10]
    finish = x.get("finishDate", "")[:10]
    source_url = f"https://goskatalog.ru/muzfo-rest/rest/exhibits/{x.get('id', '')}"

    return f"""## {x.get("name", "Без названия")}

- ID: {x.get("id", "")}
- Источник: {source_url}
- Музей: {museum}
- Типология: {typology}
- Автор: {authors}
- Место создания: {x.get("productionPlace", "")}
- Период: {x.get("periodStr", "")}
- Датировка: {start} — {finish}
- Техника: {technologies}
- Размер: {x.get("dimStr", "")}
- Инвентарный номер: {x.get("invNumber", "")}
- Номер ГИК: {x.get("gikNumber", "")}
- Поступление: {x.get("obtainingSource", "")}

"""


def main():
    records = {filename: [] for filename in MUSEUMS}

    with SOURCE.open("r", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)

            museum = x.get("museum", {}).get("name")

            for filename, target in MUSEUMS.items():
                if museum == target and len(records[filename]) < 50:
                    records[filename].append(x)

            if all(len(items) >= 50 for items in records.values()):
                break

    for filename, items in records.items():
        path = OUTPUT / filename

        with path.open("w", encoding="utf-8") as f:
            f.write(f"# Корпус: {MUSEUMS[filename]}\n\n")
            f.write(f"Количество объектов: {len(items)}\n\n")

            for item in items:
                f.write(format_object(item))

        print(f"{filename}: {len(items)} объектов")


if __name__ == "__main__":
    main()