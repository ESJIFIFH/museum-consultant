
"""
finops.py — измерение токенов, времени и оценка TCO (П8).

Для Ollama используются реальные prompt_eval_count, eval_count
и total_duration из ответа локального сервера.

Сценарий преподавателя: 500 диалогов в сутки, 8 реплик в диалоге.
"""

import json
import sys
from dataclasses import asdict, dataclass

import config
from orchestrator import Orchestrator


BASELINE = config.DATA_DIR / "finops_baseline.json"

# Эталонный диалог. Не менять между замерами «до» и «после».
REFERENCE_DIALOG = [
    "Из какого материала изготовлен «Портрет юноши в золотом венке»?",
    "А в какой стране был создан этот портрет?",
    "Какой материал указан для «Статуи царя Аменемхета III»?",
]

# Сценарий нагрузки преподавателя.
DIALOGS_PER_DAY = 500
TURNS_PER_DIALOG = 8


@dataclass
class Measurement:
    """Результат одного замера."""
    label: str
    turns: int
    prompt_tokens: int
    completion_tokens: int
    generation_seconds: float
    token_count_method: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def token_cost(self) -> float:
        """Стоимость токенов в рублях. Для локального Ollama тарифы нулевые."""
        return (
            self.prompt_tokens / 1_000_000 * config.PRICE_INPUT_PER_1M
            + self.completion_tokens / 1_000_000 * config.PRICE_OUTPUT_PER_1M
        )


def save_baseline(measurement: Measurement) -> None:
    """Сохранить базовый замер."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(
        json.dumps(asdict(measurement), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_baseline() -> Measurement | None:
    """Загрузить базовый замер."""
    if not BASELINE.exists():
        return None

    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    return Measurement(**data)


def measure_dialog(
    label: str,
    questions: list[str] | None = None,
) -> Measurement:
    """Выполнить эталонный диалог и собрать реальные показатели Ollama."""
    questions = questions or REFERENCE_DIALOG

    orchestrator = Orchestrator()
    session_id = f"finops:{label}"

    try:
        for question in questions:
            orchestrator.handle(session_id, question)

        usage = orchestrator.usage

        prompt_tokens = sum(
            int(item.get("prompt_tokens") or 0)
            for item in usage
        )
        completion_tokens = sum(
            int(item.get("completion_tokens") or 0)
            for item in usage
        )

        generation_seconds = sum(
            float(item.get("total_duration_ns") or 0) / 1_000_000_000
            for item in usage
        )

        methods = sorted({
            item.get("token_count_method", "unknown")
            for item in usage
        })

        return Measurement(
            label=label,
            turns=len(usage),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            generation_seconds=generation_seconds,
            token_count_method=", ".join(methods) if methods else "unknown",
        )

    finally:
        orchestrator.reset(session_id)
        orchestrator.close()


def estimate_tco(
    measurement: Measurement,
    dialogs_per_day: int,
    turns_per_dialog: int,
) -> dict:
    """
    Рассчитать прогноз на один диалог, сутки, 30 дней и 365 дней.

    Средний расход одной измеренной реплики умножается на число реплик
    в расчётном диалоге. Входные и выходные токены считаются раздельно.

    Для локальной модели дополнительно оцениваются время генерации
    и энергопотребление, если в config.py заданы соответствующие параметры.
    """
    if measurement.turns <= 0:
        raise ValueError("В замере нет выполненных реплик.")

    if dialogs_per_day < 0 or turns_per_dialog < 0:
        raise ValueError("Количество диалогов и реплик не может быть отрицательным.")

    average_input = measurement.prompt_tokens / measurement.turns
    average_output = measurement.completion_tokens / measurement.turns
    average_generation_seconds = (
        measurement.generation_seconds / measurement.turns
    )

    input_per_dialog = average_input * turns_per_dialog
    output_per_dialog = average_output * turns_per_dialog
    generation_seconds_per_dialog = (
        average_generation_seconds * turns_per_dialog
    )

    input_cost_per_dialog = (
        input_per_dialog / 1_000_000 * config.PRICE_INPUT_PER_1M
    )
    output_cost_per_dialog = (
        output_per_dialog / 1_000_000 * config.PRICE_OUTPUT_PER_1M
    )
    token_cost_per_dialog = input_cost_per_dialog + output_cost_per_dialog

    def periods(value: float) -> dict:
        per_day = value * dialogs_per_day
        return {
            "per_dialog": value,
            "per_day": per_day,
            "per_month": per_day * 30,
            "per_year": per_day * 365,
        }

    result = {
        "input_tokens": periods(input_per_dialog),
        "output_tokens": periods(output_per_dialog),
        "generation_seconds": periods(generation_seconds_per_dialog),
        "input_token_cost": periods(input_cost_per_dialog),
        "output_token_cost": periods(output_cost_per_dialog),
        "per_dialog": token_cost_per_dialog,
        "per_day": token_cost_per_dialog * dialogs_per_day,
        "per_month": token_cost_per_dialog * dialogs_per_day * 30,
        "per_year": token_cost_per_dialog * dialogs_per_day * 365,
    }

    # Не подставляем выдуманную мощность компьютера или тариф электричества.
    power_watts = getattr(config, "LOCAL_POWER_WATTS", None)
    electricity_price = getattr(config, "ELECTRICITY_PRICE_PER_KWH", None)

    if power_watts is not None and power_watts > 0:
        energy_per_dialog = (
            power_watts * generation_seconds_per_dialog / 3_600_000
        )
        result["energy_kwh"] = periods(energy_per_dialog)

        if electricity_price is not None and electricity_price >= 0:
            result["electricity_cost"] = periods(
                energy_per_dialog * electricity_price
            )
        else:
            result["electricity_cost"] = None
    else:
        result["energy_kwh"] = None
        result["electricity_cost"] = None

    return result


def percent_change(old: float, new: float) -> str:
    """Изменение показателя в процентах."""
    if old == 0:
        return "—"
    return f"{(new - old) / old * 100:+.1f}%"


def print_comparison(
    before: Measurement,
    after: Measurement,
    dialogs_per_day: int,
    turns_per_dialog: int,
) -> None:
    """Напечатать сравнение замеров и прогноз TCO."""
    old_tco = estimate_tco(before, dialogs_per_day, turns_per_dialog)
    new_tco = estimate_tco(after, dialogs_per_day, turns_per_dialog)

    print("\n" + "=" * 76)
    print("СРАВНЕНИЕ FINOPS: ДО И ПОСЛЕ ОПТИМИЗАЦИИ")
    print("=" * 76)

    print(
        f"Сценарий: {dialogs_per_day} диалогов/сутки, "
        f"{turns_per_dialog} реплик/диалог"
    )
    print(f"Эталонных вопросов в каждом замере: {len(REFERENCE_DIALOG)}")
    print(f"Метод подсчёта до: {before.token_count_method}")
    print(f"Метод подсчёта после: {after.token_count_method}")

    print(
        f"\n{'Показатель':<27}{'До':>15}{'После':>15}{'Изменение':>15}"
    )
    print("-" * 72)

    rows = [
        ("Реплик", before.turns, after.turns),
        ("Входные токены", before.prompt_tokens, after.prompt_tokens),
        ("Выходные токены", before.completion_tokens, after.completion_tokens),
        ("Всего токенов", before.total_tokens, after.total_tokens),
        (
            "Генерация, сек",
            before.generation_seconds,
            after.generation_seconds,
        ),
    ]

    for name, old, new in rows:
        print(
            f"{name:<27}{old:>15,.2f}{new:>15,.2f}"
            f"{percent_change(old, new):>15}"
        )

    print("\nПРОГНОЗ НА ОДИН ДИАЛОГ")
    print(
        f"Входные токены: "
        f"{old_tco['input_tokens']['per_dialog']:,.1f} → "
        f"{new_tco['input_tokens']['per_dialog']:,.1f}"
    )
    print(
        f"Выходные токены: "
        f"{old_tco['output_tokens']['per_dialog']:,.1f} → "
        f"{new_tco['output_tokens']['per_dialog']:,.1f}"
    )
    print(
        f"Время генерации: "
        f"{old_tco['generation_seconds']['per_dialog']:.2f} → "
        f"{new_tco['generation_seconds']['per_dialog']:.2f} сек"
    )

    print("\nСТОИМОСТЬ ТОКЕНОВ")
    print(
        f"Тариф входа: {config.PRICE_INPUT_PER_1M} руб. / 1 млн токенов"
    )
    print(
        f"Тариф выхода: {config.PRICE_OUTPUT_PER_1M} руб. / 1 млн токенов"
    )

    for key, title in [
        ("per_dialog", "Один диалог"),
        ("per_day", "Сутки"),
        ("per_month", "30 дней"),
        ("per_year", "365 дней"),
    ]:
        print(
            f"{title:<27}"
            f"{old_tco[key]:>15,.4f}"
            f"{new_tco[key]:>15,.4f}"
            f"{percent_change(old_tco[key], new_tco[key]):>15}"
        )

    print("\nЭНЕРГОПОТРЕБЛЕНИЕ")
    if old_tco["energy_kwh"] is None:
        print(
            "Не рассчитано: в config.py не задана фактическая "
            "или оценочная мощность системы."
        )
    else:
        for key, title in [
            ("per_dialog", "кВт·ч на диалог"),
            ("per_day", "кВт·ч в сутки"),
            ("per_month", "кВт·ч за 30 дней"),
            ("per_year", "кВт·ч за 365 дней"),
        ]:
            old = old_tco["energy_kwh"][key]
            new = new_tco["energy_kwh"][key]
            print(
                f"{title:<27}{old:>15,.6f}{new:>15,.6f}"
                f"{percent_change(old, new):>15}"
            )

    if old_tco["electricity_cost"] is None:
        print("Денежная стоимость электричества не рассчитана: тариф неизвестен.")

    print("\nДопущение: средний расход трёх измеренных реплик")
    print("экстраполируется на восемь реплик каждого расчётного диалога.")
    print("Фактический расход входных токенов зависит от длины истории.")
    print("=" * 76)


if __name__ == "__main__":
    if "--reset" in sys.argv:
        BASELINE.unlink(missing_ok=True)
        print("Базовый замер удалён. Следующий запуск выполнит замер «до».")
        raise SystemExit(0)

    baseline = load_baseline()

    if baseline is None:
        print("Выполняется базовый замер «до»...")
        measurement = measure_dialog("до")
        save_baseline(measurement)

        print("\nБазовый замер сохранён.")
        print(f"Реплик: {measurement.turns}")
        print(f"Входные токены: {measurement.prompt_tokens:,}")
        print(f"Выходные токены: {measurement.completion_tokens:,}")
        print(f"Всего токенов: {measurement.total_tokens:,}")
        print(f"Время генерации: {measurement.generation_seconds:.2f} сек")
        print(f"Метод подсчёта: {measurement.token_count_method}")
        print(f"Файл: {BASELINE}")

        print(
            "\nТеперь выполните оптимизацию MEMORY_WINDOW "
            "и запустите finops.py повторно."
        )

    else:
        print("Выполняется замер «после»...")
        after = measure_dialog("после")
        print_comparison(
            baseline,
            after,
            DIALOGS_PER_DAY,
            TURNS_PER_DIALOG,
        )

        print("\nЧтобы повторить эксперимент с нуля:")
        print("py -3.11 finops.py --reset")
