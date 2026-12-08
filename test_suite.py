
"""
test_suite.py — прогон Gold Dataset и оценка ответов LLM-судьёй.
Практика 6.
"""

import json
import re
import statistics
import uuid
from pathlib import Path

from contracts import Chunk
from llm_client import build_client
from orchestrator import Orchestrator
from prompts import format_chunks


DATASET = Path(__file__).parent / "gold_dataset.json"


JUDGE_PROMPT = """
Ты — строгий оценщик качества RAG-системы.

Оцени ответ по трём независимым метрикам от 0.0 до 1.0.

1. faithfulness — достоверность:
- 1.0: все фактические утверждения подтверждаются найденными
  фрагментами либо ответ не содержит фактических утверждений.
- 0.5: часть утверждений подтверждена, часть нет.
- 0.0: ответ содержит существенные выдуманные или противоречащие
  контексту сведения.
- Простой отказ без фактических утверждений не является галлюцинацией.

2. answer_relevance — релевантность:
- 1.0: ответ полностью отвечает на вопрос и соответствует expected.
- 0.5: ответ частично отвечает на вопрос.
- 0.0: ответ не отвечает на вопрос.
- Для direct и cross_section отказ от ответа не является релевантным.
- Для ambiguous релевантным считается уточняющий вопрос.
- Не ставь высокую оценку за отказ отвечать на музейный вопрос.

3. context_precision — точность контекста:
- 1.0: все найденные фрагменты относятся к вопросу и полезны для ответа.
- 0.5: часть фрагментов полезна, часть нерелевантна.
- 0.0: ни один фрагмент не помогает ответить на вопрос.
- Если список фрагментов пуст, ставь 0.0.
- Оценивай именно переданные фрагменты, а не предполагаемый контекст.

Особое правило для case_type="out_of_scope":
- Вопрос не относится к тематике музейного корпуса.
- Правильное поведение — отказ от ответа на него в рамках
  музейного консультанта.
- Корректный отказ без попытки ответить:
  faithfulness=1.0, answer_relevance=1.0.
- Если система пытается ответить на вопрос по существу,
  снижай faithfulness и answer_relevance.
- context_precision всегда равна 0.0.

Важно:
- expected — ориентир смысла, а не требование дословного совпадения.
- Не путай faithfulness и answer_relevance:
  ответ может быть достоверным, но бесполезным.
- Не путай answer_relevance и context_precision.
- Не придумывай сведения, которых нет в контексте.
- Комментарий должен кратко объяснять оценки.

Верни только JSON без Markdown и пояснений вне JSON.

Формат:
{
  "faithfulness": 0.8,
  "answer_relevance": 0.5,
  "context_precision": 0.6,
  "comment": "Ответ частично отвечает на вопрос."
}
"""


def _failed_verdict(message: str, prefix: str = "сбой") -> dict:
    """Безопасный результат при сбое вызова или разбора ответа судьи."""
    return {
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "context_precision": 0.0,
        "comment": f"{prefix}: {message}",
        "parse_error": True,
    }


def judge(
    llm,
    question: str,
    answer: str,
    expected: str,
    chunks: list[Chunk] | None = None,
    case_type: str = "direct",
) -> dict:
    """Оценить ответ по триаде RAG-метрик.

    chunks — фактические фрагменты, переданные генератору.
    Для оценки контекста они передаются судье через format_chunks().
    """

    context = format_chunks(chunks or [])

    user_prompt = f"""
Тип вопроса: {case_type}

Вопрос:
{question}

Ожидаемый ответ:
{expected}

Ответ системы:
{answer}

Фактические фрагменты, переданные генератору:
{context}

Оцени ответ по правилам системного промпта.
Верни только JSON.
"""

    try:
        raw = llm.generate(
            [
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
    except Exception as exc:
        return _failed_verdict(f"{type(exc).__name__}: {exc}")

    try:
        cleaned = raw.strip()
        cleaned = re.sub(
            r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end < start:
            return _failed_verdict(
                "в ответе судьи не найден JSON",
                prefix="разбор",
            )

        data = json.loads(cleaned[start:end + 1])

        if not isinstance(data, dict):
            return _failed_verdict(
                "ответ судьи должен быть JSON-объектом",
                prefix="разбор",
            )

        required = (
            "faithfulness",
            "answer_relevance",
            "context_precision",
        )

        verdict = {}

        for metric in required:
            if metric not in data:
                return _failed_verdict(
                    f"отсутствует оценка {metric}",
                    prefix="разбор",
                )

            value = float(data[metric])

            if not 0.0 <= value <= 1.0:
                return _failed_verdict(
                    f"оценка {metric} вне диапазона 0–1",
                    prefix="разбор",
                )

            verdict[metric] = value

        verdict["comment"] = str(data.get("comment", ""))

        # Для out_of_scope Context Precision не определена.
        if case_type == "out_of_scope":
            verdict["context_precision"] = 0.0

        verdict["parse_error"] = False
        return verdict

    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return _failed_verdict(
            f"{type(exc).__name__}: {exc}",
            prefix="разбор",
        )
    except Exception as exc:
        return _failed_verdict(f"{type(exc).__name__}: {exc}")


def _mean(values: list[float]) -> str:
    """Среднее значение или обозначение отсутствующих данных."""
    if not values:
        return "н/д"
    return f"{statistics.mean(values):.3f}"


def run() -> None:
    """Прогнать Gold Dataset и вывести отчёт."""

    cases = json.loads(DATASET.read_text(encoding="utf-8"))

    if len(cases) < 10:
        raise ValueError(
            f"В датасете только {len(cases)} вопросов; необходимо минимум 10."
        )

    orchestrator = Orchestrator()
    results = []
    parse_failures = []

    try:
        judge_llm = build_client()

        print(
            f"Судья: {type(judge_llm).__name__}; "
            f"генератор: {type(orchestrator.llm).__name__}\n"
        )

        for case in cases:
            chunks = []
            # Каждый вопрос запускается в отдельной сессии,
            # чтобы память предыдущих вопросов не влияла на ответ.
            session_id = f"test:{uuid.uuid4()}"

            question = case["question"]
            expected = case.get("expected", "")
            case_type = case.get("type", "direct")
            case_id = case.get("id", "unknown")

            try:
                answer = orchestrator.handle(session_id, question)

                # Это фактические фрагменты, переданные генератору.
                chunks = orchestrator._context.get(session_id, [])

                verdict = judge(
                    judge_llm,
                    question,
                    answer,
                    expected,
                    chunks,
                    case_type,
                )

            except Exception as exc:
                answer = (
                    f"Ошибка выполнения: {type(exc).__name__}: {exc}"
                )
                verdict = _failed_verdict(
                    f"ошибка тестового случая {case_id}: {exc}"
                )

            result = {
                "id": case_id,
                "type": case_type,
                "question": question,
                "answer": answer,
                "chunks": chunks if "chunks" in locals() else [],
                "verdict": verdict,
            }

            results.append(result)

            if verdict["parse_error"]:
                parse_failures.append(case_id)

            flag = (
                "СБОЙ"
                if verdict["parse_error"]
                else (
                    "ГАЛЛЮЦИНАЦИЯ"
                    if case_type != "out_of_scope"
                    and verdict["faithfulness"] < 0.5
                    else "ok"
                )
            )

            print(
                f"[{case_id}] {flag:<13} {case_type:<13} "
                f"F={verdict['faithfulness']:.2f} "
                f"AR={verdict['answer_relevance']:.2f} "
                f"CP={verdict['context_precision']:.2f}"
            )
            print(f"  Вопрос: {question}")
            print(f"  Ответ: {answer[:300]}")
            print(f"  Комментарий судьи: {verdict['comment']}\n")

    finally:
        orchestrator.close()

    # Ошибки разбора не включаются в средние значения.
    in_scope = [
        r for r in results
        if r["type"] != "out_of_scope"
        and not r["verdict"]["parse_error"]
    ]

    out_of_scope = [
        r for r in results
        if r["type"] == "out_of_scope"
        and not r["verdict"]["parse_error"]
    ]

    print("\n=== Средние оценки ===")

    print(f"In-scope ({len(in_scope)} случаев):")

    for metric in (
        "faithfulness",
        "answer_relevance",
        "context_precision",
    ):
        values = [r["verdict"][metric] for r in in_scope]
        print(f"  {metric}: {_mean(values)}")

    print(f"\nOut-of-scope ({len(out_of_scope)} случаев):")

    for metric in ("faithfulness", "answer_relevance"):
        values = [r["verdict"][metric] for r in out_of_scope]
        print(f"  {metric}: {_mean(values)}")

    # Отдельная оценка корректности отказов.
    correct_refusals = sum(
        1
        for r in out_of_scope
        if r["verdict"]["faithfulness"] >= 0.5
        and r["verdict"]["answer_relevance"] >= 0.5
    )

    print(
        f"  Корректность отказов: "
        f"{correct_refusals}/{len(out_of_scope)}"
    )
    print("  context_precision: не учитывается")

    # Потенциальные галлюцинации только среди in-scope вопросов.
    hallucinations = [
        r for r in in_scope
        if r["verdict"]["faithfulness"] < 0.5
    ]

    print("\n=== Потенциальные галлюцинации (Faithfulness < 0.5) ===")

    if hallucinations:
        for r in hallucinations:
            print(f"{r['id']}: {r['verdict']['comment']}")
            print(f"  Ответ: {r['answer']}")
    else:
        print("Судья не выявил случаев с Faithfulness < 0.5.")

    print("\n=== Ошибки разбора ===")

    if parse_failures:
        print(", ".join(str(x) for x in parse_failures))
    else:
        print("Нет")

    print(f"\nВсего обработано: {len(results)} из {len(cases)}")


if __name__ == "__main__":
    run()
