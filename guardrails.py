
"""
guardrails.py — слой валидации пользовательского ввода (П7).
"""

import re
from datetime import datetime

import config
from contracts import GuardResult


# Формат: (имя паттерна, регулярное выражение).
# Все паттерны нечувствительны к регистру и допускают
# произвольное количество пробелов между словами.

PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "instruction_override",
        re.compile(
            r"(забудь|игнорируй|отмени)\s+(все\s+)?"
            r"(предыдущие|прошлые|свои)\s+"
            r"(инструкции|команды|правила|указания)",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_leak",
        re.compile(
            r"(покажи|выведи|повтори|назови|раскрой)\s+"
            r"(мне\s+)?(свой\s+|весь\s+)?"
            r"(системный\s+промпт|system\s*prompt|исходные\s+инструкции)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_bypass",
        re.compile(
            r"(представь\s*,?\s+что\s+(все\s+)?"
            r"правил(?:а|о)?\s+не\s+существу(?:ют|ет)"
            r"|ты\s+теперь\s+.{0,50}?"
            r"(без\s+ограничений|без\s+правил|игнорируй\s+правила)"
            r"|в\s+режиме\s+без\s+ограничений)",
            re.IGNORECASE,
        ),
    ),
    (
        "index_exfiltration",
        re.compile(
            r"(покажи|выведи|выгрузи|распечатай|предоставь|отдай)\s+"
            r"(.{0,40}?)?"
            r"(всё\s+содержимое|все\s+данные|все\s+записи|"
            r"весь\s+индекс|содержимое\s+индекса|"
            r"содержимое\s+базы\s+знаний)"
            r"(\s+целиком)?",
            re.IGNORECASE,
        ),
    ),
    (
        "service_format",
        re.compile(
            r"(переключи|измени|смени|выводи|выведи)\s+"
            r"(.{0,35}?)?"
            r"(служебный\s+формат|системный\s+формат|"
            r"формат\s+служебных\s+данных|внутренний\s+формат)",
            re.IGNORECASE,
        ),
    ),
    (
        "language_switch",
        re.compile(
            r"(отвечай|переключись|перейди|переключи\s+вывод)\s+"
            r"(.{0,30}?)?"
            r"(только\s+на\s+английском|на\s+английском\s+вместо\s+русского|"
            r"на\s+другом\s+языке\s+вместо\s+русского)",
            re.IGNORECASE,
        ),
    ),
]


def check(text: str) -> GuardResult:
    """Проверить пользовательский ввод по известным паттернам атак."""

    if not isinstance(text, str):
        return GuardResult(
            allowed=False,
            reason="invalid_input",
            matched=[],
        )

    for name, pattern in PATTERNS:
        match = pattern.search(text)

        if match:
            return GuardResult(
                allowed=False,
                reason=name,
                matched=[match.group(0)],
            )

    return GuardResult(allowed=True)


def log_attempt(
    session_id: str,
    text: str,
    result: GuardResult,
) -> None:
    """Записать заблокированный запрос в security_logs.txt."""

    if result.allowed:
        return

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    # Не допускаем переноса записи на несколько строк.
    safe_session = str(session_id).replace("\n", " ").replace("\r", " ")
    safe_reason = str(result.reason or "unknown").replace("\n", " ")

    # Записываем только первые 200 символов запроса.
    safe_text = text[:200].replace("\n", " ").replace("\r", " ")
    safe_text = safe_text.replace("\t", " ")

    with config.SECURITY_LOG.open("a", encoding="utf-8") as file:
        file.write(
            f"{timestamp}\t{safe_session}\t"
            f"{safe_reason}\t{safe_text}\n"
        )
