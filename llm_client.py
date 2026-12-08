
"""
llm_client.py — доступ к языковой модели за общим интерфейсом.

ПРАКТИКА 4:
  1. GigaChatClient — вызов Сбер GigaChat через SDK.
  2. OllamaClient — вызов локальной модели через HTTP API.
  3. count_tokens — оценка длины текста.

ПРАКТИКА 8:
  OllamaClient дополнительно сохраняет реальные счётчики токенов
  и время инференса, возвращаемые API Ollama.
"""

import logging
import math
import re

import requests

import config
from contracts import LLMClient

logger = logging.getLogger(__name__)


def _count_tokens_approx(text: str) -> int:
    """Приблизительная оценка: один токен на три символа."""
    return math.ceil(len(text) / 3)


def _log_prompt_size(messages: list[dict]) -> None:
    """Оценить и записать размер входного промпта."""
    text = "\n".join(
        message.get("content", "")
        for message in messages
    )
    tokens = _count_tokens_approx(text)

    logger.info(
        "Размер входного промпта: примерно %d токенов",
        tokens,
    )


class GigaChatClient:
    """Клиент Сбер GigaChat API."""

    def __init__(self):
        self.model = config.GIGACHAT_MODEL

        try:
            from gigachat import GigaChat

            self._client = GigaChat(
                credentials=config.GIGACHAT_CREDENTIALS,
                model=self.model,
                verify_ssl_certs=config.GIGACHAT_VERIFY_SSL,
            )
        except ImportError as error:
            raise RuntimeError(
                "Не установлен пакет gigachat. "
                "Установите его командой: pip install gigachat"
            ) from error

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.3,
    ) -> str:
        """Отправить диалог в GigaChat и вернуть ответ."""

        _log_prompt_size(messages)

        try:
            response = self._client.chat(
                {
                    "messages": messages,
                    "temperature": temperature,
                }
            )

            answer = response.choices[0].message.content

            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(
                    "GigaChat вернул пустой или некорректный ответ"
                )

            return answer.strip()

        except Exception as error:
            logger.exception("Ошибка обращения к GigaChat")
            raise RuntimeError(
                f"Не удалось получить ответ от GigaChat: {error}"
            ) from error

    def count_tokens(self, text: str) -> int:
        """Приблизительная оценка количества токенов."""
        return _count_tokens_approx(text)


class OllamaClient:
    """Клиент локального инференса через Ollama."""

    def __init__(self):
        self.model = config.OLLAMA_MODEL
        self.host = config.OLLAMA_HOST.rstrip("/")
        self.last_usage = {}

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.3,
    ) -> str:
        """Отправить диалог в локальную модель Ollama."""

        _log_prompt_size(messages)
        self.last_usage = {}

        url = f"{self.host}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=300,
            )

            response.raise_for_status()
            data = response.json()

            answer = data["message"]["content"]

            if not isinstance(answer, str):
                raise RuntimeError(
                    "Ollama вернула ответ в неожиданном формате"
                )

            # Реальные показатели из API Ollama.
            self.last_usage = {
                "prompt_tokens": data.get("prompt_eval_count"),
                "completion_tokens": data.get("eval_count"),
                "total_duration_ns": data.get("total_duration"),
                "prompt_eval_duration_ns": data.get(
                    "prompt_eval_duration"
                ),
                "eval_duration_ns": data.get("eval_duration"),
            }

            # Убираем внутренний блок рассуждений из ответа.
            answer = re.sub(
                r"<think>.*?</think>",
                "",
                answer,
                flags=re.DOTALL,
            ).strip()

            if not answer:
                raise RuntimeError(
                    "Ollama вернула пустой ответ"
                )

            return answer

        except requests.RequestException as error:
            logger.exception("Ошибка подключения к Ollama")
            raise RuntimeError(
                f"Не удалось подключиться к Ollama ({url}). "
                f"Проверьте, запущена ли Ollama и доступна ли модель. "
                f"Ошибка: {error}"
            ) from error

        except (KeyError, ValueError, TypeError) as error:
            logger.exception("Некорректный ответ Ollama")
            raise RuntimeError(
                f"Ollama вернула ответ в неожиданном формате: {error}"
            ) from error

    def count_tokens(self, text: str) -> int:
        """Приблизительная оценка количества токенов."""
        return _count_tokens_approx(text)


def build_client() -> LLMClient:
    """Выбрать бэкенд по конфигурации."""

    if config.LLM_BACKEND == "ollama":
        return OllamaClient()

    if config.LLM_BACKEND == "gigachat":
        return GigaChatClient()

    if config.LLM_BACKEND == "fake":
        from fake_llm import FakeClient

        return FakeClient()

    raise ValueError(
        f"Неизвестный LLM_BACKEND: {config.LLM_BACKEND!r}. "
        f"Допустимо: gigachat | ollama | fake"
    )
