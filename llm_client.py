
"""
llm_client.py — доступ к языковой модели за общим интерфейсом.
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


def _messages_to_text(messages: list[dict]) -> str:
    """Объединить содержимое сообщений для оценки длины промпта."""
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
    )


def _log_prompt_size(messages: list[dict]) -> int:
    """Оценить размер промпта и записать результат в лог."""
    text = _messages_to_text(messages)
    tokens = _count_tokens_approx(text)

    logger.info(
        "Размер промпта: примерно %d токенов (%d символов)",
        tokens,
        len(text),
    )

    return tokens


class GigaChatClient:
    """Клиент Сбер GigaChat API."""

    def __init__(self):
        self.model = config.GIGACHAT_MODEL

        from gigachat import GigaChat

        self._client = GigaChat(
            credentials=config.GIGACHAT_CREDENTIALS,
            model=self.model,
            verify_ssl_certs=config.GIGACHAT_VERIFY_SSL,
        )

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.3,
    ) -> str:
        """Отправить диалог в GigaChat и вернуть текст ответа."""

        _log_prompt_size(messages)

        payload = {
            "messages": messages,
            "temperature": temperature,
        }

        try:
            response = self._client.chat(payload)
            answer = response.choices[0].message.content

            if not isinstance(answer, str):
                raise RuntimeError("GigaChat вернул ответ в неожиданном формате")

            return answer

        except Exception as error:
            logger.exception("Ошибка при обращении к GigaChat")
            raise RuntimeError(
                f"Не удалось получить ответ от GigaChat: {error}"
            ) from error

    def count_tokens(self, text: str) -> int:
        """Приблизительно оценить количество токенов."""
        return _count_tokens_approx(text)


class OllamaClient:
    """Клиент локального инференса через Ollama."""

    def __init__(self):
        self.model = config.OLLAMA_MODEL
        self.host = config.OLLAMA_HOST.rstrip("/")

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.3,
    ) -> str:
        """Отправить диалог в локальную модель Ollama."""

        _log_prompt_size(messages)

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
                raise RuntimeError("Ollama вернула ответ в неожиданном формате")

            # Убираем блок рассуждений DeepSeek-R1 из пользовательского ответа.
            answer = re.sub(
                r"<think>.*?</think>",
                "",
                answer,
                flags=re.DOTALL,
            ).strip()

            if not answer:
                raise RuntimeError("Ollama вернула пустой ответ")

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
        """Приблизительно оценить количество токенов."""
        return _count_tokens_approx(text)


def build_client() -> LLMClient:
    """Выбрать бэкенд по конфигурации. Готово, менять не нужно."""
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
