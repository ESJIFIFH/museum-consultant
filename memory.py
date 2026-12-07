
"""
memory.py — сессионная память на SQLite.
"""

import sqlite3
from datetime import datetime

import config
from contracts import Message

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT    NOT NULL,
    role       TEXT    NOT NULL,
    content    TEXT    NOT NULL,
    timestamp  TEXT    NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    """Соединение с БД."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(config.DB_PATH)


def create_schema() -> None:
    """Создать таблицу messages, если её ещё нет."""
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def save(session_id: str, role: str, content: str) -> None:
    """Сохранить одну реплику диалога."""
    timestamp = datetime.now().isoformat(timespec="seconds")

    conn = connect()
    try:
        conn.execute(
            """
            INSERT INTO messages (session_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, timestamp),
        )
        conn.commit()
    finally:
        conn.close()


def window(session_id: str, n: int = config.MEMORY_WINDOW) -> list[Message]:
    """Последние n сообщений сессии в хронологическом порядке."""
    conn = connect()
    try:
        rows = conn.execute(
            """
            SELECT role, content, timestamp
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, max(0, n)),
        ).fetchall()
    finally:
        conn.close()

    rows.reverse()

    return [
        Message(role=role, content=content, timestamp=timestamp)
        for role, content, timestamp in rows
    ]


def clear(session_id: str) -> None:
    """Удалить историю конкретной сессии."""
    conn = connect()
    try:
        conn.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,),
        )
        conn.commit()
    finally:
        conn.close()
