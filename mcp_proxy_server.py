
import atexit
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("iis-rag-proxy")

PROJECT_DIR = Path(__file__).resolve().parent
STDERR_LOG = PROJECT_DIR / "mcp_proxy_stderr.log"
CHILD_TIMEOUT = 180

_WORKER_CODE = r"""
import contextlib
import json
import sys
import traceback

protocol_out = sys.stdout
sys.stdout = sys.stderr

import mcp_server

for line in sys.stdin:
    try:
        request = json.loads(line)
        operation = request["operation"]
        query = request.get("query", "")
        k = int(request.get("k", 5))
        filters = request.get("filters") or {}

        with contextlib.redirect_stdout(sys.stderr):
            if operation == "search":
                result = mcp_server.search(query, k)
            elif operation == "search_filtered":
                result = mcp_server.search_filtered(query, filters, k)
            elif operation == "get_history":
                result = mcp_server.get_history(query, k)
            else:
                raise ValueError("Неизвестная операция: " + operation)

        response = {"ok": True, "result": result}

    except Exception:
        response = {"ok": False, "error": traceback.format_exc()}

    protocol_out.write(json.dumps(response, ensure_ascii=False) + "\n")
    protocol_out.flush()
"""


_worker = None
_reader_queue = None
_reader_thread = None
_worker_lock = threading.Lock()
_log_file = None


def _read_worker_output(process, result_queue):
    try:
        for line in process.stdout:
            result_queue.put(line)
    finally:
        result_queue.put(None)


def _start_worker():
    global _worker, _reader_queue, _reader_thread, _log_file

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    _log_file = open(STDERR_LOG, "ab")

    _worker = subprocess.Popen(
        [sys.executable, "-u", "-c", _WORKER_CODE],
        cwd=PROJECT_DIR,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=_log_file,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )

    _reader_queue = queue.Queue()
    _reader_thread = threading.Thread(
        target=_read_worker_output,
        args=(_worker, _reader_queue),
        daemon=True,
    )
    _reader_thread.start()


def _stop_worker():
    global _worker, _log_file

    if _worker is not None:
        if _worker.poll() is None:
            _worker.terminate()
            try:
                _worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _worker.kill()
                _worker.wait()

        _worker = None

    if _log_file is not None:
        _log_file.close()
        _log_file = None


def _run(operation, query, k, filters=None):
    global _worker

    with _worker_lock:
        if _worker is None or _worker.poll() is not None:
            _stop_worker()
            _start_worker()

        request = {
            "operation": operation,
            "query": query,
            "k": k,
            "filters": filters or {},
        }

        try:
            _worker.stdin.write(
                json.dumps(request, ensure_ascii=False) + "\n"
            )
            _worker.stdin.flush()

            line = _reader_queue.get(timeout=CHILD_TIMEOUT)

            if line is None:
                raise RuntimeError("Рабочий процесс завершился")

            response = json.loads(line)

            if not response["ok"]:
                raise RuntimeError(response["error"])

            return response["result"]

        except queue.Empty:
            _stop_worker()
            raise TimeoutError(
                f"Поиск не завершился за {CHILD_TIMEOUT} секунд. "
                f"Подробности: {STDERR_LOG.name}"
            )
        except Exception:
            if _worker is not None and _worker.poll() is not None:
                _stop_worker()
            raise


@mcp.tool()
def search(query: str, k: int = 5) -> list[dict]:
    return _run("search", query, k)


@mcp.tool()
def search_filtered(
    query: str, filters: dict, k: int = 5
) -> list[dict]:
    return _run("search_filtered", query, k, filters)


@mcp.tool()
def get_history(session_id: str, n: int = 10) -> list[dict]:
    return _run("get_history", session_id, n)


atexit.register(_stop_worker)


if __name__ == "__main__":
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    mcp.run()
