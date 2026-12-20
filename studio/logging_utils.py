"""Structured application logging with rotating files and in-memory ring buffer."""

from __future__ import annotations

import logging
from collections import deque
from logging.handlers import RotatingFileHandler
from threading import Lock

from studio.config import LOGS_DIR

_LOG_BUFFER: deque[dict[str, str]] = deque(maxlen=500)
_LOG_LOCK = Lock()
_INITIALIZED = False


class _MemoryRingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = {
                "time": self.format(record)[:19],
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            with _LOG_LOCK:
                _LOG_BUFFER.append(entry)
        except Exception:
            pass


def init_logging(level: int = logging.INFO) -> logging.Logger:
    global _INITIALIZED
    root_logger = logging.getLogger("studio")
    if _INITIALIZED:
        return root_logger

    root_logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    log_file = LOGS_DIR / "studio.log"
    file_handler = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=4, encoding="utf-8")
    file_handler.setFormatter(fmt)

    mem_handler = _MemoryRingHandler()
    mem_handler.setFormatter(fmt)

    import sys

    root_logger.addHandler(file_handler)
    root_logger.addHandler(mem_handler)
    if sys.stderr is not None and hasattr(sys.stderr, "write"):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        root_logger.addHandler(stream_handler)
    _INITIALIZED = True
    return root_logger


def get_logger(name: str) -> logging.Logger:
    init_logging()
    return logging.getLogger(f"studio.{name}")


def get_recent_logs(limit: int = 120) -> list[dict[str, str]]:
    with _LOG_LOCK:
        return list(_LOG_BUFFER)[-limit:]
