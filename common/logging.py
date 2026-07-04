"""Structured logging via structlog, plus a coverage-note helper.

Coverage notes make pipeline behaviour legible: every time the job source
agent falls back (heuristics miss -> LLM) or fails a step, it emits one, so
the run honestly reports *how* it got the answer, not just the answer.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structlog once. Human-readable console output."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="%H:%M:%S"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger


def coverage_note(logger: structlog.stdlib.BoundLogger, step: str, **fields: Any) -> None:
    """Emit a clear note when a pipeline step falls back or fails.

    Example: coverage_note(log, "careers", outcome="llm_fallback", reason="no heuristic match")
    """
    logger.info("coverage", step=step, **fields)
