"""structlog + stdlib logging wiring (JSON if ``json_output`` is set, console otherwise).

Lines from libraries (uvicorn, MLflow) go through the same renderer as the
application's own, so a JSON log stream is JSON on every line.
"""

from __future__ import annotations

import logging
import sys

import structlog
from structlog.typing import Processor

from price_predictor.config.settings import LoggingSettings

# These install their own text handlers and levels: uvicorn before it
# builds the app, MLflow when it is imported.
_LIBRARY_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "mlflow")


def configure_logging(settings: LoggingSettings) -> None:
    """Configure structlog + stdlib root. Idempotent."""
    # Pin stdio to UTF-8 so MLflow 3's emoji run-link doesn't crash on
    # Windows cp1250.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    render: list[Processor] = (
        [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
        if settings.json_output
        else [structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())]
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *render],
        )
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.getLevelNamesMapping().get(settings.level.upper(), logging.INFO))
    # Python warnings are otherwise written to stderr as plain text.
    logging.captureWarnings(capture=True)
    for name in _LIBRARY_LOGGERS:
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.NOTSET)  # The level in the settings applies to them too.

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared,
            structlog.processors.StackInfoRenderer(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Bound logger for ``name`` (usually ``__name__``)."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
