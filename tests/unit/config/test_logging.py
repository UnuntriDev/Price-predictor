"""JSON logging covers the application and the libraries around it."""

from __future__ import annotations

import json
import logging
import logging.config
import warnings
from collections.abc import Iterator

import pytest
import structlog
from uvicorn.config import LOGGING_CONFIG

from price_predictor.config import configure_logging, get_logger
from price_predictor.config.settings import LoggingSettings


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:], root.level = handlers, level
    logging.captureWarnings(capture=False)
    structlog.reset_defaults()


@pytest.mark.usefixtures("restore_logging")
def test_every_line_is_one_json_object(capsys: pytest.CaptureFixture[str]) -> None:
    # uvicorn installs its own text handlers before it builds the app.
    logging.config.dictConfig(LOGGING_CONFIG)
    configure_logging(LoggingSettings(json_output=True, level="INFO"))

    with structlog.contextvars.bound_contextvars(request_id="gw-7f3a"):
        get_logger("price_predictor.serving").info("model.loaded", version="5")
    logging.getLogger("uvicorn.error").info("Started server process [%d]", 7)
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "POST", "/predict", "1.1", 200
    )
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("mlflow").exception("registry call failed")
    # sklearn warns once per process about feature names, as plain text.
    warnings.warn("X does not have valid feature names", UserWarning, stacklevel=1)

    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [json.loads(line) for line in captured.err.splitlines()]
    assert [(line["level"], line["event"]) for line in lines[:4]] == [
        ("info", "model.loaded"),
        ("info", "Started server process [7]"),
        ("info", '127.0.0.1:1 - "POST /predict HTTP/1.1" 200'),
        ("error", "registry call failed"),
    ]
    assert lines[4]["level"] == "warning"
    assert "X does not have valid feature names" in lines[4]["event"]
    assert lines[0]["version"] == "5"
    assert lines[0]["request_id"] == "gw-7f3a"
    assert "ValueError: boom" in lines[3]["exception"]


@pytest.mark.usefixtures("restore_logging")
def test_level_from_settings_silences_what_is_below_it(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(LoggingSettings(json_output=True, level="WARNING"))
    get_logger("app").info("quiet")
    logging.getLogger("uvicorn.access").info("quiet too")
    get_logger("app").warning("loud")
    assert [json.loads(line)["event"] for line in capsys.readouterr().err.splitlines()] == ["loud"]
