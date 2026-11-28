import json
import logging

from mp117.logging_utils import JsonFormatter


def test_json_formatter_outputs_valid_json():
    rec = logging.LogRecord("x", logging.INFO, "f", 1, "hello", None, None)
    rec.fields = {"event": "predict", "prediction": 1.5}
    out = json.loads(JsonFormatter().format(rec))
    assert out["message"] == "hello" and out["event"] == "predict" and out["level"] == "INFO"
