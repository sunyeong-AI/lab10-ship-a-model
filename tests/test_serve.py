"""Test the app prediction callback and model startup without a server."""

import gradio as gr
import pytest

from stationwatch.registry import load_model
from stationwatch.serve import _predict_for_ui, build_app, main, predict_station

VALID_INPUT = (17, 2, 18.5, 0.0, 23, 3, 1, 210)


@pytest.fixture(scope="module")
def stored_model():
    return load_model("registry", "v0002")


def test_app_predicts_with_the_stored_model(stored_model):
    model, metadata = stored_model
    threshold = metadata["settings"]["warning_threshold"]
    app = build_app(model, metadata)
    probability, percentage, status = app.fn(*VALID_INPUT)
    assert metadata["version"] in app.description
    assert len(app.input_components) == 8
    assert 0.0 <= probability <= 1.0
    assert percentage == f"{probability:.2%}"
    assert status == (
        "Restock warning" if probability >= threshold else "No restock warning"
    )


@pytest.mark.parametrize(
    ("position", "invalid", "message"),
    [
        (0, 23, "Hour must be one of"),
        (2, None, "Temperature is required"),
        (2, float("nan"), "Temperature must be a finite number"),
        (3, float("inf"), "Rainfall must be a finite number"),
        (3, -0.1, "Rainfall must be at least 0 mm"),
        (5, 24, "Bikes currently available must be a whole number from 0 to 23"),
        (5, 2.5, "Bikes currently available must be a whole number from 0 to 23"),
        (7, -1, "Minutes since restock must be a whole number from 0 to 719"),
    ],
)
def test_invalid_prediction_inputs(stored_model, position, invalid, message):
    model, metadata = stored_model
    inputs = list(VALID_INPUT)
    inputs[position] = invalid
    with pytest.raises(ValueError, match=message):
        predict_station(model, metadata["settings"]["warning_threshold"], *inputs)


def test_ui_displays_friendly_validation_error(stored_model):
    model, metadata = stored_model
    inputs = list(VALID_INPUT)
    inputs[3] = -0.1
    with pytest.raises(gr.Error, match="Rainfall must be at least 0 mm"):
        _predict_for_ui(model, metadata["settings"]["warning_threshold"], *inputs)


def test_missing_model_version_exits_with_available_versions(monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", "registry")
    monkeypatch.setenv("MODEL_VERSION", "v9999")
    with pytest.raises(SystemExit, match="v9999.*Available: v0001, v0002"):
        main()
