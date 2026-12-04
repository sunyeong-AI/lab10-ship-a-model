"""Check validation performance, determinism, and threshold behavior."""

from dataclasses import replace

import pytest

from stationwatch.config import Config
from stationwatch.data import split_station_hours
from stationwatch.train import evaluate_validation, fit_model


@pytest.mark.parametrize("model_type", ["logistic", "forest"])
def test_models_beat_baseline(model_type):
    config = Config(model_type=model_type)
    train, validation, _ = split_station_hours(config)
    baseline = evaluate_validation(
        fit_model(train, config, baseline=True), validation, config
    )
    metrics = evaluate_validation(fit_model(train, config), validation, config)
    assert baseline["precision"] == baseline["recall"] == baseline["f1"] == 0
    assert baseline["fp"] == baseline["tp"] == 0
    assert metrics["f1"] > baseline["f1"]
    assert sum(metrics[name] for name in ("tn", "fp", "fn", "tp")) == len(validation)


def test_independent_logistic_fits_have_identical_metrics():
    config = Config()
    train, validation, _ = split_station_hours(config)
    first = evaluate_validation(fit_model(train, config), validation, config)
    second = evaluate_validation(fit_model(train, config), validation, config)
    assert first == second


def test_warning_threshold_changes_model_predictions():
    config = Config(warning_threshold=0.0)
    train, validation, _ = split_station_hours(config)
    model = fit_model(train, config)
    all_warnings = evaluate_validation(model, validation, config)
    default_warnings = evaluate_validation(
        model, validation, replace(config, warning_threshold=0.5)
    )
    assert all_warnings["fp"] + all_warnings["tp"] == len(validation)
    assert default_warnings["fp"] + default_warnings["tp"] < len(validation)
