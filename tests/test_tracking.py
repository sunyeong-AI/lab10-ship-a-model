"""Verify that run records can be queried by validation F1."""

from dataclasses import replace

from stationwatch.config import Config
from stationwatch.tracking import best_run, log_run, read_runs


def test_run_log_and_best_comparable_run(tmp_path, monkeypatch):
    monkeypatch.setattr("stationwatch.tracking.code_version", lambda: ("abc123", True))
    config = Config(runs_dir=str(tmp_path))
    assert read_runs(tmp_path) == []
    baseline = log_run(config, "split-a", {"f1": 0.0}, baseline=True)
    lower = log_run(config, "split-a", {"f1": 0.6})
    higher = log_run(config, "split-a", {"f1": 0.7})
    other_split = log_run(config, "split-b", {"f1": 0.9})
    other_threshold = log_run(
        replace(config, warning_threshold=0.4), "split-a", {"f1": 0.8}
    )

    runs = read_runs(tmp_path)
    assert runs == [baseline, lower, higher, other_split, other_threshold]
    assert baseline["settings"]["model_type"] == "most_frequent"
    assert higher["settings"]["model_seed"] == config.model_seed
    assert higher["git_commit"] == "abc123"
    assert higher["git_dirty"] is True
    assert (
        best_run(runs, fingerprint="split-a", split_seed=42, warning_threshold=0.5)
        == higher
    )
    assert (
        best_run(runs, fingerprint="missing", split_seed=42, warning_threshold=0.5)
        is None
    )
