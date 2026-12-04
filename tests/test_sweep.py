"""Check the predeclared practical tie and model simplicity rules."""

import csv
from collections import Counter
from dataclasses import asdict

from stationwatch.config import Config
from stationwatch.sweep import run_sweep, select_candidate
from stationwatch.tracking import read_runs


def _candidate(f1, **settings):
    return {
        "settings": asdict(Config(**settings)),
        "validation_metrics": {"f1": f1},
    }


def test_practical_tie_prefers_simpler_logistic_candidate():
    forest = _candidate(0.70, model_type="forest")
    logistic = _candidate(0.695, logistic_c=1.0)
    simpler = _candidate(0.69, logistic_c=0.1)
    outside = _candidate(0.689, logistic_c=0.01)
    selected, tied = select_candidate([forest, logistic, simpler, outside])
    assert tied == [forest, logistic, simpler]
    assert selected == simpler


def test_tied_forests_prefer_fewer_trees():
    larger = _candidate(0.70, model_type="forest", forest_n_estimators=200)
    smaller = _candidate(0.695, model_type="forest", forest_n_estimators=50)
    logistic = _candidate(0.68)
    selected, tied = select_candidate([larger, smaller, logistic])
    assert tied == [larger, smaller]
    assert selected == smaller


def test_sweep_runs_all_experiments_without_existing_artifacts(tmp_path):
    results = tmp_path / "results.csv"
    runs_dir = tmp_path / "runs"
    assert not results.exists() and not runs_dir.exists()

    run_sweep(results, str(runs_dir))

    records = read_runs(runs_dir)
    with results.open(encoding="utf-8", newline="") as report:
        rows = list(csv.DictReader(report))
    assert Counter(run["phase"] for run in records) == {
        "preliminary": 2,
        "sweep": 7,
        "seed_repeat": 2,
    }
    assert len({run["sweep_id"] for run in records}) == 1
    assert len({run["run_id"] for run in records}) == 11
    assert [row["run_id"] for row in rows] == [run["run_id"] for run in records]
    first_baseline, first_logistic = records[:2]
    assert first_baseline["settings"]["model_type"] == "most_frequent"
    assert first_logistic["settings"]["model_type"] == "logistic"
    assert first_logistic["settings"]["logistic_c"] == 1.0
    assert first_baseline["validation_metrics"] == records[2]["validation_metrics"]
    assert first_logistic["validation_metrics"] == records[4]["validation_metrics"]
