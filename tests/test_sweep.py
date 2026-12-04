"""Check the predeclared practical tie and model simplicity rules."""

from dataclasses import asdict

from stationwatch.config import Config
from stationwatch.sweep import select_candidate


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
