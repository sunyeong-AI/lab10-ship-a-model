"""Compare candidates and check seed stability on the fixed validation split."""

import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean
from uuid import uuid4

from stationwatch.config import Config
from stationwatch.data import split_station_hours, training_fingerprint
from stationwatch.tracking import log_run, read_runs
from stationwatch.train import evaluate_validation, fit_model

LOGISTIC_C_VALUES = (0.1, 1.0, 10.0)
FOREST_TREE_COUNTS = (50, 100, 200)
REPEAT_SEEDS = (43, 44)
F1_TIE_MARGIN = 0.01


def _validation_f1(run):
    return run["validation_metrics"]["f1"]


def _simplicity_order(run):
    settings = run["settings"]
    if settings["model_type"] == "logistic":
        return 0, settings["logistic_c"]
    return 1, settings["forest_n_estimators"]


def select_candidate(candidates):
    """Apply the predeclared practical F1 tie rule to the formal candidates."""
    cutoff = max(map(_validation_f1, candidates)) - F1_TIE_MARGIN
    tied = [run for run in candidates if _validation_f1(run) >= cutoff]
    return min(tied, key=_simplicity_order), tied


def _write_results(path, records):
    rows = [
        {
            "phase": record.get("phase", "preliminary"),
            "sweep_id": record.get("sweep_id"),
            "run_id": record["run_id"],
            "run_kind": record["run_kind"],
            "git_commit": record["git_commit"],
            "git_dirty": record["git_dirty"],
            "data_fingerprint": record["data_fingerprint"],
            **record["settings"],
            **record["validation_metrics"],
        }
        for record in records
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as report:
        writer = csv.DictWriter(report, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(results_path=Path("reports/results.csv"), runs_dir=Config.runs_dir):
    """Log a complete validation sweep and export the current comparison."""
    base = Config(runs_dir=runs_dir)
    train, validation, _ = split_station_hours(base)
    fingerprint = training_fingerprint(train)
    sweep_id = uuid4().hex
    preliminary = [
        run
        for run in read_runs(runs_dir)
        if run.get("phase", "preliminary") == "preliminary"
    ]

    def run(config, phase, *, baseline=False):
        model = fit_model(train, config, baseline=baseline)
        metrics = evaluate_validation(model, validation, config)
        return log_run(
            config,
            fingerprint,
            metrics,
            baseline=baseline,
            phase=phase,
            sweep_id=sweep_id,
        )

    baseline = run(base, "sweep", baseline=True)
    configs = [replace(base, logistic_c=value) for value in LOGISTIC_C_VALUES] + [
        replace(base, model_type="forest", forest_n_estimators=count)
        for count in FOREST_TREE_COUNTS
    ]
    candidates = [run(config, "sweep") for config in configs]
    selected, tied = select_candidate(candidates)
    selected_config = Config(**selected["settings"])
    repeats = [
        run(replace(selected_config, model_seed=seed), "seed_repeat")
        for seed in REPEAT_SEEDS
    ]
    _write_results(Path(results_path), [*preliminary, baseline, *candidates, *repeats])
    return baseline, candidates, selected, tied, [selected, *repeats]


def main():
    """Run the agreed comparison and print its selection and stability results."""
    _, _, selected, tied, seed_runs = run_sweep()
    settings = selected["settings"]
    print(f"Selected: {settings['model_type']} (seed {settings['model_seed']})")
    print(f"Practical F1 tie margin: {F1_TIE_MARGIN:.2f} (not a significance test)")
    for run in tied:
        settings = run["settings"]
        print(
            f"Tied: {settings['model_type']} C={settings['logistic_c']} "
            f"trees={settings['forest_n_estimators']} F1={_validation_f1(run):.6f}"
        )
    scores = [_validation_f1(run) for run in seed_runs]
    print(
        f"Seed F1 mean={mean(scores):.6f}, range={min(scores):.6f} to {max(scores):.6f}"
    )
    print("Results written to reports/results.csv")


if __name__ == "__main__":
    main()
