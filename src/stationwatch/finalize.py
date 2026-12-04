"""Score the approved model once on the held-out test rows."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from stationwatch.config import Config
from stationwatch.data import split_station_hours, training_fingerprint
from stationwatch.sweep import F1_TIE_MARGIN, REPEAT_SEEDS
from stationwatch.train import evaluate_model, fit_model

FINAL_CONFIG = Config(
    model_type="forest",
    forest_n_estimators=50,
    split_seed=42,
    model_seed=42,
    warning_threshold=0.5,
)


def _validation_records(results_path, fingerprint):
    """Read validation evidence for the approved configuration from the sweep."""
    with results_path.open(encoding="utf-8", newline="") as report:
        rows = list(csv.DictReader(report))

    records = []
    for seed in (FINAL_CONFIG.model_seed, *REPEAT_SEEDS):
        phase = "sweep" if seed == FINAL_CONFIG.model_seed else "seed_repeat"
        matches = [
            row
            for row in rows
            if row["phase"] == phase
            and row["run_kind"] == "model"
            and row["data_fingerprint"] == fingerprint
            and row["model_type"] == FINAL_CONFIG.model_type
            and int(row["forest_n_estimators"]) == FINAL_CONFIG.forest_n_estimators
            and int(row["split_seed"]) == FINAL_CONFIG.split_seed
            and int(row["model_seed"]) == seed
            and float(row["warning_threshold"]) == FINAL_CONFIG.warning_threshold
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one matching validation result for seed {seed}")
        row = matches[0]
        metrics = {
            name: float(row[name]) for name in ("accuracy", "precision", "recall", "f1")
        }
        metrics.update({name: int(row[name]) for name in ("tn", "fp", "fn", "tp")})
        records.append(
            {
                "model_seed": seed,
                "phase": phase,
                "sweep_id": row["sweep_id"],
                "run_id": row["run_id"],
                "validation_metrics": metrics,
            }
        )
    if len({record["sweep_id"] for record in records}) != 1:
        raise ValueError("Validation results must come from a single sweep")
    return records


def finalize(results_path, output_path):
    """Write the fixed model's test results to a new report."""
    if output_path.exists():
        raise FileExistsError(f"Final report already exists: {output_path}")
    train, _, test = split_station_hours(FINAL_CONFIG)
    fingerprint = training_fingerprint(train)
    seed_runs = _validation_records(results_path, fingerprint)
    f1_scores = [run["validation_metrics"]["f1"] for run in seed_runs]
    record = {
        "settings": asdict(FINAL_CONFIG),
        "data_fingerprint": fingerprint,
        "selection": {
            "metric": "positive-class validation F1",
            "practical_tie_margin": F1_TIE_MARGIN,
            "reason": (
                "The three forests were within 0.01 F1 of the validation leader. "
                "The 50-tree forest uses the fewest trees among those candidates."
            ),
        },
        "validation_metrics": seed_runs[0]["validation_metrics"],
        "seed_stability": {
            "runs": seed_runs,
            "f1_mean": mean(f1_scores),
            "f1_min": min(f1_scores),
            "f1_max": max(f1_scores),
        },
    }
    model = fit_model(train, FINAL_CONFIG)
    with output_path.open("x", encoding="utf-8") as output:
        record["test_metrics"] = evaluate_model(model, test, FINAL_CONFIG)
        json.dump(record, output, indent=2, allow_nan=False)
        output.write("\n")
    return record


def main():
    """Write the final report or reproduce it at a different output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("reports/results.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/final.json"))
    args = parser.parse_args()
    try:
        finalize(args.results, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Final results written to {args.output}")


if __name__ == "__main__":
    main()
