"""Generate a model card from a registry version's stored metadata."""

import argparse
import json
from pathlib import Path

METRIC_COLUMNS = ("accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp")


def _metric_row(label, scores):
    values = [
        f"{scores[key]:.4f}" if key in METRIC_COLUMNS[:4] else str(scores[key])
        for key in METRIC_COLUMNS
    ]
    return "| " + " | ".join([label, *values]) + " |"


def write_model_card(version_dir):
    """Read metadata and write MODEL_CARD.md alongside it."""
    folder = Path(version_dir)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    settings = metadata["settings"]
    data = metadata["data"]
    metrics = metadata["metrics"]
    if settings["model_type"] == "logistic":
        model = (
            f"Logistic Regression with StandardScaler and C={settings['logistic_c']}"
        )
    else:
        model = f"Random Forest with {settings['forest_n_estimators']} trees"
    lines = [
        f"# Stationwatch Model Card ({metadata['version']})",
        "",
        "## Intended use",
        "",
        "Estimate the chance a bike station runs out of bikes in the next hour. "
        "Operations staff can use the warning to prioritize stations for review "
        "and decide where to send a restocking van.",
        "",
        "## Model",
        "",
        f"- Classifier — {model}",
        f"- Warning threshold — {settings['warning_threshold']}",
        f"- Model seed — {settings['model_seed']}",
        f"- Split seed — {settings['split_seed']}",
        "",
        "## Data",
        "",
        f"The default data generator produced {data['rows']:,} synthetic "
        "Lakeshore Bike Share station-hours. The fixed stratified 60/20/20 split "
        f"contains {data['train_rows']:,} training, "
        f"{data['validation_rows']:,} validation, and {data['test_rows']:,} test rows. "
        "Model fitting and any feature scaling used only training rows.",
        "",
        f"Training data SHA-256 — `{metadata['data_fingerprint']}`",
        "",
        "## Results",
        "",
        "The most-common-label baseline and the model used the same validation rows.",
        "",
        "| Evaluation | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _metric_row("Validation baseline", metrics["validation_baseline"]),
        _metric_row("Validation model", metrics["validation"]),
    ]
    if metadata["stage"] == "final":
        test = metrics["test"]
        stability = metadata["seed_stability"]
        selection = metadata["selection"]
        per_seed = ", ".join(
            f"{run['model_seed']} = {run['validation_metrics']['f1']:.4f}"
            for run in stability["runs"]
        )
        missed_share = test["fn"] / (test["fn"] + test["tp"])
        lines.extend(
            [
                _metric_row("Test model", test),
                "",
                "The test set was scored only once for the selected model, after "
                "all model selection and hyperparameter decisions had been made "
                "using the validation set.",
                "",
                f"The predeclared practical tie margin was "
                f"{selection['practical_tie_margin']:.2f} in positive-class "
                "validation F1. The margin was an operational decision rule "
                "and carried no statistical significance claim. "
                f"{selection['reason']}",
                "",
                f"Validation F1 by model seed was {per_seed}. Only the model seed "
                "changed across repeats, with the data split held fixed. "
                f"Mean F1 was {stability['f1_mean']:.4f}, with a range of "
                f"{stability['f1_min']:.4f} to {stability['f1_max']:.4f}.",
                "",
                f"Validation and test F1 were close "
                f"({metrics['validation']['f1']:.4f} and {test['f1']:.4f}). "
                f"Test accuracy was {test['accuracy']:.2%}, and the model still "
                f"missed {test['fn']} of {test['fn'] + test['tp']} actual stockouts "
                f"({missed_share:.2%}). It raised {test['fp']} false alarms.",
            ]
        )
    else:
        validation = metrics["validation"]
        lines.extend(
            [
                "",
                "This development model was evaluated only on validation rows. "
                "The test set was reserved for the final selected model.",
                "",
                f"On validation, the model missed {validation['fn']} stockouts "
                f"and raised {validation['fp']} false alarms.",
            ]
        )
    lines.extend(
        [
            "",
            "A missed warning can leave riders without bikes. A false alarm can "
            "prompt an unnecessary van trip and delay service elsewhere.",
            "",
            "## Limits",
            "",
            "The model has only been evaluated on synthetic station-hour data. "
            "Performance and probability calibration at real stations, during "
            "service disruptions, and under changing travel patterns are unverified.",
        ]
    )
    path = folder / "MODEL_CARD.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def main():
    """Generate cards for the supplied registry version folders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version_dirs", type=Path, nargs="+")
    for folder in parser.parse_args().version_dirs:
        print(write_model_card(folder))


if __name__ == "__main__":
    main()
