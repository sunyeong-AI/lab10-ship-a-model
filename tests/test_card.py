"""Verify that each generated card reflects its stored model evidence."""

import json
from pathlib import Path

import pytest

from stationwatch.card import write_model_card


@pytest.mark.parametrize("version", ["v0001", "v0002"])
def test_model_card_matches_metadata(tmp_path, version):
    source = Path("registry") / version / "metadata.json"
    metadata = json.loads(source.read_text(encoding="utf-8"))
    (tmp_path / "metadata.json").write_bytes(source.read_bytes())
    card = write_model_card(tmp_path).read_text(encoding="utf-8")
    assert card == source.with_name("MODEL_CARD.md").read_text(encoding="utf-8")
    assert [line for line in card.splitlines() if line.startswith("## ")] == [
        "## Intended use",
        "## Model",
        "## Data",
        "## Results",
        "## Limits",
    ]
    assert metadata["data_fingerprint"] in card
    assert f"Warning threshold — {metadata['settings']['warning_threshold']}" in card

    metrics = metadata["metrics"]
    expected_rows = {
        "Validation baseline": metrics["validation_baseline"],
        "Validation model": metrics["validation"],
    }
    if version == "v0002":
        expected_rows["Test model"] = metrics["test"]
        assert "The test set was scored only once for the selected model" in card
        stability = metadata["seed_stability"]
        assert f"Mean F1 was {stability['f1_mean']:.4f}" in card
        assert f"{stability['f1_min']:.4f} to {stability['f1_max']:.4f}" in card
    else:
        assert "| Test model |" not in card
        assert "evaluated only on validation rows" in card

    for label, scores in expected_rows.items():
        parts = next(
            line.split("|")[2:-1]
            for line in card.splitlines()
            if line.startswith(f"| {label} |")
        )
        assert [part.strip() for part in parts] == [
            *(
                f"{scores[key]:.4f}"
                for key in ("accuracy", "precision", "recall", "f1")
            ),
            *(str(scores[key]) for key in ("tn", "fp", "fn", "tp")),
        ]
