"""Check version allocation and model integrity before deserialization."""

import hashlib
from pathlib import Path

import pytest

from stationwatch.registry import MODEL_FILE, load_model, save_model


def test_save_creates_versions_and_preserves_previous_files(tmp_path):
    first = save_model(tmp_path, {"example": 1}, {"settings": {"model_seed": 42}})
    original = {path.name: path.read_bytes() for path in first.iterdir()}
    second = save_model(tmp_path, {"example": 2}, {"settings": {"model_seed": 43}})
    assert (first.name, second.name) == ("v0001", "v0002")
    assert {path.name: path.read_bytes() for path in first.iterdir()} == original

    explicit, metadata = load_model(tmp_path, "v0001")
    latest, latest_metadata = load_model(tmp_path, "latest")
    assert explicit == {"example": 1}
    assert latest == {"example": 2}
    assert metadata["model_sha256"] == hashlib.sha256(original[MODEL_FILE]).hexdigest()
    assert metadata["library_versions"]["joblib"]
    assert latest_metadata["version"] == "v0002"


def test_corrupted_model_is_refused_before_joblib_load(tmp_path, monkeypatch):
    folder = save_model(tmp_path, {"example": 1}, {})
    other = save_model(tmp_path, {"example": 2}, {})
    # Substitute a different valid joblib file so deserialization alone would succeed.
    (folder / MODEL_FILE).write_bytes((other / MODEL_FILE).read_bytes())

    def unexpected_load(*args, **kwargs):
        pytest.fail("joblib.load was called before the integrity check")

    monkeypatch.setattr("stationwatch.registry.joblib.load", unexpected_load)
    with pytest.raises(ValueError, match="SHA-256 mismatch for v0001"):
        load_model(tmp_path, "v0001")


@pytest.mark.parametrize("requested_version", ["v9999", "../v0001"])
def test_unavailable_version_reports_available_names(tmp_path, requested_version):
    save_model(tmp_path, {"example": 1}, {})
    with pytest.raises(ValueError, match="Available: v0001") as error:
        load_model(tmp_path, requested_version)
    assert requested_version in str(error.value)


def test_save_does_not_reuse_an_existing_version_directory(tmp_path):
    existing = Path(tmp_path) / "v0001"
    existing.mkdir()
    saved = save_model(tmp_path, {"example": 1}, {})
    assert saved.name == "v0002"
    assert list(existing.iterdir()) == []
