"""Store locally trained models in numbered versions and verify their integrity."""

import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

import joblib

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
VERSION_PATTERN = re.compile(r"v[0-9]{4,}")
LIBRARIES = ("numpy", "pandas", "scikit-learn", "joblib", "PyYAML", "gradio")


def _sha256(path):
    with path.open("rb") as model_file:
        return hashlib.file_digest(model_file, "sha256").hexdigest()


def _version_number(path):
    return int(path.name[1:])


def save_model(root, model, metadata):
    """Save a locally trained model and metadata without reusing a version."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    numbered = (path for path in root.iterdir() if VERSION_PATTERN.fullmatch(path.name))
    last = max(map(_version_number, numbered), default=0)
    libraries = {name: version(name) for name in LIBRARIES}
    while True:
        last += 1
        folder = root / f"v{last:04d}"
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        break

    model_path = folder / MODEL_FILE
    metadata_path = folder / METADATA_FILE
    try:
        joblib.dump(model, model_path)
        record = {
            **metadata,
            "version": folder.name,
            "library_versions": libraries,
            "model_sha256": _sha256(model_path),
        }
        pending = folder / "metadata.tmp"
        pending.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pending.rename(metadata_path)
    except Exception:
        (folder / "metadata.tmp").unlink(missing_ok=True)
        model_path.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return folder


def _available_versions(root):
    if not root.is_dir():
        return []
    return sorted(
        (
            folder
            for folder in root.iterdir()
            if VERSION_PATTERN.fullmatch(folder.name)
            and folder.resolve().parent == root
            and (folder / METADATA_FILE).is_file()
        ),
        key=_version_number,
    )


def load_model(root, requested_version):
    """Load a trusted local version after checking its stored model digest."""
    root = Path(root).resolve()
    versions = _available_versions(root)
    by_name = {folder.name: folder for folder in versions}
    folder = versions[-1] if requested_version == "latest" and versions else None
    if folder is None:
        folder = by_name.get(requested_version)
    if folder is None:
        available = ", ".join(by_name) or "none"
        raise ValueError(
            f"Model version {requested_version!r} not found. Available: {available}"
        )

    model_path = (folder / MODEL_FILE).resolve()
    metadata_path = (folder / METADATA_FILE).resolve()
    if (
        model_path.parent != folder.resolve()
        or metadata_path.parent != folder.resolve()
    ):
        raise ValueError(
            f"Model version {folder.name} contains a path outside its folder"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if _sha256(model_path) != metadata.get("model_sha256"):
        raise ValueError(f"Model file SHA-256 mismatch for {folder.name}")
    return joblib.load(model_path), metadata
