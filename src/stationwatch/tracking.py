"""Append, read, and compare validation runs in a JSONL log."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from stationwatch.config import Config


def code_version():
    """Return the current Git commit and whether the working tree has changes."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return commit, None
    return commit, bool(status.strip())


def log_run(
    config: Config,
    fingerprint,
    metrics,
    *,
    baseline=False,
    phase="preliminary",
    sweep_id=None,
):
    """Append a completed validation run and return its record."""
    commit, dirty = code_version()
    settings = asdict(config)
    if baseline:
        settings["model_type"] = "most_frequent"
    record = {
        "run_id": uuid4().hex,
        "run_kind": "baseline" if baseline else "model",
        "phase": phase,
        "sweep_id": sweep_id,
        "settings": settings,
        "data_fingerprint": fingerprint,
        "git_commit": commit,
        "git_dirty": dirty,
        "validation_metrics": metrics,
    }
    path = Path(config.runs_dir) / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def read_runs(runs_dir):
    """Read the run records in execution order."""
    path = Path(runs_dir) / "runs.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as log:
        return [json.loads(line) for line in log]


def best_run(runs, *, fingerprint, split_seed, warning_threshold):
    """Find the highest validation F1 among comparable model runs."""
    candidates = (
        run
        for run in runs
        if run["run_kind"] == "model"
        and run["data_fingerprint"] == fingerprint
        and run["settings"]["split_seed"] == split_seed
        and run["settings"]["warning_threshold"] == warning_threshold
    )
    return max(
        candidates, key=lambda run: run["validation_metrics"]["f1"], default=None
    )
