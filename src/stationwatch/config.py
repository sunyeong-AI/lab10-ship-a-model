"""Load and validate experiment settings."""

import math
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    """Settings shared by the training and evaluation code."""

    split_seed: int = 42
    model_seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_n_estimators: int = 100
    warning_threshold: float = 0.5
    runs_dir: str = "runs"
    versions_dir: str = "registry"

    def __post_init__(self):
        for name in ("split_seed", "model_seed"):
            seed = getattr(self, name)
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError(f"{name} must be an integer from 0 to {2**32 - 1}")
        if self.model_type not in ("logistic", "forest"):
            raise ValueError("model_type must be logistic or forest")
        if not _is_finite_number(self.logistic_c) or self.logistic_c <= 0:
            raise ValueError("logistic_c must be a finite positive number")
        if type(self.forest_n_estimators) is not int or self.forest_n_estimators < 1:
            raise ValueError("forest_n_estimators must be a positive integer")
        if not _is_finite_number(self.warning_threshold) or not (
            0 <= self.warning_threshold <= 1
        ):
            raise ValueError("warning_threshold must be a number from 0 to 1")
        for name in ("runs_dir", "versions_dir"):
            path = getattr(self, name)
            if not isinstance(path, str) or not path.strip() or "\x00" in path:
                raise ValueError(f"{name} must be a nonempty path string")


def _is_finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def load_config(yaml_path=None, overrides=None):
    """Apply YAML, environment variables, and explicit overrides in that order."""
    setting_types = {field.name: field.type for field in fields(Config)}
    config = Config()
    if yaml_path is not None:
        try:
            yaml_settings = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as error:
            raise ValueError(f"Cannot read config {yaml_path}: {error}") from error
        if not isinstance(yaml_settings, dict):
            raise ValueError(f"Config {yaml_path} must contain a mapping")
        _check_names(yaml_settings, setting_types, "YAML")
        config = replace(config, **yaml_settings)

    prefix = "STATIONWATCH_"
    env_settings = {}
    for variable, value in os.environ.items():
        if variable.startswith(prefix):
            name = variable.removeprefix(prefix).lower()
            if name not in setting_types:
                raise ValueError(f"Unknown environment setting: {variable}")
            try:
                env_settings[name] = setting_types[name](value)
            except ValueError as error:
                expected = setting_types[name].__name__
                raise ValueError(f"{variable} must be of type {expected}") from error

    config = replace(config, **env_settings)
    if overrides is not None:
        _check_names(overrides, setting_types, "CLI")
        config = replace(config, **overrides)
    return config


def _check_names(settings, setting_types, source):
    for name in settings:
        if name not in setting_types:
            raise ValueError(f"Unknown {source} setting: {name!r}")
