"""Check how settings are merged and rejected."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from stationwatch.cli import parse_config
from stationwatch.config import Config, load_config


@pytest.mark.parametrize(
    ("yaml_seed", "env_seed", "cli_seed", "expected"),
    [
        (None, None, None, 42),
        (11, None, None, 11),
        (11, "12", None, 12),
        (11, "12", "13", 13),
    ],
)
def test_config_precedence(
    tmp_path, monkeypatch, yaml_seed, env_seed, cli_seed, expected
):
    monkeypatch.delenv("STATIONWATCH_MODEL_SEED", raising=False)
    args = []
    if yaml_seed is not None:
        path = tmp_path / "config.yaml"
        path.write_text(f"model_seed: {yaml_seed}\n", encoding="utf-8")
        args.extend(["--config", str(path)])
    if env_seed is not None:
        monkeypatch.setenv("STATIONWATCH_MODEL_SEED", env_seed)
    if cli_seed is not None:
        args.extend(["--model-seed", cli_seed])

    config = parse_config(args)
    assert config.model_seed == expected
    assert config.split_seed == 42


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"split_seed": -1}, "split_seed must be an integer"),
        ({"model_seed": True}, "model_seed must be an integer"),
        ({"model_type": "tree"}, "model_type must be logistic or forest"),
        ({"logistic_c": float("inf")}, "logistic_c must be a finite positive number"),
        ({"forest_n_estimators": 0}, "forest_n_estimators must be a positive integer"),
        ({"warning_threshold": 1.1}, "warning_threshold must be a number from 0 to 1"),
        (
            {"warning_threshold": "0.5"},
            "warning_threshold must be a number from 0 to 1",
        ),
        ({"runs_dir": " "}, "runs_dir must be a nonempty path string"),
    ],
)
def test_invalid_settings(settings, message):
    with pytest.raises(ValueError, match=message):
        Config(**settings)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("model_sead: 4", "Unknown YAML setting: 'model_sead'"),
        ("- forest", "must contain a mapping"),
        ("model_type: [", "Cannot read config"),
        ("forest_n_estimators: 0", "forest_n_estimators must be a positive integer"),
    ],
)
def test_invalid_yaml(tmp_path, contents, message):
    path = tmp_path / "config.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_unknown_environment_setting(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_MODEL_SEAD", "4")
    with pytest.raises(ValueError, match="Unknown environment setting"):
        load_config()


def test_invalid_environment_value(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_SPLIT_SEED", "bad")
    with pytest.raises(ValueError, match="STATIONWATCH_SPLIT_SEED must be of type int"):
        load_config()


def test_environment_converts_float_and_integer(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_WARNING_THRESHOLD", "0.65")
    monkeypatch.setenv("STATIONWATCH_FOREST_N_ESTIMATORS", "75")
    config = load_config()
    assert config.warning_threshold == 0.65
    assert config.forest_n_estimators == 75


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--model-see", "4"], "unrecognized arguments: --model-see 4"),
        (["--split-seed", "-1"], "split_seed must be an integer"),
    ],
)
def test_cli_reports_errors(args, message, capsys):
    with pytest.raises(SystemExit) as error:
        parse_config(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_unknown_override():
    with pytest.raises(ValueError, match="Unknown CLI setting: 'model_sead'"):
        load_config(overrides={"model_sead": 5})


def test_config_is_frozen():
    config = Config()
    with pytest.raises(FrozenInstanceError):
        config.model_seed = 9


@pytest.mark.parametrize(
    ("file", "model_type"), [("base.yaml", "logistic"), ("forest.yaml", "forest")]
)
def test_example_yaml(file, model_type):
    config = load_config(Path("configs") / file)
    assert config.model_type == model_type
    assert config.warning_threshold == 0.5
