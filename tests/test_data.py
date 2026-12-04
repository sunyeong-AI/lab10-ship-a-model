"""Verify split integrity and training fingerprints."""

from dataclasses import replace

from pandas.testing import assert_frame_equal

from bike_data import TARGET, make_station_hours
from stationwatch.config import Config
from stationwatch.data import split_station_hours, training_fingerprint


def test_stratified_split_preserves_all_rows():
    source = make_station_hours()
    splits = split_station_hours(Config())
    assert tuple(map(len, splits)) == (3600, 1200, 1200)

    seen = set()
    for split in splits:
        assert split.index.is_unique
        assert seen.isdisjoint(split.index)
        seen.update(split.index)
        assert_frame_equal(split, source.loc[split.index])
        expected = source[TARGET].value_counts(normalize=True) * len(split)
        assert (split[TARGET].value_counts().sub(expected).abs() <= 1).all()
    assert seen == set(source.index)


def test_same_split_seed_reproduces_splits_and_fingerprint():
    first = split_station_hours(Config())
    second = split_station_hours(Config())
    for first_part, second_part in zip(first, second, strict=True):
        assert_frame_equal(first_part, second_part)
    assert training_fingerprint(first[0]) == training_fingerprint(second[0])


def test_different_split_seed_changes_fingerprint():
    config = Config()
    train, _, _ = split_station_hours(config)
    other_train, _, _ = split_station_hours(
        replace(config, split_seed=config.split_seed + 1)
    )
    assert training_fingerprint(train) != training_fingerprint(other_train)


def test_model_seed_does_not_change_the_split():
    config = Config()
    first = split_station_hours(config)
    second = split_station_hours(replace(config, model_seed=config.model_seed + 1))
    for first_part, second_part in zip(first, second, strict=True):
        assert_frame_equal(first_part, second_part)
    assert training_fingerprint(first[0]) == training_fingerprint(second[0])
