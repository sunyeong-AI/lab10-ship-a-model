"""Split station-hour records and fingerprint the training rows."""

import hashlib

from sklearn.model_selection import train_test_split

from bike_data import TARGET, make_station_hours
from stationwatch.config import Config


def split_station_hours(config: Config):
    """Return stratified train, validation, and test frames with original indices."""
    rows = make_station_hours()
    train, holdout = train_test_split(
        rows, test_size=0.4, stratify=rows[TARGET], random_state=config.split_seed
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.5,
        stratify=holdout[TARGET],
        random_state=config.split_seed,
    )
    return train, validation, test


def training_fingerprint(train):
    """Hash training values and original row identities in index order."""
    csv = train.sort_index().to_csv(
        index=True, index_label="row_index", lineterminator="\n", float_format="%.17g"
    )
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()
