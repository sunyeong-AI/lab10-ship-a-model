"""Fit classifiers on training rows and evaluate them on validation rows."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import FEATURES, TARGET
from stationwatch.config import Config


def fit_model(train, config: Config, *, baseline=False):
    """Fit the baseline or configured classifier using only training rows."""
    if baseline:
        model = DummyClassifier(strategy="most_frequent")
    elif config.model_type == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=config.logistic_c, random_state=config.model_seed),
        )
    else:
        model = RandomForestClassifier(
            n_estimators=config.forest_n_estimators, random_state=config.model_seed
        )
    return model.fit(train[FEATURES], train[TARGET])


def positive_probability(model, features):
    """Return the probabilities for the positive class."""
    positive_index = list(model.classes_).index(1)
    return model.predict_proba(features)[:, positive_index]


def evaluate_validation(model, validation, config: Config):
    """Score the model on the validation rows."""
    return evaluate_model(model, validation, config)


def evaluate_model(model, rows, config: Config):
    """Calculate binary metrics using the experiment's warning threshold."""
    features = rows[FEATURES]
    actual = rows[TARGET]
    if isinstance(model, DummyClassifier):
        predicted = model.predict(features)
    else:
        predicted = positive_probability(model, features) >= config.warning_threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
