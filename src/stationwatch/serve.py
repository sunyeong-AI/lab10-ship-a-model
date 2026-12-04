"""Serve a stored stationwatch model locally with Gradio."""

import math
import os
from functools import partial

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import load_model
from stationwatch.train import positive_probability

HOURS = range(5, 23)
WEEKDAYS = range(7)
CAPACITIES = (15, 19, 23, 27, 35)
EVENT_VALUES = (0, 1)
MAX_RESTOCK_MINUTES = 719


def _number(value, label):
    if value is None:
        raise ValueError(f"{label} is required.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be a finite number.") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _choice(value, label, choices):
    number = _number(value, label)
    if number not in choices:
        raise ValueError(f"{label} must be one of: {', '.join(map(str, choices))}.")
    return int(number)


def _count(value, label, maximum):
    number = _number(value, label)
    if not number.is_integer() or not 0 <= number <= maximum:
        raise ValueError(f"{label} must be a whole number from 0 to {maximum}.")
    return int(number)


def predict_station(
    model,
    threshold,
    hour,
    weekday,
    temp_c,
    rain_mm,
    capacity,
    bikes_now,
    event_nearby,
    minutes_since_restock,
):
    """Validate the eight station inputs and return a probability and warning."""
    hour = _choice(hour, "Hour", HOURS)
    weekday = _choice(weekday, "Weekday", WEEKDAYS)
    temp_c = _number(temp_c, "Temperature")
    rain_mm = _number(rain_mm, "Rainfall")
    if rain_mm < 0:
        raise ValueError("Rainfall must be at least 0 mm.")
    capacity = _choice(capacity, "Dock capacity", CAPACITIES)
    bikes_now = _count(bikes_now, "Bikes currently available", capacity)
    event_nearby = _choice(event_nearby, "Nearby event", EVENT_VALUES)
    minutes_since_restock = _count(
        minutes_since_restock, "Minutes since restock", MAX_RESTOCK_MINUTES
    )
    features = pd.DataFrame(
        [
            [
                hour,
                weekday,
                temp_c,
                rain_mm,
                capacity,
                bikes_now,
                event_nearby,
                minutes_since_restock,
            ]
        ],
        columns=FEATURES,
    )
    probability = float(positive_probability(model, features)[0])
    return probability, probability >= threshold


def _predict_for_ui(model, threshold, *inputs):
    try:
        probability, warning = predict_station(model, threshold, *inputs)
    except ValueError as error:
        raise gr.Error(str(error)) from None
    status = "Restock warning" if warning else "No restock warning"
    return probability, f"{probability:.2%}", status


def build_app(model, metadata):
    """Connect the station input components to the saved model's prediction."""
    threshold = metadata["settings"]["warning_threshold"]
    version = metadata["version"]
    return gr.Interface(
        fn=partial(_predict_for_ui, model, threshold),
        inputs=[
            gr.Dropdown(list(HOURS), label="Hour of day (24-hour clock)", value=None),
            gr.Dropdown(
                list(WEEKDAYS), label="Weekday (0 = Monday, 6 = Sunday)", value=None
            ),
            gr.Number(label="Air temperature (°C)"),
            gr.Number(label="Rainfall during the hour (mm)"),
            gr.Dropdown(list(CAPACITIES), label="Station capacity (docks)", value=None),
            gr.Number(label="Bikes currently available (bikes)"),
            gr.Dropdown([("No", 0), ("Yes", 1)], label="Nearby event", value=None),
            gr.Number(label="Time since the last restock (minutes)"),
        ],
        outputs=[
            gr.Number(label="Stockout probability (0–1)"),
            gr.Textbox(label="Stockout probability (%)"),
            gr.Textbox(label="Restock warning"),
        ],
        title="Stationwatch",
        description=(
            "Estimate the chance a station runs out of bikes in the next hour. "
            f"Model version: {version}. Warning threshold: {threshold:.0%}."
        ),
        submit_btn="Predict",
        flagging_mode="never",
        analytics_enabled=False,
    )


def main():
    """Load the selected registry model and run the local interface."""
    root = os.environ.get("MODEL_ROOT", "registry")
    version = os.environ.get("MODEL_VERSION", "v0002")
    try:
        model, metadata = load_model(root, version)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot start Stationwatch: {error}") from None
    app = build_app(model, metadata)
    print(f"Stationwatch model {metadata['version']} is ready.", flush=True)
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
