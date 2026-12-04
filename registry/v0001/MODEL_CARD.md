# Stationwatch Model Card (v0001)

## Intended use

Estimate the chance a bike station runs out of bikes in the next hour. Operations staff can use the warning to prioritize stations for review and decide where to send a restocking van.

## Model

- Classifier — Logistic Regression with StandardScaler and C=1.0
- Warning threshold — 0.5
- Model seed — 42
- Split seed — 42

## Data

The default data generator produced 6,000 synthetic Lakeshore Bike Share station-hours. The fixed stratified 60/20/20 split contains 3,600 training, 1,200 validation, and 1,200 test rows. Model fitting and any feature scaling used only training rows.

Training data SHA-256 — `bbf1338d83ee40dd118a8ac4c4451d4d2332fc967d67d931f3e4baae9f5efb9c`

## Results

The most-common-label baseline and the model used the same validation rows.

| Evaluation | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation baseline | 0.7483 | 0.0000 | 0.0000 | 0.0000 | 898 | 0 | 302 | 0 |
| Validation model | 0.8358 | 0.7043 | 0.5993 | 0.6476 | 822 | 76 | 121 | 181 |

This development model was evaluated only on validation rows. The test set was reserved for the final selected model.

On validation, the model missed 121 stockouts and raised 76 false alarms.

A missed warning can leave riders without bikes. A false alarm can prompt an unnecessary van trip and delay service elsewhere.

## Limits

The model has only been evaluated on synthetic station-hour data. Performance and probability calibration at real stations, during service disruptions, and under changing travel patterns are unverified.
