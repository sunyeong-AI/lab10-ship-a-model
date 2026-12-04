# Stationwatch Model Card (v0002)

## Intended use

Estimate the chance a bike station runs out of bikes in the next hour. Operations staff can use the warning to prioritize stations for review and decide where to send a restocking van.

## Model

- Classifier — Random Forest with 50 trees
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
| Validation model | 0.8442 | 0.7170 | 0.6291 | 0.6702 | 823 | 75 | 112 | 190 |
| Test model | 0.8475 | 0.7333 | 0.6192 | 0.6715 | 830 | 68 | 115 | 187 |

The test set was scored only once for the selected model, after all model selection and hyperparameter decisions had been made using the validation set.

The predeclared practical tie margin was 0.01 in positive-class validation F1. The margin was an operational decision rule and carried no statistical significance claim. The three forests were within 0.01 F1 of the validation leader. The 50-tree forest uses the fewest trees among those candidates.

Validation F1 by model seed was 42 = 0.6702, 43 = 0.6608, 44 = 0.6738. Only the model seed changed across repeats, with the data split held fixed. Mean F1 was 0.6683, with a range of 0.6608 to 0.6738.

Validation and test F1 were close (0.6702 and 0.6715). Test accuracy was 84.75%, and the model still missed 115 of 302 actual stockouts (38.08%). It raised 68 false alarms.

A missed warning can leave riders without bikes. A false alarm can prompt an unnecessary van trip and delay service elsewhere.

## Limits

The model has only been evaluated on synthetic station-hour data. Performance and probability calibration at real stations, during service disruptions, and under changing travel patterns are unverified.
