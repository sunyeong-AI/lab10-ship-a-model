# Stationwatch operations handover

Stationwatch estimates the chance that a bike station will run out of bikes in the next hour. It helps operations staff decide where to send restocking vehicles. The delivered model is `v0002`, a random forest with 50 trees. The app gives a warning when the estimated probability reaches 50%.

To start the app, activate the Conda environment and run:

```powershell
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python -m stationwatch.serve
```

Accuracy alone can be misleading. The baseline achieved 74.83% validation accuracy by predicting that stations would never run out of bikes. However, it did not identify a single stockout, resulting in an F1 score of 0.0000. We therefore selected positive-class F1 as our main measure because it considers both missed warnings and false alarms.

We compared six model settings. The three random forest models with 50, 100, and 200 trees performed within 0.01 F1 of the highest score. We treated this as a practical tie, not a statistical conclusion, and selected the model with the fewest trees. Its validation F1 was 0.6702.

We repeated the selected settings with three model seeds while keeping the data split unchanged. The average validation F1 was 0.6683, ranging from 0.6608 to 0.6738.

After all model choices were made using the validation data, only the selected model was evaluated on the test set, once. It achieved 84.75% accuracy, 0.7333 precision, 0.6192 recall, and 0.6715 F1.

Despite its relatively high accuracy, the model missed 115 of 302 actual stockouts (38.08%) and produced 68 false alarms. Missed warnings may leave customers without bikes, while false alarms may waste vehicle trips and delay service at other stations.

Since the model was trained and evaluated on synthetic data, its performance at real stations remains unknown. The app should support operational decisions rather than automatically dispatch vehicles. The final decision should remain with operations staff.

Model settings, the training data fingerprint, and library versions are recorded in `registry/v0002/metadata.json`. Experiment results are available in `reports/results.csv` and `reports/final.json`.

The sweep reproduces all 11 validation runs without relying on previous local logs. Each execution replaces the results table while preserving the experiment history in the run log.

To reproduce the formal experiments and verify the final results, run:

```sh
python -m stationwatch.sweep
python -m stationwatch.finalize --output reports/final_reproduced.json
```
