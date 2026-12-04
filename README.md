# stationwatch: will this station run out of bikes?

Model card: [v0002 Model Card](registry/v0002/MODEL_CARD.md)

Run (PowerShell):

```powershell
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python -m stationwatch.serve
```

## What it does

Stationwatch helps operations staff assess next-hour stockout risk. Enter hour, weekday, temperature, rainfall, dock capacity, current bike count, nearby event status, and minutes since restock. The app returns a probability and restock warning.

## How to run it

Clone the [GitHub repository](https://github.com/sunyeong-AI/lab10-ship-a-model) and run from its root.

```sh
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -m stationwatch.sweep
python -m stationwatch.finalize --output reports/final_reproduced.json
```

The sweep rewrites `reports/results.csv`. Final reproduction keeps `reports/final.json` intact. Use a new output filename for each reproduction. See [Running the app](#running-the-app) and [Tests](#tests).

## Configuration

The frozen `Config` rejects invalid values and unknown names. Priority is defaults → YAML → `STATIONWATCH_*` → explicit CLI options. For example, [forest.yaml](configs/forest.yaml) sets `model_type: forest` and `forest_n_estimators: 100`.

Options include the split and model seeds, model type, logistic C, tree count, warning threshold, and output folders. For each setting, use uppercase with the `STATIONWATCH_` prefix for the environment variable and hyphens for the CLI flag, such as `STATIONWATCH_MODEL_SEED` and `--model-seed`. The parser takes YAML through `--config`. Formal runs use the fixed settings below. [`.env.example`](.env.example) lists the app's separate shell variables.

To print the effective settings with a CLI override:

```sh
python -c "from stationwatch.cli import parse_config; print(parse_config())" --config configs/forest.yaml --forest-n-estimators 50
```

## Data and split

The default `make_station_hours()` generates 6,000 synthetic rows with 4,491 negatives (74.85%) and 1,509 positives (25.15%). Missing values and duplicate rows were both zero. The stratified split uses seed 42 and preserves 3,600 training, 1,200 validation, and 1,200 test rows without overlap. Scaling and fitting use training rows only. Each run and model version records the training SHA-256 fingerprint.

## Experiments

The majority-label baseline found no stockouts despite 74.83% validation accuracy. Positive-class F1 balances precision and recall for stockout warnings. Logistic regression combines scaled inputs to estimate risk. A forest averages predictions from decision trees.

All candidates used the same split, model seed 42, and threshold 0.5.

| Candidate | Validation accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Most-common-label baseline | 0.7483 | 0.0000 | 0.0000 | 0.0000 |
| Logistic, C=0.1 | 0.8350 | 0.7114 | 0.5795 | 0.6387 |
| Logistic, C=1.0 | 0.8358 | 0.7043 | 0.5993 | 0.6476 |
| Logistic, C=10.0 | 0.8367 | 0.7054 | 0.6026 | 0.6500 |
| Forest, 50 trees | 0.8442 | 0.7170 | 0.6291 | 0.6702 |
| Forest, 100 trees | 0.8425 | 0.7198 | 0.6126 | 0.6619 |
| Forest, 200 trees | 0.8433 | 0.7262 | 0.6060 | 0.6606 |

The predeclared practical tie margin was 0.01 F1 and carried no statistical significance claim. All three forests qualified. We chose the 50-tree forest because it uses the fewest trees.

With the same split, model seeds 42, 43, and 44 gave F1 scores of 0.6702, 0.6608, and 0.6738 (mean 0.6683, range 0.6608–0.6738). We reused the sweep result for deployment seed 42. The repeats measure model randomness on one split.

The test set was scored only once for the selected model, after all model selection and hyperparameter decisions had been made using the validation set. Test accuracy was 0.8475, precision 0.7333, recall 0.6192, and F1 0.6715, close to validation F1 of 0.6702. Test counts were TN 830, FP 68, FN 115, and TP 187.

[results.csv](reports/results.csv) separates preliminary, sweep, and seed-repeat runs. Each sweep reruns all 11 experiments, including the two preliminary runs, and replaces the CSV with the current results. It can start without a prior CSV or local log. Each run gets a new ID and records its settings, fingerprint, validation metrics, and current Git commit. The extra `git_dirty` flag shows when uncommitted changes may make the commit alone insufficient to reproduce a run.

## Versions

| Version | Model | Recorded evaluation |
|---|---|---|
| [v0001](registry/v0001/MODEL_CARD.md) | Development logistic regression, C=1.0 | Validation F1 0.6476 |
| [v0002](registry/v0002/MODEL_CARD.md) | Delivered random forest, 50 trees | Validation F1 0.6702 and test F1 0.6715 |

Each version includes a model, metadata, and a generated card. Metadata records settings, metrics, the training fingerprint, library versions, and model SHA-256. The hash checks file integrity before loading. Trust depends on the source of the model and metadata. Never load untrusted Joblib files because pickle can execute code.

## Running the app

Use the PowerShell command at the top or run this in Bash or Zsh on macOS or Linux:

```sh
export MODEL_ROOT="registry"
export MODEL_VERSION="v0002"
python -m stationwatch.serve
```

Open [the local app](http://127.0.0.1:7860). The app displays the requested version and keeps serving it until restarted with a different setting. It reports missing or invalid inputs and lists available versions if the requested version is missing. See [app_check.txt](reports/app_check.txt) for actual startup, prediction, and error output.

## Tests

```sh
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

Both Ruff checks and 55 pytest cases passed locally. Tests cover configuration, reproducibility, run tracking, model selection, registry integrity, cards, and app predictions and errors.

## Limitations

The synthetic training data includes only five station capacities: 15, 19, 23, 27 and 35 docks. The application restricts capacity inputs to these values because model performance has not been validated for other station sizes.

Although the model achieved a test accuracy of 84.75%, it missed 115 out of 302 actual bike depletion cases (38.08%). Therefore, the application should be used as a decision-support tool for operations staff rather than as an automated system for dispatching restocking vehicles. The final decision should remain with the human operator.

False alarms can waste van trips. Real-station performance and probability calibration remain unverified.
