# Spotter Freight Rate ML Assessment

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
Place the four supplied CSVs in `data/` (they are included in this package), then run:

```bash
python -m src.train
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs/scorer_results
```

The training script reports chronological holdout metrics, fits the model on all labeled rows, writes exactly 12,000 final predictions in the provided template order, and predicts the 31 fixed December dates. The scoring script validates both output files and creates the December chart.

## Method
- Target: `posted_rate`; identifier excluded: `load_id`.
- Date features: year, month, ISO week, day of week, and days since 2000-01-01.
- Categorical route/equipment fields are ordinal-encoded using categories learned from training data; unseen categories become missing.
- Missing numeric and encoded categorical values are left as NaN for the histogram gradient boosting model's native missing-value handling.
- Validation strategy: chronological holdout; earliest 80% of labeled rows for training, latest 20% for holdout. This better reflects predicting later loads than a random split.
- Model: `HistGradientBoostingRegressor`, compared with a training-mean baseline using MAE, RMSE, and MAPE.

## Outputs
- `outputs/holdout_metrics.json`
- `outputs/validation_predictions.csv`
- `outputs/december_predictions.csv`
- `outputs/scorer_results/candidate_december.png`

Do not describe holdout metrics as Spotter's final hidden-test score; the provided scorer explicitly states that final validation metrics are calculated by Spotter after submission.
